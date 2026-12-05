"""Graph build flow: phases and resume, fingerprints, locks, incremental append, artifacts and records."""
from __future__ import annotations

import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from kb_pipeline import db
from kb_pipeline.graph import resolution
from kb_pipeline.graph.build import graph_paths
from kb_pipeline.graph.llm import ChatClient, LLMCache, LLMSpec
from kb_pipeline.graph.units import ChunkRef, Unit
from kb_pipeline.localfs.scanner import stable_int
from kb_pipeline.models import KBSource, SourceFile
from kb_pipeline.vector.qdrant import activate_graph_aliases, restore_graph_aliases

from _support import _CodexAudit20260906TestsSupport, _CodexFinalTestsSupport, _block, _bundle_dir, _repo_file


class GraphPathRegressionTests(unittest.TestCase):
    def test_future_build_artifacts_are_versioned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = SimpleNamespace(graph_work_dir=root)
            source = KBSource(
                kb_id="work_product",
                collection="kb_product",
                source_root="Catalog Library",
                source_type="local_mirror",
                max_tokens=400,
                overlap_tokens=80,
            )
            legacy = graph_paths(settings, source)
            versioned = graph_paths(settings, source, "product-20260713-120000-test")
        self.assertEqual(legacy.output_dir, root / "work" / "product")
        self.assertEqual(
            versioned.output_dir,
            root / "work" / "product" / "product-20260713-120000-test",
        )
        self.assertEqual(versioned.units_file, versioned.work_dir / "units.jsonl")
        self.assertEqual(versioned.cache_file, root / "cache" / "product.sqlite")

    def test_graph_alias_switch_and_rollback_are_atomic_batches(self) -> None:
        old_version = "product-20260627-223336"
        new_version = "product-20260713-120000-test"

        class FakeQdrant:
            def __init__(self):
                self.aliases = {
                    "graph_product_entity": f"graph_product_entity__{old_version}",
                    "graph_product_relation": f"graph_product_relation__{old_version}",
                }
                self.collections = {
                    *self.aliases.values(),
                    f"graph_product_entity__{new_version}",
                    f"graph_product_relation__{new_version}",
                }
                self.batch_sizes: list[int] = []

            def get_aliases(self):
                return SimpleNamespace(
                    aliases=[
                        SimpleNamespace(alias_name=alias, collection_name=target)
                        for alias, target in self.aliases.items()
                    ]
                )

            def get_collections(self):
                return SimpleNamespace(
                    collections=[SimpleNamespace(name=name) for name in self.collections]
                )

            def update_collection_aliases(self, operations):
                self.batch_sizes.append(len(operations))
                for operation in operations:
                    delete_alias = getattr(operation, "delete_alias", None)
                    create_alias = getattr(operation, "create_alias", None)
                    if delete_alias is not None:
                        self.aliases.pop(delete_alias.alias_name, None)
                    if create_alias is not None:
                        self.aliases[create_alias.alias_name] = create_alias.collection_name

        q = FakeQdrant()
        activated = activate_graph_aliases(
            q,
            source_collection="kb_product",
            graph_version=new_version,
        )
        self.assertEqual(set(q.aliases.values()), {
            f"graph_product_entity__{new_version}",
            f"graph_product_relation__{new_version}",
        })
        self.assertTrue(restore_graph_aliases(q, activated["previous"]))
        self.assertEqual(set(q.aliases.values()), {
            f"graph_product_entity__{old_version}",
            f"graph_product_relation__{old_version}",
        })
        self.assertEqual(q.batch_sizes, [4, 4])


class RebuildPolicyTests(unittest.TestCase):
    """The combinations of the automatic rebuild policy had zero coverage before -- they decide when hours of
    LLM spend are committed."""

    def _prepare(self, tmp: str, *, policy: dict, chunks: list[dict], baseline: list[str] | None,
                 finished_days_ago: float = 10.0, content_hash: str | None = None):
        from unittest import mock

        from kb_pipeline import discovery
        from kb_pipeline.graph import build as build_mod

        root = Path(tmp); (root / "库").mkdir()
        state = root / "s.db"; db.init_db(state)
        with db.connect(state) as con:
            src, _ = discovery.enroll(con, root, "库")
            discovery.set_config(con, src.kb_id, {"graph_enabled": True, **policy})
            if baseline is not None:
                build_id = db.begin_graph_build(con, source_key=src.kb_id, kb_id=src.kb_id,
                                                source_collection=src.collection, graph_version="v1")
                db.finish_graph_build(con, build_id, status="done", source_content_hash=content_hash or "h0")
                con.execute("UPDATE graph_builds SET finished_at = ? WHERE graph_build_id = ?",
                            (int(time.time() - finished_days_ago * 86400), build_id))
                db.replace_graph_build_chunks(con, build_id, [{"point_id": pid} for pid in baseline])
            con.commit()
        settings = SimpleNamespace(state_db=state, mirror_root=root,
                                   qdrant_url="http://q", qdrant_api_key="")
        source = discovery.enrolled_sources(state, root)[src.kb_id]
        patcher = mock.patch.object(build_mod, "active_source_chunks", return_value=chunks)
        patcher.start(); self.addCleanup(patcher.stop)
        return build_mod, settings, src.kb_id, source

    def test_interval_and_ratio_combinations(self) -> None:
        base = [{"point_id": f"p{i}", "chunk_uid": f"u{i}", "doc_id": "d", "content_version": "v"}
                for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            # Interval elapsed + corpus changed -> should rebuild
            mod, settings, key, source = self._prepare(
                tmp, policy={"graph_rebuild_interval": "7d"},
                chunks=base + [{"point_id": "new", "chunk_uid": "un", "doc_id": "d", "content_version": "v2"}],
                baseline=[c["point_id"] for c in base], finished_days_ago=10)
            decision = mod.evaluate_rebuild(settings, source_key=key, source=source)
            self.assertTrue(decision["due"], decision)

    def test_evaluating_the_policy_does_not_touch_the_schema(self) -> None:
        """The console evaluates the rebuild policy of every KB with a graph once a minute: nothing on that path may
        create tables or run migrations."""
        from unittest import mock

        base = [{"point_id": f"p{i}", "chunk_uid": f"u{i}", "doc_id": "d", "content_version": "v"} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._prepare(
                tmp, policy={"graph_rebuild_interval": "7d"}, chunks=base + [dict(base[0], point_id="new")],
                baseline=[c["point_id"] for c in base], finished_days_ago=10)
            with mock.patch.object(db, "init_db", side_effect=AssertionError("evaluating the policy must not initialise the state database")), \
                    mock.patch.object(db, "migrate_schema", side_effect=AssertionError("evaluating the policy must not run migrations")):
                decision = mod.evaluate_rebuild(settings, source_key=key, source=source)
            self.assertTrue(decision["due"], decision)

    def test_interval_due_but_corpus_unchanged_is_skipped(self) -> None:
        chunks = [{"point_id": "p1", "chunk_uid": "u1", "doc_id": "d", "content_version": "v"}]
        with tempfile.TemporaryDirectory() as tmp:
            from kb_pipeline.graph.build import source_snapshot_hash

            mod, settings, key, source = self._prepare(
                tmp, policy={"graph_rebuild_interval": "1d"}, chunks=chunks,
                baseline=["p1"], finished_days_ago=30,
                content_hash=source_snapshot_hash(chunks))
            decision = mod.evaluate_rebuild(settings, source_key=key, source=source)
            self.assertFalse(decision["due"])      # not a character of the corpus changed; no need to burn hours of LLM again
            self.assertEqual(decision.get("skipped_reason"), "source_unchanged_since_last_build")

    def test_no_policy_means_first_build_only(self) -> None:
        chunks = [{"point_id": "p1", "chunk_uid": "u1", "doc_id": "d", "content_version": "v"}]
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._prepare(tmp, policy={}, chunks=chunks, baseline=["p1"])
            decision = mod.evaluate_rebuild(settings, source_key=key, source=source)
            self.assertFalse(decision["due"])
            self.assertEqual(decision["reason"], "no_policy")

    def test_invalid_operator_falls_back_to_or(self) -> None:
        """Health check B12: an operator other than or / and is treated as or and logged, so one KB does not
        fail the whole check-rebuild round."""
        base = [{"point_id": f"p{i}", "chunk_uid": f"u{i}", "doc_id": "d", "content_version": "v"}
                for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._prepare(
                tmp, policy={"graph_rebuild_interval": "7d", "graph_rebuild_operator": "xor"},
                chunks=base + [{"point_id": "new", "chunk_uid": "un", "doc_id": "d", "content_version": "v2"}],
                baseline=[c["point_id"] for c in base], finished_days_ago=10)
            decision = mod.evaluate_rebuild(settings, source_key=key, source=source)
        self.assertTrue(decision["due"], decision)
        self.assertEqual(decision["operator"], "or")

    def test_new_chunk_count_threshold(self) -> None:
        """Triggered by an absolute count. A ratio is not comparable between KBs of very different size --
        20% growth on a 1496-file KB is hundreds of chunks, 20% on a 28-file KB is just a few."""
        base = [{"point_id": f"p{i}", "chunk_uid": f"u{i}", "doc_id": "d", "content_version": "v"}
                for i in range(10)]
        baseline = [c["point_id"] for c in base]

        def decide(new_count: int) -> dict:
            fresh = [{"point_id": f"n{i}", "chunk_uid": f"un{i}", "doc_id": "d",
                      "content_version": "v2"} for i in range(new_count)]
            with tempfile.TemporaryDirectory() as tmp:
                mod, settings, key, source = self._prepare(
                    tmp, policy={"graph_rebuild_new_chunk_count": 5},
                    chunks=base + fresh, baseline=baseline)
                return mod.evaluate_rebuild(settings, source_key=key, source=source)

        self.assertFalse(decide(4)["due"])          # one short does not count
        due = decide(5)
        self.assertTrue(due["due"], due)            # exactly at the threshold counts
        cond = [c for c in due["conditions"] if c["name"] == "new_chunk_count"]
        self.assertEqual(len(cond), 1, due)
        self.assertEqual(cond[0]["threshold"], 5)
        self.assertEqual(cond[0]["new_chunks"], 5)

    def test_percent_over_100_is_clamped_at_save_and_at_read(self) -> None:
        """Clamped in both places: at save time the stored value is rewritten (otherwise the UI would show 150
        while the behaviour follows 100), and at read time it is caught again (the config can also be changed
        through the CLI or by writing the database directly)."""
        from kb_pipeline import discovery
        from kb_server.service import normalize_graph_updates

        updates = {"graph_rebuild_new_chunk_pct": "150%"}
        self.assertEqual(
            normalize_graph_updates(updates)["graph_rebuild_new_chunk_pct"], "100%")
        # Values within range are untouched
        self.assertEqual(
            normalize_graph_updates({"graph_rebuild_new_chunk_pct": "20%"})
            ["graph_rebuild_new_chunk_pct"], "20%")

        with tempfile.TemporaryDirectory() as tmp:
            src = discovery.build_source(Path(tmp), "库",
                                         {"graph_rebuild_new_chunk_pct": "300%"}, kb_id="kb_001")
            self.assertEqual(src.graph_rebuild_policy.new_chunk_ratio, 1.0)

    def test_two_new_chunk_units_are_mutually_exclusive(self) -> None:
        """If both units of the same condition were in effect at once, the operator's semantics would be
        undefined. The console dropdown is already either-or; this blocks direct API calls that bypass the
        UI."""
        from kb_server import service

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            limits = {"embedding_max_model_len": 4096, "effective_max_model_len": 4096,
                      "max_tokens_cap": 3276, "max_tokens_min": 128, "cap_ratio": 0.8,
                      "overlap_rule": "", "live": False}
            base = {"max_tokens": 400, "overlap_tokens": 80,
                    "graph_chunk_size": 1200, "graph_chunk_overlap": 100}
            with db.connect(state) as con:
                both = service._validate_config(
                    con, {**base, "graph_rebuild_new_chunk_pct": "20%",
                          "graph_rebuild_new_chunk_count": 300}, {}, limits)
                self.assertTrue(any("either a percentage or a chunk count" in e for e in both), both)
                # Each on its own is valid
                for one in ({"graph_rebuild_new_chunk_pct": "20%"},
                            {"graph_rebuild_new_chunk_count": 300}):
                    self.assertEqual(service._validate_config(con, {**base, **one}, {}, limits), [])
                bad = service._validate_config(
                    con, {**base, "graph_rebuild_new_chunk_count": 0}, {}, limits)
                self.assertTrue(any("new chunk count" in e for e in bad), bad)

    def test_never_built_is_always_due(self) -> None:
        chunks = [{"point_id": "p1", "chunk_uid": "u1", "doc_id": "d", "content_version": "v"}]
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._prepare(tmp, policy={"graph_rebuild_interval": "7d"},
                                                       chunks=chunks, baseline=None)
            decision = mod.evaluate_rebuild(settings, source_key=key, source=source)
            self.assertTrue(decision["due"])       # never built means due


class EmptyGraphSourceTests(unittest.TestCase):
    """A KB with not a single file parsed must not trigger a graph build, nor be fed to GraphRAG."""

    def _settings(self, tmp: Path):
        return SimpleNamespace(
            runtime_dir=tmp / "runtime", state_db=tmp / "state.db",
            graphrag_root=tmp / "graphrag", graph_work_dir=tmp / "work",
        )

    def _source(self):
        return KBSource(
            kb_id="project_materials", collection="kb_project", source_root="Synthetic Delta",
            source_type="local_mirror", max_tokens=400, overlap_tokens=80, graph_enabled=True,
        )

    def test_rebuild_policy_reports_no_content_instead_of_due(self) -> None:
        # Otherwise the nightly rebuild check would leave a failed record for every new KB
        from kb_pipeline.graph import build as build_mod

        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            db.init_db(settings.state_db)
            verdict = build_mod.evaluate_rebuild(settings, source_key="Synthetic Delta", source=self._source())
        self.assertFalse(verdict["due"])
        self.assertEqual(verdict["reason"], "no_active_content")

    def test_prepare_graph_input_refuses_an_empty_source(self) -> None:
        # A manual build bypasses the policy layer, so this must block on its own -- an empty input directory
        # would only make GraphRAG report an error unrelated to the root cause.
        from kb_pipeline.graph import build as build_mod

        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            db.init_db(settings.state_db)
            source = self._source()
            paths = build_mod.graph_paths(settings, source, "v1")
            with self.assertRaises(build_mod.NoGraphCorpus) as caught:
                build_mod.prepare_graph_input(settings, source, paths=paths, q=object())
        self.assertIn("no active chunks", str(caught.exception))


class KbIsolationTests(unittest.TestCase):
    """With two knowledge bases side by side, every boundary of the graph build must see only its own KB.

    Cross-KB leakage is invisible: entities from another KB end up in the graph while every count and
    reconciliation still passes. These assertions pin down each boundary.
    """

    def _settings(self, tmp: Path):
        return SimpleNamespace(
            runtime_dir=tmp / "runtime", state_db=tmp / "state.db",
            graphrag_root=tmp / "g", graph_work_dir=tmp / "w", embedding_dim=1024,
        )

    def _seed(self, con, settings, *, collection: str, source_root: str, rel_path: str, text: str):
        from kb_pipeline.localfs.scanner import stable_int
        from kb_pipeline.models import SourceFile, UnifiedChunk

        file_key = stable_int(f"file:{collection}:{rel_path}")
        parent = str(Path(rel_path).parent)
        file = SourceFile(
            kb_id=collection, collection=collection, source_root=source_root,
            source_type="local_mirror", file_key=file_key,
            source_path=f"{source_root}/{rel_path}", rel_path=rel_path,
            filename=Path(rel_path).name, dir="" if parent == "." else parent,
            physical_path="/x", mime_type="application/pdf", size=10, mtime=1,
            checksum=f"c{file_key}",
        )
        db.upsert_file(con, file, status="indexed")
        fid = db.file_id_for(collection, file_key)
        db.replace_chunks(
            con, file_id=fid, collection=collection, content_version="v1",
            chunks=[UnifiedChunk(chunk_uid=f"{collection}:{file_key}:v1:pdf:b0:0",
                                 chunk_index=0, text="x", block=_block("b0", "x"))],
            point_ids=[f"pt-{collection}"],
        )
        return KBSource(kb_id=collection, collection=collection, source_root=source_root,
                        source_type="local_mirror", max_tokens=400, overlap_tokens=80)

    def test_every_graph_boundary_stays_inside_one_kb(self) -> None:
        from kb_pipeline.graph import build as build_mod
        from kb_pipeline.vector.qdrant import graph_collection_name

        with tempfile.TemporaryDirectory() as tmp:
            settings = self._settings(Path(tmp))
            db.init_db(settings.state_db)
            with db.connect(settings.state_db) as con:
                a = self._seed(con, settings, collection="kb_003", source_root="知识库",
                               rel_path="技术/编译原理.pdf", text="A库独有内容")
                b = self._seed(con, settings, collection="kb_004", source_root="Catalog Library",
                               rel_path="手册/安装.pdf", text="B库独有内容")
                con.commit()

                # Chunk ledger: each sees only its own
                for source in (a, b):
                    refs = db.active_chunk_refs(con, source.collection)
                    self.assertEqual(len(refs), 1)
                    self.assertTrue(refs[0]["chunk_uid"].startswith(source.collection))

                paths_a = build_mod.graph_paths(settings, a, "v1")
                paths_b = build_mod.graph_paths(settings, b, "v1")

            # Graph workspace and cache: one per KB
            self.assertNotEqual(paths_a.work_dir, paths_b.work_dir)
            self.assertNotEqual(paths_a.cache_file, paths_b.cache_file)

            # Qdrant graph collections: names do not collide
            names_a = {graph_collection_name("kb_003", t, "v1") for t in ("entity", "relation")}
            names_b = {graph_collection_name("kb_004", t, "v1") for t in ("entity", "relation")}
            self.assertEqual(names_a & names_b, set())


class GraphCacheFingerprintTests(unittest.TestCase):
    """The "resume build" button is a promise about cost: LLM calls that already ran come back instantly.

    But the cache key is a hash of a single call's input_args, and the exclusion list holds only metrics /
    stream / timeout / base_url / api_base / api_key / drop_params -- model and messages are both in the key.
    Switch the build model, re-extract the labels once, tweak a chunking parameter, and the old cache is all
    useless; clicking "resume build" then is hours of a full rerun while the button says "resume".

    So a config fingerprint is recorded when the build starts, and after a pause it is compared with the
    current config."""

    # _resolve_graph_llm reads graph_llm from the **database** (by kb_id), not from the KBSource passed in,
    # so the fixture must create real kb_sources rows + a model registry.
    def _prep(self, tmp: str):
        from kb_pipeline import discovery

        root = Path(tmp); (root / "Catalog Library").mkdir(exist_ok=True)
        state = root / "s.db"
        db.init_db(state)
        with db.connect(state) as con:
            for name, model in (("抽取", "m-extract"), ("摘要", "m-sum"),
                                ("社区", "m-comm"), ("另一个", "m-other")):
                db.upsert_llm(con, name=name, base_url="http://x/v1",
                              api_key="k", model_id=model)
            src, _ = discovery.enroll(con, root, "Catalog Library")
            con.commit()
        return root, state, src.kb_id

    def _fp(self, root: Path, state: Path, kb_id: str, config: dict | None = None) -> str:
        from kb_pipeline import discovery
        from kb_pipeline.graph.build import graph_cache_fingerprint

        # Write the full set of relevant keys every time: set_config merges, so writing only the difference
        # would let one test case's changes leak into the next.
        full = {
            "graph_llm": {"extract": "抽取", "summarize": "摘要"},
            "graph_entity_types": ["alpha", "beta"],
            "graph_language": "Chinese",
            "graph_predicates": [{"name": "part_of"}],
            "graph_parent_types": {"alpha": "thing"},
            "graph_unit_chunks": 3,
            "graph_max_gleanings": 1,
        }
        full.update(config or {})
        with db.connect(state) as con:
            discovery.set_config(con, kb_id, full)
            con.commit()
            stored = discovery.get_config(con, kb_id)
        source = discovery.build_source(root, "Catalog Library", stored,
                                        kb_id=kb_id, collection=kb_id)
        return graph_cache_fingerprint(self._settings(state), source)

    def _settings(self, state: Path):
        """The fingerprint only reads the model registry from the state database, no file; runtime_dir stays inside
        the temporary directory."""
        return SimpleNamespace(state_db=state, runtime_dir=state.parent / "runtime")

    def test_everything_that_invalidates_the_cache_changes_the_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, state, kb_id = self._prep(tmp)
            base = self._fp(root, state, kb_id)
            for label, cfg in (
                ("换建图模型", {"graph_llm": {"extract": "另一个", "summarize": "摘要"}}),
                ("改类型表", {"graph_entity_types": ["pin", "voltage"]}),
                ("改输出语言", {"graph_language": "English"}),
                ("改谓词表", {"graph_predicates": [{"name": "requires"}]}),
                ("改父类", {"graph_parent_types": {"alpha": "other"}}),
                ("改合并切片数", {"graph_unit_chunks": 2}),
                ("改补漏轮数", {"graph_max_gleanings": 0}),
            ):
                self.assertNotEqual(self._fp(root, state, kb_id, cfg), base,
                                    f"{label} 之后指纹没变")

    def test_the_build_record_carries_the_fingerprint(self) -> None:
        """The fingerprint must be stored **when the build starts**: a pause goes through the exception path,
        and computing it then would hash the already-changed config, so it would always compare equal."""
        source = _repo_file("app/kb_pipeline/graph/build.py")
        begin = source.split("build_id = db.begin_graph_build(", 1)[1].split("\n\n", 1)[0]
        self.assertIn("cache_fingerprint=graph_cache_fingerprint(", begin,
                      "指纹必须在开建时落库:暂停走的是异常路径,那时再算就算的是"
                      "被改过的配置,等于永远相等")
        self.assertIn("ALTER TABLE graph_builds ADD COLUMN cache_fingerprint TEXT",
                      _repo_file("app/kb_pipeline/db.py"))

    def _paused_row(self, root: Path, state: Path, kb_id: str, *,
                    fingerprint: str, corpus: str | None):
        """Create a build record "paused here" and return (con, row) for the server-side verdict."""
        from kb_pipeline import discovery

        con = db.connect(state).__enter__()
        stored = discovery.get_config(con, kb_id)
        source = discovery.build_source(root, "Catalog Library", stored,
                                        kb_id=kb_id, collection=kb_id)
        bid = db.begin_graph_build(
            con, source_key="Catalog Library", kb_id=kb_id,
            source_collection=source.collection, graph_version="v-test",
            cache_fingerprint=fingerprint)
        con.execute("UPDATE graph_builds SET status='cancelled', source_content_hash=? "
                    "WHERE graph_build_id=?", (corpus, bid))
        con.commit()
        row = con.execute(
            "SELECT cache_fingerprint, source_content_hash FROM graph_builds "
            "WHERE graph_build_id=?", (bid,)).fetchone()
        return con, row, source

    def _verdict(self, root: Path, state: Path, kb_id: str, *,
                 fingerprint: str, corpus: str | None):
        from unittest import mock

        from kb_server import service

        con, row, _ = self._paused_row(root, state, kb_id,
                                       fingerprint=fingerprint, corpus=corpus)
        try:
            with mock.patch.object(service, "settings", lambda: SimpleNamespace(
                    state_db=state, mirror_root=root, runtime_dir=state.parent / "runtime")):
                return service._paused_cache_reuse(con, kb_id, row)
        finally:
            con.close()

    def test_it_does_say_resume_when_nothing_changed(self) -> None:
        """The other half: when neither config nor corpus changed, the verdict must be resumable. Without this
        the mechanism would degrade into "never resumable" -- worse than nothing, since "resume build" would
        never appear again."""
        from kb_pipeline import discovery
        from kb_pipeline.graph.build import source_snapshot_hash

        with tempfile.TemporaryDirectory() as tmp:
            root, state, kb_id = self._prep(tmp)
            fp = self._fp(root, state, kb_id)
            with db.connect(state) as con:
                corpus = source_snapshot_hash(db.active_chunk_refs(con, kb_id))
            out = self._verdict(root, state, kb_id, fingerprint=fp, corpus=corpus)
        self.assertTrue(out["cache_reusable"], out)
        self.assertEqual(out["cache_stale"], "")

    def test_changing_the_tags_flips_it_back_to_a_full_rebuild(self) -> None:
        """The user's own words: once the labels change, it should go back to "build now / rebuild"."""
        from kb_pipeline.graph.build import source_snapshot_hash

        with tempfile.TemporaryDirectory() as tmp:
            root, state, kb_id = self._prep(tmp)
            old_fp = self._fp(root, state, kb_id)
            with db.connect(state) as con:
                corpus = source_snapshot_hash(db.active_chunk_refs(con, kb_id))
            # The record keeps the old fingerprint while the current config has a different set of labels
            self._fp(root, state, kb_id, {"graph_entity_types": ["pin", "voltage"]})
            out = self._verdict(root, state, kb_id, fingerprint=old_fp, corpus=corpus)
        self.assertFalse(out["cache_reusable"])
        self.assertIn("labels", out["cache_stale"])

    def test_an_old_record_without_a_fingerprint_never_promises_resume(self) -> None:
        """This column was added later. Old records do not know which config was used, so no promise can be
        made out of thin air."""
        svc = _repo_file("app/kb_server/service.py")
        body = svc.split("def _paused_cache_reuse", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("if not stored_fp:", body)
        self.assertIn("source_content_hash", body)   # the corpus dimension is compared too
        self.assertIn('"cache_reusable": False', body)   # no promise when it cannot be computed


class GraphPhaseResumeTests(unittest.TestCase):
    """Graph build phase marks + per-phase retries + resuming the same version.

    When an hours-long build stopped at the last step (Neo4j hiccuped), the only option used to be starting
    over: the LLM cache answers instantly, but the write-back and import had to be redone in full. Now every
    heavy phase leaves a mark when it completes, and when neither config nor corpus changed, resuming the
    same version skips it outright.
    """

    def _state(self, tmp: str) -> Path:
        state = Path(tmp) / "s.db"
        db.init_db(state)
        return state

    def _build(self, state: Path, version: str = "v1", **kw) -> str:
        with db.connect(state) as con:
            return db.begin_graph_build(con, source_key="k", kb_id="kb_x", source_collection="kb_x",
                                        graph_version=version, **kw)

    def test_run_phase_skips_done_retries_failures_and_marks_success(self) -> None:
        from kb_pipeline.graph.build import _run_phase

        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(tmp)
            bid = self._build(state)
            settings = SimpleNamespace(state_db=state)
            stages: list[str] = []
            calls = {"n": 0}

            def flaky():
                calls["n"] += 1
                if calls["n"] < 3:
                    raise RuntimeError("neo4j hiccup")
                return "ok"

            done: set[str] = set()
            out = _run_phase(settings, build_id=bid, phase="neo4j_import", label="Graph database import",
                             fn=flaky, done=done, stage=stages.append, retries=3, backoff=0)
            self.assertEqual(out, "ok")
            self.assertEqual(calls["n"], 3)
            self.assertIn("Graph database import (attempt 1 failed, retrying in 0s)", stages)
            self.assertEqual(done, {"neo4j_import"})
            with db.connect(state) as con:
                self.assertEqual(db.graph_phases_done(con, bid), ["neo4j_import"])

            # A marked phase: fn is never called, only "done, skipped" is checked in
            never = mock_fn = lambda: (_ for _ in ()).throw(AssertionError("must not run"))
            stages.clear()
            self.assertIsNone(_run_phase(settings, build_id=bid, phase="neo4j_import", label="Graph database import",
                                         fn=never, done=done, stage=stages.append))
            self.assertEqual(stages, ["Graph database import (done, skipped)"])

            # Retries exhausted: the exception propagates, no mark is written
            def always():
                raise RuntimeError("down")
            with self.assertRaises(RuntimeError):
                _run_phase(settings, build_id=bid, phase="enrich", label="回写图谱负载",
                           fn=always, done=done, stage=stages.append, retries=2, backoff=0)
            with db.connect(state) as con:
                self.assertEqual(db.graph_phases_done(con, bid), ["neo4j_import"])

    def test_resume_keeps_the_previous_runs_assets(self) -> None:
        """When resuming the same version, the chunk ledger, corpus fingerprint and phase marks are assets of
        the previous run and must not be zeroed as for a fresh build -- once cleared, there is nothing left
        to resume."""
        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(tmp)
            bid = self._build(state, cache_fingerprint="fp1")
            chunks = [{"point_id": "p1", "chunk_uid": "u1", "doc_id": "kb_x:1", "content_version": "c1"}]
            with db.connect(state) as con:
                db.replace_graph_build_chunks(con, bid, chunks)
                db.record_graph_build_input(con, bid, input_rows=1, chunks=chunks, source_content_hash="h1")
                db.mark_graph_phase_done(con, bid, "prepare_input")
                db.mark_graph_phase_done(con, bid, "index")
                db.finish_graph_build(con, bid, status="cancelled", input_rows=1, active_chunk_count=1,
                                      active_doc_count=1, source_content_hash="h1", error="stopped")
            again = self._build(state, allow_existing=True, cache_fingerprint="fp1")
            self.assertEqual(again, bid)
            with db.connect(state) as con:
                row = db.graph_build_by_version(con, "kb_x", "v1")
                self.assertEqual(str(row["status"]), "running")
                self.assertEqual(str(row["source_content_hash"]), "h1")
                self.assertEqual(int(row["active_chunk_count"]), 1)
                back = [{k: r[k] for k in ("point_id", "chunk_uid", "doc_id", "content_version")}
                        for r in db.graph_build_chunk_refs(con, bid)]
                self.assertEqual(back, chunks)
                self.assertEqual(db.graph_phases_done(con, bid), ["prepare_input", "index"])

    def test_phases_count_only_when_config_and_corpus_are_unchanged(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import build as gb

        with tempfile.TemporaryDirectory() as tmp:
            state = self._state(tmp)
            bid = self._build(state, cache_fingerprint="fp1")
            settings = SimpleNamespace(state_db=state)
            source = KBSource(kb_id="kb_x", collection="kb_x", source_root="r", source_type="local",
                              max_tokens=400, overlap_tokens=80, graph_enabled=True)
            with db.connect(state) as con:
                corpus = gb.source_snapshot_hash(db.active_chunk_refs(con, "kb_x"))
                db.record_graph_build_input(con, bid, input_rows=0, chunks=[], source_content_hash=corpus)
                db.mark_graph_phase_done(con, bid, "index")
                db.update_graph_build_manifest(con, bid, {"pipeline_revision": gb.PIPELINE_REVISION})
                previous = db.graph_build_by_version(con, "kb_x", "v1")
                with mock.patch.object(gb, "graph_cache_fingerprint", return_value="fp1"):
                    self.assertEqual(gb._resumable_phases(con, previous, settings=settings, source=source),
                                     {"index"})
                with mock.patch.object(gb, "graph_cache_fingerprint", return_value="fp2"):
                    self.assertEqual(gb._resumable_phases(con, previous, settings=settings, source=source),
                                     set())
                # Once judged not resumable the marks are cleared, so even if the fingerprint matches again
                # later nothing is wrongly skipped
                self.assertEqual(db.graph_phases_done(con, bid), [])

    def test_trigger_resumes_the_same_version_only_when_reusable(self) -> None:
        from unittest import mock

        from kb_pipeline import discovery
        from kb_server import service

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); mirror = root / "mirror"; (mirror / "库C").mkdir(parents=True)
            state = self._state(tmp)
            with db.connect(state) as con:
                s, _ = discovery.enroll(con, mirror, "库C")
                discovery.set_config(con, s.kb_id, {
                    "graph_enabled": True,
                    "graph_llm": {"extract": "m", "summarize": "m", "tune": "m"}})
                bid = db.begin_graph_build(con, source_key=s.kb_id, kb_id=s.kb_id,
                                           source_collection=s.collection, graph_version="v-halt",
                                           cache_fingerprint="fp")
                db.mark_graph_phase_done(con, bid, "extract")
                db.finish_graph_build(con, bid, status="failed", error="neo4j down")
                con.commit()
            stub = SimpleNamespace(state_db=state, mirror_root=mirror)
            with mock.patch.object(service, "settings", return_value=stub), \
                    mock.patch.object(service, "_spawn_graph_build", return_value={"started": True}) as spawn, \
                    mock.patch.object(service, "_paused_cache_reuse",
                                      return_value={"cache_reusable": True, "cache_stale": ""}):
                service.trigger_graph_build(s.kb_id)
                spawn.assert_called_once_with(stub, s.kb_id, graph_version="v-halt")
            with mock.patch.object(service, "settings", return_value=stub), \
                    mock.patch.object(service, "_spawn_graph_build", return_value={"started": True}) as spawn, \
                    mock.patch.object(service, "_paused_cache_reuse",
                                      return_value={"cache_reusable": False, "cache_stale": "标签改过"}):
                service.trigger_graph_build(s.kb_id)
                spawn.assert_called_once_with(stub, s.kb_id, graph_version=None)
            # Panel data: the failed state also reports the completed phases and resumability
            with db.connect(state) as con, \
                    mock.patch.object(service, "settings", return_value=SimpleNamespace(
                        state_db=state, mirror_root=mirror, graph_work_dir=root / "gw")), \
                    mock.patch.object(service, "_paused_cache_reuse",
                                      return_value={"cache_reusable": True, "cache_stale": ""}):
                info = service._graph_build_info(con, s.kb_id, s.collection)
            self.assertEqual(info["phases_done"], ["Entity extraction"])
            self.assertEqual(info["graph_version"], "v-halt")
            self.assertTrue(info["cache_reusable"])

    def test_spawn_passes_the_version_through(self) -> None:
        src = _repo_file("app/kb_server/service.py")
        body = src.split("def _spawn_graph_build", 1)[1].split("\ndef ", 1)[0]
        self.assertIn('"--graph-version", graph_version, "--allow-existing-graph-version"', body)

    def test_dropping_the_graph_clears_phase_marks(self) -> None:
        src = _repo_file("app/kb_pipeline/maintenance.py")
        body = src.split("def _drop_graph_data", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("graph_build_phases", body)

    def test_stage_labels_are_declared_in_the_build(self) -> None:
        """Stage names are the keys the panel uses to compute progress; this pins that the backend labels come
        from GRAPH_PHASES, that the names of unmarked steps were not renamed, and that every name in the
        console's GRAPH_STAGES has the same literal in the backend source -- change one side and forget the
        other, and the progress bar sticks at 2%."""
        import re

        from kb_pipeline.graph.build import GRAPH_PHASE_LABELS

        build = _repo_file("app/kb_pipeline/graph/build.py")
        for label in ("Switching version aliases", "Cleaning up old versions", "Entity resolution", "Description summaries"):
            self.assertIn(f'"{label}', build)
        backend = build + _repo_file("app/kb_pipeline/graph/vectors.py") + _repo_file("app/kb_pipeline/graph/compile.py")
        js = _repo_file("app/kb_server/static/app.js")
        table = js.split("const GRAPH_STAGES = [", 1)[1].split("];", 1)[0]
        names = re.findall(r'\["([^"]+)",', table)
        # Deployments may store either language in the progress table. The UI
        # normalizes backend labels before matching; compare the same names here.
        dictionary = _repo_file("app/kb_server/static/i18n.js")
        translations = dict(re.findall(r'"([^"\n]+)": "([^"\n]+)"', dictionary))
        names = [translations.get(name, name) for name in names]
        self.assertGreaterEqual(len(names), 8)
        for name in names:
            self.assertIn(f'"{name}', backend, f"控制台阶段「{name}」在后端找不到同名字面量")
        # The reverse: every phase name the backend writes into stage must be known to the console
        for label in GRAPH_PHASE_LABELS.values():
            if label == "Merge & resolution":
                continue   # merge itself writes no stage; its inner entity resolution / description summaries do
            self.assertIn(label, names, label)
        for runtime in ("Entity resolution", "Description summaries", "Structured facts", "Writing vectors",
                        "Switching version aliases", "Cleaning up old versions"):
            self.assertIn(runtime, names, runtime)
        self.assertNotIn("GraphRAG 索引", js)
        self.assertEqual(list(GRAPH_PHASE_LABELS.values()), ["Preparing corpus", "Entity extraction", "Merge & resolution", "Structured facts",
                                                             "Compiling view pages", "Writing vectors", "Graph database import"])


class RetiredRaptorModeTests(unittest.TestCase):
    """The summary tree (RAPTOR) mode was removed on 2026-09-05: the graph build has only the entity graph
    pipeline left. Pins that the old config key is retired, no leftover branches remain in the code, the old
    collection type is still known to GC, and old summary-tree build records can still be displayed."""

    def test_mode_is_gone_but_history_still_reads(self) -> None:
        from kb_pipeline import discovery
        from kb_pipeline.vector.qdrant import (ALL_GRAPH_VECTOR_TYPES, GRAPH_COLLECTION_RE, GRAPH_VECTOR_TYPES,
                                               graph_collection_name)
        from kb_server.service import RETIRED_CONFIG_KEYS, _graph_build_summary

        self.assertNotIn("graph_mode", discovery.DEFAULTS)
        self.assertNotIn("graph_mode", discovery.CONFIG_KEYS)
        self.assertIn("graph_mode", RETIRED_CONFIG_KEYS)
        self.assertFalse((Path(__file__).resolve().parents[1] / "kb_pipeline" / "graph" / "raptor.py").exists())
        for name in ("app/kb_pipeline/cli.py", "app/kb_pipeline/graph/build.py", "app/kb_pipeline/discovery.py",
                     "app/kb_server/service.py", "app/kb_server/static/index.html", "app/kb_server/static/app.js"):
            text = _repo_file(name)
            for leftover in ("cfg-gmode", "_build_by_mode", "graph_mode_value", "RAPTOR_LLM_STEPS", "graphrag-only"):
                self.assertNotIn(leftover, text, f"{name} 还留着 {leftover}")
        # The old collection type must still be known to GC, or historical collections could not be collected
        self.assertNotIn("raptor", GRAPH_VECTOR_TYPES)
        self.assertIn("raptor", ALL_GRAPH_VECTOR_TYPES)
        self.assertTrue(GRAPH_COLLECTION_RE.match(graph_collection_name("kb_005", "raptor", "v1")))
        maint = _repo_file("app/kb_pipeline/maintenance.py")
        self.assertIn("ALL_GRAPH_VECTOR_TYPES", maint.split("def _drop_graph_artifacts", 1)[1].split("\ndef ", 1)[0])
        # An old summary-tree build record: recognised by its manifest, a few numbers read, no error
        row = {"graph_build_id": "b0", "graph_version": "003-old", "status": "done", "stage": "完成",
               "started_at": 1, "finished_at": 2, "error": None, "input_rows": 3, "active_chunk_count": 10,
               "manifest_json": json.dumps({"mode": "raptor", "raptor": {"nodes": 134, "documents": 3}})}
        out = _graph_build_summary(row, [], {})
        self.assertEqual(out["mode"], "raptor")
        self.assertEqual(out["counts"]["nodes"], 134)
        # Current records are always entity graphs, even with an empty manifest (still running)
        out = _graph_build_summary(dict(row, manifest_json=None, status="running"), [], {})
        self.assertEqual((out["mode"], out["counts"]), ("entity_graph", None))


class GraphBuildRecordPruneTests(unittest.TestCase):
    """Now that artifacts keep only the latest few versions (GRAPH_GC_KEEP_VERSIONS, default 2), build records
    also keep only the useful rows: the running one, the latest successful one, and those after the latest
    full version; older ones are deleted together with their chunk ledger and phase check-ins."""

    def test_prune_keeps_the_rows_the_policy_needs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                def row(bid, kind, status, started, finished):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, finished_at, build_kind) VALUES(?, 'k', 'kb_1', 'kb_1', ?, ?, ?, ?, ?)",
                        (bid, "v-" + bid, status, started, finished, kind))
                row("old_full", "full", "done", 50, 60)
                row("old_append", "append", "done", 70, 80)
                row("full", "full", "done", 100, 110)
                row("a1", "append", "done", 200, 210)
                row("a2", "append", "done", 300, 310)
                row("run", "append", "running", 400, None)
                db.replace_graph_build_chunks(con, "old_full", [{"point_id": "p", "chunk_uid": "u", "doc_id": "d", "content_version": "v"}])
                db.replace_graph_build_chunks(con, "a2", [{"point_id": "p", "chunk_uid": "u", "doc_id": "d", "content_version": "v"}])
                self.assertEqual(db.prune_graph_builds(con, "kb_1"), 2)
                left = sorted(r["graph_build_id"] for r in con.execute("SELECT graph_build_id FROM graph_builds"))
                self.assertEqual(left, ["a1", "a2", "full", "run"])
                self.assertEqual(con.execute("SELECT COUNT(*) FROM graph_build_chunks WHERE graph_build_id='old_full'").fetchone()[0], 0)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM graph_build_chunks WHERE graph_build_id='a2'").fetchone()[0], 1)
                self.assertEqual(db.count_graph_builds_since(con, "kb_1", kind="append", since_ts=110), 2)   # policy counts unaffected
                self.assertEqual(db.prune_graph_builds(con, "kb_1"), 0)
        src = _repo_file("app/kb_pipeline/graph/build.py")
        self.assertIn('pruned = db.prune_graph_builds(con, source.kb_id, keep_versions=kept)', src)                   # the end-of-build cleanup still prunes records
        # Codex 2026-09-13 F05: the sample list is capped at 50 and the total kept separately; the API uses the
        # total; truncation in this run and truncation in the cached assets are reported separately
        self.assertIn('"partial_units_total": sum(', src)
        self.assertIn('"truncated_cached": asset_flags.get("truncated", 0)', src)
        self.assertIn('facts_stats.get("partial_units_total")', _repo_file("app/kb_server/service.py"))
        self.assertIn('gc_step("build_records_pruned", prune_records', src)                         # 2026-09-13: its own step, not dragged down by the earlier cleanups


class ExtractionPersistenceTests(unittest.TestCase):
    def test_extractions_are_keyed_by_unit_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                db.save_graph_extraction(con, kb_id="kb_003", unit_id="u1", fingerprint="fp1",
                                         entities=[{"name": "A"}], relations=[], model="m", calls=2, stats={"records": 1})
                db.save_graph_extraction(con, kb_id="kb_003", unit_id="u2", fingerprint="fp1",
                                         entities=[], relations=[], model="m", calls=2)
                db.save_graph_extraction(con, kb_id="kb_003", unit_id="u1", fingerprint="fp2",
                                         entities=[{"name": "B"}, {"name": "C"}], relations=[], model="m2", calls=1)
                self.assertEqual(db.graph_extraction_unit_ids(con, "kb_003", "fp1"), {"u1", "u2"})
                rows = db.load_graph_extractions(con, "kb_003", "fp1", ["u1", "u9"])
                self.assertEqual(list(rows), ["u1"])
                self.assertEqual(rows["u1"]["entities"], [{"name": "A"}])
                self.assertEqual(db.graph_extraction_entity_total(con, "kb_003", "fp2", ["u1"]), 2)
                self.assertEqual(db.graph_extraction_count(con, "kb_003"), 3)
                self.assertEqual(db.delete_graph_extractions(con, "kb_003"), 3)

    def test_prune_keeps_current_units_across_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                for unit, fp in (("u1", "fp1"), ("u2", "fp1"), ("u1", "fp2"), ("u3", "fp2")):
                    db.save_graph_extraction(con, kb_id="kb_003", unit_id=unit, fingerprint=fp,
                                             entities=[], relations=[], model="m", calls=1)
                db.save_graph_extraction(con, kb_id="kb_009", unit_id="u2", fingerprint="fp1",
                                         entities=[], relations=[], model="m", calls=1)
                self.assertEqual(db.prune_graph_extractions(con, "kb_003", ["u1"]), 2)   # u2 and u3 no longer exist
                self.assertEqual(db.graph_extraction_count(con, "kb_003"), 2)            # both fingerprints of u1 are kept
                self.assertEqual(db.graph_extraction_count(con, "kb_009"), 1)            # other KBs untouched
        src = (Path(__file__).resolve().parents[1] / "kb_pipeline" / "graph" / "build.py").read_text(encoding="utf-8")
        self.assertIn("db.prune_graph_extractions(con, source.kb_id, keep_ids)", src)
        # a sample build, and a build that is not published, do not clear the cache
        self.assertIn("doc_ids is None and should_activate and paths.units_file.exists()", src)

    def test_fact_cache_is_pruned_by_the_same_unit_table(self) -> None:
        """The facts cache is content-addressed by unit just like the extraction cache: when a document is deleted
        or a re-parse changes the unit ids, the fact rows of the old units have to go as well."""
        from kb_pipeline.graph.build import prune_unit_caches
        from kb_pipeline.graph.units import write_units

        from _support import _unit

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                for unit, fp in (("u1", "fp1"), ("u1", "fp2"), ("gone", "fp1"), ("gone2", "fp2")):
                    db.save_graph_facts(con, kb_id="kb_003", unit_id=unit, fingerprint=fp,
                                        facts=[{"subject": "A", "value": "1"}], model="m", calls=1)
                    db.save_graph_extraction(con, kb_id="kb_003", unit_id=unit, fingerprint=fp,
                                             entities=[], relations=[], model="m", calls=1)
                db.save_graph_facts(con, kb_id="kb_009", unit_id="gone", fingerprint="fp1", facts=[], model="m", calls=1)
            units_file = Path(tmp) / "units.jsonl"
            write_units(units_file, [_unit("u1"), _unit("u-new", order=1)])          # u-new has no cache yet
            settings = SimpleNamespace(state_db=state)
            source = SimpleNamespace(kb_id="kb_003")
            self.assertEqual(prune_unit_caches(settings, source, units_file),
                             {"extraction_cache_pruned": 2, "facts_cache_pruned": 2})
            with db.connect(state) as con:
                self.assertEqual(db.graph_fact_unit_ids(con, "kb_003", "fp1"), {"u1"})      # both fingerprints of a current unit are kept
                self.assertEqual(db.graph_fact_unit_ids(con, "kb_003", "fp2"), {"u1"})
                self.assertEqual(db.graph_fact_unit_ids(con, "kb_009", "fp1"), {"gone"})    # other KBs untouched
                self.assertEqual(db.graph_extraction_count(con, "kb_003"), 2)
            self.assertEqual(prune_unit_caches(settings, source, units_file),
                             {"extraction_cache_pruned": 0, "facts_cache_pruned": 0})


class BundleTests(unittest.TestCase):
    """graph.json + units.jsonl -> Neo4j batches and Qdrant payloads, without connecting to a database."""

    _bundle_dir = _bundle_dir  # the fixture lives in _support; other test classes call it directly too

    def test_load_bundle_builds_nodes_edges_and_counts(self) -> None:
        from kb_pipeline.graph.neo4j_import import graph_uid, load_bundle

        source = KBSource(kb_id="kb_003", collection="kb_003", source_root="样例模块", source_type="local_mirror",
                          max_tokens=400, overlap_tokens=80)
        with tempfile.TemporaryDirectory() as tmp:
            out, graph, units, entity_id = self._bundle_dir(tmp)
            bundle = load_bundle(out, source=source, graph_version="v1")
        counts = bundle["expected_counts"]
        self.assertEqual(counts["documents"], 2)
        self.assertEqual(counts["text_units"], 2)
        self.assertEqual(counts["qdrant_chunks"], 3)
        self.assertEqual((counts["entities"], counts["relations"]), (2, 1))
        self.assertEqual(counts["contributes_to_edges"], 3)
        self.assertEqual(counts["mentions_edges"], 3)         # a→u1,u2;b→u1
        self.assertEqual(counts["evidences_edges"], 1)
        self.assertEqual(counts["mentioned_in_edges"], 3)     # ghost is dropped
        self.assertNotIn("communities", counts)
        tu = bundle["text_units"][0]
        self.assertNotIn("text", tu)                          # text does not go into Neo4j
        self.assertEqual(tu["section"], "S")
        rel = bundle["relation_entity_edges"][0]["related_props"]
        self.assertEqual((rel["type"], rel["weight"], rel["directed"]), ("has_pin", 7.5, True))
        self.assertEqual(bundle["entities"][0]["uid"], graph_uid("kb_003", "v1", "Entity", entity_id("a")))
        self.assertEqual((bundle["entities"][0]["upper"], bundle["entities"][0]["type_path"], bundle["entities"][0]["kind"]),
                         ("part", ["t", "part"], "instance"))
        self.assertEqual(bundle["entities"][0]["ids"], [entity_id("a")])
        self.assertNotIn("upper", bundle["entities"][1])          # 空值不写
        self.assertNotIn("parent_type", bundle["entities"][0])   # 旧字段不再写

    def test_vector_payloads_and_upsert(self) -> None:
        from kb_pipeline.graph.vectors import entity_payload, point_id_for, relation_id, write_graph_vectors

        with tempfile.TemporaryDirectory() as tmp:
            out, graph, units, entity_id = self._bundle_dir(tmp)
            units_by_id = {u.unit_id: u for u in units}
            upserts: dict[str, list] = {}
            created: list[str] = []

            class FakeQ:
                def get_collections(self):
                    return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in created])

                def create_collection(self, collection_name, vectors_config):
                    created.append(collection_name)

                def get_collection(self, collection_name):
                    return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=4))))

                def create_payload_index(self, **kw):
                    pass

                def upsert(self, collection_name, points, wait):
                    upserts.setdefault(collection_name, []).extend(points)

                def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
                    return list(upserts.get(collection_name, [])) + stale.get(collection_name, []), None

                def delete(self, collection_name, points_selector, wait):
                    ids = set(points_selector.points)
                    stale[collection_name] = [p for p in stale.get(collection_name, []) if str(p.id) not in ids]
                    deleted.append((collection_name, sorted(ids)))

                def count(self, collection_name, exact):
                    return SimpleNamespace(count=len(upserts.get(collection_name, [])) + len(stale.get(collection_name, [])))

            # A relation point left over from the previous run of the same version: not in the graph this
            # run, it must be removed or the counts will not match
            stale = {"graph_003_relation__v1": [SimpleNamespace(id="stale-point")]}
            deleted: list = []

            embedded: list[str] = []

            def embed(texts):
                embedded.extend(texts)
                return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

            summary = write_graph_vectors(FakeQ(), embed, kb_id="kb_003", source_collection="kb_003", graph_version="v1",
                                          bundle=graph, units_by_id=units_by_id, vector_size=4)
        self.assertEqual(summary["collections"]["entity"]["points"], 2)
        self.assertEqual(summary["collections"]["relation"]["points"], 1)
        self.assertEqual(summary["collections"]["relation"]["stale_removed"], 1)
        self.assertEqual(deleted, [("graph_003_relation__v1", ["stale-point"])])
        self.assertIn("A: da", embedded)
        self.assertIn("A -[has_pin]-> B: A has B", embedded)
        ent_points = upserts["graph_003_entity__v1"]
        payload = ent_points[0].payload
        self.assertEqual((payload["gr_id"], payload["graph_type"], payload["pagerank"]), (entity_id("a"), "entity", 0.6))
        self.assertEqual(payload["point_ids"], ["p1", "p3"])            # ordered by hit count, inferred ones included
        self.assertEqual(ent_points[0].id, point_id_for("v1", entity_id("a")))
        rel_payload = upserts["graph_003_relation__v1"][0].payload
        self.assertEqual((rel_payload["type"], rel_payload["source_id"], rel_payload["point_ids"]),
                         ("has_pin", entity_id("a"), ["p1", "p2"]))
        self.assertEqual(rel_payload["gr_id"], relation_id("a", "b", "has_pin"))
        self.assertEqual(entity_payload(graph["entities"][1], kb_id="k", source_collection="c", graph_version="v", point_ids=[]).get("parent_type"), None)


class BuildWiringTests(unittest.TestCase):
    def test_fingerprint_covers_models_schema_and_unit_params(self) -> None:
        from kb_pipeline import discovery
        from kb_pipeline.graph.build import graph_cache_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / "库").mkdir()
            state = root / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                src, _ = discovery.enroll(con, root, "库")
                db.upsert_llm(con, name="A", base_url="http://x/v1", api_key="", model_id="model-a")
                db.upsert_llm(con, name="B", base_url="http://x/v1", api_key="", model_id="model-b")
                discovery.set_config(con, src.kb_id, {"graph_llm": {"extract": "A", "summarize": "A"}})
                base_cfg = discovery.get_config(con, src.kb_id)
            settings = SimpleNamespace(state_db=state)

            def fp(extra):
                # The model slots are read from the database by kb_id, so the full set is written back every time
                cfg = dict(base_cfg); cfg.update(extra)
                with db.connect(state) as con:
                    discovery.set_config(con, src.kb_id, {**{k: None for k in discovery.CONFIG_KEYS if k.startswith("graph_")}, **cfg})
                    stored = discovery.get_config(con, src.kb_id)
                return graph_cache_fingerprint(settings, discovery.build_source(root, "库", stored, kb_id=src.kb_id))

            base = fp({})
            self.assertEqual(base, fp({}))
            for label, extra in (
                ("换模型", {"graph_llm": {"extract": "B", "summarize": "A"}}),
                ("改类型表", {"graph_entity_types": ["pin"]}),
                ("改谓词", {"graph_predicates": [{"name": "has_pin"}]}),
                ("改语言", {"graph_language": "Chinese"}),
                ("改合并切片数", {"graph_unit_chunks": 2}),
                ("改补漏轮数", {"graph_max_gleanings": 0}),
            ):
                self.assertNotEqual(base, fp(extra), label)
            # 有模式时:父类、类型树、作用域、谓词的单值与否各自都进指纹
            typed = {"graph_entity_types": ["pin", "chip"], "graph_parent_types": {"pin": "part", "chip": "entity"},
                     "graph_predicates": [{"name": "has_pin"}]}
            with_schema = fp(typed)
            for label, extra in (
                ("改父类", {"graph_parent_types": {"pin": "property", "chip": "entity"}}),
                ("改类型树", {"graph_type_parents": {"pin": "chip", "chip": "entity"}}),
                ("改作用域", {"graph_type_scopes": {"pin": "document"}}),
                ("改单值", {"graph_predicates": [{"name": "has_pin", "multivalued": False}]}),
            ):
                self.assertNotEqual(with_schema, fp({**typed, **extra}), label)
            with db.connect(state) as con:
                discovery.set_config(con, src.kb_id, {"graph_llm": {"extract": "A"}})
                cfg = discovery.get_config(con, src.kb_id)
            with self.assertRaisesRegex(RuntimeError, "Description summary model"):
                graph_cache_fingerprint(settings, discovery.build_source(root, "库", cfg, kb_id=src.kb_id))

    def test_phases_and_paths(self) -> None:
        from kb_pipeline.graph.build import GRAPH_PHASES, graph_paths

        self.assertEqual([p for p, _ in GRAPH_PHASES], ["prepare_input", "extract", "merge", "facts", "compile", "enrich", "neo4j_import"])
        settings = SimpleNamespace(graph_work_dir=Path("/w"))
        src = SimpleNamespace(collection="kb_003")
        paths = graph_paths(settings, src, "v1")
        self.assertEqual(paths.work_dir, Path("/w/work/003/v1"))
        self.assertEqual(paths.output_dir, paths.work_dir)
        self.assertEqual(paths.units_file, Path("/w/work/003/v1/units.jsonl"))
        self.assertEqual(paths.cache_file, Path("/w/cache/003.sqlite"))
        self.assertEqual(graph_paths(settings, src).work_dir, Path("/w/work/003"))

    def test_config_keys_and_validators(self) -> None:
        from kb_pipeline import discovery
        from kb_pipeline.limits import validate_graph_schema_config, validate_graph_unit_config

        for key in ("graph_unit_chunks", "graph_max_gleanings", "graph_predicates", "graph_parent_types"):
            self.assertIn(key, discovery.CONFIG_KEYS)
        self.assertNotIn("graph_competency_questions", discovery.CONFIG_KEYS)   # removed 2026-09-06
        for key in ("graph_chunk_size", "graph_chunk_overlap", "graph_encoding_model", "graph_max_cluster_size", "graph_use_lcc"):
            self.assertNotIn(key, discovery.CONFIG_KEYS)
        self.assertEqual(validate_graph_unit_config(3, 1), [])
        self.assertEqual(validate_graph_unit_config(1, 0), [])
        self.assertEqual(validate_graph_unit_config(None, None), [])
        self.assertTrue(validate_graph_unit_config(0, 1))
        self.assertTrue(validate_graph_unit_config(9, 1))
        self.assertTrue(validate_graph_unit_config(3, 5))
        self.assertTrue(validate_graph_unit_config("x", 1))
        self.assertEqual(validate_graph_schema_config([{"name": "a"}], {"t": "part"}), [])
        # 数量上限在截断之前数:过去先截到上限再比,永远不超,多出来的谓词保存时被无声丢掉
        self.assertEqual(validate_graph_schema_config([f"p{i}" for i in range(28)] + ["p0", "related_to"], {}), [])
        self.assertEqual(validate_graph_schema_config([f"p{i}" for i in range(29)], {}), [])
        self.assertTrue(validate_graph_schema_config("", {"t": "p"}))           # 父类必须是八个上层类之一
        with tempfile.TemporaryDirectory() as tmp:
            src = discovery.build_source(Path(tmp), "库", {
                "graph_predicates": [{"name": "Has Pin", "source_parents": ["Component"]}, "related_to"],
                "graph_parent_types": {"pin": "Interface", "chip": "Part", "x": "??"},
                "graph_unit_chunks": "2",
            })
        self.assertEqual(src.graph_predicates[0]["name"], "has_pin")
        self.assertEqual(len(src.graph_predicates), 1)
        self.assertEqual(src.graph_parent_types, {"pin": "part", "chip": "part"})      # 只认上层类(含同义词)
        self.assertEqual((src.graph_unit_chunks, src.graph_max_gleanings), (2, 1))

    def test_retired_console_keys_are_dropped_not_rejected(self) -> None:
        from kb_server.service import strip_retired_config

        out = strip_retired_config({"graph_chunk_size": 1200, "graph_use_lcc": False, "graph_unit_tokens": 1000, "max_tokens": 400,
                                    "graph_llm": {"extract": "a", "community": "b", "tune": "c"}})
        self.assertEqual(out, {"max_tokens": 400, "graph_llm": {"extract": "a", "tune": "c"}})

    def test_cli_has_query_and_no_eval_or_graphrag_flags(self) -> None:
        from kb_pipeline.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["graph", "query", "--source", "kb_003", "哪些器件支持 QDR", "--hops", "1"])
        self.assertEqual((args.graph_command, args.question, args.hops), ("query", "哪些器件支持 QDR", 1))
        for gone in (["graph", "eval", "--source", "kb_003", "--questions", "q.json"],        # 2026-09-09: graph QA / eval removed wholesale
                     ["graph", "answer", "--source", "kb_003", "VCC 是多少"]):
            with self.assertRaises(SystemExit):
                parser.parse_args(gone)
        fc = parser.parse_args(["graph", "factcheck", "--source", "kb_003", "--gold", "g.json"])   # fact-level comparison stays
        self.assertEqual((fc.graph_command, fc.gold), ("factcheck", "g.json"))
        with self.assertRaises(SystemExit):
            parser.parse_args(["graph", "build", "--skip-index"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["graph", "check-ready"])


class SampleBuildTests(unittest.TestCase):
    """Sample build: pick a few files, build a version without switching aliases, and evaluate it by
    version name."""

    def test_chunk_refs_filter_by_document(self) -> None:
        from kb_pipeline.graph.build import filter_chunk_refs

        chunks = [{"point_id": "p1", "doc_id": "kb_004:1"}, {"point_id": "p2", "doc_id": "kb_004:2"}, {"point_id": "p3", "doc_id": "kb_004:1"}]
        self.assertEqual([c["point_id"] for c in filter_chunk_refs(chunks, ["kb_004:1"])], ["p1", "p3"])
        self.assertEqual(filter_chunk_refs(chunks, None), chunks)
        self.assertEqual(filter_chunk_refs(chunks, []), [])

    def test_build_can_import_neo4j_without_activating(self) -> None:
        import inspect
        from kb_pipeline.graph.build import build_graph

        params = inspect.signature(build_graph).parameters
        self.assertIn("doc_ids", params)
        self.assertIn("import_neo4j", params)
        self.assertIsNone(params["import_neo4j"].default)      # defaults to following activate_aliases; old callers unchanged

    def test_recall_addresses_a_named_version_directly(self) -> None:
        from kb_pipeline.graph.recall import graph_collections_for

        self.assertEqual(graph_collections_for("kb_004"), {"entity": "graph_004_entity", "relation": "graph_004_relation",
                                                          "spec": "graph_004_spec", "page": "graph_004_page"})
        self.assertEqual(graph_collections_for("kb_004", "004-sample-1")["spec"], "graph_004_spec__004-sample-1")


class IncrementalAppendTests(unittest.TestCase):
    """Incremental append (2026-09-05): document-level delta, resolution replay, vector reuse, the append
    verdict, the rebuild baseline accepting only full versions, GC keeping only the latest few versions, and
    the console summary carrying the kind and reuse statistics."""

    def test_document_delta_detects_added_removed_and_modified_documents(self) -> None:
        from kb_pipeline.graph.build import document_delta

        base = {"d1": {("p1", "v1"), ("p2", "v1")}, "d2": {("p3", "v1")}, "d3": {("p4", "v1")}}
        chunks = [{"point_id": "p1", "content_version": "v1", "doc_id": "d1"},
                  {"point_id": "p2", "content_version": "v1", "doc_id": "d1"},
                  {"point_id": "p3b", "content_version": "v2", "doc_id": "d2"},     # d2 re-parsed: chunks changed
                  {"point_id": "p9", "content_version": "v1", "doc_id": "d9"}]      # d9 added; d3 removed
        d = document_delta(base, chunks)
        self.assertEqual((d["added_docs"], d["removed_docs"], d["modified_docs"], d["unchanged_docs"]),
                         (["d9"], ["d3"], ["d2"], 1))
        self.assertEqual((d["new_chunks"], d["removed_chunks"], d["documents"], d["base_documents"]), (2, 2, 3, 3))

    def test_document_delta_sees_changed_text_under_the_same_uid(self) -> None:
        """Without a profile upgrade block ids are stable, so after a re-parse uid and content_version stay
        the same and only the text changes: when the ledger holds a text fingerprint, changes are detected by
        it; an old ledger without fingerprints (empty string) raises no false alarm."""
        from kb_pipeline.graph.build import document_delta

        base = {"d1": {("p1", "v1", "aaaa"), ("p2", "v1", "bbbb")}, "d2": {("p3", "v1", "")}}
        chunks = [{"point_id": "p1", "content_version": "v1", "doc_id": "d1", "text_sha": "aaaa"},
                  {"point_id": "p2", "content_version": "v1", "doc_id": "d1", "text_sha": "b2b2"},   # text changed
                  {"point_id": "p3", "content_version": "v1", "doc_id": "d2", "text_sha": "cccc"}]   # old ledger has no fingerprint
        d = document_delta(base, chunks)
        self.assertEqual((d["added_docs"], d["removed_docs"], d["modified_docs"], d["unchanged_docs"]), ([], [], ["d1"], 1))
        self.assertEqual((d["new_chunks"], d["removed_chunks"]), (0, 0))
        # No fingerprint on the current side (old chunks rows) is likewise not a change; an old two-tuple
        # ledger still works
        chunks[1]["text_sha"] = ""
        self.assertEqual(document_delta(base, chunks)["modified_docs"], [])
        self.assertEqual(document_delta({"d1": {("p1", "v1"), ("p2", "v1")}}, chunks[:2])["modified_docs"], [])

    def _chat_client(self, responses):
        from kb_pipeline.graph.llm import ChatClient, LLMCache, LLMSpec

        calls: list[int] = []

        def chat(*a, **k):
            calls.append(1)
            return responses[min(len(calls) - 1, len(responses) - 1)] if responses else ""

        spec = LLMSpec(name="m", base_url="http://x", api_key="", model_id="m")
        return ChatClient(spec, cache=LLMCache(None), chat=chat, attempts=1, workers=1), calls

    @staticmethod
    def _param(key, title, desc, freq, doc="d"):
        return {"key": key, "title": title, "type": "parameter", "scope": "", "descriptions": [desc], "description": "",
                "frequency": freq, "unit_ids": [f"u-{doc}"], "doc_ids": [doc], "aliases": [], "attributes": []}

    def test_resolution_replays_prior_decisions_and_only_judges_new_pairs(self) -> None:
        ents = [self._param("tas", "tAS", "address setup", 3), self._param("tas setup time", "tAS setup time", "setup time", 1),
                self._param("vih", "VIH", "input high", 2), self._param("vih input high", "VIH input high", "input high voltage", 1),
                self._param("clk", "CLK", "clock", 2, doc="d2"), self._param("clk clock input", "CLK clock input", "clock input pin", 1, doc="d2")]
        # Previous version: the tAS pair was judged the same, the VIH pair was judged different; CLK comes
        # from a document new in this version
        prior = {"map": {"tas setup time": "tas"}, "judged": [["tas", "tas setup time"], ["vih", "vih input high"]]}
        client, calls = self._chat_client(["1: yes"])
        merged, _, stats = resolution.resolve(client, ents, [], prior=prior)
        self.assertEqual(len(calls), 1)                                          # only the CLK pair was asked
        self.assertEqual({e["key"] for e in merged}, {"tas", "vih", "vih input high", "clk"})
        self.assertEqual((stats["replayed_pairs"], stats["replayed_yes"], stats["judged_new"], stats["yes"]), (2, 1, 1, 1))
        self.assertEqual(stats["_map"], {"tas setup time": "tas", "clk clock input": "clk"})
        self.assertIn(["clk", "clk clock input"], stats["_judged"])
        self.assertIn(["vih", "vih input high"], stats["_judged"])               # negative verdicts are recorded too; not asked again next version
        # A pair merged in the previous version is merged again even if a changed title keeps it out of the
        # candidates this version; with no new pairs, nothing is asked at all
        ents2 = [self._param("tas", "tAS", "address setup", 3), self._param("tas setup time", "Address Setup", "setup time", 1)]
        client2, calls2 = self._chat_client([])
        merged2, _, stats2 = resolution.resolve(client2, ents2, [], prior=prior)
        self.assertEqual(([e["key"] for e in merged2], stats2["replayed_yes"], len(calls2)), (["tas"], 1, 0))
        # No prior (full rebuild) = everything judged afresh
        client3, calls3 = self._chat_client(["1: yes\n2: no\n3: yes"])
        _, _, stats3 = resolution.resolve(client3, ents, [])
        self.assertEqual((len(calls3), stats3["replayed_pairs"], stats3["batches"], stats3["candidates"]), (1, 0, 1, 3))

    def test_vectors_reuse_unchanged_rows_from_the_base_version(self) -> None:
        from kb_pipeline.graph.vectors import embed_sha, entity_id, point_id_for, write_graph_vectors

        def ent(key, title, desc):
            return {"key": key, "title": title, "type": "t", "description": desc, "descriptions": [desc], "frequency": 1,
                    "degree": 0, "pagerank": 0.0, "unit_ids": [], "aliases": [], "doc_ids": []}

        bundle = {"entities": [ent("a", "A", "da"), ent("b", "B", "db"), ent("c", "C", "dc")],
                  "relations": [], "specs": [], "mentions": [], "stats": {}}
        pid = lambda k: point_id_for("v0", entity_id(k))
        base = {
            pid("a"): SimpleNamespace(id=pid("a"), payload={"graph_type": "entity", "title": "A", "description": "da", "embed_sha": embed_sha("A: da")}, vector=[9.0, 9.0, 9.0, 9.0]),
            pid("b"): SimpleNamespace(id=pid("b"), payload={"graph_type": "entity", "title": "B", "description": "old"}, vector=[8.0] * 4),   # description changed
            pid("c"): SimpleNamespace(id=pid("c"), payload={"graph_type": "entity", "title": "C", "description": "dc"}, vector=[7.0] * 4),    # the old version wrote no embed_sha: recomputed from the fields
        }
        upserts: dict[str, list] = {}
        created: list[str] = []
        retrieved: list[str] = []

        class FakeQ:
            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in created])

            def create_collection(self, collection_name, vectors_config):
                created.append(collection_name)

            def get_collection(self, collection_name):
                return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=4))))

            def create_payload_index(self, **kw):
                pass

            def upsert(self, collection_name, points, wait):
                upserts.setdefault(collection_name, []).extend(points)

            def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
                return list(upserts.get(collection_name, [])), None

            def delete(self, collection_name, points_selector, wait):
                pass

            def count(self, collection_name, exact):
                return SimpleNamespace(count=len(upserts.get(collection_name, [])))

            def retrieve(self, collection_name, ids, with_payload, with_vectors):
                retrieved.append(collection_name)
                if collection_name != "graph_003_entity__v0":
                    raise RuntimeError("no such collection")
                return [base[i] for i in ids if i in base]

        embedded: list[str] = []

        def embed(texts):
            embedded.extend(texts)
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        reuse = {"entity": "graph_003_entity__v0", "relation": "graph_003_relation__v0", "spec": "graph_003_spec__v0"}
        summary = write_graph_vectors(FakeQ(), embed, kb_id="kb_003", source_collection="kb_003", graph_version="v1",
                                      bundle=bundle, units_by_id={}, vector_size=4, reuse_from=reuse, base_version="v0")
        self.assertEqual(embedded, ["B: db"])
        ent_summary = summary["collections"]["entity"]
        self.assertEqual((ent_summary["points"], ent_summary["reused"], ent_summary["embedded"]), (3, 2, 1))
        pts = {p.payload["gr_id"]: p for p in upserts["graph_003_entity__v1"]}
        self.assertEqual(pts[entity_id("a")].vector, [9.0, 9.0, 9.0, 9.0])
        self.assertEqual(pts[entity_id("c")].vector, [7.0] * 4)
        self.assertEqual(pts[entity_id("b")].payload["embed_sha"], embed_sha("B: db"))
        self.assertEqual(retrieved, ["graph_003_entity__v0"])                  # no relation / fact rows, so nothing fetched from the previous version
        # No reuse_from (full rebuild) = everything re-embedded
        embedded.clear()
        write_graph_vectors(FakeQ(), embed, kb_id="kb_003", source_collection="kb_003", graph_version="v2",
                            bundle=bundle, units_by_id={}, vector_size=4)
        self.assertEqual(embedded, ["A: da", "B: db", "C: dc"])

    def _seed_kb(self, root: Path, *, chunks_now, base=None, config=None):
        """A KB with the graph enabled and models chosen; base = [(version, chunk ledger, kind, same
        fingerprint?, finished days ago)] is built in order."""
        import time
        from unittest import mock

        from kb_pipeline import discovery
        from kb_pipeline.graph import build as build_mod

        (root / "库").mkdir(exist_ok=True)
        state = root / "s.db"
        db.init_db(state)
        with db.connect(state) as con:
            db.upsert_llm(con, name="甲", base_url="http://x/v1", api_key="k", model_id="m")
            src, _ = discovery.enroll(con, root, "库")
            discovery.set_config(con, src.kb_id, {"graph_enabled": True, "graph_llm": {"extract": "甲", "summarize": "甲"},
                                                  **(config or {})})
            con.commit()
        settings = SimpleNamespace(state_db=state, mirror_root=root, qdrant_url="http://q", qdrant_api_key="",
                                   graph_work_dir=root / "g", runtime_dir=root / "rt")
        source = discovery.enrolled_sources(state, root)[src.kb_id]
        fp = build_mod.graph_cache_fingerprint(settings, source)
        with db.connect(state) as con:
            for version, rows, kind, same_fp, days_ago in (base or []):
                bid = db.begin_graph_build(con, source_key=src.kb_id, kb_id=src.kb_id, source_collection=src.collection,
                                           graph_version=version, cache_fingerprint=fp if same_fp else "stale", build_kind=kind)
                db.replace_graph_build_chunks(con, bid, rows)
                db.finish_graph_build(con, bid, status="done", source_content_hash=build_mod.source_snapshot_hash(rows))
                con.execute("UPDATE graph_builds SET finished_at = ? WHERE graph_build_id = ?",
                            (int(time.time() - days_ago * 86400), bid))
            con.commit()
        patcher = mock.patch.object(build_mod, "active_source_chunks", return_value=chunks_now)
        patcher.start()
        self.addCleanup(patcher.stop)
        return build_mod, settings, src.kb_id, source

    @staticmethod
    def _rows(doc, ids, ver="v"):
        return [{"point_id": p, "chunk_uid": f"c{p}", "doc_id": doc, "content_version": ver} for p in ids]

    def test_evaluate_append_reasons_and_delta(self) -> None:
        old = self._rows("d1", ["p1", "p2"])
        new = old + self._rows("d2", ["p3"])
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._seed_kb(Path(tmp), chunks_now=old)
            self.assertEqual(mod.evaluate_append(settings, source_key=key, source=source)["reason"], "no_successful_build")
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._seed_kb(Path(tmp), chunks_now=old, base=[("v1", old, "full", True, 1)])
            self.assertEqual(mod.evaluate_append(settings, source_key=key, source=source)["reason"], "source_unchanged")
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._seed_kb(Path(tmp), chunks_now=new, base=[("v1", old, "full", True, 1)])
            out = mod.evaluate_append(settings, source_key=key, source=source)
            self.assertTrue(out["due"], out)
            self.assertEqual((out["base_version"], out["delta"]["added_docs"], out["delta"]["new_chunks"]), ("v1", ["d2"], 1))
        with tempfile.TemporaryDirectory() as tmp:   # config fingerprint changed: the previous extraction and resolution cannot be reused
            mod, settings, key, source = self._seed_kb(Path(tmp), chunks_now=new, base=[("v1", old, "full", False, 1)])
            self.assertEqual(mod.evaluate_append(settings, source_key=key, source=source)["reason"], "config_changed_needs_full_rebuild")
        with tempfile.TemporaryDirectory() as tmp:   # auto append off: the timer does not append, manual still does
            mod, settings, key, source = self._seed_kb(Path(tmp), chunks_now=new, base=[("v1", old, "full", True, 1)],
                                                       config={"graph_auto_append": False})
            self.assertEqual(mod.evaluate_append(settings, source_key=key, source=source)["reason"], "auto_append_off")
            self.assertTrue(mod.evaluate_append(settings, source_key=key, source=source, ignore_auto_flag=True)["due"])
        with tempfile.TemporaryDirectory() as tmp:
            mod, settings, key, source = self._seed_kb(Path(tmp), chunks_now=new, base=[("v1", old, "full", True, 1)],
                                                       config={"graph_paused": True})
            self.assertEqual(mod.evaluate_append(settings, source_key=key, source=source)["reason"], "paused_by_operator")

    def test_rebuild_policy_takes_the_last_full_build_as_baseline(self) -> None:
        old = self._rows("d1", [f"p{i}" for i in range(10)])
        now = old + self._rows("d2", ["n1", "n2"])
        with tempfile.TemporaryDirectory() as tmp:
            # Full v1 (10 days ago, 10 chunks) -> append v2 (1 hour ago, 12 chunks) -> still those 12 chunks now
            mod, settings, key, source = self._seed_kb(
                Path(tmp), chunks_now=now, config={"graph_rebuild_new_chunk_count": 2, "graph_rebuild_interval": "7d"},
                base=[("v1", old, "full", True, 10), ("v2", now, "append", True, 1 / 24)])
            out = mod.evaluate_rebuild(settings, source_key=key, source=source)
            self.assertTrue(out["due"], out)
            self.assertEqual((out["baseline_graph_version"], out["latest_graph_version"], out["appends_since_full"]), ("v1", "v2", 1))
            by_name = {c["name"]: c for c in out["conditions"]}
            self.assertEqual(by_name["new_chunk_count"]["new_chunks"], 2)      # counted against the full version; the append did not reset it
            self.assertTrue(by_name["interval"]["due"])                         # the clock also starts from the full version
            with db.connect(settings.state_db) as con:
                self.assertEqual(db.latest_successful_graph_build(con, key)["graph_version"], "v2")
                self.assertEqual(db.latest_successful_graph_build(con, key, kind="full")["graph_version"], "v1")
                # A sample build (manifest carries doc_filter) does not count as the current graph
                bid = db.begin_graph_build(con, source_key=key, kb_id=key, source_collection=source.collection, graph_version="v3-sample")
                db.finish_graph_build(con, bid, status="done", manifest={"input": {"doc_filter": ["d1"]}})
                con.commit()
                self.assertEqual(db.latest_successful_graph_build(con, key)["graph_version"], "v2")
                self.assertEqual(db.latest_successful_graph_build(con, key, exclude_samples=False)["graph_version"], "v3-sample")

    def test_graph_gc_keeps_only_the_latest_versions(self) -> None:
        import time

        from kb_pipeline.vector.qdrant import delete_old_graph_collections, graph_collection_name

        versions = [f"003-{time.strftime('%Y%m%d-%H%M%S', time.localtime(time.time() - i * 3600))}-{i:06x}" for i in range(5)]   # newest -> oldest
        names = [graph_collection_name("kb_003", t, v) for v in versions for t in ("entity", "relation")]

        class FakeQ:
            def get_aliases(self):
                return SimpleNamespace(aliases=[SimpleNamespace(alias_name="graph_003_entity", collection_name=names[0])])

            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names])

        out = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True, keep_latest=2)
        self.assertEqual({d["collection"] for d in out["deleted"]}, set(names[4:]))          # versions 3, 4 and 5 (one of each collection)
        self.assertTrue(all(d["reason"] == "beyond_keep_latest" for d in out["deleted"]))
        self.assertEqual({s["reason"] for s in out["skipped_collections"]}, {"aliased", "active_version", "within_keep_latest"})
        untouched = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True)
        self.assertEqual(untouched["deleted"], [])                                            # no keep_latest = by age only

    def test_graph_gc_discards_unsuccessful_versions_without_a_keep_slot(self) -> None:
        import time

        from kb_pipeline.vector.qdrant import delete_old_graph_collections, graph_collection_name

        versions = [f"003-{time.strftime('%Y%m%d-%H%M%S', time.localtime(time.time() - i * 3600))}-{i:06x}" for i in range(4)]   # newest -> oldest
        names = {v: graph_collection_name("kb_003", "entity", v) for v in versions}

        class FakeQ:
            def get_aliases(self):
                return SimpleNamespace(aliases=[SimpleNamespace(alias_name="graph_003_entity", collection_name=names[versions[0]])])

            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names.values()])

        # Without discard: the half-finished version 2 takes a keep slot by timestamp and pushes out
        # version 3 (the last good graph)
        plain = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True, keep_latest=2)
        self.assertEqual({d["collection"] for d in plain["deleted"]}, {names[versions[2]], names[versions[3]]})
        # With discard: the half-finished version is deleted outright without taking a slot; version 3 stays
        out = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True, keep_latest=2,
                                           discard_versions={versions[1]})
        reasons = {d["collection"]: d["reason"] for d in out["deleted"]}
        self.assertEqual(reasons, {names[versions[1]]: "unsuccessful", names[versions[3]]: "beyond_keep_latest"})
        self.assertEqual(out["discard_versions"], [versions[1]])
        # The aliased version is never deleted, even when named explicitly
        aliased = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True, keep_latest=2,
                                               discard_versions={versions[0]})
        self.assertNotIn(names[versions[0]], {d["collection"] for d in aliased["deleted"]})

    def test_workspace_gc_discards_unsuccessful_versions_without_a_keep_slot(self) -> None:
        import os
        import time

        from kb_pipeline.graph.build import _prune_graph_workspaces

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "work" / "003"
            now = time.time()
            for i, v in enumerate(("v0", "v1", "v2", "v3")):          # newest -> oldest
                (parent / v).mkdir(parents=True)
                os.utime(parent / v, (now - i * 3600, now - i * 3600))
            settings = SimpleNamespace(graph_work_dir=Path(tmp))
            source = SimpleNamespace(collection="kb_003")
            out = _prune_graph_workspaces(settings, source, keep_version="v0", retention_days=14, keep_latest=2, discard_versions={"v1"})
            self.assertEqual({Path(d).name for d in out["removed_dirs"]}, {"v1", "v3"})
            self.assertEqual(sorted(p.name for p in parent.iterdir()), ["v0", "v2"])          # the last good graph stays
            self.assertEqual(out["discard_versions"], ["v1"])

    def test_neo4j_gc_discards_unsuccessful_versions_without_a_keep_slot(self) -> None:
        import time
        from unittest import mock

        from kb_pipeline.graph import neo4j_import as n4

        versions = [f"003-{time.strftime('%Y%m%d-%H%M%S', time.localtime(time.time() - i * 3600))}-{i:06x}" for i in range(4)]
        deleted: list[str] = []
        fakes = dict(
            neo4j_driver=lambda settings: SimpleNamespace(close=lambda: None),
            active_neo4j_graph_version=lambda driver, kb_id: versions[0],
            neo4j_graph_versions=lambda driver, kb_id: [{"graph_version": v, "imported_at": None} for v in versions[:3]],  # version 4 has no GraphVersion marker
            count_version_nodes=lambda driver, kb_id, version: 10,
            delete_version=lambda driver, kb_id, version: deleted.append(version) or 10,
        )
        with mock.patch.multiple(n4, **fakes):
            out = n4.delete_old_neo4j_graph_versions(SimpleNamespace(), sources=[SimpleNamespace(kb_id="kb_003", collection="kb_003")],
                                                     retention_days=14, dry_run=False, keep_latest=2,
                                                     discard_versions={versions[1], versions[3]})
        rows = {d["graph_version"]: d.get("reason") for d in out["sources"]["kb_003"]["deleted"]}
        self.assertEqual(rows, {versions[1]: "unsuccessful", versions[3]: "unsuccessful"})   # half-finished versions deleted; version 3 (within the keep slots) stays
        self.assertEqual(sorted(deleted), sorted([versions[1], versions[3]]))
        self.assertEqual(out["total_deleted_nodes"], 20)

    class _FakeNeo4j:
        """Records every Cypher statement and simulates "how many relationships / nodes are left" per label. segment:
        the label name for a labelled match, * for the unlabelled sweep."""

        def __init__(self, remaining: dict[str, dict[str, int]], *, rel_limit: int | None = None, fail_at: tuple[str, str] | None = None):
            self.remaining = remaining
            self.rel_limit = rel_limit
            self.fail_at = fail_at
            self.calls: list[tuple[str, str, int]] = []
            self.queries: list[tuple[str, dict]] = []

        def session(self):
            return self

        def __enter__(self): return self
        def __exit__(self, *a): return False

        def run(self, query, **params):
            from neo4j.exceptions import TransientError

            self.queries.append((query, params))
            m = re.match(r"MATCH \(n(?::(\w+))?\)", query)
            segment = m.group(1) or "*"
            if "RETURN count(n) AS count" in query:
                return SimpleNamespace(single=lambda: {"count": self.remaining.get(segment, {}).get("nodes", 0)})
            kind = "rels" if "DELETE r" in query else "nodes"
            size = int(params["batch_size"])
            self.calls.append((segment, kind, size))
            if self.fail_at == (segment, kind):
                self.fail_at = None
                raise ConnectionError("neo4j went away")
            if kind == "rels" and self.rel_limit is not None and size > self.rel_limit:
                raise TransientError("The allocation of an extra 2.0 MiB would use more than the limit 1.4 GiB")
            left = self.remaining.setdefault(segment, {})
            n = min(size, left.get(kind, 0))
            left[kind] = left.get(kind, 0) - n
            return SimpleNamespace(single=lambda: {"n": n})

    def test_neo4j_version_delete_removes_rels_first_and_halves_the_batch_under_memory_pressure(self) -> None:
        from kb_pipeline.graph.neo4j_import import delete_version

        driver = self._FakeNeo4j({"Entity": {"rels": 12000, "nodes": 7000}, "GraphVersion": {"rels": 1, "nodes": 1}}, rel_limit=2500)
        total = delete_version(driver, "kb_003", "003-v", batch_size=5000)
        self.assertEqual(total, 7001)                                                   # the return value is the node count
        entity = [(k, s) for seg, k, s in driver.calls if seg == "Entity"]
        self.assertEqual([c for c in entity if c[0] == "rels"][:3], [("rels", 5000), ("rels", 2500), ("rels", 2500)])   # halved on hitting the limit
        first_node = next(i for i, c in enumerate(entity) if c[0] == "nodes")
        self.assertTrue(all(c[0] == "rels" for c in entity[:first_node]))               # nodes are deleted only after all relationships
        self.assertEqual(entity[first_node], ("nodes", 5000))                             # the node round starts from the original batch size
        self.assertEqual(driver.remaining["Entity"], {"rels": 0, "nodes": 0})

    def test_neo4j_delete_seeks_by_label_and_keeps_the_version_marker_until_last(self) -> None:
        """Matching by properties without a label scans every node of the database for every batch; and with the
        GraphVersion marker deleted among the other nodes, a cleanup interrupted halfway could lose the marker, after
        which the remaining nodes could never be listed again."""
        from kb_pipeline.graph.neo4j_import import NODE_LABELS, delete_kb_projection, delete_version

        def world():
            return {label: {"rels": 3, "nodes": 2} for label in NODE_LABELS}

        driver = self._FakeNeo4j(world(), fail_at=("Entity", "nodes"))
        with self.assertRaises(ConnectionError):
            delete_version(driver, "kb_003", "003-v", batch_size=5000)
        self.assertEqual(driver.remaining["GraphVersion"], {"rels": 3, "nodes": 2})        # interrupted halfway: the marker is still there
        self.assertEqual(driver.remaining["Entity"]["nodes"], 2)
        self.assertGreater(delete_version(driver, "kb_003", "003-v", batch_size=5000), 0)  # the next round finishes the deletion
        self.assertTrue(all(v == {"rels": 0, "nodes": 0} for v in driver.remaining.values()), driver.remaining)

        driver = self._FakeNeo4j(world())
        delete_version(driver, "kb_003", "003-v", batch_size=5000)
        segments = list(dict.fromkeys(seg for seg, _, _ in driver.calls))
        self.assertEqual(segments[-2:], ["*", "GraphVersion"])                              # the sweep segment, only then the marker
        self.assertEqual(set(segments[:-2]), set(NODE_LABELS) - {"GraphVersion"})
        unlabeled = [q for q, _ in driver.queries if q.startswith("MATCH (n) ")]
        self.assertEqual(len(unlabeled), 2)                                                 # only the sweep scans the whole database: once for relationships, once for nodes
        self.assertTrue(all("NOT n:GraphVersion" in q for q in unlabeled))
        for query, params in driver.queries:
            if query.startswith("MATCH (n:Entity)"):
                self.assertIn("n.uid STARTS WITH $prefix", query)                           # uses the unique index on uid
                self.assertEqual(params["prefix"], "kb_003:003-v:Entity:")
                self.assertEqual((params["kb_id"], params["graph_version"]), ("kb_003", "003-v"))

        driver = self._FakeNeo4j({**world(), "KB": {"rels": 0, "nodes": 1}})
        self.assertEqual(delete_kb_projection(driver, "kb_003"), 2 * len(NODE_LABELS) + 1)
        segments = list(dict.fromkeys(seg for seg, _, _ in driver.calls))
        self.assertEqual(segments[-3:], ["*", "GraphVersion", "KB"])                        # whole-KB deletion: the anchor after the markers
        self.assertEqual({p.get("prefix") for _, p in driver.queries if "prefix" in p}, {"kb_003:"})
        self.assertTrue(all("graph_version" not in p for _, p in driver.queries))

    def test_neo4j_version_count_adds_up_label_seeks(self) -> None:
        from kb_pipeline.graph.neo4j_import import NODE_LABELS, count_version_nodes

        driver = self._FakeNeo4j({label: {"nodes": 10} for label in NODE_LABELS} | {"*": {"nodes": 999}})
        self.assertEqual(count_version_nodes(driver, "kb_003", "003-v"), 10 * len(NODE_LABELS))
        self.assertFalse([q for q, _ in driver.queries if q.startswith("MATCH (n) ")])      # counting does not scan the whole database
        self.assertEqual(count_version_nodes(self._FakeNeo4j({}), "kb_003", "no-such-version"), 0)

    def test_resumed_build_recomputes_the_same_corpus_fingerprint(self) -> None:
        """2026-09-29 audit: a resumed build reads the chunk ledger back from graph_build_chunks; without text_sha the
        corpus fingerprint recomputed at the end differs from the one recorded at the start, so the build cannot
        be resumed once more, and for a resumed version used as baseline "corpus unchanged, skip" never holds."""
        from kb_pipeline.graph.build import source_snapshot_hash

        chunks = [{"point_id": f"p{i}", "chunk_uid": f"u{i}", "doc_id": "d1", "content_version": "v1",
                   "block_id": f"b{i}", "block_start": None, "block_end": None, "text_sha": db.chunk_text_sha(f"text {i}")}
                  for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                build_id = db.begin_graph_build(con, source_key="k", kb_id="kb_1", source_collection="kb_1",
                                                graph_version="v-1", cache_fingerprint="fp")
                db.replace_graph_build_chunks(con, build_id, chunks)
                refs = db.graph_build_chunk_refs(con, build_id)
        self.assertEqual(sorted(r["text_sha"] for r in refs), sorted(c["text_sha"] for c in chunks))
        self.assertEqual(source_snapshot_hash(refs), source_snapshot_hash(chunks))

    def test_unsuccessful_graph_versions_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                def add(version, status, started):
                    bid = db.begin_graph_build(con, source_key="kb_003", kb_id="kb_003", source_collection="kb_003", graph_version=version)
                    if status != "running":
                        db.finish_graph_build(con, bid, status=status)
                    con.execute("UPDATE graph_builds SET started_at = ? WHERE graph_build_id = ?", (started, bid))
                add("v-old-cancel", "cancelled", 100)
                add("v-done", "done", 200)
                add("v-new-fail", "failed", 300)
                add("v-resumed", "cancelled", 150)
                con.execute("UPDATE graph_builds SET status = 'done' WHERE graph_version = 'v-resumed'")   # later resumed successfully
                add("v-run", "running", 400)
                con.commit()
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_003"), {"v-old-cancel", "v-new-fail"})
                # Timed cleanup: only versions started before the latest success count; the newest failed
                # one is left for resume
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_003", superseded_only=True), {"v-old-cancel"})
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_999", superseded_only=True), set())

    def test_extraction_flag_counts_read_the_cached_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                for uid, st in (("u1", {"truncated": 1}), ("u2", {"truncated": 0, "partial": 1}), ("u3", {})):
                    db.save_graph_extraction(con, kb_id="kb_x", unit_id=uid, fingerprint="fp", entities=[], relations=[], model="m", calls=1, stats=st)
                    db.save_graph_facts(con, kb_id="kb_x", unit_id=uid, fingerprint="fp", facts=[], model="m", calls=1, stats=st)
                con.commit()
                self.assertEqual(db.graph_extraction_flag_counts(con, "kb_x", "fp"), {"truncated": 1, "partial": 1})
                self.assertEqual(db.graph_extraction_flag_counts(con, "kb_x", "fp", flags=("partial",), table="graph_facts"), {"partial": 1})
                self.assertEqual(db.graph_extraction_flag_counts(con, "kb_x", "other"), {"truncated": 0, "partial": 0})

    def test_resumed_build_recomputes_the_extract_summary_from_the_cache(self) -> None:
        """Codex 2026-09-14 O01: when a resume skips extraction, the summary is recomputed from the cached
        assets rather than reduced to "skipped"."""
        src = (Path(__file__).resolve().parents[2] / "app/kb_pipeline/graph/build.py").read_text(encoding="utf-8")
        self.assertIn('extract_stats.update(_cached_extract_summary(settings, source, schema, specs, paths))', src)
        self.assertIn('"truncated_cached": flags.get("truncated", 0), "failed_documents"', src)

    def test_gc_callers_pass_unsuccessful_versions(self) -> None:
        root = Path(__file__).resolve().parents[2] / "app/kb_pipeline"
        build_src = (root / "graph/build.py").read_text(encoding="utf-8")
        self.assertEqual(build_src.count("discard_versions=discard"), 3)                    # Qdrant / workspace / Neo4j: one rule in three places
        self.assertIn("db.unsuccessful_graph_versions(con, source.kb_id) - {graph_version}", build_src)
        maint_src = (root / "maintenance.py").read_text(encoding="utf-8")
        self.assertEqual(maint_src.count("discard_versions=superseded_unsuccessful_versions(settings)"), 2)   # two sites in the timed cleanup
        self.assertEqual(build_src.count("gc_step(\""), 4)                                       # four independent cleanups; one failing does not drag down the others

    def test_cli_config_and_build_wiring(self) -> None:
        import inspect

        from kb_pipeline import discovery
        from kb_pipeline.cli import build_parser
        from kb_pipeline.graph.build import build_graph

        parser = build_parser()
        args = parser.parse_args(["graph", "append", "--source", "kb_003", "--force"])
        self.assertEqual((args.graph_command, args.source, args.force), ("append", ["kb_003"], True))
        self.assertIn("incremental", inspect.signature(build_graph).parameters)
        self.assertIn("graph_auto_append", discovery.CONFIG_KEYS)
        self.assertIs(discovery.DEFAULTS["graph_auto_append"], True)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(discovery.build_source(Path(tmp), "库", {}).graph_auto_append)
            self.assertFalse(discovery.build_source(Path(tmp), "库", {"graph_auto_append": False}).graph_auto_append)

    def test_build_summary_carries_kind_base_delta_and_reuse(self) -> None:
        from kb_server.service import _graph_build_summary

        manifest = {"build_kind": "append", "base_version": "v0",
                    "delta": {"added_docs": ["d9"], "removed_docs": [], "modified_docs": [], "new_chunks": 3},
                    "enrich": {"collections": {"entity": {"reused": 5, "embedded": 2}, "relation": {"reused": 7, "embedded": 0}}},
                    "graph": {"entities": 10, "relations": 12, "units": 4, "resolution": {"replayed_pairs": 3, "judged_new": 1}}}
        row = {"graph_build_id": "b", "graph_version": "v1", "status": "done", "stage": "完成", "started_at": 1, "finished_at": 2,
               "manifest_json": json.dumps(manifest), "error": None, "input_rows": 3, "active_chunk_count": 9, "build_kind": "append"}
        out = _graph_build_summary(row, [], {})
        self.assertEqual((out["build_kind"], out["base_version"], out["delta"]["added_docs"]), ("append", "v0", ["d9"]))
        self.assertEqual(out["stats"]["reuse"], {"vectors_reused": 12, "vectors_embedded": 2})
        self.assertEqual(out["resolution"]["replayed_pairs"], 3)
        # An old record: no build_kind column and none in the manifest -> full, reuse statistics empty
        old = {k: v for k, v in row.items() if k != "build_kind"}
        old["manifest_json"] = "{}"
        self.assertEqual((_graph_build_summary(old, [], {})["build_kind"], _graph_build_summary(old, [], {})["stats"]["reuse"]), ("full", None))


class LLMCacheVersioningTests(unittest.TestCase):
    """Response cache managed per version (2026-09-09): entries hit / written during a build are tagged with
    the build id, and after a full build completes the entries this version did not use are deleted."""

    def test_marks_hits_and_prunes_the_rest(self) -> None:
        from kb_pipeline.graph.llm import LLMCache

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.sqlite"
            c = LLMCache(path)
            for k in ("a", "b", "c"):
                c.put(k, "m", "r-" + k)                      # no build id: used_by is empty
            c.close()
            LLMCache.build_tag = "build-1"
            try:
                c = LLMCache(path)
                self.assertEqual(c.get("a"), "r-a")          # hit: tagged build-1
                c.put("d", "m", "r-d")                       # new write: also tagged build-1
                self.assertIsNone(c.get("zzz"))
                c.close()
                c = LLMCache(path)
                self.assertEqual(c.prune_unused("build-1"), 2)   # b and c unused, deleted
                self.assertEqual(c.count(), 2)
                self.assertEqual((c.get("a"), c.get("d"), c.get("b")), ("r-a", "r-d", None))
                c.close()
            finally:
                LLMCache.build_tag = None
            # Without a build id, hits are not tagged and nothing is deleted
            c = LLMCache(path)
            self.assertEqual(c.get("a"), "r-a")
            self.assertEqual(c.prune_unused(""), 0)
            self.assertEqual(LLMCache(None).prune_unused("x"), 0)
            c.close()

    def test_old_cache_files_get_the_column(self) -> None:
        from kb_pipeline.graph.llm import LLMCache

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite"
            con = sqlite3.connect(path)
            con.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, model TEXT NOT NULL, response TEXT NOT NULL, created_at INTEGER NOT NULL)")
            con.execute("INSERT INTO responses VALUES ('k', 'm', 'v', 1)")
            con.commit(); con.close()
            c = LLMCache(path)                               # old file: the used_by column is added automatically
            self.assertEqual(c.get("k"), "v")
            cols = {r[1] for r in c._con.execute("PRAGMA table_info(responses)").fetchall()}
            self.assertIn("used_by", cols)
            c.close()
        # Build wiring: set the build id at start, clear it at the end, prune after a full build completes and goes
        # live; incremental append, resume and a build that is not published do not prune (the last is exercised
        # end to end in test_graph_candidates)
        src = (Path(__file__).resolve().parents[2] / "app/kb_pipeline/graph/build.py").read_text(encoding="utf-8")
        self.assertIn("LLMCache.build_tag = build_id if not dry_run else None", src)
        self.assertIn("LLMCache.build_tag = None", src)
        self.assertIn("if (not dry_run and doc_ids is None and not incremental and should_activate\n"
                      '                    and not result.get("resumed_phases")):', src)
        self.assertIn("llm_cache.prune_unused(build_id)", src)


class GraphBuildFixRegressionTests(_CodexAudit20260906TestsSupport, _CodexFinalTestsSupport, unittest.TestCase):
    """Regressions for problems found in successive re-checks, health checks and reviews; each test's docstring
    gives the source and the symptom observed at the time."""

    def test_check_rebuild_noop_when_no_graph_enabled(self) -> None:
        """The midnight policy check must idle normally (exit 0) when no KB has the graph enabled, instead of
        ERROR: no graph-enabled source selected marking the unit failed."""
        import argparse
        from unittest import mock

        from kb_pipeline import cli

        with tempfile.TemporaryDirectory() as tmp:
            stub = SimpleNamespace(state_db=Path(tmp) / "s.db", sources={})
            base = dict(env_file=None, source=None, collection=None, all=False)
            with mock.patch.object(cli, "load_settings", return_value=stub):
                args = argparse.Namespace(graph_command="check-rebuild",
                                          execute=True, dry_run=False, **base)
                self.assertEqual(cli.cmd_graph(args), 0)   # idles successfully
                with self.assertRaises(ValueError):        # an explicit build without a target is still an error
                    cli.cmd_graph(argparse.Namespace(graph_command="build",
                                                     graph_version=None, **base))

    def test_dead_graph_build_is_reconciled_not_stuck_running(self) -> None:
        """H1: after the build process is killed (deployment restart, power loss), the running record must be
        judged failed, otherwise the console shows "building" forever and build now / delete graph are
        refused for good."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                def put(build_id: str, *, host: str, pid: int, heartbeat: int) -> None:
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, "
                        "graph_version, status, started_at, worker_host, worker_pid, heartbeat_at) "
                        "VALUES(?, 'k', 'k', 'kb_k', ?, 'running', ?, ?, ?, ?)",
                        (build_id, build_id, int(time.time()), host, pid, heartbeat),
                    )

                now = int(time.time())
                put("alive", host=socket.gethostname(), pid=os.getpid(), heartbeat=now)   # this process, alive
                put("dead", host=socket.gethostname(), pid=99999999, heartbeat=now)       # this host, pid gone
                put("stale-remote", host="other-host", pid=1234, heartbeat=now - 7200)    # other host, heartbeat timed out
                put("fresh-remote", host="other-host", pid=1234, heartbeat=now - 60)      # other host, heartbeat fresh
                con.commit()

                recovered = set(db.reconcile_stale_graph_builds(con))
                self.assertEqual(recovered, {"dead", "stale-remote"})
                status = dict(con.execute("SELECT graph_build_id, status FROM graph_builds").fetchall())
                self.assertEqual(status["alive"], "running")          # the live one must not be touched
                self.assertEqual(status["fresh-remote"], "running")
                self.assertEqual(status["dead"], "failed")
                self.assertEqual(status["stale-remote"], "failed")
                err = con.execute("SELECT error FROM graph_builds WHERE graph_build_id='dead'").fetchone()[0]
                self.assertIn("pid", str(err))                        # the failure reason is spelled out

    def test_graph_step_model_resolution(self) -> None:
        from kb_pipeline import discovery
        from kb_pipeline.graph.build import GRAPH_LLM_STEPS, resolve_llm_specs

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / "Catalog Library").mkdir()
            state = Path(tmp) / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                src, _ = discovery.enroll(con, root, "Catalog Library")
                db.upsert_llm(con, name="通用模型", base_url="http://gpu-b:8000/v1", api_key="k", model_id="glm-5.2")
                db.upsert_llm(con, name="抽取专用", base_url="http://gpu-a:8000/v1", api_key="k2",
                              model_id="qwen3.7-plus", protocol="anthropic")
                # graph models are strictly per-KB: every step must be chosen
                # in the KB's own config, there is no global fallback
                discovery.set_config(con, src.kb_id, {"graph_llm": {
                    "extract": "抽取专用", "summarize": "通用模型"}})
            settings = SimpleNamespace(state_db=state)
            specs = resolve_llm_specs(settings, src, GRAPH_LLM_STEPS)
            self.assertEqual(specs["extract"].model_id, "qwen3.7-plus")
            self.assertEqual(specs["extract"].base_url, "http://gpu-a:8000/v1")
            self.assertEqual(specs["extract"].protocol, "anthropic")
            self.assertEqual(specs["summarize"].model_id, "glm-5.2")
            self.assertEqual(specs["summarize"].protocol, "openai")
            with db.connect(state) as con:
                discovery.set_config(con, src.kb_id, {"graph_llm": {"extract": "抽取专用"}})
            with self.assertRaisesRegex(RuntimeError, "Description summary model"):
                resolve_llm_specs(settings, src, GRAPH_LLM_STEPS)      # any unchosen step fails loudly

    def test_failed_extraction_units_are_reported(self) -> None:
        """R3: the hard-coded per-document failure threshold is removed; failed unit / document counts go into
        the status card data."""
        build = _repo_file("app/kb_pipeline/graph/build.py")
        self.assertNotIn("_MAX_FAILED_UNITS_PER_DOC", build)
        self.assertIn("failed_docs = sorted(per_doc)", build)
        svc = _repo_file("app/kb_server/service.py")
        summary = svc.split("def _graph_build_summary", 1)[1].split("\ndef ", 1)[0]
        self.assertIn('"failed_documents"', summary)
        self.assertIn('info["extract_failed_units"]', svc)
        self.assertNotIn("entity and community", _repo_file("app/kb_pipeline/cli.py"))

    def test_partial_fact_units_reach_the_status_card(self) -> None:
        """Codex review F10: the number of units still incomplete after the split-in-half retry goes into an
        API field; the build does not pretend to have fully succeeded. Decided by the user 2026-09-12: the
        status card no longer shows that sentence, the field stays."""
        svc = _repo_file("app/kb_server/service.py")
        self.assertIn('info["facts_partial_units"] = int(facts_stats.get("partial_units_total")', svc)   # 2026-09-13 F05: use the real total, the old list as fallback
        js = _repo_file("app/kb_server/static/app.js")
        self.assertNotIn("个单元的事实没有写完", js)
        self.assertNotIn("partialUnits", js)
        self.assertNotIn("个单元的事实没有写完", _repo_file("app/kb_server/static/i18n.js"))

    def test_f04_snapshot_hash_is_content_based_and_uncached(self) -> None:
        """F04: the snapshot hash used to be cached by id(chunks) (id reuse after garbage collection would hit
        a stale value) and did not include the text fingerprint."""
        from kb_pipeline.graph import build as gb

        self.assertFalse(hasattr(gb, "_snapshot_hash_cache"))
        a = [{"point_id": "p1", "chunk_uid": "c1", "doc_id": "d1", "content_version": "v1", "text_sha": "s1"},
             {"point_id": "p2", "chunk_uid": "c2", "doc_id": "d1", "content_version": "v1", "text_sha": "s2"}]
        same_reordered = [dict(a[1]), dict(a[0])]
        text_changed = [dict(a[0]), {**a[1], "text_sha": "s2-changed"}]
        h = gb.source_snapshot_hash(a)
        self.assertEqual(h, gb.source_snapshot_hash(same_reordered))          # order-independent
        self.assertNotEqual(h, gb.source_snapshot_hash(text_changed))         # same point_id / version, changed text changes the hash
        ident = id(a)
        del a
        b = [{"point_id": "p9", "chunk_uid": "c9", "doc_id": "d9", "content_version": "v9", "text_sha": "s9"}]
        self.assertNotEqual(gb.source_snapshot_hash(b), h, f"id reuse={id(b) == ident}")
        src = _repo_file("app/kb_pipeline/graph/build.py")
        self.assertIn('"text_sha": str(chunk.get("text_sha") or "")', src)

    def test_f05_fingerprint_covers_predicate_definitions_and_the_embedding_model(self) -> None:
        from kb_pipeline import discovery
        from kb_pipeline.graph.build import graph_cache_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root / "库").mkdir()
            state = root / "s.db"
            db.init_db(state)
            with db.connect(state) as con:
                src, _ = discovery.enroll(con, root, "库")
                db.upsert_llm(con, name="A", base_url="http://x/v1", api_key="", model_id="model-a")
                discovery.set_config(con, src.kb_id, {"graph_llm": {"extract": "A", "summarize": "A"}})

            def fp(predicates, model="qwen3-embedding-0.6b"):
                with db.connect(state) as con:
                    discovery.set_config(con, src.kb_id, {"graph_predicates": predicates})
                    stored = discovery.get_config(con, src.kb_id)
                settings = SimpleNamespace(state_db=state, embedding_model_id=model, embedding_dim=1024)
                return graph_cache_fingerprint(settings, discovery.build_source(root, "库", stored, kb_id=src.kb_id))

            base = fp([{"name": "has_pin"}])
            self.assertEqual(base, fp([{"name": "has_pin"}]))
            self.assertNotEqual(base, fp([{"name": "has_pin", "description": "component exposes a pin"}]), "改描述")
            self.assertNotEqual(base, fp([{"name": "has_pin", "source_parents": ["component"], "target_parents": ["interface"]}]), "改端点约束")
            self.assertNotEqual(base, fp([{"name": "has_pin"}], model="other-1024d-model"), "同维换嵌入模型")

    def test_f05_vector_reuse_requires_the_same_embedding_model(self) -> None:
        from kb_pipeline.graph.vectors import embed_sha, entity_id, point_id_for, write_graph_vectors

        ent = {"key": "a", "title": "A", "type": "t", "description": "da", "descriptions": ["da"], "frequency": 1,
               "degree": 0, "pagerank": 0.0, "unit_ids": [], "aliases": [], "doc_ids": []}
        bundle = {"entities": [ent], "relations": [], "specs": [], "mentions": [], "stats": {}}
        pid = point_id_for("v0", entity_id("a"))
        upserts: dict[str, list] = {}

        def fake_q(base_model):
            base = {pid: SimpleNamespace(id=pid, payload={"graph_type": "entity", "title": "A", "description": "da",
                                                           "embed_sha": embed_sha("A: da"), "embed_model": base_model}, vector=[9.0] * 4)}

            class FakeQ:
                def get_collections(self): return SimpleNamespace(collections=[])
                def create_collection(self, collection_name, vectors_config): pass
                def get_collection(self, collection_name):
                    return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=4))))
                def create_payload_index(self, **kw): pass
                def upsert(self, collection_name, points, wait): upserts.setdefault(collection_name, []).extend(points)
                def scroll(self, collection_name, limit, offset, with_payload, with_vectors): return list(upserts.get(collection_name, [])), None
                def delete(self, collection_name, points_selector, wait): pass
                def count(self, collection_name, exact): return SimpleNamespace(count=len(upserts.get(collection_name, [])))
                def retrieve(self, collection_name, ids, with_payload, with_vectors): return [base[i] for i in ids if i in base]
            return FakeQ()

        embedded: list[str] = []

        def embed(texts):
            embedded.extend(texts)
            return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

        reuse = {"entity": "graph_003_entity__v0", "relation": "graph_003_relation__v0", "spec": "graph_003_spec__v0"}
        common = dict(kb_id="kb_003", source_collection="kb_003", bundle=bundle, units_by_id={}, vector_size=4,
                      reuse_from=reuse, base_version="v0")
        s = write_graph_vectors(fake_q("m-old"), embed, graph_version="v1", embed_model="m-old", **common)
        self.assertEqual((embedded, s["collections"]["entity"]["reused"]), ([], 1))          # same model: reused
        upserts.clear()
        s = write_graph_vectors(fake_q("m-old"), embed, graph_version="v2", embed_model="m-new", **common)
        self.assertEqual((embedded, s["collections"]["entity"]["reused"]), (["A: da"], 0))    # model changed: re-embedded
        self.assertEqual(upserts["graph_003_entity__v2"][0].payload["embed_model"], "m-new")
        embedded.clear(); upserts.clear()
        s = write_graph_vectors(fake_q(""), embed, graph_version="v3", embed_model="m-new", **common)
        self.assertEqual(embedded, ["A: da"])                                                # old point recorded no model: not reused

    def test_build_lock_follows_the_holder_process(self) -> None:
        """2026-09-09 14:08: a manual `kb graph build` held the lock while the timer's check guessed whether
        the lock was stale by "pid alive + command line looks like one of ours"; a wrong guess meant two
        builds running side by side. The lock is now a flock: it counts only while a live process holds it;
        if the holder is SIGKILLed the kernel releases it; a leftover pid file is not a lock; the lock file
        is never deleted."""
        from kb_pipeline.graph.lock import GraphBuildLock, build_lock_held, build_lock_holder

        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(runtime_dir=Path(tmp))
            lock_dir = Path(tmp) / "state" / "graph_build.lock.d"
            self.assertFalse(build_lock_held(lock_dir))                     # never built a graph
            lock = GraphBuildLock(cfg)
            lock.acquire()
            self.assertTrue(build_lock_held(lock_dir))
            self.assertEqual(build_lock_holder(lock_dir)["pid"], os.getpid())
            with self.assertRaises(RuntimeError):
                GraphBuildLock(cfg).acquire()                                # only one at a time
            lock.release()
            self.assertFalse(build_lock_held(lock_dir))
            self.assertTrue((lock_dir / "lock").exists())                   # the lock file is never deleted
            self.assertFalse((lock_dir / "pid").exists())
            # Another process holds the lock and is SIGKILLed: the kernel releases it without any pid /
            # command-line check
            app_dir = Path(__file__).resolve().parents[1]
            code = ("import sys, time; sys.path.insert(0, %r); from types import SimpleNamespace; from pathlib import Path; "
                    "from kb_pipeline.graph.lock import GraphBuildLock; "
                    "GraphBuildLock(SimpleNamespace(runtime_dir=Path(%r))).acquire(); print('held', flush=True); time.sleep(60)"
                    % (str(app_dir), tmp))
            proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(proc.stdout.readline().strip(), "held")
                self.assertTrue(build_lock_held(lock_dir))
                self.assertNotEqual(build_lock_holder(lock_dir).get("pid"), os.getpid())
            finally:
                proc.kill()
                proc.wait(timeout=10)
            self.assertFalse(build_lock_held(lock_dir))
            self.assertTrue((lock_dir / "pid").exists())                    # the pid file it had no time to delete stays, but is not a lock
            src = _repo_file("app/kb_pipeline/cli.py")
            self.assertIn("if build_lock_held(lock):", src)
            self.assertNotIn("remove_stale_pid_lock", src)
            self.assertNotIn("remove_stale_pid_lock", _repo_file("app/kb_pipeline/maintenance.py"))

    def test_frozen_input_must_match_the_vector_store(self) -> None:
        from kb_pipeline.graph.build import input_drift
        from kb_pipeline.graph.units import ChunkRef

        def ref(pid: str, text: str, ver: str = "v1") -> ChunkRef:
            return ChunkRef(point_id=pid, chunk_uid=f"u{pid}", doc_id="d", content_version=ver, chunk_index=0, block_id="b",
                            block_type="text", section_path=[], text=text, n_tokens=1)

        ledger = [{"point_id": "p1", "content_version": "v1", "text_sha": db.chunk_text_sha("alpha")},
                  {"point_id": "p2", "content_version": "v1", "text_sha": db.chunk_text_sha("beta")},
                  {"point_id": "p3", "content_version": "v2", "text_sha": db.chunk_text_sha("gamma")},
                  {"point_id": "p4", "content_version": "v1", "text_sha": ""}]
        drift = input_drift(ledger, [ref("p1", "alpha"), ref("p2", "beta CHANGED"), ref("p3", "gamma"), ref("p4", "whatever")])
        self.assertEqual(drift, {"missing": 0, "text_mismatch": 1, "version_mismatch": 1})
        self.assertEqual(input_drift(ledger[:1], []), {"missing": 1, "text_mismatch": 0, "version_mismatch": 0})
        self.assertEqual(input_drift(ledger[:2], [ref("p1", "alpha"), ref("p2", "beta")]),
                         {"missing": 0, "text_mismatch": 0, "version_mismatch": 0})
        self.assertIn("raise GraphInputIncomplete(", _repo_file("app/kb_pipeline/graph/build.py"))


class GraphVersionRetentionTests(unittest.TestCase):
    """2026-09-29: keeping N versions is unconditional -- the active version plus the N-1 newest others, whatever
    their age; the rollback command switches the live graph back to a kept version, marks the rejected version
    rolled_back and deletes it right after."""

    @staticmethod
    def _versions(days: list[int]) -> list[str]:
        import time

        return [f"003-{time.strftime('%Y%m%d-%H%M%S', time.localtime(time.time() - d * 86400))}-{i:06x}"
                for i, d in enumerate(days)]

    def test_keep_window_is_age_independent_and_counts_the_active_version(self) -> None:
        from kb_pipeline.vector.qdrant import delete_old_graph_collections, graph_collection_name

        versions = self._versions([10, 20, 30, 40])            # v0 active; v1 onward are older than the 14-day retention
        names = {(v, t): graph_collection_name("kb_003", t, v) for v in versions for t in ("entity", "relation")}

        class FakeQ:
            def get_aliases(self):
                return SimpleNamespace(aliases=[SimpleNamespace(alias_name="graph_003_entity", collection_name=names[(versions[0], "entity")])])

            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names.values()])

        out = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True, keep_latest=2)
        deleted = {d["collection"]: d["reason"] for d in out["deleted"]}
        self.assertEqual(set(deleted), {names[(v, t)] for v in versions[2:] for t in ("entity", "relation")})
        self.assertEqual(set(deleted.values()), {"beyond_keep_latest"})
        skipped = {s["collection"]: s["reason"] for s in out["skipped_collections"]}
        self.assertEqual(skipped[names[(versions[0], "entity")]], "aliased")
        self.assertEqual(skipped[names[(versions[0], "relation")]], "active_version")      # the active version's unaliased collection stays too
        self.assertEqual(skipped[names[(versions[1], "entity")]], "within_keep_latest")   # the 20-day-old previous version stays
        only_active = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True, keep_latest=1)
        self.assertEqual({d["collection"] for d in only_active["deleted"]}, {n for (v, t), n in names.items() if v != versions[0]})
        days_only = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True)
        self.assertEqual({d["reason"] for d in days_only["deleted"]}, {"expired"})        # no keep window = the manual days-only rule
        self.assertEqual({d["graph_version"] for d in days_only["deleted"]}, set(versions[1:]))

    def test_neo4j_keep_window_is_age_independent(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import neo4j_import as n4

        versions = self._versions([10, 20, 30])
        deleted: list[str] = []
        fakes = dict(
            neo4j_driver=lambda settings: SimpleNamespace(close=lambda: None),
            active_neo4j_graph_version=lambda driver, kb_id: versions[0],
            neo4j_graph_versions=lambda driver, kb_id: [{"graph_version": v, "imported_at": None} for v in versions],
            count_version_nodes=lambda driver, kb_id, version: 10,
            delete_version=lambda driver, kb_id, version: deleted.append(version) or 10,
        )
        with mock.patch.multiple(n4, **fakes):
            out = n4.delete_old_neo4j_graph_versions(SimpleNamespace(), sources=[SimpleNamespace(kb_id="kb_003", collection="kb_003")],
                                                     retention_days=14, dry_run=False, keep_latest=2)
        src = out["sources"]["kb_003"]
        self.assertEqual([(d["graph_version"], d["reason"]) for d in src["deleted"]], [(versions[2], "beyond_keep_latest")])
        self.assertEqual({s["graph_version"]: s["reason"] for s in src["skipped"]}, {versions[0]: "active", versions[1]: "within_keep_latest"})
        self.assertEqual(deleted, [versions[2]])

    def test_workspace_keep_window_is_age_independent(self) -> None:
        import os
        import time

        from kb_pipeline.graph.build import _prune_graph_workspaces

        versions = self._versions([10, 20, 30])
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "work" / "003"
            for i, v in enumerate(versions):
                (parent / v).mkdir(parents=True)
                old = time.time() - (10 + 10 * i) * 86400
                os.utime(parent / v, (old, old))
            settings = SimpleNamespace(graph_work_dir=Path(tmp))
            source = SimpleNamespace(collection="kb_003")
            out = _prune_graph_workspaces(settings, source, keep_version=versions[0], retention_days=14, keep_latest=2)
            self.assertEqual([Path(d).name for d in out["removed_dirs"]], [versions[2]])
            self.assertEqual(sorted(p.name for p in parent.iterdir()), sorted(versions[:2]))
            dry = _prune_graph_workspaces(settings, source, keep_version=versions[0], retention_days=14, keep_latest=1, dry_run=True)
            self.assertEqual([Path(d).name for d in dry["removed_dirs"]], [versions[1]])
            self.assertTrue((parent / versions[1]).exists())                                  # dry_run deletes nothing

    def test_ledgers_stay_only_where_something_reads_them(self) -> None:
        """Append and failed records since the last full build are kept for counting, but nobody reads their chunk
        ledgers, each one the size of the whole KB: ledgers stay only for the current version, the latest full
        version, versions whose artifacts remain (rollback / resume) and the running build."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                def row(bid, kind, status, started, finished):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, finished_at, build_kind) VALUES(?, 'k', 'kb_1', 'kb_1', ?, ?, ?, ?, ?)",
                        (bid, "v-" + bid, status, started, finished, kind))
                    db.replace_graph_build_chunks(con, bid, [{"point_id": f"p-{bid}-{i}", "chunk_uid": f"u{i}", "doc_id": "d",
                                                              "content_version": "v"} for i in range(3)])
                    db.mark_graph_phase_done(con, bid, "prepare_input")
                row("full", "full", "done", 100, 110)             # the baseline of the rebuild policy
                row("a1", "append", "done", 200, 210)
                row("failed", "append", "failed", 250, 260)
                row("a2", "append", "done", 300, 310)             # the previous version within the keep slots (rollback target)
                row("a3", "append", "done", 400, 410)             # the current version: baseline of the next append
                row("paused", "append", "cancelled", 500, 510)    # kept for a resume
                row("run", "append", "running", 600, None)
                self.assertEqual(db.prune_graph_builds(con, "kb_1", keep_versions={"v-a3", "v-a2", "v-paused"}), 0)
                ledgers = {r[0]: r[1] for r in con.execute(
                    "SELECT graph_build_id, COUNT(*) FROM graph_build_chunks GROUP BY graph_build_id")}
                self.assertEqual(ledgers, {"full": 3, "a2": 3, "a3": 3, "paused": 3, "run": 3})
                self.assertEqual(con.execute("SELECT COUNT(*) FROM graph_builds").fetchone()[0], 7)           # no record lost
                self.assertEqual(db.count_graph_builds_since(con, "kb_1", kind="append", since_ts=110), 3)   # counting unchanged
                self.assertEqual(con.execute("SELECT COUNT(*) FROM graph_build_phases").fetchone()[0], 7)    # phase check-ins stay to weight the progress bar
                self.assertEqual(len(db.graph_build_doc_chunks(con, "a3")["d"]), 3)                          # the append baseline is readable
                self.assertEqual(len(db.graph_build_point_ids(con, "full")), 3)                              # the rebuild baseline is readable
                self.assertEqual(len(db.graph_build_chunk_refs(con, "paused")), 3)                           # a resume can read it

    def test_trial_builds_do_not_move_the_baselines(self) -> None:
        """A trial build (a few documents only) is also recorded as done and of the full kind, but it is not the
        current graph: pruning must not take it as a baseline and delete the records and chunk ledgers of the real
        full version and of the current version."""
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                def row(bid, kind, started, finished, manifest="{}"):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, finished_at, build_kind, manifest_json) VALUES(?, 'k', 'kb_1', 'kb_1', ?, 'done', ?, ?, ?, ?)",
                        (bid, "v-" + bid, started, finished, kind, manifest))
                    db.replace_graph_build_chunks(con, bid, [{"point_id": f"p-{bid}", "chunk_uid": "u", "doc_id": "d", "content_version": "v"}])
                row("full", "full", 100, 110)
                row("a1", "append", 200, 210)
                row("trial", "full", 300, 310, json.dumps({"input": {"doc_filter": ["kb_1:7"]}}))
                self.assertEqual(db.prune_graph_builds(con, "kb_1"), 0)
                self.assertEqual(str(db.latest_successful_graph_build(con, "k")["graph_build_id"]), "a1")
                self.assertEqual(str(db.latest_successful_graph_build(con, "k", kind="full")["graph_build_id"]), "full")
                self.assertEqual(db.graph_build_point_ids(con, "full"), {"p-full"})
                self.assertEqual(db.graph_build_point_ids(con, "a1"), {"p-a1"})
                self.assertEqual(db.graph_build_point_ids(con, "trial"), set())        # nobody reads a trial build's ledger

    def test_prune_keeps_the_rows_of_kept_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                def row(bid, kind, status, started, finished):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, finished_at, build_kind) VALUES(?, 'k', 'kb_1', 'kb_1', ?, ?, ?, ?, ?)",
                        (bid, "v-" + bid, status, started, finished, kind))
                row("old_full", "full", "done", 50, 60)
                row("full", "full", "done", 100, 110)
                row("a1", "append", "done", 200, 210)
                self.assertEqual(db.prune_graph_builds(con, "kb_1", keep_versions={"v-old_full"}), 0)     # a kept version keeps its record
                self.assertEqual(db.prune_graph_builds(con, "kb_1"), 1)

    def test_rolled_back_versions_are_discarded_even_when_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                for bid, status, started in (("good", "done", 100), ("bad", "rolled_back", 200), ("paused", "cancelled", 300)):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, build_kind) VALUES(?, 'k', 'kb_1', 'kb_1', ?, ?, ?, 'full')",
                        (bid, "v-" + bid, status, started))
                # the newest paused version is left for a resume; a rolled-back one is discarded regardless
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_1", superseded_only=True), {"v-bad"})
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_1"), {"v-bad", "v-paused"})

    def test_rollback_switches_records_and_discards_the_rejected_version(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import build as build_mod
        from kb_pipeline.models import KBSource
        from kb_pipeline.vector.qdrant import graph_collection_name

        old, new = self._versions([3, 1])
        types = ("entity", "relation", "spec", "page")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "s.db"; db.init_db(state)
            source = KBSource(kb_id="kb_003", collection="kb_003", source_root="r", source_type="local_mirror",
                              max_tokens=400, overlap_tokens=80, physical_base=root / "r", graph_enabled=True)
            settings = SimpleNamespace(state_db=state, runtime_dir=root / "rt", graph_work_dir=root / "graph",
                                       graph_neo4j_import_after_build=False, graph_gc_keep_versions=2,
                                       graph_gc_retention_days=14, neo4j_graph_retention_days=14, graph_gc_grace_seconds=0,
                                       qdrant_url="http://q", qdrant_api_key=None)
            for v in (old, new):
                (root / "graph" / "work" / "003" / v).mkdir(parents=True)
                (root / "graph" / "work" / "003" / v / "graph.json").write_text("{}", encoding="utf-8")
            with db.connect(state) as con:
                for bid, v, kind, started, finished in (("b_old", old, "full", 100, 110), ("b_new", new, "append", 200, 210)):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                        "started_at, finished_at, build_kind, cache_fingerprint) VALUES(?, 'kb_003', 'kb_003', 'kb_003', ?, 'done', ?, ?, ?, 'fp')",
                        (bid, v, started, finished, kind))
            names = {(v, t): graph_collection_name("kb_003", t, v) for v in (old, new) for t in types}
            aliases = {f"graph_003_{t}": names[(new, t)] for t in types}
            deleted: list[str] = []

            class FakeQ:
                def get_aliases(self):
                    return SimpleNamespace(aliases=[SimpleNamespace(alias_name=a, collection_name=c) for a, c in aliases.items()])

                def get_collections(self):
                    return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names.values()])

                def collection_exists(self, name):
                    return name in names.values()

                def count(self, collection_name, exact=True):
                    return SimpleNamespace(count=7)

                def delete_collection(self, *args, **kwargs):
                    deleted.append(args[0] if args else kwargs.get("collection_name"))
                    return True

            def fake_activate(q, *, source_collection, graph_version, graph_types=None):
                previous = dict(aliases)
                for t in types:
                    aliases[f"graph_003_{t}"] = names[(graph_version, t)]
                return {"previous": previous, "targets": dict(aliases), "changed": True, "skipped": []}

            with mock.patch("kb_pipeline.storage.standard.qdrant.activate_graph_aliases", fake_activate), \
                    mock.patch.object(build_mod, "active_source_chunks", lambda s, src: []):
                with self.assertRaisesRegex(ValueError, "already the active"):
                    build_mod.rollback_graph_version(settings, source_key="kb_003", source=source, graph_version=new, q=FakeQ())
                out = build_mod.rollback_graph_version(settings, source_key="kb_003", source=source, graph_version=old, q=FakeQ())
            self.assertEqual((out["from_graph_version"], out["graph_version"]), (new, old))
            self.assertEqual(out["records"], {"graph_build_id": "b_old", "record": "updated", "rejected": [new]})
            self.assertEqual(aliases["graph_003_entity"], names[(old, "entity")])
            self.assertEqual(set(deleted), {names[(new, t)] for t in types})                 # the rejected version is deleted right away
            self.assertFalse((root / "graph" / "work" / "003" / new).exists())
            self.assertTrue((root / "graph" / "work" / "003" / old).exists())
            with db.connect(state) as con:
                status = {r["graph_version"]: r["status"] for r in con.execute("SELECT graph_version, status FROM graph_builds")}
                self.assertEqual(status, {old: "done", new: "rolled_back"})
                self.assertEqual(db.latest_successful_graph_build(con, "kb_003")["graph_version"], old)   # the append baseline follows the rollback
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_003"), {new})
            # refused when the target's workspace is gone: incremental appends replay from it
            (root / "graph" / "work" / "003" / old / "graph.json").unlink()
            with mock.patch("kb_pipeline.storage.standard.qdrant.activate_graph_aliases", fake_activate):
                with self.assertRaisesRegex(ValueError, "workspace"):
                    build_mod.rollback_graph_version(settings, source_key="kb_003", source=source, graph_version=new, q=FakeQ())

    def test_resumable_version_stays_outside_the_quota(self) -> None:
        """2026-09-29 audit: the newest paused / failed version is kept for a resume; the GC neither deletes it nor
        counts it against the "latest N versions". Counted, it pushed out the previous good graph with KEEP=2 and
        lost its own resume artifacts the same night with KEEP=1. Collections, Neo4j and workspaces follow one rule."""
        import os
        import time
        from unittest import mock

        from kb_pipeline.graph import neo4j_import as n4
        from kb_pipeline.graph.build import _prune_graph_workspaces
        from kb_pipeline.vector.qdrant import delete_old_graph_collections, graph_collection_name

        paused, active, previous, older = self._versions([0, 1, 2, 3])          # the paused version is the newest
        names = {(v, t): graph_collection_name("kb_003", t, v) for v in (paused, active, previous, older)
                 for t in ("entity", "relation")}

        class FakeQ:
            def get_aliases(self):
                return SimpleNamespace(aliases=[SimpleNamespace(alias_name=f"graph_003_{t}", collection_name=names[(active, t)])
                                                for t in ("entity", "relation")])

            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names.values()])

        def qdrant(keep):
            out = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True,
                                               keep_latest=keep, protect_versions={paused})
            return ({d["graph_version"] for d in out["deleted"]},
                    {s["graph_version"]: s["reason"] for s in out["skipped_collections"]})

        deleted, skipped = qdrant(2)
        self.assertEqual(deleted, {older})                                      # the previous good graph is still there
        self.assertEqual((skipped[paused], skipped[previous]), ("resumable", "within_keep_latest"))
        deleted, skipped = qdrant(1)
        self.assertEqual(deleted, {previous, older})
        self.assertEqual(skipped[paused], "resumable")                          # KEEP=1 keeps the resume artifacts too
        # a version listed both as discard and as protect is kept
        both = delete_old_graph_collections(FakeQ(), source_collections=["kb_003"], retention_days=14, dry_run=True,
                                            keep_latest=1, discard_versions={paused}, protect_versions={paused})
        self.assertNotIn(paused, {d["graph_version"] for d in both["deleted"]})

        removed: list[str] = []
        fakes = dict(
            neo4j_driver=lambda settings: SimpleNamespace(close=lambda: None),
            active_neo4j_graph_version=lambda driver, kb_id: active,
            neo4j_graph_versions=lambda driver, kb_id: [{"graph_version": v, "imported_at": None}
                                                        for v in (paused, active, previous, older)],
            count_version_nodes=lambda driver, kb_id, version: 10,
            delete_version=lambda driver, kb_id, version: removed.append(version) or 10,
        )
        for keep, expect in ((2, [older]), (1, [previous, older])):
            removed.clear()
            with mock.patch.multiple(n4, **fakes):
                out = n4.delete_old_neo4j_graph_versions(
                    SimpleNamespace(), sources=[SimpleNamespace(kb_id="kb_003", collection="kb_003")],
                    retention_days=14, dry_run=False, keep_latest=keep, protect_versions={paused})
            self.assertEqual(sorted(removed), sorted(expect))
            reasons = {s["graph_version"]: s["reason"] for s in out["sources"]["kb_003"]["skipped"]}
            self.assertEqual(reasons[paused], "resumable")

        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "work" / "003"
            for v in (paused, active, previous, older):
                (parent / v).mkdir(parents=True)
                old_ts = time.time() - 30 * 86400
                os.utime(parent / v, (old_ts, old_ts))
            settings = SimpleNamespace(graph_work_dir=Path(tmp))
            source = SimpleNamespace(collection="kb_003")
            out = _prune_graph_workspaces(settings, source, keep_version=active, retention_days=14, keep_latest=2,
                                          protect_versions={paused})
            self.assertEqual([Path(d).name for d in out["removed_dirs"]], [older])
            out = _prune_graph_workspaces(settings, source, keep_version=active, retention_days=14, keep_latest=1,
                                          protect_versions={paused})
            self.assertEqual([Path(d).name for d in out["removed_dirs"]], [previous])
            self.assertEqual(sorted(p.name for p in parent.iterdir()), sorted([paused, active]))

    def test_resumable_graph_versions_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                def row(bid, status, started, kb="kb_1"):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, build_kind) VALUES(?, 'k', ?, ?, ?, ?, ?, 'full')",
                        (bid, kb, kb, "v-" + bid, status, started))
                self.assertEqual(db.resumable_graph_versions(con, "kb_1"), set())           # no record
                row("good", "done", 100)
                self.assertEqual(db.resumable_graph_versions(con, "kb_1"), set())           # the newest record succeeded
                row("fail1", "failed", 200)
                row("fail2", "cancelled", 300)
                # only the newest one is kept for a resume; nothing resumes an older half-finished version, the GC deletes it
                self.assertEqual(db.resumable_graph_versions(con, "kb_1"), {"v-fail2"})
                self.assertEqual(db.unsuccessful_graph_versions(con, "kb_1") - db.resumable_graph_versions(con, "kb_1"),
                                 {"v-fail1"})
                row("dead", "running", 400)                                                  # still marked running after its process died: kept as well
                self.assertEqual(db.resumable_graph_versions(con, "kb_1"), {"v-dead"})
                row("undone", "rolled_back", 500)
                self.assertEqual(db.resumable_graph_versions(con, "kb_1"), set())           # a rolled-back version does not count
                self.assertEqual(db.resumable_graph_versions(con, "kb_2"), set())

    def test_rollback_refuses_an_unfinished_or_incomplete_target(self) -> None:
        """2026-09-29 audit: a rollback that ignores the target's state can switch the live graph to a half-finished
        version left by a paused / failed build, and marks the good version rolled_back on the way. A record that
        is not done / rolled_back is refused (only --force lets it through); collections whose point count differs
        from the figure recorded at build time are always refused."""
        from unittest import mock

        from kb_pipeline.graph import build as build_mod
        from kb_pipeline.models import KBSource
        from kb_pipeline.vector.qdrant import graph_collection_name

        good, half, live = self._versions([3, 2, 1])
        types = ("entity", "relation")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "s.db"; db.init_db(state)
            source = KBSource(kb_id="kb_003", collection="kb_003", source_root="r", source_type="local_mirror",
                              max_tokens=400, overlap_tokens=80, physical_base=root / "r", graph_enabled=True)
            settings = SimpleNamespace(state_db=state, runtime_dir=root / "rt", graph_work_dir=root / "graph",
                                       graph_neo4j_import_after_build=False, graph_gc_keep_versions=3,
                                       graph_gc_retention_days=14, neo4j_graph_retention_days=14, graph_gc_grace_seconds=0,
                                       qdrant_url="http://q", qdrant_api_key=None)
            for v in (good, half, live):
                (root / "graph" / "work" / "003" / v).mkdir(parents=True)
                (root / "graph" / "work" / "003" / v / "graph.json").write_text("{}", encoding="utf-8")
            recorded = json.dumps({"enrich": {"collections": {"entity": {"points": 5}, "relation": {"points": 9}}}})
            with db.connect(state) as con:
                for bid, v, status, started in (("b_good", good, "done", 100), ("b_half", half, "failed", 200),
                                                ("b_live", live, "done", 300)):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                        "started_at, finished_at, build_kind, cache_fingerprint, manifest_json) "
                        "VALUES(?, 'kb_003', 'kb_003', 'kb_003', ?, ?, ?, ?, 'full', 'fp', ?)",
                        (bid, v, status, started, started + 10, recorded))
            names = {(v, t): graph_collection_name("kb_003", t, v) for v in (good, half, live) for t in types}
            aliases = {f"graph_003_{t}": names[(live, t)] for t in types}
            points = {names[(good, "entity")]: 5, names[(good, "relation")]: 9,
                      names[(half, "entity")]: 5, names[(half, "relation")]: 9,
                      names[(live, "entity")]: 5, names[(live, "relation")]: 9}
            switched: list[str] = []

            class FakeQ:
                def get_aliases(self):
                    return SimpleNamespace(aliases=[SimpleNamespace(alias_name=a, collection_name=c) for a, c in aliases.items()])

                def get_collections(self):
                    return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in names.values()])

                def collection_exists(self, name):
                    return name in names.values()

                def count(self, collection_name, exact=True):
                    return SimpleNamespace(count=points[collection_name])

                def delete_collection(self, *args, **kwargs):
                    return True

            def fake_activate(q, *, source_collection, graph_version, graph_types=None):
                switched.append(graph_version)
                previous = dict(aliases)
                for t in types:
                    aliases[f"graph_003_{t}"] = names[(graph_version, t)]
                return {"previous": previous, "targets": dict(aliases), "changed": True, "skipped": []}

            def rollback(version, **kwargs):
                with mock.patch("kb_pipeline.storage.standard.qdrant.activate_graph_aliases", fake_activate), \
                        mock.patch.object(build_mod, "active_source_chunks", lambda s, src: []):
                    return build_mod.rollback_graph_version(settings, source_key="kb_003", source=source,
                                                            graph_version=version, q=FakeQ(), **kwargs)

            with self.assertRaisesRegex(ValueError, "not a finished build"):
                rollback(half)                                       # the half-finished version of a failed build: refused
            self.assertEqual(switched, [])
            with db.connect(state) as con:                           # nothing was touched: the good version is still done
                self.assertEqual(con.execute("SELECT status FROM graph_builds WHERE graph_version = ?", (live,)).fetchone()[0], "done")
            points[names[(good, "relation")]] = 4                    # the collection was written only in part
            with self.assertRaisesRegex(ValueError, "incomplete"):
                rollback(good)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                rollback(good, force=True)                           # a wrong point count is refused even when forced
            self.assertEqual(switched, [])
            points[names[(good, "relation")]] = 9
            with db.connect(state) as con:
                con.execute("DELETE FROM graph_builds WHERE graph_version = ?", (good,))
            with self.assertRaisesRegex(ValueError, "no build record"):
                rollback(good)                                       # no record: an explicit --force is required
            out = rollback(half, force=True)                         # only on request does it switch to an unfinished version
            self.assertEqual(switched, [half])
            self.assertEqual(out["target"]["record_status"], "failed")
            self.assertTrue(out["target"]["forced"])

    def test_cleanup_after_publishing_never_changes_the_terminal_state(self) -> None:
        """2026-09-29 audit: done is recorded right after the aliases switch and the clean-up runs afterwards; a stop
        or an error during the clean-up must not turn the live version into cancelled / failed. A stop signal
        must not be swallowed by a clean-up step as an ordinary error either."""
        from kb_pipeline.graph import build as build_mod

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "s.db"; db.init_db(state)
            with db.connect(state) as con:
                for bid, status in (("live", "done"), ("half", "running")):
                    con.execute(
                        "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, "
                        "status, started_at, finished_at, build_kind) VALUES(?, 'k', 'kb_1', 'kb_1', ?, ?, 100, ?, 'full')",
                        (bid, "v-" + bid, status, 110 if status == "done" else None))
                kept = build_mod.record_build_outcome(con, "live", status="cancelled", manifest={"interrupted_during_gc": "x"},
                                                      error="stopped", active_chunk_count=3)
                changed = build_mod.record_build_outcome(con, "half", status="cancelled", manifest={"steps": []},
                                                         error="stopped", active_chunk_count=3)
                rows = {r["graph_build_id"]: r for r in con.execute("SELECT * FROM graph_builds")}
            self.assertEqual((kept, changed), ("done", "cancelled"))
            self.assertEqual((rows["live"]["status"], rows["live"]["finished_at"], rows["live"]["error"]), ("done", 110, None))
            self.assertEqual(json.loads(rows["live"]["manifest_json"]), {"interrupted_during_gc": "x"})
            self.assertEqual(rows["half"]["status"], "cancelled")

            def interrupted(*args, **kwargs):
                raise build_mod.GraphBuildInterrupted("stop")

            settings = SimpleNamespace(state_db=state, graph_work_dir=Path(tmp), graph_gc_keep_versions=2,
                                       graph_gc_retention_days=14, neo4j_graph_retention_days=14,
                                       graph_neo4j_import_after_build=False)
            source = SimpleNamespace(kb_id="kb_1", collection="kb_1")
            from unittest import mock

            with mock.patch("kb_pipeline.storage.standard.qdrant.delete_old_graph_collections", interrupted):
                with self.assertRaises(build_mod.GraphBuildInterrupted):
                    build_mod.gc_graph_versions(settings, source, q=object(), graph_version="v-live")

            def broken(*args, **kwargs):
                raise RuntimeError("qdrant down")

            with mock.patch("kb_pipeline.storage.standard.qdrant.delete_old_graph_collections", broken):
                out = build_mod.gc_graph_versions(settings, source, q=object(), graph_version="v-live")
            self.assertIn("graph_gc", out["errors"])                                 # an ordinary error is still only recorded
        source_text = _repo_file("app/kb_pipeline/graph/build.py")
        body = source_text[source_text.index("def build_graph("):source_text.index("def record_build_outcome(")]
        self.assertLess(body.index('status="done"'), body.index('stage("Cleaning up old versions")'))   # done first, clean-up second
        self.assertIn("record_build_outcome(", body)


class BuildInterruptTests(unittest.TestCase):
    """When a stop signal lands inside an HTTP call (embedding, writing vectors), the interruption the handler raises
    is swallowed by the client's retries or wrapped in the client's own exception type. The build must still wind
    down: the mark is set as soon as the signal arrives, the phase is neither retried nor marked done, the next batch
    / phase does not start, and the record is written as cancelled like any interruption."""

    def _phase(self, tmp: str):
        state = Path(tmp) / "s.db"
        db.init_db(state)
        with db.connect(state) as con:
            bid = db.begin_graph_build(con, source_key="k", kb_id="kb_x", source_collection="kb_x", graph_version="v1")
        return SimpleNamespace(state_db=state), bid

    def test_a_signal_swallowed_or_wrapped_inside_a_phase_still_ends_the_build(self) -> None:
        import signal
        import threading

        from kb_pipeline.graph.build import GraphBuildInterrupted, _install_build_signal_handlers, _run_phase

        with tempfile.TemporaryDirectory() as tmp:
            settings, bid = self._phase(tmp)
            stop, interrupted = threading.Event(), threading.Event()
            calls = {"wrapped": 0, "swallowed": 0, "next": 0}
            done: set[str] = set()

            def send_signal() -> None:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.05)                          # the handler runs at the main thread's next bytecode

            def wrapped():                                # the vector store client wraps any exception raised while sending in its own type
                calls["wrapped"] += 1
                try:
                    send_signal()
                except Exception as exc:
                    raise ConnectionError(exc) from exc

            restore = _install_build_signal_handlers(stop, interrupted)
            try:
                with self.assertRaises(GraphBuildInterrupted):
                    _run_phase(settings, build_id=bid, phase="enrich", label="Writing vectors", fn=wrapped, done=done,
                               stage=lambda label: None, retries=3, backoff=0, interrupted=interrupted)
            finally:
                restore()
            self.assertEqual(calls["wrapped"], 1)         # not retried
            self.assertTrue(stop.is_set() and interrupted.is_set())
            self.assertEqual(done, set())

            def swallowed():                              # the branch that drops one route of resolution candidates when the vector service fails: the interruption passes for an unavailable service
                calls["swallowed"] += 1
                try:
                    send_signal()
                except Exception:
                    return "degraded"
                return "complete"

            def following():
                calls["next"] += 1

            stop, interrupted = threading.Event(), threading.Event()
            restore = _install_build_signal_handlers(stop, interrupted)
            try:
                for phase, fn in (("merge", swallowed), ("facts", following)):
                    with self.assertRaises(GraphBuildInterrupted):
                        _run_phase(settings, build_id=bid, phase=phase, label=phase, fn=fn, done=done,
                                   stage=lambda label: None, retries=3, backoff=0, interrupted=interrupted)
            finally:
                restore()
            self.assertEqual((calls["swallowed"], calls["next"]), (1, 0))
            self.assertEqual(done, set())                 # the output may be degraded: the phase is not marked done, a resume runs it again
            with db.connect(settings.state_db) as con:
                self.assertEqual(db.graph_phases_done(con, bid), [])
            # no signal received: other exceptions are retried as before
            flaky = iter([RuntimeError("hiccup"), "ok"])

            def retried():
                item = next(flaky)
                if isinstance(item, Exception):
                    raise item
                return item

            self.assertEqual(_run_phase(settings, build_id=bid, phase="compile", label="Compiling view pages", fn=retried, done=done,
                                        stage=lambda label: None, retries=2, backoff=0, interrupted=threading.Event()), "ok")

    def test_vector_writing_stops_at_the_next_batch(self) -> None:
        from kb_pipeline.graph.build import GraphBuildInterrupted
        from kb_pipeline.graph.vectors import write_graph_vectors

        rows = [{"key": f"e{i}", "title": f"E{i}", "type": "t", "description": "d", "unit_ids": []} for i in range(5)]
        upserts: list[int] = []

        class FakeQ:
            def get_collections(self): return SimpleNamespace(collections=[])
            def create_collection(self, collection_name, vectors_config): pass
            def get_collection(self, collection_name):
                return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=4))))
            def create_payload_index(self, **kw): pass
            def upsert(self, collection_name, points, wait): upserts.append(len(points))

        state = {"stop": False}

        def embed(texts):
            state["stop"] = True                          # the signal lands in the embedding call and a retry swallows it: the call returns normally
            return [[0.0] * 4 for _ in texts]

        def check_stop():
            if state["stop"]:
                raise GraphBuildInterrupted("stop")

        with self.assertRaises(GraphBuildInterrupted):
            write_graph_vectors(FakeQ(), embed, kb_id="kb_x", source_collection="kb_x", graph_version="v1",
                                bundle={"entities": rows}, units_by_id={}, vector_size=4, batch=2, check_stop=check_stop)
        self.assertEqual(upserts, [2])                    # the first batch is written, the second never starts


class BuildGateTests(unittest.TestCase):
    """Once the build holds the lock it writes the run record first and does the slow preparation afterwards; the
    graph switch and the pause mark are checked again at the start and before publishing; the timer check rereads
    each KB's configuration when its turn comes."""

    VERSION = "001-20260930-000000-abcdef"

    def _kb(self, tmp: str, *, config: dict | None = None):
        from kb_pipeline import discovery
        from kb_pipeline.graph import build as build_mod

        root = Path(tmp)
        mirror = root / "mirror"
        (mirror / "库").mkdir(parents=True)
        state = root / "state" / "s.db"
        db.init_db(state)
        with db.connect(state) as con:
            db.upsert_llm(con, name="甲", base_url="http://x/v1", api_key="k", model_id="m")
            src, _ = discovery.enroll(con, mirror, "库")
            discovery.set_config(con, src.kb_id, {"graph_enabled": True, "graph_llm": {"extract": "甲", "summarize": "甲", "tune": "甲"},
                                                  "graph_entity_types": ["role"], **(config or {})})
        settings = SimpleNamespace(state_db=state, runtime_dir=root, graph_work_dir=root / "graph", mirror_root=mirror,
                                   qdrant_url="http://q", qdrant_api_key="", graph_neo4j_import_after_build=False,
                                   graph_llm_timeout_seconds=60, graph_llm_concurrency=1, graph_circuit_fails=0,
                                   embedding_model_id="example-embedding")
        source = discovery.enrolled_sources(state, mirror)[src.kb_id]
        return build_mod, settings, source

    @staticmethod
    def _set(settings, kb_id: str, updates: dict) -> None:
        from kb_pipeline import discovery

        with db.connect(settings.state_db) as con:
            discovery.set_config(con, kb_id, updates)

    @staticmethod
    def _row(settings, kb_id: str):
        with db.connect(settings.state_db) as con:
            return con.execute("SELECT * FROM graph_builds WHERE kb_id = ? ORDER BY started_at DESC, rowid DESC LIMIT 1",
                               (kb_id,)).fetchone()

    def _finished_phases(self, build_mod, settings, source) -> None:
        """A version with every phase finished that stopped just before publishing: resuming it goes straight to
        switching the version."""
        from kb_pipeline.graph.units import write_units

        paths = build_mod.graph_paths(settings, source, self.VERSION)
        paths.work_dir.mkdir(parents=True)
        write_units(paths.units_file, [])
        paths.manifest_file.write_text(json.dumps({"documents": 0}), encoding="utf-8")
        paths.graph_file.write_text(json.dumps({"stats": {}}), encoding="utf-8")
        with db.connect(settings.state_db) as con:
            bid = db.begin_graph_build(con, source_key=source.kb_id, kb_id=source.kb_id, source_collection=source.collection,
                                       graph_version=self.VERSION,
                                       cache_fingerprint=build_mod.graph_cache_fingerprint(settings, source))
            for phase, _label in build_mod.GRAPH_PHASES:
                db.mark_graph_phase_done(con, bid, phase)
            db.finish_graph_build(con, bid, status="cancelled", source_content_hash=build_mod.source_snapshot_hash([]),
                                  error="stopped", manifest={"pipeline_revision": build_mod.PIPELINE_REVISION})

    def _resume(self, build_mod, settings, source, *, during=None):
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        switched: list[str] = []

        def activate(q, *, source_collection, graph_version, graph_types=None):
            switched.append(graph_version)
            return {"previous": {}, "targets": {}, "changed": True, "skipped": []}

        def prepare_labels(settings_, source_, **kw):
            if during is not None:
                during()
            return source_, None

        with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=SimpleNamespace()), \
                mock.patch("kb_pipeline.storage.standard.qdrant.activate_graph_aliases", activate), \
                mock.patch("kb_pipeline.storage.standard.qdrant.drop_graph_aliases", lambda q, collection, types: []), \
                mock.patch.object(schema_flow, "ensure_schema_before_build", prepare_labels):
            try:
                out = build_mod.build_graph(settings, source_key=source.kb_id, source=source, graph_version=self.VERSION,
                                            allow_existing_graph_version=True, run_gc=False)
            except Exception as exc:
                out = exc
        return out, switched

    def test_the_running_record_is_written_before_the_slow_preparation(self) -> None:
        import signal
        from unittest import mock

        from kb_pipeline.graph import schema_flow
        from kb_pipeline.graph.lock import build_lock_held, build_lock_path

        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            seen: dict = {}
            outside = signal.getsignal(signal.SIGTERM)

            def prepare_labels(settings_, source_, **kw):
                row = self._row(settings, source.kb_id)
                seen.update(status=row["status"], pid=row["worker_pid"], held=build_lock_held(build_lock_path(settings)),
                            stop=kw.get("stop"), handler=signal.getsignal(signal.SIGTERM))
                return source_, None

            q = SimpleNamespace(get_collections=lambda: SimpleNamespace(collections=[]))
            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                    mock.patch.object(schema_flow, "ensure_schema_before_build", prepare_labels):
                with self.assertRaises(build_mod.NoGraphCorpus):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source)
            # during the minutes of label extraction, "Turn off knowledge graph" and "Pause build" find this process
            # through the running record and its pid
            self.assertEqual((seen["status"], seen["pid"], seen["held"]), ("running", os.getpid(), True))
            self.assertIsNotNone(seen["stop"])                   # the stop event reaches the model calls of the label extraction
            self.assertTrue(callable(seen["handler"]) and seen["handler"] is not outside)   # the stop signal already has a handler by then
            self.assertIs(signal.getsignal(signal.SIGTERM), outside)
            row = self._row(settings, source.kb_id)
            self.assertEqual(row["status"], "failed")
            self.assertFalse(build_lock_held(build_lock_path(settings)))

            def stopped(settings_, source_, **kw):               # stopped by "Turn off knowledge graph" during label extraction
                raise build_mod.GraphBuildInterrupted("Graph build interrupted by signal 15")

            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                    mock.patch.object(schema_flow, "ensure_schema_before_build", stopped):
                with self.assertRaises(build_mod.GraphBuildInterrupted):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source)
            self.assertEqual(self._row(settings, source.kb_id)["status"], "cancelled")
            self.assertFalse(build_lock_held(build_lock_path(settings)))

    def test_a_graph_switched_off_meanwhile_is_not_built(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            # the configuration held by the process is stale: in the registry the graph is already off
            self._set(settings, source.kb_id, {"graph_enabled": False})
            q = SimpleNamespace(get_collections=lambda: SimpleNamespace(collections=[]))
            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                    mock.patch.object(schema_flow, "ensure_schema_before_build",
                                      side_effect=AssertionError("the graph is off, preparation must not start")):
                with self.assertRaisesRegex(build_mod.GraphBuildInterrupted, "this build does not start"):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source)
            self.assertEqual(self._row(settings, source.kb_id)["status"], "cancelled")
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)

            def prepare_labels(settings_, source_, **kw):          # the graph is turned off during label extraction and the process is not stopped
                self._set(settings, source.kb_id, {"graph_enabled": False})
                return schema_flow.reload_source(settings_, source_), {"version_id": "v1", "origin": "auto_blank"}

            q = SimpleNamespace(get_collections=lambda: SimpleNamespace(collections=[]))
            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                    mock.patch.object(schema_flow, "ensure_schema_before_build", prepare_labels), \
                    mock.patch.object(build_mod, "prepare_graph_input", side_effect=AssertionError("the corpus must not be prepared")):
                with self.assertRaisesRegex(build_mod.GraphBuildInterrupted, "The knowledge graph has been turned off"):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source)
            self.assertEqual(self._row(settings, source.kb_id)["status"], "cancelled")

    def test_publishing_rechecks_the_switch_and_the_pause_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)
            out, switched = self._resume(build_mod, settings, source)
            self.assertIsInstance(out, dict, out)
            self.assertEqual(switched, [self.VERSION])                       # nothing changed: published as usual
            self.assertEqual(self._row(settings, source.kb_id)["status"], "done")
        for label, updates in (("graph off", {"graph_enabled": False}), ("paused", {"graph_paused": True})):
            with tempfile.TemporaryDirectory() as tmp:
                build_mod, settings, source = self._kb(tmp)
                self._finished_phases(build_mod, settings, source)
                out, switched = self._resume(build_mod, settings, source,
                                             during=lambda: self._set(settings, source.kb_id, updates))
                self.assertIsInstance(out, build_mod.GraphBuildInterrupted, label)
                self.assertIn("this version is not published", str(out))
                self.assertEqual(switched, [], label)
                self.assertEqual(self._row(settings, source.kb_id)["status"], "cancelled", label)
        # already paused when the run started (a manual build from the command line): built and published as usual
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp, config={"graph_paused": True})
            self.assertTrue(source.graph_paused)
            self._finished_phases(build_mod, settings, source)
            out, switched = self._resume(build_mod, settings, source)
            self.assertEqual(switched, [self.VERSION])

    @staticmethod
    def _hide_registry(settings) -> None:
        """The registry table disappears (a missing table: the read fails while the rest of the database works)."""
        with db.connect(settings.state_db) as con:
            con.execute("ALTER TABLE kb_sources RENAME TO kb_sources_hidden")
            con.commit()

    @staticmethod
    def _restore_registry(settings) -> None:
        with db.connect(settings.state_db) as con:
            con.execute("ALTER TABLE kb_sources_hidden RENAME TO kb_sources")
            con.commit()

    def test_the_publish_checks_tell_an_unreadable_registry_from_an_unregistered_kb(self) -> None:
        """C6: kb_still_active, graph_switched_off and active_schema_entry_for passed any read error as "on" / "no
        schema". Only "the registry has no such KB" keeps that meaning; a missing table or a lock timeout raises."""
        import dataclasses
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            stranger = dataclasses.replace(source, kb_id="kb_nonexistent")
            self.assertTrue(build_mod.kb_still_active(settings, "kb_nonexistent"))          # not registered: not blocked
            self.assertIsNone(schema_flow.active_schema_entry_for(settings, "kb_nonexistent"))
            self.assertIsNone(build_mod.graph_switched_off(settings, stranger))
            self.assertIsNone(build_mod.graph_switched_off(settings, source))
            self._hide_registry(settings)
            for label, call in (("still active", lambda: build_mod.kb_still_active(settings, source.kb_id)),
                                ("switched off", lambda: build_mod.graph_switched_off(settings, source)),
                                ("schema", lambda: schema_flow.active_schema_entry_for(settings, source.kb_id))):
                with self.assertRaises(schema_flow.RegistryUnreadable, msg=label) as caught:
                    call()
                self.assertIn("no such table", str(caught.exception), label)
                self.assertNotRegex(str(caught.exception), "(?i)paused|turned off", label)
            self._restore_registry(settings)

            def locked(*a, **kw):
                raise sqlite3.OperationalError("database is locked")

            with mock.patch.object(db, "connect", locked):
                for label, call in (("still active", lambda: build_mod.kb_still_active(settings, source.kb_id)),
                                    ("switched off", lambda: build_mod.graph_switched_off(settings, source)),
                                    ("schema", lambda: schema_flow.active_schema_entry_for(settings, source.kb_id))):
                    with self.assertRaisesRegex(schema_flow.RegistryUnreadable, "database is locked", msg=label):
                        call()

    def test_a_registry_that_cannot_be_read_holds_the_version_back(self) -> None:
        """C6: a failed read right before publishing used to count as "still on" and the version went live. Now the
        version is not published: the record ends failed (not cancelled, and nothing says paused or turned off), the
        aliases are untouched, the finished phases stay, and a resume publishes it once the registry reads again."""
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)
            real_check = build_mod.kb_still_active

            def hide_then_check(settings_, kb_id):     # the registry becomes unreadable right at the publish check
                self._hide_registry(settings)
                return real_check(settings_, kb_id)

            with mock.patch.object(build_mod, "kb_still_active", hide_then_check):
                out, switched = self._resume(build_mod, settings, source)
            self.assertIsInstance(out, schema_flow.RegistryUnreadable, out)
            self.assertIn("this version is not published", str(out))
            self.assertNotRegex(str(out), "(?i)paused|turned off")
            self.assertEqual(switched, [])
            self._restore_registry(settings)
            row, phases = self._account(settings, source.kb_id)
            self.assertEqual(row["status"], "failed")
            self.assertNotRegex(str(row["error"]), "(?i)paused|turned off")
            self.assertEqual(phases, {phase for phase, _label in build_mod.GRAPH_PHASES})
            out, switched = self._resume(build_mod, settings, source)
            self.assertIsInstance(out, dict, out)                              # resumed: published from the kept phases
            self.assertEqual(switched, [self.VERSION])
            self.assertEqual(self._row(settings, source.kb_id)["status"], "done")
        # unreadable when the run starts: the build does not start and is not mistaken for a switch-off
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)
            real_load = schema_flow.load_config
            reads: list[str] = []

            def fail_from_second(settings_, kb_id, **kw):
                reads.append(kb_id)
                if len(reads) >= 2:          # the start check passes; the read of the active schema fails
                    raise sqlite3.OperationalError("database is locked")
                return real_load(settings_, kb_id, **kw)

            with mock.patch.object(schema_flow, "load_config", fail_from_second):
                out, switched = self._resume(build_mod, settings, source)
            # the build stops instead of recording a version with no schema id and skipping the endpoint ledger
            self.assertIsInstance(out, schema_flow.RegistryUnreadable, out)
            self.assertEqual(switched, [])
            row = self._row(settings, source.kb_id)
            self.assertEqual(row["status"], "failed")
            self.assertIn("database is locked", str(row["error"]))
            self.assertNotRegex(str(row["error"]), "(?i)paused|turned off")

    def test_a_registry_row_whose_configuration_cannot_be_decoded_holds_the_version_back(self) -> None:
        """C6: a registered KB whose config_json cannot be decoded was read as an empty configuration, so the build
        reported the graph as turned off and ended cancelled. It is a read failure like any other: not published,
        failed, phases kept, and a resume after the configuration is repaired publishes. An empty string is such a
        row too: every write stores a JSON object, and the strict read used to replace the empty string with {}
        before decoding it (Codex re-check of batch 1)."""
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        def set_raw(settings, kb_id, raw):
            with db.connect(settings.state_db) as con:
                con.execute("UPDATE kb_sources SET config_json = ? WHERE kb_id = ?", (raw, kb_id))
                con.commit()

        def raw_config(settings, kb_id):
            with db.connect(settings.state_db) as con:
                return con.execute("SELECT config_json FROM kb_sources WHERE kb_id = ?", (kb_id,)).fetchone()[0]

        for damaged in ("{not json", ""):
            for when in ("before publishing", "at the start"):
                label = (damaged, when)
                with tempfile.TemporaryDirectory() as tmp:
                    build_mod, settings, source = self._kb(tmp)
                    self._finished_phases(build_mod, settings, source)
                    good = raw_config(settings, source.kb_id)
                    if when == "at the start":
                        set_raw(settings, source.kb_id, damaged)
                        out, switched = self._resume(build_mod, settings, source)
                    else:
                        real_check = build_mod.kb_still_active

                        def damage_then_check(settings_, kb_id):
                            set_raw(settings, kb_id, damaged)
                            return real_check(settings_, kb_id)

                        with mock.patch.object(build_mod, "kb_still_active", damage_then_check):
                            out, switched = self._resume(build_mod, settings, source)
                    self.assertIsInstance(out, schema_flow.RegistryUnreadable, (label, out))
                    self.assertIn("cannot be decoded", str(out), label)
                    self.assertNotRegex(str(out), "(?i)paused|turned off", label)
                    self.assertEqual(switched, [], label)
                    row, phases = self._account(settings, source.kb_id)
                    if when == "at the start":
                        # F22: with no default model the model slots are read first, so the run is refused before it
                        # begins: the earlier record keeps its state and its phases (it used to get that far only
                        # because the test registry's lone model stood in for the unreadable selection)
                        self.assertNotEqual(row["status"], "done", label)
                    else:
                        self.assertEqual(row["status"], "failed", label)
                        self.assertNotRegex(str(row["error"]), "(?i)paused|turned off", label)
                    self.assertEqual(phases, {phase for phase, _label in build_mod.GRAPH_PHASES}, label)
                    set_raw(settings, source.kb_id, good)                   # repaired: the resume publishes
                    out, switched = self._resume(build_mod, settings, source)
                    self.assertIsInstance(out, dict, (label, out))
                    self.assertEqual(switched, [self.VERSION], label)
            # a resume started after the damage reads the source from the registry (a new process): it reads as
            # "graph off", and the refusal says the row cannot be decoded instead
            with tempfile.TemporaryDirectory() as tmp:
                from kb_pipeline import discovery

                build_mod, settings, source = self._kb(tmp)
                self._finished_phases(build_mod, settings, source)
                good = raw_config(settings, source.kb_id)
                set_raw(settings, source.kb_id, damaged)
                reread = discovery.enrolled_sources(settings.state_db, settings.mirror_root)[source.kb_id]
                self.assertFalse(reread.graph_enabled)
                out, switched = self._resume(build_mod, settings, reread)
                self.assertIsInstance(out, schema_flow.RegistryUnreadable, (damaged, out))
                self.assertNotIn("graph_enabled=false", str(out))
                self.assertEqual(switched, [])
                set_raw(settings, source.kb_id, good)
                out, switched = self._resume(build_mod, settings, discovery.enrolled_sources(settings.state_db, settings.mirror_root)[source.kb_id])
                self.assertEqual(switched, [self.VERSION])
        # an object without graph_enabled is a configuration: it means the defaults, and the graph is off by default
        # (the model slots stay chosen: with no default model, F22, an empty object is refused at the model check)
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)
            set_raw(settings, source.kb_id, json.dumps({"graph_llm": {"extract": "甲", "summarize": "甲", "tune": "甲"}}))
            out, switched = self._resume(build_mod, settings, source)
            self.assertIsInstance(out, build_mod.GraphBuildCalledOff)
            self.assertIn("turned off", str(out))
            self.assertEqual(switched, [])
        with tempfile.TemporaryDirectory() as tmp:
            from kb_pipeline import discovery

            build_mod, settings, source = self._kb(tmp)
            with db.connect(settings.state_db) as con:
                for raw, error in (("[1, 2]", "not an object"), ("", "cannot be decoded")):
                    set_raw(settings, source.kb_id, raw)
                    self.assertEqual(discovery.get_config(con, source.kb_id), {}, raw)  # lenient readers as before
                    with self.assertRaisesRegex(ValueError, error, msg=raw):
                        discovery.get_config(con, source.kb_id, strict=True)
                set_raw(settings, source.kb_id, "{}")
                self.assertEqual(discovery.get_config(con, source.kb_id, strict=True), {})

    def _account(self, settings, kb_id: str):
        row = self._row(settings, kb_id)
        with db.connect(settings.state_db) as con:
            return row, set(db.graph_phases_done(con, str(row["graph_build_id"])))

    def test_a_resumed_build_stopped_before_it_prepared_anything_keeps_what_the_last_run_finished(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)
            corpus = self._row(settings, source.kb_id)["source_content_hash"]
            self._set(settings, source.kb_id, {"graph_paused": True})          # "resume" and then "pause" clicked right away: the configuration held by the process is stale
            out, switched = self._resume(build_mod, settings, source)
            self.assertIn("this build does not start", str(out))
            row, phases = self._account(settings, source.kb_id)
            self.assertEqual((row["status"], row["source_content_hash"]), ("cancelled", corpus))
            self.assertEqual(phases, {phase for phase, _label in build_mod.GRAPH_PHASES})
            self._set(settings, source.kb_id, {"graph_paused": False})
            out, switched = self._resume(build_mod, settings, source)
            self.assertIsInstance(out, dict, out)                              # the finished phases all still count: published directly
            self.assertEqual(switched, [self.VERSION])

    def test_phases_finished_under_another_configuration_are_never_picked_up(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        def resume(build_mod, settings, source, prepare_labels, failure):
            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=SimpleNamespace()), \
                    mock.patch.object(schema_flow, "ensure_schema_before_build", prepare_labels), \
                    mock.patch.object(build_mod, "prepare_graph_input", side_effect=LookupError("start over from corpus preparation")):
                with self.assertRaises(failure):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source, graph_version=self.VERSION,
                                          allow_existing_graph_version=True, run_gc=False)

        # labels are only extracted in this round: the record's fingerprint becomes that of the new labels, and phases
        # finished under the old labels are void
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)

            def prepare_labels(settings_, source_, **kw):
                self._set(settings, source.kb_id, {"graph_entity_types": ["role", "skill"]})
                return schema_flow.reload_source(settings_, source_), {"version_id": "v1", "origin": "auto_blank"}

            resume(build_mod, settings, source, prepare_labels, LookupError)
            row, phases = self._account(settings, source.kb_id)
            relabelled = schema_flow.reload_source(settings, source)
            self.assertEqual(row["cache_fingerprint"], build_mod.graph_cache_fingerprint(settings, relabelled))
            self.assertNotEqual(row["cache_fingerprint"], build_mod.graph_cache_fingerprint(settings, source))
            self.assertEqual(phases, set())
        # the configuration changed after the last stop, and this resume is killed during preparation (no time to wind
        # down): the record already carries the new fingerprint, so phase marks left on it would be taken by the next
        # resume as finished under the new configuration
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            self._finished_phases(build_mod, settings, source)
            self._set(settings, source.kb_id, {"graph_entity_types": ["role", "skill"]})
            changed = schema_flow.reload_source(settings, source)

            def killed(settings_, source_, **kw):
                raise KeyboardInterrupt

            resume(build_mod, settings, changed, killed, KeyboardInterrupt)
            row, phases = self._account(settings, source.kb_id)
            self.assertEqual((row["status"], row["cache_fingerprint"]),
                             ("running", build_mod.graph_cache_fingerprint(settings, changed)))
            self.assertEqual(phases, set())

    def test_check_rebuild_does_not_build_a_graph_switched_off_while_the_labels_were_revised(self) -> None:
        import argparse
        from unittest import mock

        from kb_pipeline import cli
        from kb_pipeline.graph import schema_flow

        args = argparse.Namespace(graph_command="check-rebuild", execute=True, dry_run=False, force_full=False,
                                  env_file=None, source=None, collection=None, all=False)
        for updates, reason in (({"graph_paused": True}, "paused_by_operator"), ({"graph_enabled": False}, "disabled"),
                                ({}, None)):
            with tempfile.TemporaryDirectory() as tmp:
                _build_mod, settings, source = self._kb(tmp)
                loaded = SimpleNamespace(state_db=settings.state_db, mirror_root=settings.mirror_root,
                                         runtime_dir=settings.runtime_dir, sources={source.kb_id: source})
                built: list = []

                def revise(settings_, source_, **kw):          # re-extracting labels takes minutes, with no run record yet
                    self._set(settings, source.kb_id, updates)
                    return schema_flow.reload_source(settings_, source_), {"version_id": "v2"}

                due = {"source": source.kb_id, "graph_enabled": True, "due": True, "reason": "interval"}
                with mock.patch.object(cli, "load_settings", return_value=loaded), \
                        mock.patch.object(cli, "evaluate_rebuild", return_value=due), \
                        mock.patch.object(cli, "_rebuild_blocked", return_value=None), \
                        mock.patch.object(schema_flow, "resuggest_for_rebuild", revise), \
                        mock.patch.object(cli, "build_graph", side_effect=lambda s, **kw: built.append(kw["source"]) or {"ok": True}):
                    self.assertEqual(cli.cmd_graph(args), 0)
                self.assertEqual(len(built), 0 if reason else 1, updates)
                with db.connect(settings.state_db) as con:
                    self.assertEqual(db.latest_graph_check(con, source.kb_id)["skipped_reason"], reason, updates)

    def test_check_rebuild_goes_on_to_the_next_kb_when_one_was_called_off_by_its_own_switch(self) -> None:
        """A build called off by the KB's own switch (graph off, paused, KB off) only skips that KB; only a stop signal
        received by the process ends the whole round."""
        import argparse
        from unittest import mock

        from kb_pipeline import cli
        from kb_pipeline.graph.build import GraphBuildCalledOff, GraphBuildInterrupted

        args = argparse.Namespace(graph_command="check-rebuild", execute=True, dry_run=False, force_full=False,
                                  env_file=None, source=None, collection=None, all=False)
        for error, expected in ((GraphBuildCalledOff("The knowledge graph has been turned off; this build does not start"), ["kb_a", "kb_b"]),
                                (GraphBuildInterrupted("Graph build interrupted by a stop signal"), ["kb_a"])):
            with tempfile.TemporaryDirectory() as tmp:
                _build_mod, settings, source = self._kb(tmp)
                first = SimpleNamespace(**{**vars(source), "kb_id": "kb_a", "collection": "kb_a"})
                second = SimpleNamespace(**{**vars(source), "kb_id": "kb_b", "collection": "kb_b"})
                loaded = SimpleNamespace(state_db=settings.state_db, mirror_root=settings.mirror_root,
                                         runtime_dir=settings.runtime_dir, sources={"kb_a": first, "kb_b": second})
                tried: list = []

                def build(s, **kw):
                    tried.append(kw["source"].kb_id)
                    if kw["source"].kb_id == "kb_a":
                        raise error
                    return {"ok": True}

                with mock.patch.object(cli, "load_settings", return_value=loaded), \
                        mock.patch.object(cli, "_fresh_source", side_effect=lambda settings_, source_: source_), \
                        mock.patch.object(cli, "evaluate_rebuild", side_effect=lambda s, *, source_key, source: {
                            "source": source_key, "graph_enabled": True, "due": True, "reason": "interval"}), \
                        mock.patch.object(cli, "_rebuild_blocked", return_value=None), \
                        mock.patch.object(cli, "llm_ready", return_value=None), \
                        mock.patch("kb_pipeline.graph.schema_flow.resuggest_for_rebuild",
                                   side_effect=lambda settings_, source_, **kw: (source_, None)), \
                        mock.patch.object(cli, "build_graph", side_effect=build):
                    self.assertEqual(cli.cmd_graph(args), 1)
                self.assertEqual(tried, expected, type(error).__name__)

    def test_check_rebuild_rereads_each_kb_when_its_turn_comes(self) -> None:
        import argparse
        from unittest import mock

        from kb_pipeline import cli, discovery

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp, config={"graph_rebuild_interval": "7d"})
            stale = SimpleNamespace(state_db=settings.state_db, mirror_root=settings.mirror_root,
                                    runtime_dir=settings.runtime_dir, sources={source.kb_id: source})
            args = argparse.Namespace(graph_command="check-rebuild", execute=True, dry_run=False, force_full=False,
                                      env_file=None, source=None, collection=None, all=False)
            chunk = {"point_id": "p1", "chunk_uid": "u1", "doc_id": "d", "content_version": "v"}
            built: list = []
            seen: list = []
            real = cli.evaluate_rebuild

            def evaluate(settings_, *, source_key, source):
                seen.append((source.graph_enabled, tuple(source.graph_entity_types)))
                return real(settings_, source_key=source_key, source=source)

            def run():
                built.clear(); seen.clear()
                with mock.patch.object(cli, "load_settings", return_value=stale), \
                        mock.patch.object(cli, "evaluate_rebuild", evaluate), \
                        mock.patch("kb_pipeline.graph.build.active_source_chunks", return_value=[chunk]), \
                        mock.patch.object(cli, "_rebuild_blocked", return_value=None), \
                        mock.patch.object(cli, "build_graph", side_effect=lambda s, **kw: built.append(kw["source"]) or {"ok": True}):
                    return cli.cmd_graph(args)

            # labels changed: build with the labels now in the registry, not those read when the process started
            self._set(settings, source.kb_id, {"graph_entity_types": ["role", "skill"]})
            self.assertEqual(run(), 0)
            self.assertEqual(seen, [(True, ("role", "skill"))])
            self.assertEqual([tuple(s.graph_entity_types) for s in built], [("role", "skill")])
            # graph turned off: not built
            self._set(settings, source.kb_id, {"graph_enabled": False})
            self.assertEqual(run(), 0)
            self.assertEqual((seen, built), ([(False, ("role", "skill"))], []))
            # KB turned off: neither evaluated nor built
            self._set(settings, source.kb_id, {"graph_enabled": True})
            with db.connect(settings.state_db) as con:
                discovery.mark_inactive(con, source.kb_id, reason="unenrolled")
            self.assertEqual(run(), 0)
            self.assertEqual((seen, built), ([], []))
            with db.connect(settings.state_db) as con:
                self.assertEqual(db.latest_graph_check(con, source.kb_id)["reason"], "kb_closed")


class GraphAutoResumeTests(unittest.TestCase):
    """A full build stopped by a machine shutdown, reboot or power loss is resumed by the scheduled check under the
    same version; builds a person stopped (pause, switch-off, Ctrl-C, kill, systemctl stop), OOM, sample builds,
    versions after a rollback and builds whose configuration fingerprint changed are not; the attempts are capped,
    and a round that yields or never gets going does not count."""

    VERSION = BuildGateTests.VERSION
    SIGTERM = "GraphBuildInterrupted('Graph build interrupted by signal 15')"
    PUBLISH = {"publish": True, "full_corpus": True}
    SHUTDOWN = {"signals": [15], "system_state": {"user": "stopping", "system": "stopping"}, "shutdown": True}
    _kb = BuildGateTests._kb
    _set = staticmethod(BuildGateTests._set)
    _row = staticmethod(BuildGateTests._row)

    def _put(self, settings, source, *, status="cancelled", error=SIGTERM, intent=PUBLISH, stopped_by=SHUTDOWN,
             kind="full", fingerprint=None, build_id="b1", version=None, pid=99999999, started=None,
             finished=None) -> None:
        from kb_pipeline.graph import build as build_mod

        started = int(time.time()) - 600 if started is None else int(started)
        if finished is None and status != "running":
            finished = started + 60
        manifest = {k: v for k, v in (("intent", intent), ("stopped_by", stopped_by)) if v is not None}
        fp = build_mod.graph_cache_fingerprint(settings, source) if fingerprint is None else fingerprint
        with db.connect(settings.state_db) as con:
            con.execute(
                "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                "started_at, finished_at, worker_host, worker_pid, heartbeat_at, cache_fingerprint, build_kind, "
                "manifest_json, error) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (build_id, source.kb_id, source.kb_id, source.collection, version or self.VERSION, status, started,
                 finished, socket.gethostname(), pid, started, fp, kind, json.dumps(manifest), error))

    @staticmethod
    def _found(settings, kb_id: str):
        with db.connect(settings.state_db) as con:
            return db.interrupted_full_build(con, kb_id)

    @staticmethod
    def _mark(settings, kb_id: str, **value) -> None:
        with db.connect(settings.state_db) as con:
            db.set_app_config(con, db.GRAPH_AUTO_RESUME_PREFIX + kb_id, {"graph_build_id": "b1", **value})

    def _check(self, settings, source, *, execute=True, dry_run=False, build=None, append=None, blocked=None):
        """One check-rebuild round: the policy is not due; building, appending and yielding are stubbed. Returns
        (exit code, list of decisions)."""
        import argparse
        import contextlib
        import io
        from unittest import mock

        from kb_pipeline import cli

        loaded = SimpleNamespace(state_db=settings.state_db, mirror_root=settings.mirror_root,
                                 runtime_dir=settings.runtime_dir, sources={source.kb_id: source},
                                 embedding_model_id=settings.embedding_model_id)
        args = argparse.Namespace(graph_command="check-rebuild", execute=execute, dry_run=dry_run, force_full=False,
                                  env_file=None, source=None, collection=None, all=False)
        out = io.StringIO()
        with mock.patch.object(cli, "load_settings", return_value=loaded), \
                mock.patch.object(cli, "evaluate_rebuild", side_effect=lambda s, *, source_key, source: {
                    "source": source_key, "kb_id": source.kb_id, "graph_enabled": True, "due": False}), \
                mock.patch.object(cli, "evaluate_append",
                                  side_effect=append or (lambda s, **kw: {"due": False, "reason": "source_unchanged"})), \
                mock.patch.object(cli, "_rebuild_blocked", return_value=blocked), \
                mock.patch.object(cli, "build_graph", side_effect=build or AssertionError("must not build")), \
                contextlib.redirect_stdout(out):
            code = cli.cmd_graph(args)
        text = out.getvalue()
        return code, json.loads(text[text.index("[\n"):])

    def test_only_publishing_full_builds_stopped_by_a_shutdown_are_taken(self) -> None:
        manual = {"signals": [15], "system_state": {"user": "running", "system": "running"}, "shutdown": False}
        cases = [
            ({}, True),
            ({"error": "LLMInterrupted('stop requested')"}, True),
            ({"error": "GraphBuildInterrupted('Graph build interrupted by a stop signal')"}, True),  # re-raised during a shutdown
            ({"status": "failed", "stopped_by": None,
              "error": f"{db.GRAPH_RECLAIMED_REBOOT} (pid=5); marked failed by the reaper"}, True),  # SIGKILL at shutdown, power loss
            ({"stopped_by": manual}, False),             # kill, systemctl stop, wall-clock limit, console pause / switch-off
            ({"stopped_by": {**manual, "signals": [2]},
              "error": "GraphBuildInterrupted('Graph build interrupted by a stop signal')"}, False),   # Ctrl-C swallowed, re-raised
            ({"stopped_by": None, "error": "LLMInterrupted('stop requested')"}, False),   # no signal (circuit break etc.)
            ({"error": "GraphBuildCalledOff('Graph build is paused; this build does not start')", "stopped_by": None}, False),
            ({"status": "failed", "stopped_by": None,
              "error": f"{db.GRAPH_RECLAIMED_DEAD} (pid=5, it does not hold the build lock); marked failed by the reaper"},
             False),                                     # kill -9, OOM during this boot
            ({"status": "failed", "stopped_by": None, "error": f"{db.GRAPH_RECLAIMED_STALE} (7200s); marked failed"}, False),
            ({"status": "failed", "stopped_by": None, "error": "LLMMalformedResponse('bad json')"}, False),
            ({"status": "running", "error": None, "stopped_by": None}, False),
            ({"status": "done", "error": None, "stopped_by": None}, False),
            ({"kind": "append"}, False),
            ({"intent": None}, False),                                          # old record without an intent
            ({"intent": {"publish": False, "full_corpus": True}}, False),       # does not switch aliases
            ({"intent": {"publish": False, "full_corpus": False}}, False),      # sample build
        ]
        for kw, expected in cases:
            with self.subTest(kw=kw), tempfile.TemporaryDirectory() as tmp:
                _build_mod, settings, source = self._kb(tmp)
                self._put(settings, source, **kw)
                found = self._found(settings, source.kb_id)
                self.assertEqual(found is not None, expected)
                if found is not None:
                    self.assertEqual((found["row"]["graph_build_id"], found["attempts"], found["ours"]), ("b1", 0, False))

    def test_a_rollback_retires_the_interrupted_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source, build_id="old", version="v-old", status="done", error=None, stopped_by=None,
                      started=100, finished=200)
            self._put(settings, source, started=1000)
            self.assertIsNotNone(self._found(settings, source.kb_id))
            with db.connect(settings.state_db) as con:       # rolling back to the old version refreshes its finish time
                con.execute("UPDATE graph_builds SET finished_at = 2000 WHERE graph_build_id = 'old'")
            self.assertIsNone(self._found(settings, source.kb_id))

    def test_attempts_count_only_the_runs_that_began(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source, started=1000, pid=4242)
            self._mark(settings, source.kb_id, count=1, started_at=1000, pid=os.getpid())   # previous round never got going
            self.assertEqual(self._found(settings, source.kb_id)["attempts"], 0)
            self._mark(settings, source.kb_id, count=1, started_at=900, pid=4242)            # this run is the one resumed
            found = self._found(settings, source.kb_id)
            self.assertEqual((found["attempts"], found["ours"]), (1, True))
            self._mark(settings, source.kb_id, count=2, started_at=900, pid=7)               # someone resumed it by hand
            self.assertEqual(self._found(settings, source.kb_id)["attempts"], 0)
            with db.connect(settings.state_db) as con:
                db.set_app_config(con, db.GRAPH_AUTO_RESUME_PREFIX + source.kb_id,
                                  {"graph_build_id": "other", "count": 2, "started_at": 900, "pid": 4242})
            self.assertEqual(self._found(settings, source.kb_id)["attempts"], 0)

    def test_a_run_resumed_by_the_check_may_fail_for_real_and_still_be_retried(self) -> None:
        """Dependencies not up yet after boot: the resumed run fails with a connection error, and the next round
        resumes again (the limit bounds it); a round that never gets going does not change that. A resumed run a
        person stopped, or one that hit OOM, is not resumed."""
        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source, status="failed", error="RuntimeError('connection refused')", stopped_by=None,
                      started=1000, pid=4242)
            self.assertIsNone(self._found(settings, source.kb_id))                 # not resumed by us: a real error
            self._mark(settings, source.kb_id, count=1, started_at=900, pid=4242)
            self.assertEqual(self._found(settings, source.kb_id)["attempts"], 1)
            self._mark(settings, source.kb_id, count=2, started_at=1000, pid=os.getpid(), ours=True)   # never got going
            self.assertEqual(self._found(settings, source.kb_id)["attempts"], 1)
            self._mark(settings, source.kb_id, count=2, started_at=1000, pid=os.getpid(), ours=False)
            self.assertIsNone(self._found(settings, source.kb_id))
            for status, error, stopped_by in (
                    ("failed", f"{db.GRAPH_RECLAIMED_DEAD} (pid=4242); marked failed by the reaper", None),   # OOM
                    ("failed", f"{db.GRAPH_RECLAIMED_STALE} (7200s); marked failed", None),
                    ("cancelled", self.SIGTERM, {"signals": [15], "shutdown": False}),           # a person stopped it
                    ("cancelled", "GraphBuildCalledOff('Graph build is paused; this version is not published')", None)):
                with db.connect(settings.state_db) as con:
                    con.execute("UPDATE graph_builds SET status = ?, error = ?, manifest_json = ?",
                                (status, error, json.dumps({"intent": self.PUBLISH, **({"stopped_by": stopped_by}
                                                                                        if stopped_by else {})})))
                self._mark(settings, source.kb_id, count=1, started_at=900, pid=4242)
                self.assertIsNone(self._found(settings, source.kb_id), error)

    def test_reclaiming_tells_a_shutdown_from_a_kill_in_this_boot(self) -> None:
        from unittest import mock

        from kb_pipeline.graph.lock import GraphBuildLock

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source, status="running", error=None, stopped_by=None, started=1000, build_id="dead")
            self._put(settings, source, status="running", error=None, stopped_by=None, started=1000, build_id="alive",
                      version="v-alive", pid=os.getpid())
            for booted, prefix in ((2000, db.GRAPH_RECLAIMED_REBOOT), (500, db.GRAPH_RECLAIMED_DEAD),
                                   (None, db.GRAPH_RECLAIMED_DEAD)):
                with self.subTest(booted=booted), db.connect(settings.state_db) as con:
                    con.execute("UPDATE graph_builds SET status = 'running', error = NULL")
                    with mock.patch.object(db, "boot_time", return_value=booted):
                        self.assertEqual(db.reconcile_stale_graph_builds(con), ["dead"])   # liveness first
                    error = con.execute("SELECT error FROM graph_builds WHERE graph_build_id = 'dead'").fetchone()[0]
                    self.assertTrue(str(error).startswith(prefix), error)
            # In production the lock file is always there, so the lock branch is the one taken: this process holds
            # the lock and 'alive' records this process
            lock = GraphBuildLock(settings)
            lock.acquire()
            try:
                for booted, prefix in ((2000, db.GRAPH_RECLAIMED_REBOOT), (500, db.GRAPH_RECLAIMED_DEAD)):
                    with self.subTest(lock=True, booted=booted), db.connect(settings.state_db) as con:
                        con.execute("UPDATE graph_builds SET status = 'running', error = NULL")
                        with mock.patch.object(db, "boot_time", return_value=booted):
                            self.assertEqual(db.reconcile_stale_graph_builds(con), ["dead"])
                        error = con.execute("SELECT error FROM graph_builds WHERE graph_build_id = 'dead'").fetchone()[0]
                        self.assertTrue(str(error).startswith(prefix), error)
            finally:
                lock.release()

    def test_boot_time_is_read_from_proc_stat(self) -> None:
        from unittest import mock

        for text, expected in (("cpu 1 2\nbtime 1700000000\nprocesses 9\n", 1700000000), ("cpu 1 2\n", None),
                               ("btime abc\n", None)):
            with self.subTest(text=text), mock.patch("kb_pipeline.db.open", mock.mock_open(read_data=text), create=True):
                self.assertEqual(db.boot_time(), expected)
        with mock.patch("kb_pipeline.db.open", side_effect=OSError("no proc"), create=True):
            self.assertIsNone(db.boot_time())
        if sys.platform.startswith("linux"):
            booted = db.boot_time()
            self.assertIsInstance(booted, int)
            self.assertTrue(0 < booted <= time.time())
        else:
            self.assertIsNone(db.boot_time())        # no /proc: everything reclaimed counts as dying in this boot

    def test_check_rebuild_reclaims_a_build_killed_by_a_shutdown_and_resumes_it_up_to_the_limit(self) -> None:
        from unittest import mock

        from kb_pipeline import cli
        from kb_pipeline.graph.build import GraphBuildInterrupted

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            started = int(time.time()) - 600
            self._put(settings, source, status="running", error=None, stopped_by=None, started=started)  # SIGKILL at shutdown
            calls: list = []
            appended: list = []

            def build(s, **kw):                     # same version resumed, then caught by a shutdown again
                row = self._row(settings, source.kb_id)
                calls.append({**kw, "status": row["status"], "error": row["error"]})
                with db.connect(settings.state_db) as con:
                    con.execute("UPDATE graph_builds SET status = 'cancelled', started_at = started_at + ?, worker_pid = ?, "
                                "error = ?, manifest_json = ?", (len(calls), os.getpid(), self.SIGTERM,
                                                                 json.dumps({"intent": self.PUBLISH, "stopped_by": self.SHUTDOWN})))
                raise GraphBuildInterrupted("Graph build interrupted by signal 15")

            def append(s, **kw):
                appended.append(kw)
                return {"due": False, "reason": "source_unchanged"}

            with mock.patch.object(db, "boot_time", return_value=started + 1):
                for _ in range(cli.GRAPH_AUTO_RESUME_LIMIT):
                    code, _results = self._check(settings, source, build=build, append=append)
                    self.assertEqual(code, 1)           # the resumed run was stopped: the round records an error and ends
                code, results = self._check(settings, source, build=build, append=append)
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), cli.GRAPH_AUTO_RESUME_LIMIT)
            first = calls[0]
            self.assertEqual((first["graph_version"], first["allow_existing_graph_version"]), (self.VERSION, True))
            self.assertNotIn("incremental", first)
            self.assertTrue(first.get("activate_aliases", True))           # it resumes a publishing full build
            self.assertFalse(first.get("dry_run", False))
            self.assertIsNone(first.get("doc_ids"))
            self.assertEqual(first["status"], "failed")                    # reclaimed at the start of the round first
            self.assertTrue(str(first["error"]).startswith(db.GRAPH_RECLAIMED_REBOOT))
            self.assertEqual(results[0]["resume_declined"]["reason"], "attempts_exhausted")
            self.assertEqual(len(appended), 1)                              # only then the append is looked at as before
            code, results = self._check(settings, source, execute=False)    # the read-only check agrees
            self.assertEqual(results[0]["resume_declined"]["reason"], "attempts_exhausted")
            self.assertNotIn("would_resume", results[0])

    def test_a_build_killed_in_this_boot_is_not_resumed(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            started = int(time.time()) - 600
            self._put(settings, source, status="running", error=None, stopped_by=None, started=started)  # kill -9, OOM
            appended: list = []
            with mock.patch.object(db, "boot_time", return_value=started - 3600):
                code, results = self._check(settings, source, append=lambda s, **kw: appended.append(kw) or {"due": False})
            self.assertEqual(code, 0)
            self.assertTrue(str(self._row(settings, source.kb_id)["error"]).startswith(db.GRAPH_RECLAIMED_DEAD))
            self.assertEqual(len(appended), 1)
            self.assertNotEqual(results[0].get("reason"), "resume_interrupted")

    def test_a_resume_that_never_began_costs_nothing_and_success_clears_the_count(self) -> None:
        calls: list = []

        def neo4j_down(s, **kw):                    # fails before writing the record: the record is untouched
            calls.append(kw)
            raise RuntimeError("Neo4j unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source)
            for _ in range(3):
                code, _results = self._check(settings, source, build=neo4j_down)
                self.assertEqual(code, 1)
            self.assertEqual(len(calls), 3)                                  # no attempt wasted
            with db.connect(settings.state_db) as con:
                self.assertEqual(db.get_app_config(con, db.GRAPH_AUTO_RESUME_PREFIX + source.kb_id)["count"], 1)
            code, results = self._check(settings, source, build=lambda s, **kw: {"ok": True})
            self.assertEqual((code, results[0]["reason"], results[0]["build"]), (0, "resume_interrupted", {"ok": True}))
            with db.connect(settings.state_db) as con:
                self.assertIsNone(db.get_app_config(con, db.GRAPH_AUTO_RESUME_PREFIX + source.kb_id))
                self.assertEqual(db.latest_graph_check(con, source.kb_id)["resumed_graph_version"], self.VERSION)

    def test_a_resumed_run_that_failed_for_real_keeps_its_claim_through_a_round_that_never_began(self) -> None:
        """Dependencies not up after boot: the resumed run fails with a connection error, the next round fails
        before writing the record (Neo4j not ready yet), and the round after still resumes it as "resumed by us" --
        the mark carries this round's judgement along; the limit still applies."""
        calls: list[str] = []

        def begin_and_fail(s, **kw):                # rewrites the record the way the real begin does, then fails
            calls.append("begin")
            with db.connect(settings.state_db) as con:
                con.execute("UPDATE graph_builds SET started_at = started_at + ?, worker_pid = ?, status = 'failed', "
                            "error = ?, manifest_json = ?", (10 * len(calls), os.getpid(), "RuntimeError('connection refused')",
                                                             json.dumps({"intent": self.PUBLISH})))
            raise RuntimeError("connection refused")

        def never_began(s, **kw):
            calls.append("neo4j")
            raise RuntimeError("Neo4j unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source)
            for stub in (begin_and_fail, never_began, begin_and_fail):
                code, _results = self._check(settings, source, build=stub)
                self.assertEqual(code, 1)
            code, results = self._check(settings, source)
            self.assertEqual(calls, ["begin", "neo4j", "begin"])
            self.assertEqual((code, results[0]["resume_declined"]["reason"]), (0, "attempts_exhausted"))

    def test_check_rebuild_leaves_paused_disabled_and_reconfigured_builds_alone(self) -> None:
        for case in ("paused", "disabled", "config_changed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                _build_mod, settings, source = self._kb(tmp)
                self._put(settings, source, fingerprint="old-config" if case == "config_changed" else None)
                if case == "paused":
                    self._set(settings, source.kb_id, {"graph_paused": True})
                elif case == "disabled":
                    self._set(settings, source.kb_id, {"graph_enabled": False})
                code, results = self._check(settings, source)
                self.assertEqual(code, 0)
                self.assertNotEqual(results[0].get("reason"), "resume_interrupted")
                if case == "config_changed":
                    self.assertEqual(results[0]["resume_declined"]["reason"], "config_changed")

    def test_yielding_does_not_spend_an_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source)
            code, results = self._check(settings, source, blocked={"reason": "kb parsing", "retry": True},
                                        append=lambda s, **kw: self.fail("a yielding round must not look at the append"))
            self.assertEqual(code, 75)
            self.assertEqual((results[0]["reason"], results[0]["resumed_graph_version"]), ("resume_interrupted", self.VERSION))
            with db.connect(settings.state_db) as con:
                self.assertIsNone(db.get_app_config(con, db.GRAPH_AUTO_RESUME_PREFIX + source.kb_id))
                self.assertEqual(db.latest_graph_check(con, source.kb_id)["skipped_reason"], "kb parsing")

    def test_read_only_and_dry_runs_change_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source = self._kb(tmp)
            self._put(settings, source)
            code, results = self._check(settings, source, execute=False)
            self.assertEqual(code, 0)
            self.assertEqual(results[0]["would_resume"], {"graph_version": self.VERSION, "attempts": 0})
            code, results = self._check(settings, source, dry_run=True)       # dry run: no resume (the stub would error)
            self.assertEqual(code, 0)
            self.assertNotIn("resumed_graph_version", results[0])
            with db.connect(settings.state_db) as con:
                self.assertIsNone(db.get_app_config(con, db.GRAPH_AUTO_RESUME_PREFIX + source.kb_id))
        for execute, dry_run in ((False, False), (True, True)):
            with self.subTest(execute=execute, dry_run=dry_run), tempfile.TemporaryDirectory() as tmp:
                _build_mod, settings, source = self._kb(tmp)
                self._put(settings, source, status="running", error=None, stopped_by=None)
                self._check(settings, source, execute=execute, dry_run=dry_run)
                self.assertEqual(self._row(settings, source.kb_id)["status"], "running")   # neither reclaims

    def test_a_build_records_its_intent_and_whether_a_shutdown_stopped_it(self) -> None:
        import signal
        from unittest import mock

        from kb_pipeline.graph import schema_flow

        q = SimpleNamespace(get_collections=lambda: SimpleNamespace(collections=[]))
        for shutdown in (True, False):
            with self.subTest(shutdown=shutdown), tempfile.TemporaryDirectory() as tmp:
                build_mod, settings, source = self._kb(tmp)
                seen: dict = {}

                def stopped(settings_, source_, **kw):     # SIGTERM while revising labels (a shutdown, or a kill)
                    seen["manifest"] = json.loads(self._row(settings, source.kb_id)["manifest_json"])
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(5)                          # the signal handler raises here

                probe = {"system_state": {"system": "stopping" if shutdown else "running"}, "shutdown": shutdown}
                with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                        mock.patch.object(build_mod, "_shutdown_probe", return_value=probe), \
                        mock.patch.object(schema_flow, "ensure_schema_before_build", stopped):
                    with self.assertRaises(build_mod.GraphBuildInterrupted):
                        build_mod.build_graph(settings, source_key=source.kb_id, source=source)
                self.assertEqual(seen["manifest"]["intent"], self.PUBLISH)    # written at start: survives a SIGKILL
                row = self._row(settings, source.kb_id)
                manifest = json.loads(row["manifest_json"])
                self.assertEqual((row["status"], manifest["intent"]), ("cancelled", self.PUBLISH))
                self.assertEqual(manifest["stopped_by"], {"signals": [signal.SIGTERM], **probe})
                self.assertEqual(self._found(settings, source.kb_id) is not None, shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source = self._kb(tmp)
            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                    mock.patch.object(build_mod, "_shutdown_probe", side_effect=AssertionError("no signal, no probe")), \
                    mock.patch.object(schema_flow, "ensure_schema_before_build",
                                      side_effect=build_mod.GraphBuildInterrupted("Graph build interrupted by signal 15")):
                with self.assertRaises(build_mod.GraphBuildInterrupted):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source)
            self.assertNotIn("stopped_by", json.loads(self._row(settings, source.kb_id)["manifest_json"]))
            with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q):
                with self.assertRaises(Exception):
                    build_mod.build_graph(settings, source_key=source.kb_id, source=source, doc_ids=["d1"],
                                          activate_aliases=False, run_gc=False)
            row = self._row(settings, source.kb_id)                        # sample build: no publish, not the corpus
            self.assertEqual(json.loads(row["manifest_json"])["intent"], {"publish": False, "full_corpus": False})

    def test_a_signal_swallowed_on_the_way_is_still_recorded(self) -> None:
        """A signal mostly lands in an HTTP call, where the client's retries swallow it and a checkpoint re-raises it
        (without the signal number), or a client library wraps it into another exception: which signal arrived and
        whether the machine was shutting down are recorded all the same, and the run ends as interrupted."""
        import signal
        from unittest import mock

        from kb_pipeline.graph import schema_flow
        from kb_pipeline.graph.llm import LLMInterrupted

        q = SimpleNamespace(get_collections=lambda: SimpleNamespace(collections=[]))
        cases = [
            (signal.SIGTERM, True, None, "Graph build interrupted by a stop signal", True),
            (signal.SIGINT, False, None, "Graph build interrupted by a stop signal", False),
            (signal.SIGTERM, True, LLMInterrupted("stop requested"), "LLMInterrupted", True),
            (signal.SIGTERM, False, RuntimeError("ResponseHandlingException(GraphBuildInterrupted())"), "RuntimeError", False),
        ]
        for sig, shutdown, after, error_part, resumable in cases:
            with self.subTest(sig=sig, after=after), tempfile.TemporaryDirectory() as tmp:
                build_mod, settings, source = self._kb(tmp)

                def swallowed(settings_, source_, **kw):
                    self.assertIsNot(signal.getsignal(sig), signal.SIG_DFL)   # a handler is installed: pytest survives
                    try:
                        os.kill(os.getpid(), sig)
                        time.sleep(5)
                    except Exception:
                        pass                                  # swallowed the way a client's retry would
                    if after is not None:
                        raise after
                    return source_, None

                probe = {"system_state": {"system": "stopping" if shutdown else "running"}, "shutdown": shutdown}
                with mock.patch("kb_pipeline.storage.standard.vector_client", return_value=q), \
                        mock.patch.object(build_mod, "_shutdown_probe", return_value=probe), \
                        mock.patch.object(schema_flow, "ensure_schema_before_build", swallowed):
                    with self.assertRaises(Exception):
                        build_mod.build_graph(settings, source_key=source.kb_id, source=source)
                row = self._row(settings, source.kb_id)
                manifest = json.loads(row["manifest_json"])
                self.assertEqual(row["status"], "cancelled")
                self.assertIn(error_part, str(row["error"]))
                self.assertEqual(manifest["stopped_by"], {"signals": [int(sig)], **probe})
                self.assertEqual(self._found(settings, source.kb_id) is not None, resumable)
                self._mark(settings, source.kb_id, count=1, started_at=0, pid=int(row["worker_pid"]))   # even if resumed by us
                self.assertEqual(self._found(settings, source.kb_id) is not None, resumable)

    def test_the_shutdown_probe_trusts_only_pid1(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import build as build_mod

        def run(states):
            def fake(cmd, **kw):                     # is-system-running exits 0 only when running and prints the state
                state = states["user" if "--user" in cmd else "system"]
                if isinstance(state, BaseException):
                    raise state
                code = 0 if state == "running" else 1
                if kw.get("check") and code:
                    raise subprocess.CalledProcessError(code, cmd, output=state)
                return SimpleNamespace(stdout=state + "\n" if state else "", returncode=code)
            return fake

        for states, shutdown in (({"user": "running", "system": "stopping"}, True),
                                 ({"user": "stopping", "system": "stopping"}, True),
                                 ({"user": "stopping", "system": "running"}, False),     # only the user manager went down
                                 ({"user": "stopping", "system": "starting"}, False),
                                 ({"user": "running", "system": "starting"}, False),
                                 ({"user": "running", "system": "degraded"}, False)):
            with self.subTest(states=states), mock.patch.object(build_mod.subprocess, "run", run(states)):
                probe = build_mod._shutdown_probe()
                self.assertEqual((probe["shutdown"], probe["system_state"]), (shutdown, states))
        with mock.patch.object(build_mod.subprocess, "run", run({"user": "running", "system": ""})):
            self.assertEqual(build_mod._shutdown_probe()["system_state"]["system"], "exit 1")
        with mock.patch.object(build_mod.subprocess, "run",
                               run({"user": FileNotFoundError("systemctl"), "system": subprocess.TimeoutExpired("x", 3)})):
            # no systemd (another Linux setup, macOS) or no answer: not a shutdown, so nothing is resumed on its own
            self.assertEqual(build_mod._shutdown_probe(),
                             {"system_state": {"user": "FileNotFoundError", "system": "TimeoutExpired"}, "shutdown": False})


class GraphRetireTests(unittest.TestCase):
    """Once a KB has been emptied (the directory remains, every file deleted) there is no corpus, so no append or
    rebuild ever happens, and the current graph would keep its aliases and keep turning up in searches. The graph
    maintenance check retires the graph of such a KB; even before that, the search catalogue stops treating it as
    a KB with a graph."""

    VERSION = "001-20260901-000000-abcdef"
    TYPES = ("entity", "relation", "spec", "page")

    def _kb(self, tmp: str):
        from kb_pipeline import discovery
        from kb_pipeline.graph import build as build_mod
        from kb_pipeline.vector.qdrant import graph_collection_name

        root = Path(tmp)
        mirror = root / "mirror"
        (mirror / "库").mkdir(parents=True)
        state = root / "state" / "s.db"
        db.init_db(state)
        with db.connect(state) as con:
            src, _ = discovery.enroll(con, mirror, "库")
            discovery.set_config(con, src.kb_id, {"graph_enabled": True})
            con.execute(
                "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                "started_at, finished_at, build_kind, cache_fingerprint) VALUES('b1', ?, ?, ?, ?, 'done', 100, 110, 'full', 'fp')",
                (src.kb_id, src.kb_id, src.collection, self.VERSION))
        settings = SimpleNamespace(state_db=state, runtime_dir=root, graph_work_dir=root / "graph", mirror_root=mirror,
                                   qdrant_url="http://q", qdrant_api_key="", graph_neo4j_import_after_build=False,
                                   graph_gc_keep_versions=2, graph_gc_retention_days=14, neo4j_graph_retention_days=14,
                                   graph_gc_grace_seconds=0)
        source = discovery.enrolled_sources(state, mirror)[src.kb_id]
        work = build_mod.graph_paths(settings, source, self.VERSION).work_dir
        work.mkdir(parents=True)
        (work / "units.jsonl").write_text("", encoding="utf-8")
        names = {t: graph_collection_name(source.collection, t, self.VERSION) for t in self.TYPES}
        q = self._qdrant(source, names)
        return build_mod, settings, source, q, work

    @staticmethod
    def _qdrant(source, names):
        short = source.collection[3:]

        class FakeQ:
            aliases = {f"graph_{short}_{t}": name for t, name in names.items()}
            collections = set(names.values())

            def get_aliases(self):
                return SimpleNamespace(aliases=[SimpleNamespace(alias_name=a, collection_name=c) for a, c in self.aliases.items()])

            def update_collection_aliases(self, operations):
                for op in operations:
                    self.aliases.pop(op.delete_alias.alias_name, None)

            def get_collections(self):
                return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in sorted(self.collections)])

            def collection_exists(self, name):
                return name in self.collections

            def delete_collection(self, collection_name):
                self.collections.discard(collection_name)

        return FakeQ()

    @staticmethod
    def _active_chunk(settings, source) -> None:
        with db.connect(settings.state_db) as con:
            con.execute(
                "INSERT INTO files(file_id, kb_id, collection, source_root, source_type, file_key, source_path, rel_path, "
                "filename, dir, physical_path, mime_type, size, mtime, content_version, metadata_fingerprint, first_seen_at, "
                "last_seen_at, status) VALUES('f1', ?, ?, '库', 'local_mirror', 1, '库/a.md', 'a.md', 'a.md', '', '/x/a.md', "
                "'text/markdown', 1, 1, 'v1', 'fp', 1, 1, 'indexed')", (source.kb_id, source.collection))
            con.execute("INSERT INTO chunks(chunk_uid, file_id, content_version, chunk_index, point_id, collection, status, "
                        "created_at) VALUES('c1', 'f1', 'v1', 0, 'p1', ?, 'active', 1)", (source.collection,))

    def test_an_emptied_kb_retires_its_graph(self) -> None:
        from kb_pipeline import discovery

        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source, q, work = self._kb(tmp)
            self.assertEqual(build_mod.graph_retirable(settings, source), [self.VERSION])
            out = build_mod.retire_graph(settings, source_key=source.kb_id, source=source, q=q)
            self.assertEqual(out["retired_versions"], [self.VERSION])
            self.assertEqual(len(out["aliases_dropped"]), 4)
            self.assertEqual((q.aliases, q.collections), ({}, set()))                  # aliases dropped, collections deleted by the cleanup rules
            self.assertFalse(work.exists())                                            # the workspace holds text of deleted documents
            with db.connect(settings.state_db) as con:
                row = con.execute("SELECT status, error FROM graph_builds WHERE graph_build_id = 'b1'").fetchone()
                self.assertEqual(row["status"], "rolled_back")
                self.assertIn("retired", row["error"])
                self.assertIsNone(db.latest_successful_graph_build(con, source.kb_id))   # when files come back it is handled as a first build
                self.assertTrue(discovery.get_config(con, source.kb_id)["graph_enabled"])   # the switch is left alone
            self.assertEqual(build_mod.graph_retirable(settings, source), [])
            self.assertIsNone(build_mod.retire_graph(settings, source_key=source.kb_id, source=source, q=q))

    def test_a_kb_that_is_only_momentarily_without_chunks_keeps_its_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source, q, work = self._kb(tmp)
            # KB turned off and on again, deleted files put back: the chunk count is 0 until the restore jobs finish,
            # but the files are in the directory
            (settings.mirror_root / "库" / "a.md").write_text("# a", encoding="utf-8")
            self.assertEqual(build_mod.graph_retirable(settings, source), [])
            self.assertIsNone(build_mod.retire_graph(settings, source_key=source.kb_id, source=source, q=q))
            self.assertEqual(len(q.aliases), 4)
            self.assertTrue(work.exists())
            (settings.mirror_root / "库" / "a.md").unlink()
            (settings.mirror_root / "库" / ".DS_Store").write_text("x", encoding="utf-8")   # files that are not ingested do not count
            self.assertEqual(build_mod.graph_retirable(settings, source), [self.VERSION])
            self._active_chunk(settings, source)
            self.assertEqual(build_mod.graph_retirable(settings, source), [])              # active chunks exist: appends / rebuilds take care of it
        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source, q, _work = self._kb(tmp)
            (settings.mirror_root / "库").rmdir()                                          # the whole directory is gone (mirror not mounted): the graph is left alone
            self.assertEqual(build_mod.graph_retirable(settings, source), [])

    def test_neo4j_is_deactivated_before_the_versions_are_collected(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import neo4j_import as n4

        with tempfile.TemporaryDirectory() as tmp:
            build_mod, settings, source, q, _work = self._kb(tmp)
            settings.graph_neo4j_import_after_build = True
            order: list[str] = []
            state = {"active": self.VERSION}

            class FakeSession:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def run(self, query, **params):
                    if "REMOVE kb.active_graph_version" in query:
                        order.append("deactivate")
                        state["active"] = None
                    return SimpleNamespace(consume=lambda: None,
                                           single=lambda: {"version": state["active"]})

            driver = SimpleNamespace(session=lambda: FakeSession(), close=lambda: None)

            def collect(settings_, *, sources, discard_versions, **kw):
                order.append(f"gc:active={state['active']}")
                return {"discard_versions": sorted(discard_versions)}

            with mock.patch.object(n4, "neo4j_driver", lambda s: driver), \
                    mock.patch.object(n4, "delete_old_neo4j_graph_versions", collect):
                out = build_mod.retire_graph(settings, source_key=source.kb_id, source=source, q=q)
            self.assertEqual(order, ["deactivate", "gc:active=None"])                    # a version that is still active would be skipped by the cleanup
            self.assertEqual(out["neo4j_deactivation"]["previous_graph_version"], self.VERSION)
            self.assertEqual(out["neo4j_graph_gc"]["discard_versions"], [self.VERSION])

    def test_check_rebuild_retires_and_yields_like_any_other_graph_action(self) -> None:
        import argparse
        from unittest import mock

        from kb_pipeline import cli

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source, _q, _work = self._kb(tmp)
            stub = SimpleNamespace(state_db=settings.state_db, mirror_root=settings.mirror_root,
                                   runtime_dir=settings.runtime_dir, sources={source.kb_id: source})
            args = argparse.Namespace(graph_command="check-rebuild", execute=True, dry_run=False, force_full=False,
                                      env_file=None, source=None, collection=None, all=False)
            retired: list[str] = []

            def run(*, blocked=None):
                with mock.patch.object(cli, "load_settings", return_value=stub), \
                        mock.patch.object(cli, "_rebuild_blocked", return_value=blocked) as gate, \
                        mock.patch.object(cli, "build_graph", side_effect=AssertionError("an empty KB is not built")), \
                        mock.patch.object(cli, "retire_graph",
                                          side_effect=lambda s, **kw: retired.append(kw["source"].kb_id) or {"steps": []}):
                    return cli.cmd_graph(args), gate.call_count

            self.assertEqual(run(blocked={"reason": "another graph build is running", "retry": True}), (75, 1))
            self.assertEqual(retired, [])                                   # a build is running: yield, come back next round
            self.assertEqual(run(), (0, 1))
            self.assertEqual(retired, [source.kb_id])
            with db.connect(settings.state_db) as con:
                con.execute("DELETE FROM graph_builds")
            retired.clear()
            self.assertEqual(run(blocked={"reason": "another graph build is running", "retry": True}), (0, 0))
            self.assertEqual(retired, [])                                   # an empty KB that never had a graph: no retirement, no yield recorded

    def test_the_search_catalog_stops_offering_the_graph_of_an_empty_kb(self) -> None:
        from kb_search import catalog

        with tempfile.TemporaryDirectory() as tmp:
            _build_mod, settings, source, q, _work = self._kb(tmp)
            q.count = lambda collection_name, count_filter, exact: SimpleNamespace(count=0)
            stub = SimpleNamespace(state_db=settings.state_db, sources={source.kb_id: source})
            entry = catalog.build_catalog(stub, q)[0]
            self.assertEqual((entry["docs"], entry["has_graph"]), (0, False))   # the aliases remain, but the KB has no active document any more
            self._active_chunk(settings, source)
            entry = catalog.build_catalog(stub, q)[0]
            self.assertEqual((entry["docs"], entry["has_graph"], entry["graph_version"]), (1, True, self.VERSION))


class BuildArtefactAndRecordTests(unittest.TestCase):
    """Small defects of build artifacts and records: graph.json overwritten in place, dead records judged alive by
    pid, queries on GraphVersion properties that are never written, entity vector payloads without their scope."""

    def test_graph_file_is_replaced_whole_or_not_at_all(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import build as build_mod

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.json"
            build_mod.write_graph_file(path, {"entities": ["合并阶段的产物"], "stats": {}})
            merged = path.read_text(encoding="utf-8")
            self.assertEqual(json.loads(merged)["entities"], ["合并阶段的产物"])
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["graph.json"])
            # the process is killed halfway through the facts phase's rewrite: the merge phase's output stays intact
            # and a resume can still read it
            for crash in ("fsync", "replace"):
                with mock.patch.object(build_mod.os, crash, side_effect=KeyboardInterrupt("killed")):
                    with self.assertRaises(KeyboardInterrupt):
                        build_mod.write_graph_file(path, {"entities": ["x"] * 1000, "specs": ["y"] * 1000})
                self.assertEqual(path.read_text(encoding="utf-8"), merged, crash)
            build_mod.write_graph_file(path, {"entities": ["x"], "specs": ["y"]})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["specs"], ["y"])
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["graph.json"])      # the temporary file left last time is replaced

    def test_a_dead_record_whose_pid_was_reused_is_still_reconciled(self) -> None:
        from kb_pipeline.graph.lock import GraphBuildLock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "state" / "s.db"
            db.init_db(state)
            cfg = SimpleNamespace(runtime_dir=root)

            def put(con, build_id: str, pid: int) -> None:
                con.execute(
                    "INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                    "started_at, worker_host, worker_pid, heartbeat_at) VALUES(?, 'k', 'k', 'kb_k', ?, 'running', ?, ?, ?, ?)",
                    (build_id, build_id, int(time.time()), socket.gethostname(), pid, int(time.time())))

            def statuses(con) -> dict:
                return dict(con.execute("SELECT graph_build_id, status FROM graph_builds").fetchall())

            lock = GraphBuildLock(cfg)
            lock.acquire()
            lock.release()                                  # a graph was built: the lock file exists, nobody holds it now
            with db.connect(state) as con:
                # the record's pid is alive (the test process itself here, as if another process had reused it), but no
                # process holds the build lock
                put(con, "reused-pid", os.getpid())
                self.assertEqual(db.reconcile_stale_graph_builds(con), ["reused-pid"])
                self.assertEqual(statuses(con)["reused-pid"], "failed")
                lock.acquire()                              # a build is running and this process holds the lock
                try:
                    put(con, "building", os.getpid())
                    put(con, "other-pid", os.getppid())      # the pid is alive but does not hold the lock
                    self.assertEqual(db.reconcile_stale_graph_builds(con), ["other-pid"])
                    self.assertEqual(statuses(con)["building"], "running")
                    (root / "state" / "graph_build.lock.d" / "pid").unlink()
                    put(con, "just-started", os.getppid())   # lock just taken, pid not yet written: when in doubt it counts as alive
                    self.assertEqual(db.reconcile_stale_graph_builds(con), [])
                finally:
                    lock.release()
            # the state database is not in the default place (no lock file next to it): the caller passes the lock directory
            elsewhere = root / "other" / "s.db"
            db.init_db(elsewhere)
            with db.connect(elsewhere) as con:
                put(con, "alive-pid", os.getpid())
                self.assertEqual(db.reconcile_stale_graph_builds(con), [])                       # falls back to the pid
                self.assertEqual(db.reconcile_stale_graph_builds(con, lock_path=lock.path), ["alive-pid"])

    def test_graph_version_queries_only_touch_properties_that_are_written(self) -> None:
        from kb_pipeline.graph import neo4j_import as n4

        queries: list[tuple[str, dict]] = []

        class FakeSession:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def run(self, query, **params):
                queries.append((query, params))
                return SimpleNamespace(consume=lambda: None, data=lambda: [], single=lambda: None)

        driver = SimpleNamespace(session=lambda: FakeSession())
        source = KBSource(kb_id="kb_003", collection="kb_003", source_root="r", source_type="local_mirror",
                          max_tokens=400, overlap_tokens=80)
        # the record passed in at the end of a build and the full row read back by a manual import write the same set
        # of properties to the node
        for build in ({"graph_build_id": "b", "input_rows": 3}, {"graph_build_id": "b", "input_rows": 3, "started_at": 1, "finished_at": 2}):
            n4.upsert_kb_and_graph_version(driver, source_key="kb_003", source=source, graph_version="v1",
                                           graph_version_uid="uid", output_dir=Path("/w"), build=build, activate=False)
        written = [set(params["props"]) for _query, params in queries]
        self.assertEqual(written[0], written[1])
        self.assertIn("imported_at", written[0])
        queries.clear()
        n4.neo4j_graph_versions(driver, "kb_003")
        returned = set(re.findall(r"gv\.(\w+)", queries[0][0]))
        self.assertEqual(returned - {"graph_version"}, {"imported_at"})
        self.assertLessEqual(returned, written[0])                       # every property queried has been written: no more UnknownPropertyKeyWarning

    def test_entity_scope_reaches_the_vector_payload_and_the_recall_rows(self) -> None:
        from unittest import mock

        from kb_pipeline.graph import recall
        from kb_pipeline.graph.vectors import embed_sha, entity_embed_text, entity_payload

        scoped = {"key": "kb_1:7::密封检测", "title": "密封检测", "type": "检查", "description": "d", "scope": "kb_1:7"}
        plain = {"key": "白细胞", "title": "白细胞", "type": "指标", "description": "d", "scope": ""}
        payload = entity_payload(scoped, kb_id="kb_1", source_collection="kb_1", graph_version="v1", point_ids=[])
        self.assertEqual(payload["scope"], "kb_1:7")
        self.assertNotIn("scope", entity_payload(plain, kb_id="kb_1", source_collection="kb_1", graph_version="v1", point_ids=[]))
        # the scope is not part of the embedding text: with the new field the previous version's vectors are still reused
        self.assertEqual(embed_sha(entity_embed_text(scoped)), embed_sha(entity_embed_text({**scoped, "scope": ""})))

        seed = SimpleNamespace(id="p-e1", score=0.9, payload={**payload, "gr_id": "e1", "graph_version": "v1"})
        relation = SimpleNamespace(id="p-r1", score=0.8, payload={"gr_id": "r1", "source": "密封检测", "target": "溶质", "type": "has",
                                                                   "source_id": "e1", "target_id": "e3", "graph_version": "v1"})

        class FakeQ:
            def query_points(self, collection_name, query, limit, with_payload, query_filter=None, **kw):
                points = {"graph_1_entity": [seed], "graph_1_relation": [relation]}.get(collection_name, [])
                return SimpleNamespace(points=points)

            def scroll(self, **kw): return [], None
            def retrieve(self, **kw): return []

        class FakeSession:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def run(self, query, **params):
                rows: list = []
                if "[r:RELATED_TO]" in query:
                    rows = [{"eid": "e1", "neighbours": [{"rid": "r2", "type": "has", "weight": 2.0, "description": "", "nid": "e2",
                                                         "title": "密封检测", "ntype": "检查", "scope": "kb_1:9", "pagerank": 0.1, "degree": 1}]}]
                elif "RETURN eid, e.title" in query:
                    rows = [{"eid": eid, "title": "溶质", "type": "指标", "scope": "kb_1:7"} for eid in params["ids"]]
                return SimpleNamespace(data=lambda: rows, single=lambda: {"m": 1.0, "n": 0})

        driver = SimpleNamespace(session=lambda: FakeSession(), close=lambda: None)
        settings = SimpleNamespace(qdrant_url="http://q", qdrant_api_key="")
        source = SimpleNamespace(kb_id="kb_1", collection="kb_1")
        with mock.patch.object(recall, "qdrant_client", return_value=FakeQ()), \
                mock.patch.object(recall, "neo4j_driver", return_value=driver), \
                mock.patch.object(recall, "active_neo4j_graph_version", return_value="v1"):
            out = recall.graph_query(settings, source, "密封检测", vector=[0.1] * 4, hops=1)
        scopes = {e["id"]: e.get("scope") for e in out["entities"]}
        # seeds, expanded neighbours and entities filled in from relation endpoints all carry their scope: the two
        # same-named urinalysis entities can be told apart
        self.assertEqual(scopes, {"e1": "kb_1:7", "e2": "kb_1:9", "e3": "kb_1:7"})


class ExpansionRelevanceTests(unittest.TestCase):
    """Synthetic regression: Expansion Relevance Tests."""

    def _run(self, vectors: dict | None, query_vector: list[float]):
        from unittest import mock

        from kb_pipeline.graph import recall
        from kb_pipeline.graph.vectors import point_id_for

        seed = SimpleNamespace(id="p-e1", score=0.9, payload={"gr_id": "e1", "title": "DSE", "type": "role", "graph_version": "v1"})
        seen: dict = {}

        class FakeQ:
            def query_points(self, collection_name, query, limit, with_payload, query_filter=None, **kw):
                return SimpleNamespace(points=[seed] if collection_name == "graph_1_entity" else [])

            def scroll(self, **kw): return [], None

            def retrieve(self, collection_name, ids, **kw):
                if collection_name != "graph_1_relation" or vectors is None:
                    return []
                by_point = {point_id_for("v1", rid): (rid, vec) for rid, vec in vectors.items()}
                return [SimpleNamespace(id=pid, vector=by_point[pid][1]) for pid in ids if pid in by_point]

        class FakeSession:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def run(self, query, **params):
                rows: list = []
                if "[r:RELATED_TO]" in query:
                    seen["k"] = params.get("k")
                    rows = [{"eid": "e1", "neighbours": [
                        {"rid": "r-years", "type": "has_parameter", "weight": 5.0, "description": "岗位常见的工作年限", "nid": "e2",
                         "title": "3-5年经验", "ntype": "parameter", "pagerank": 0.1, "degree": 1},
                        {"rid": "r-skill", "type": "requires", "weight": 3.0, "description": "DSE 需要懂业务的能力", "nid": "e3",
                         "title": "业务理解能力", "ntype": "skill", "pagerank": 0.1, "degree": 1}]}]
                elif "RETURN eid, e.title" in query:
                    rows = [{"eid": eid, "title": "x", "type": "t"} for eid in params["ids"]]
                return SimpleNamespace(data=lambda: rows, single=lambda: {"m": 1.0, "n": 0})

        driver = SimpleNamespace(session=lambda: FakeSession(), close=lambda: None)
        settings = SimpleNamespace(qdrant_url="http://q", qdrant_api_key="")
        source = SimpleNamespace(kb_id="kb_1", collection="kb_1")
        with mock.patch.object(recall, "qdrant_client", return_value=FakeQ()), \
                mock.patch.object(recall, "neo4j_driver", return_value=driver), \
                mock.patch.object(recall, "active_neo4j_graph_version", return_value="v1"):
            out = recall.graph_query(settings, source, "DSE 需要具备哪些能力？", vector=query_vector, hops=1, per_node=1)
        return out, seen, recall

    def test_without_relation_vectors_the_word_overlap_picks_the_edge(self) -> None:
        out, seen, recall = self._run(None, [0.1] * 4)
        self.assertEqual(seen["k"], recall.EXPAND_FETCH_FACTOR)                     # 先多取几倍
        self.assertEqual({r["id"] for r in out["relations"]}, {"r-skill"})          # 留下的是对得上问题的那条
        self.assertIn("e3", {e["id"] for e in out["entities"]})

    def test_relation_vectors_pick_the_edge_closest_to_the_question(self) -> None:
        # 「能力」那条边的向量与问题同向,年限那条正交:就算年限那条强度高、词也对得上,留下的也是能力那条
        out, _, recall = self._run({"r-skill": [1.0, 0.0, 0.0, 0.0], "r-years": [0.0, 1.0, 0.0, 0.0]}, [1.0, 0.0, 0.0, 0.0])
        rels = {r["id"]: r for r in out["relations"]}
        self.assertEqual(set(rels), {"r-skill"})
        # 分数仍按强度算(种子分 / 3 × 强度 / 10),相关度不乘进去;问题点了 DSE 的名,种子分是它自己的相似度加名字匹配的加分
        self.assertAlmostEqual(rels["r-skill"]["score"], (0.9 + recall.LEXICAL_MATCH_BONUS) / 3 * 3.0 / 10.0, places=4)


class GraphVectorWriteTests(unittest.TestCase):
    """Writing graph vectors is the longest step of a build: the batch for reading the previous version and writing
    the new one is separate from the embedding batch, only the payload fields needed to decide on reuse are
    fetched, writes are not awaited batch by batch and the point count is checked once per collection; the pause
    between embedding calls follows the configuration."""

    @staticmethod
    def _entity(i: int) -> dict:
        return {"key": f"e{i}", "title": f"E{i}", "type": "t", "description": f"d{i}", "unit_ids": []}

    def _fake_q(self, *, base: dict | None = None, lose_last_batch: bool = False):
        calls = {"upsert": [], "retrieve": [], "points": {}}

        class FakeQ:
            def get_collections(self): return SimpleNamespace(collections=[])
            def create_collection(self, collection_name, vectors_config): pass
            def get_collection(self, collection_name):
                return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=4))))
            def create_payload_index(self, **kw): pass

            def upsert(self, collection_name, points, wait):
                calls["upsert"].append((len(points), wait))
                if lose_last_batch and wait:
                    return
                calls["points"].setdefault(collection_name, []).extend(points)

            def retrieve(self, collection_name, ids, with_payload, with_vectors):
                calls["retrieve"].append((len(ids), with_payload, with_vectors))
                return [base[i] for i in ids if i in (base or {})]

            def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
                return list(calls["points"].get(collection_name, [])), None

            def delete(self, collection_name, points_selector, wait): pass

            def count(self, collection_name, exact):
                return SimpleNamespace(count=len(calls["points"].get(collection_name, [])))

        return FakeQ(), calls

    def test_rows_are_written_in_large_batches_and_verified_once_at_the_end(self) -> None:
        from kb_pipeline.graph import vectors

        self.assertGreaterEqual(vectors.UPSERT_BATCH, 256)
        rows = [self._entity(i) for i in range(5)]
        pid = lambda i: vectors.point_id_for("v0", vectors.entity_id(f"e{i}"))
        base = {pid(i): SimpleNamespace(id=pid(i), vector=[float(i)] * 4,
                                        payload={"graph_type": "entity", "embed_sha": vectors.embed_sha(f"E{i}: d{i}"), "embed_model": "m"})
                for i in (0, 1, 2, 4)}                                  # e3 is new
        q, calls = self._fake_q(base=base)
        embedded: list[list[str]] = []

        def embed(texts):
            embedded.append(list(texts))
            return [[0.5] * 4 for _ in texts]

        out = vectors.write_graph_vectors(q, embed, kb_id="kb_x", source_collection="kb_x", graph_version="v1",
                                          bundle={"entities": rows}, units_by_id={}, vector_size=4, batch=2,
                                          reuse_from={"entity": "graph_x_entity__v0"}, base_version="v0", embed_model="m")
        self.assertEqual(calls["upsert"][:3], [(2, False), (2, False), (1, True)])      # only the last batch is awaited
        self.assertEqual([n for n, _fields, _vec in calls["retrieve"]], [2, 2, 1])
        fields = calls["retrieve"][0][1]
        self.assertIsInstance(fields, list)                                             # not the whole payload
        self.assertTrue({"embed_sha", "embed_model"} <= set(fields))
        self.assertNotIn("search_text", fields)
        self.assertEqual(embedded, [["E3: d3"]])                                        # only the row that cannot be reused is embedded
        entity = out["collections"]["entity"]
        self.assertEqual((entity["points"], entity["reused"], entity["embedded"]), (5, 4, 1))

    def test_a_batch_that_never_landed_fails_the_final_count(self) -> None:
        from kb_pipeline.graph import vectors

        q, _calls = self._fake_q(lose_last_batch=True)
        with self.assertRaisesRegex(RuntimeError, "point count mismatch: actual=2 expected=3"):
            vectors.write_graph_vectors(q, lambda texts: [[0.5] * 4 for _ in texts], kb_id="kb_x", source_collection="kb_x",
                                        graph_version="v1", bundle={"entities": [self._entity(i) for i in range(3)]},
                                        units_by_id={}, vector_size=4, batch=2)

    def test_the_build_embedder_follows_the_configured_pacing(self) -> None:
        from kb_pipeline.graph.build import graph_embedder

        settings = SimpleNamespace(embedding_base_url="http://e/v1", embedding_api_key="k", embedding_model_id="m",
                                   embedding_dim=4, embedding_batch=20, embedding_retry=3, embedding_sleep_seconds=0.0)
        client = graph_embedder(settings)
        self.assertEqual((client.sleep_seconds, client.retry, client.batch_size), (0.0, 3, 20))

    def test_the_build_embedder_honours_a_stop_after_each_request(self) -> None:
        from unittest import mock

        from kb_pipeline.embedding import client as embedding_client
        from kb_pipeline.graph.build import GraphBuildInterrupted, graph_embedder

        settings = SimpleNamespace(embedding_base_url="http://e/v1", embedding_api_key="k", embedding_model_id="m",
                                   embedding_dim=4, embedding_batch=2, embedding_retry=3, embedding_sleep_seconds=0.0)
        state = {"stop": False, "stop_at": None}
        requests: list[list[str]] = []

        class FakeClient:
            def __init__(self, **kw):
                self.batch_size = kw["batch_size"]

            def embed(self, texts):
                requests.append(list(texts))
                if len(requests) == state["stop_at"]:
                    state["stop"] = True                  # the stop signal lands in this request and the client's retries swallow it: the request returns normally
                return [[float(len(t))] * 4 for t in texts]

        def check_stop():
            if state["stop"]:
                raise GraphBuildInterrupted("stop")

        titles = [f"t{i}" for i in range(5)]
        with mock.patch.object(embedding_client, "EmbeddingClient", FakeClient):
            embedder = graph_embedder(settings, check_stop)
            self.assertEqual(embedder.embed(titles), [[2.0] * 4] * 5)
            self.assertEqual(requests, [["t0", "t1"], ["t2", "t3"], ["t4"]])
            requests.clear()
            state["stop_at"] = 1
            with self.assertRaises(GraphBuildInterrupted):
                embedder.embed(titles)                    # the resolution phase embeds all titles in one call: no waiting until it is done
            self.assertEqual(requests, [["t0", "t1"]])

    def test_a_stop_between_the_named_vectors_of_a_batch_is_honoured(self) -> None:
        from kb_pipeline.graph import vectors
        from kb_pipeline.graph.build import GraphBuildInterrupted

        q, calls = self._fake_q()
        fact = {"id": "f1", "subject": "IC", "property": "Supply voltage", "symbol": "VCC", "min": "3.0", "max": "3.6",
                "unit": "V", "conditions": {}}
        state = {"stop": False}
        embedded: list[list[str]] = []

        def embed(texts):
            embedded.append(list(texts))
            state["stop"] = True                          # the stop signal lands in the first named vector's embedding and the client's retries swallow it
            return [[0.5] * 4 for _ in texts]

        def check_stop():
            if state["stop"]:
                raise GraphBuildInterrupted("stop")

        with self.assertRaises(GraphBuildInterrupted):
            vectors.write_graph_vectors(q, embed, kb_id="kb_x", source_collection="kb_x", graph_version="v1",
                                        bundle={"specs": [fact]}, units_by_id={}, vector_size=4, check_stop=check_stop)
        self.assertEqual((len(embedded), calls["upsert"]), (1, []))      # a fact batch is embedded three times: it stops after the first, the other two are skipped

    def test_a_stop_during_the_base_lookup_does_not_turn_into_a_full_re_embed(self) -> None:
        from kb_pipeline.graph import vectors
        from kb_pipeline.graph.build import GraphBuildInterrupted

        q, calls = self._fake_q()
        state = {"stop": False}

        def retrieve(collection_name, ids, with_payload, with_vectors):
            state["stop"] = True                          # the stop signal lands in the call reading the previous version and the client wraps it in its own exception
            raise ConnectionError("wrapped")

        q.retrieve = retrieve

        def check_stop():
            if state["stop"]:
                raise GraphBuildInterrupted("stop")

        embedded: list = []
        with self.assertRaises(GraphBuildInterrupted):
            vectors.write_graph_vectors(q, lambda texts: embedded.append(texts) or [[0.5] * 4 for _ in texts], kb_id="kb_x",
                                        source_collection="kb_x", graph_version="v1",
                                        bundle={"entities": [self._entity(i) for i in range(3)]}, units_by_id={}, vector_size=4,
                                        batch=2, reuse_from={"entity": "graph_x_entity__v0"}, base_version="v0",
                                        check_stop=check_stop)
        self.assertEqual((embedded, calls["upsert"]), ([], []))
        # the previous version's collection really is gone (no stop signal): everything is re-embedded as before
        state["stop"] = None
        out = vectors.write_graph_vectors(q, lambda texts: [[0.5] * 4 for _ in texts], kb_id="kb_x", source_collection="kb_x",
                                          graph_version="v1", bundle={"entities": [self._entity(i) for i in range(3)]},
                                          units_by_id={}, vector_size=4, batch=2, reuse_from={"entity": "graph_x_entity__v0"},
                                          base_version="v0", check_stop=lambda: None)
        self.assertEqual((out["collections"]["entity"]["embedded"], out["collections"]["entity"]["reused"]), (3, 0))


class StoreIndexTests(unittest.TestCase):
    """Qdrant payload indexes and Neo4j composite indexes are only created for fields a filter uses: an index nobody
    reads is maintained on every point written. A field a filter uses without an index (rel_path and block_id of the
    main collection) makes the filter read the payload of every point."""

    @staticmethod
    def _keys(flt) -> set[str]:
        out: set[str] = set()
        for group in (flt.must, flt.should, flt.must_not):
            for cond in group or []:
                if hasattr(cond, "is_empty") and cond.is_empty is not None:
                    out.add(cond.is_empty.key)
                elif hasattr(cond, "has_id"):
                    continue                      # by point id, no payload index involved
                elif hasattr(cond, "key"):
                    out.add(cond.key)
                else:
                    out |= StoreIndexTests._keys(cond)
        return out

    def _recording_q(self):
        filters: list = []

        class FakeQ:
            def scroll(self, collection_name, scroll_filter=None, **kw):
                filters.append(scroll_filter)
                return [], None

            def query_points(self, collection_name, query, limit, with_payload, query_filter=None, **kw):
                filters.append(query_filter)
                return SimpleNamespace(points=[])

            def set_payload(self, collection_name, payload, points, **kw):
                filters.append(points)

            def count(self, collection_name, count_filter=None, exact=True):
                filters.append(count_filter)
                return SimpleNamespace(count=1)

            def delete(self, collection_name, points_selector, wait=True):
                filters.append(points_selector.filter)

            def collection_exists(self, name):
                return True

        return FakeQ(), filters

    def test_graph_collections_index_exactly_the_fields_their_filters_use(self) -> None:
        from kb_pipeline.graph import recall
        from kb_pipeline.vector.qdrant import GRAPH_PAYLOAD_INDEX_FIELDS, ensure_graph_collection

        q, filters = self._recording_q()
        recall.lexical_seeds(q, "graph_1_entity", "graph_1_relation", "tAS 的最小值是多少")
        recall.spec_seeds(q, "graph_1_spec", None, "tAS 的最小值是多少")
        # with a question vector: lookups by relevance inside the same filters, and the named subject's facts
        recall.lexical_seeds(q, "graph_1_entity", "graph_1_relation", "tAS 的最小值是多少", vector=[0.1])
        recall.spec_seeds(q, "graph_1_spec", [0.1], "tAS 的最小值是多少")
        filters.append(recall.seed_filter())
        used = set().union(*(self._keys(f) for f in filters if f is not None))
        self.assertEqual(used, {"title", "aliases", "external_ids", "source", "target", "symbol", "property", "subject", "boilerplate",
                                "reference", "doc_status"})
        self.assertEqual(set(GRAPH_PAYLOAD_INDEX_FIELDS), used | {"superseded_by"})  # retained for older readers
        created: list[str] = []
        fake = SimpleNamespace(
            get_collections=lambda: SimpleNamespace(collections=[]),
            create_collection=lambda collection_name, vectors_config: None,
            get_collection=lambda collection_name: SimpleNamespace(
                config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=4)))),
            create_payload_index=lambda collection_name, field_name, field_schema: created.append(field_name))
        ensure_graph_collection(fake, "graph_1_entity__v1", 4)
        self.assertEqual(set(created), set(GRAPH_PAYLOAD_INDEX_FIELDS))

    def test_the_main_collection_indexes_exactly_the_fields_its_filters_use(self) -> None:
        from kb_pipeline.vector import qdrant as vq
        from kb_search import channels

        q, filters = self._recording_q()
        filters.append(channels.ACTIVE_FILTER)
        filters.append(channels.hint_filter({"doc_ids": ["kb_1:1"], "rel_paths": ["a/b.pdf"], "content_version": "v1"}))
        payload = {"doc_id": "kb_1:1", "block_id": "b3", "chunk_index": 5, "content_version": "v1", "text": "| 1 | 2 |"}
        channels.table_head(q, "kb_1", payload)
        channels.neighbor_payloads(q, "kb_1", payload, span=2)
        channels.context_range(q, "kb_1", doc_id="kb_1:1", chunk_from=0, chunk_to=3, content_version="v1")
        filters += [vq.doc_filter("kb_1", 1), vq.active_doc_filter("kb_1", 1), vq.doc_version_filter("kb_1", 1, "v1"),
                    vq.inactive_older_than_filter(100)]
        vq.mark_old_versions_inactive(q, "kb_1", kb_id="kb_1", file_key=1, active_content_version="v1")
        ids = vq.expired_inactive_point_ids(q, "kb_1", doc_id="kb_1:1", content_version="v1", cutoff_ts=100)
        vq.delete_expired_inactive_points(q, "kb_1", ids or ["00000000-0000-0000-0000-000000000001"], 100)
        vq.delete_malformed_inactive_points(q, "kb_1", 100)
        vq.backfill_inactive_at(q, "kb_1", 100, dry_run=True)
        used = set().union(*(self._keys(f) for f in filters if f is not None))
        self.assertEqual(used, {"is_active", "doc_id", "rel_path", "content_version", "block_id", "chunk_index", "inactive_at"})
        self.assertEqual(set(vq.PAYLOAD_INDEX_FIELDS), used)

    def test_neo4j_keeps_only_the_indexes_that_queries_read(self) -> None:
        from kb_pipeline.graph import neo4j_import as n4

        statements: list[str] = []

        class FakeSession:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def run(self, statement, **params):
                statements.append(statement)
                return SimpleNamespace(consume=lambda: None)

        n4.ensure_constraints(SimpleNamespace(session=lambda: FakeSession()))
        indexes = {m.group(1): m.group(2) for s in statements
                   for m in [re.match(r"CREATE INDEX (\w+) IF NOT EXISTS FOR \(n:(\w+)\) ON \(n\.kb_id, n\.graph_version, n\.(\w+)\)", s)] if m}
        self.assertEqual(indexes, {"ak_entity_pagerank": "Entity", "ak_entity_id": "Entity", "ak_relation_id": "Relation",
                                   "ak_spec_series": "Spec"})
        constraints = [s for s in statements if s.startswith("CREATE CONSTRAINT")]
        self.assertEqual(len(constraints), 1 + len(n4.NODE_LABELS))                     # the uid unique constraint of each label stays
        # recall and the neighbourhood endpoint fetch entities / relations by (kb_id, graph_version, id) and read the
        # maximum pagerank: each of these three queries has an index to use
        recall_src = _repo_file("app/kb_pipeline/graph/recall.py") + _repo_file("app/kb_search/graphwalk.py")
        for label, prop in re.findall(r"\(\w+:(\w+) \{kb_id: \$kb, graph_version: \$gv, (\w+): ", recall_src):
            self.assertIn((label, prop), {("Entity", "id"), ("Relation", "id")})


class MentionAttributionInputTests(unittest.TestCase):
    """The merge phase is the only point of a build that reads the main store again (chunk texts for entity
    attribution). When a file of the same version is re-parsed during the build and its text replaced in place, the
    new text must not be matched against the old extraction results."""

    def test_chunks_whose_text_changed_after_the_freeze_fall_back_to_unit_level(self) -> None:
        from kb_pipeline.graph.build import attribution_texts
        from kb_pipeline.graph.merge import attribute_mentions

        def ref(pid: str, text: str) -> ChunkRef:
            return ChunkRef(point_id=pid, chunk_uid=f"u{pid}", doc_id="d", content_version="v1", chunk_index=0, block_id="b",
                            block_type="text", section_path=["电气特性"], text=text, n_tokens=1)

        ledger = [{"point_id": "p1", "text_sha": db.chunk_text_sha("VCC 的范围是 2.7 V 到 3.6 V")},
                  {"point_id": "p2", "text_sha": db.chunk_text_sha("订购信息")},
                  {"point_id": "p3", "text_sha": ""}]                                   # an old ledger has no fingerprint: not compared
        payloads = [ref("p1", "VCC 的范围是 2.7 V 到 3.6 V"),
                    ref("p2", "重新解析之后这一片变成了 VCC 的说明"),
                    ref("p3", "封装")]
        texts, sections, stale = attribution_texts(ledger, payloads)
        self.assertEqual((sorted(texts), stale), (["p1", "p3"], 1))
        self.assertEqual(sections["p1"], "电气特性")
        unit = Unit(unit_id="u1", doc_id="d", rel_path="a.pdf", section_path=["电气特性"], block_ids=["b"],
                    chunk_uids=["up1", "up2", "up3"], point_ids=["p1", "p2", "p3"], n_tokens=10, text="t", order=0)
        entities = [{"key": "vcc", "title": "VCC", "aliases": [], "unit_ids": ["u1"]},
                    {"key": "订购信息", "title": "订购信息", "aliases": [], "unit_ids": ["u1"]}]
        rows = attribute_mentions(entities, {"u1": unit}, texts, chunk_sections=sections)
        by_entity: dict[str, dict[str, int]] = {}
        for r in rows:
            by_entity.setdefault(r["entity_key"], {})[r["point_id"]] = r["count"]
        self.assertEqual(by_entity["vcc"], {"p1": 1})                                     # p2, whose text changed, is not a hit
        self.assertEqual(by_entity["订购信息"], {"p1": 0, "p2": 0, "p3": 0})              # a mismatch falls back to the whole unit
        # text unchanged: all take part
        same = attribution_texts(ledger, [ref("p1", "VCC 的范围是 2.7 V 到 3.6 V"), ref("p2", "订购信息")])
        self.assertEqual((sorted(same[0]), same[2]), (["p1", "p2"], 0))


class GraphStatsTests(unittest.TestCase):
    """整版统计(方案第 2 条):导入时按 graph.json 与单元算好、写在 GraphVersion 上,/graph/stats 与目录的概览直接用。
    覆盖面按文档数与周数算,不按提及次数。"""

    def _graph(self):
        from _support import _unit

        units = []
        for i, day in enumerate(("2026-01-05", "2026-01-07", "2026-02-20", "", "2025-12-30")):
            u = _unit(f"u{i}", doc=f"kb:{i}", order=i)
            u.doc_date = day
            units.append(u)
        entities = [
            {"key": "样例A", "title": "样例A", "type": "person", "upper": "agent", "kind": "instance", "pagerank": 0.9,
             "doc_ids": ["kb:0", "kb:1", "kb:2", "kb:3"], "unit_ids": ["u0", "u1", "u2", "u3"], "aliases": ["小张", "Sample A"]},
            {"key": "项目甲", "title": "项目甲", "type": "project", "upper": "entity", "kind": "instance", "pagerank": 0.5,
             "doc_ids": ["kb:0", "kb:1"], "unit_ids": ["u0", "u1"], "aliases": [], "external_ids": [{"scheme": "编号", "value": "P-1"}]},
            {"key": "周报", "title": "周报", "type": "report", "upper": "document", "kind": "class", "pagerank": 0.2,
             "doc_ids": ["kb:4"], "unit_ids": ["u4"], "aliases": []},
            {"key": "某漂移", "title": "某漂移", "type": "gadget", "upper": "entity", "kind": "instance", "pagerank": 0.1,
             "doc_ids": ["kb:2"], "unit_ids": ["u2"], "aliases": []},
            {"key": "函数f", "title": "f", "type": "function", "upper": "part", "kind": "instance", "exact": True, "pagerank": 0.0,
             "doc_ids": ["kb:2"], "unit_ids": ["u2"], "aliases": []},
        ]
        relations = [
            {"source_key": "样例A", "target_key": "项目甲", "predicate": "works_on", "doc_ids": ["kb:0", "kb:1"], "evidence": 2},
            {"source_key": "样例A", "target_key": "某漂移", "predicate": "related_to", "doc_ids": ["kb:2"], "evidence": 3},
            {"source_key": "样例A", "target_key": "周报", "predicate": "authored", "doc_ids": ["kb:4"], "evidence": 1,
             "superseded_by": "x", "valid_from": "2025-12"},
        ]
        specs = [
            {"id": "f1", "subject_key": "样例A", "concept": "职位", "source_kind": "narrative"},
            {"id": "f2", "subject_key": "样例A", "concept": "职位", "superseded_by": "f1"},
            {"id": "f3", "subject_key": "项目甲", "concept": "预算", "source_kind": "table", "doc_status": "superseded"},
        ]
        graph = {"graph_version": "v9", "built_at": 1, "schema": {"version_id": "s3", "entity_types": ["person", "project", "report"]},
                 "entities": entities, "relations": relations, "specs": specs}
        return graph, units

    def test_stats_cover_types_predicates_time_and_subjects(self) -> None:
        from kb_pipeline.graph.stats import entity_coverage, graph_stats, overview

        graph, units = self._graph()
        st = graph_stats(graph, units)
        self.assertEqual((st["graph_version"], st["schema_version_id"], st["documents"]), ("v9", "s3", 5))
        self.assertEqual(st["time_span"], {"from": "2025-12-30", "to": "2026-02-20", "dated_documents": 4,
                                           "by_year": {"2025": 1, "2026": 3}})
        self.assertEqual((st["entities"]["total"], st["entities"]["classes"], st["entities"]["with_external_ids"]), (5, 1, 1))
        person = next(t for t in st["types"] if t["type"] == "person")
        # 四份文档、其中三份有日期,落在 2026-W02(两份)和 2026-W08:两个周
        self.assertEqual((person["upper"], person["entities"], person["docs"], person["weeks"], person["first_seen"], person["last_seen"]),
                         ("agent", 1, 4, 2, "2026-01-05", "2026-02-20"))
        self.assertEqual(st["types"][0]["type"], "person")                                    # 按涉及的文档数排
        self.assertFalse(next(t for t in st["types"] if t["type"] == "gadget")["in_schema"])
        self.assertTrue(next(t for t in st["types"] if t["type"] == "function")["in_schema"])   # 规则抽取的类型不算漂移
        self.assertEqual(st["unclassified"]["types_outside_schema"], [{"type": "gadget", "entities": 1}])
        self.assertEqual(st["unclassified"]["frequent_related_to"], [{"source": "样例A", "target": "某漂移", "evidence": 3}])
        self.assertEqual((st["relations"]["related_to_share"], st["relations"]["superseded"], st["relations"]["with_period"]), (0.333, 1, 1))
        works = next(p for p in st["predicates"] if p["predicate"] == "works_on")
        self.assertEqual((works["edges"], works["docs"], works["pairs"]), (1, 2, [{"source_type": "person", "target_type": "project", "count": 1}]))
        self.assertEqual((st["facts"]["total"], st["facts"]["superseded"], st["facts"]["narrative"], st["facts"]["table"],
                          st["facts"]["non_current_documents"]), (3, 1, 1, 1, 1))
        self.assertEqual(st["facts"]["properties"][0], {"property": "职位", "facts": 2, "subjects": 1})
        self.assertEqual([s["title"] for s in st["subjects"]], ["样例A", "项目甲", "某漂移"])      # 类别名、文档类不当主体
        self.assertEqual(st["alias_clusters"][0], {"title": "样例A", "type": "person", "count": 2, "aliases": ["小张", "Sample A"]})
        cov = entity_coverage(graph["entities"][0], {u.doc_id: u.doc_date for u in units})
        self.assertEqual(cov, {"doc_count": 4, "week_count": 2, "first_seen": "2026-01-05", "last_seen": "2026-02-20"})
        view = overview(st)
        self.assertEqual((view["documents"], view["entities"], view["facts"]), (5, 5, 3))
        self.assertEqual(view["predicates"][0]["pair"].count("->"), 1)
        self.assertEqual(view["subjects"][:1], ["样例A"])
        self.assertEqual(overview({}), {})

    def test_core_subjects_start_with_the_profile_subject_types(self) -> None:
        """核心主体应覆盖画像中的不同类型,避免高频辅助概念占满。
        合成图谱验证按类型轮流取样,然后按上层类补足。"""
        from kb_pipeline.graph.stats import graph_stats

        graph, units = self._graph()
        graph["entities"].append({"key": "项目乙", "title": "项目乙", "type": "project", "upper": "entity", "kind": "instance",
                                  "pagerank": 0.4, "doc_ids": ["kb:0"], "unit_ids": ["u0"], "aliases": []})
        graph["profile"] = {"subject_types": ["project", "report"]}
        st = graph_stats(graph, units)
        self.assertEqual([s["title"] for s in st["subjects"]], ["项目甲", "周报", "项目乙", "样例A", "某漂移"])

    def test_bundle_carries_stats_status_and_coverage(self) -> None:
        from kb_pipeline.graph.neo4j_import import load_bundle

        source = KBSource(kb_id="kb_003", collection="kb_003", source_root="样例模块", source_type="local_mirror",
                          max_tokens=400, overlap_tokens=80)
        with tempfile.TemporaryDirectory() as tmp:
            out, graph, units, entity_id = _bundle_dir(self, tmp)
            graph["relations"][0].update({"doc_status": "archived", "observed_first": "2024-01-01", "superseded_on": "2025-01-01"})
            graph["specs"] = [{"id": "f1", "subject": "A", "property": "p", "subject_key": "a", "doc_status": "superseded"}]
            (out / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
            from kb_pipeline.graph.units import read_units, write_units

            us = read_units(out / "units.jsonl")
            us[0].doc_date = "2024-03-04"
            write_units(out / "units.jsonl", us)
            bundle = load_bundle(out, source=source, graph_version="v1")
        doc = next(d for d in bundle["documents"] if d["doc_id"] == "kb_003:1")
        self.assertEqual(doc["date"], "2024-03-04")
        self.assertNotIn("date", next(d for d in bundle["documents"] if d["doc_id"] == "kb_003:2"))
        a = next(e for e in bundle["entities"] if e["title"] == "A")
        self.assertEqual((a["doc_count"], a["week_count"], a["first_seen"]), (1, 1, "2024-03-04"))
        edge = bundle["relation_entity_edges"][0]["related_props"]
        self.assertEqual((edge["doc_status"], edge["observed_first"], edge["superseded_on"]), ("archived", "2024-01-01", "2025-01-01"))
        self.assertEqual(bundle["relations"][0]["doc_status"], "archived")
        self.assertEqual(bundle["specs"][0]["doc_status"], "superseded")
        self.assertEqual((bundle["stats"]["documents"], bundle["stats"]["entities"]["total"]), (2, 2))
