"""Builds that are not published (a whole-corpus trial, a candidate): what they leave for the live graph."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

from kb_pipeline import db, discovery


def harness(tmp_path, monkeypatch, *, types=("product",), extract=None):
    """Real orchestration, SQLite, merge, pages and vector publication, with only the service boundaries faked (the
    same set-up as test_graph_integrity's end-to-end build). types: the schema's entity types, names or (name,
    parent) pairs; extract: unit -> (entities, relations) in place of one product named by the unit's first word."""
    from qdrant_client import QdrantClient

    from _support import _schema_entry
    from kb_pipeline.graph import build as gb, neo4j_import as ni, units as gu
    from kb_pipeline.graph.extract import ExtractionResult
    from kb_pipeline.graph.llm import ChatClient, LLMSpec

    settings = NS(state_db=tmp_path / "state.db", runtime_dir=tmp_path / "runtime", graph_work_dir=tmp_path / "graph",
                  mirror_root=tmp_path / "mirror", corrections_dir=tmp_path / "corrections", qdrant_url="unused",
                  qdrant_api_key="", graph_neo4j_import_after_build=True, graph_neo4j_import_batch_size=32,
                  graph_llm_timeout_seconds=2, graph_llm_concurrency=1, graph_circuit_fails=0, embedding_dim=4,
                  embedding_model_id="synthetic")
    (settings.mirror_root / "test").mkdir(parents=True)
    settings.corrections_dir.mkdir()
    db.init_db(settings.state_db)
    with db.connect(settings.state_db) as con:
        source, _ = discovery.enroll(con, settings.mirror_root, "test")
        from kb_pipeline.ontology import entry_model, expand_model

        entry = _schema_entry("s1", [t if isinstance(t, (tuple, list)) else (t, "entity") for t in types])
        # the effective fields as activating the version writes them (limits.apply_schema_version): the menu order
        # of the version, while the build record keeps the version with sorted keys
        discovery.set_config(con, source.kb_id, {"graph_enabled": True, "graph_schema_versions": [entry],
                                                 "graph_schema_active": "s1",
                                                 **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
        source = discovery.source_from_row(settings.mirror_root, con.execute("SELECT * FROM kb_sources").fetchone())
    settings.sources = {source.kb_id: source}
    h = NS(settings=settings, source=source, corpus=[], refs=[], extracted=[], live={"version": None},
           q=QdrantClient(":memory:"))

    def set_corpus(items):
        """(path, name) or (path, name, text): one chunk per document."""
        h.corpus.clear()
        h.refs.clear()
        for path, name, *text in items:
            uid = f"{path}-{name}"
            c = gu.ChunkRef(point_id=uid, chunk_uid=uid, doc_id=f"{source.kb_id}:{path}", content_version=uid,
                            chunk_index=0, block_id="b1", block_type="text", section_path=["Body"],
                            text=text[0] if text else f"{name} is documented here.", n_tokens=10, rel_path=path,
                            filename=path)
            h.corpus.append(c)
            h.refs.append({"point_id": uid, "chunk_uid": uid, "doc_id": c.doc_id, "rel_path": path,
                           "content_version": uid, "text_sha": db.chunk_text_sha(c.text)})

    class Extractor:
        fingerprint = "synthetic-entity-v1"
        max_tokens = 100

        def __init__(self, *a, **kw):
            pass

        def extract(self, u):
            name = u.text.split()[0]
            h.extracted.append((u.rel_path, name))
            if extract is not None:
                entities, relations = extract(u)
            else:
                entities, relations = [{"name": name, "type": "product", "types": {"product": 1}, "mentions": 1,
                                        "descriptions": [u.text]}], []
            return ExtractionResult(unit_id=u.unit_id, entities=entities, relations=relations, calls=1,
                                    stats={"unit_kind": "body"})

    spec = LLMSpec(name="synthetic", base_url="http://unused", api_key="", model_id="synthetic", protocol="openai")

    def activate(settings, *, source, graph_version):
        h.live["version"] = graph_version
        return {"active": graph_version}

    monkeypatch.setenv("KB_GRAPH_VIEWS_NO_NARRATE", "1")
    monkeypatch.setattr("kb_pipeline.storage.standard.vector_client", lambda *a, **kw: h.q)
    monkeypatch.setattr(db, "active_chunk_refs", lambda *a, **kw: list(h.refs))
    monkeypatch.setattr(gu, "fetch_chunk_payloads", lambda *a, **kw: list(h.corpus))
    monkeypatch.setattr(gb, "GraphExtractor", Extractor)
    monkeypatch.setattr(gb, "resolve_llm_specs", lambda *a, **kw: {"extract": spec, "summarize": spec})
    monkeypatch.setattr(gb, "graph_embedder", lambda *a, **kw: NS(embed=lambda texts: [[1., 0., 0., 0.] for _ in texts]))
    monkeypatch.setattr(gb, "_phase_retry_config", lambda: {"retries": 1, "backoff": 0})
    monkeypatch.setattr(ChatClient, "chat", lambda *a, **kw: "1. no\n2. no\n3. no")
    monkeypatch.setattr(ni, "neo4j_driver", lambda *a: NS(verify_connectivity=lambda: None, close=lambda: None))
    monkeypatch.setattr(ni, "import_graph_to_neo4j", lambda *a, **kw: {"imported": True})
    monkeypatch.setattr(ni, "activate_neo4j_graph_version", activate)
    # the projection's pointer is h.live: what it names now, and taken down
    def deactivate(settings, *, source):
        previous, h.live["version"] = h.live["version"], None
        return {"kb_id": source.kb_id, "previous_graph_version": previous}

    monkeypatch.setattr(ni, "active_projection_version", lambda settings, *, source: h.live["version"])
    monkeypatch.setattr(ni, "deactivate_neo4j_graph_version", deactivate)
    def reload():
        """Read the library again, as each real build does (after a config change)."""
        with db.connect(settings.state_db) as con:
            h.source = discovery.source_from_row(settings.mirror_root, con.execute("SELECT * FROM kb_sources").fetchone())
        settings.sources = {h.source.kb_id: h.source}

    h.set_corpus = set_corpus
    h.reload = reload
    h.run = lambda version, **kw: gb.build_graph(settings, source_key=h.source.kb_id, source=h.source,
                                                 graph_version=version, run_gc=False, **kw)
    h.graph = lambda version: json.loads(gb.graph_paths(settings, h.source, version).graph_file.read_text())
    return h


def test_a_build_not_published_is_no_baseline_and_keeps_the_live_caches(tmp_path, monkeypatch):
    """A whole-corpus build that does not switch the aliases (`graph build --no-activate-aliases`) is not the live
    graph: the next append measures the corpus against the live version, and the trial leaves the extraction cache as
    the live version needs it. It used to become the baseline (C16(a)), and its clean-up pruned the units of the live
    version it did not have: here two.pdf, which the next append then extracted again."""
    h = harness(tmp_path, monkeypatch)
    h.set_corpus([("one.pdf", "A100"), ("two.pdf", "B200")])
    h.run("v1")
    assert len(h.extracted) == 2 and h.live["version"] == "v1"
    from kb_pipeline.graph.build import graph_paths
    from kb_pipeline.graph.llm import LLMCache

    with db.connect(h.settings.state_db) as con:
        cached = {r[0] for r in con.execute("SELECT unit_id FROM graph_extractions WHERE kb_id=?", (h.source.kb_id,))}
    assert len(cached) == 2
    responses = LLMCache(graph_paths(h.settings, h.source, "v1").cache_file)    # a model answer the live version used
    LLMCache.build_tag = "live-build"
    responses.put("k-live", "synthetic", "an answer of the live graph")
    LLMCache.build_tag = None
    responses.close()
    h.set_corpus([("one.pdf", "A100")])
    h.run("v2", activate_aliases=False)
    assert h.live["version"] == "v1"
    with db.connect(h.settings.state_db) as con:       # the trial pruned neither two.pdf's extraction...
        assert {r[0] for r in con.execute("SELECT unit_id FROM graph_extractions WHERE kb_id=?",
                                          (h.source.kb_id,))} == cached
    responses = LLMCache(graph_paths(h.settings, h.source, "v2").cache_file)    # ...nor the live version's answers
    assert responses.get("k-live") == "an answer of the live graph"
    responses.close()
    with db.connect(h.settings.state_db) as con:
        assert db.latest_successful_graph_build(con, h.source.kb_id)["graph_version"] == "v1"
        assert db.latest_successful_graph_build(con, h.source.kb_id, published_only=False)["graph_version"] == "v2"
    h.set_corpus([("one.pdf", "A100"), ("two.pdf", "B200"), ("three.pdf", "C300")])
    third = h.run("v3", incremental=True)
    assert h.extracted[2:] == [("three.pdf", "C300")]          # only the new document is extracted
    assert third["extract"]["cached"] == 2
    assert {e["title"] for e in h.graph("v3")["entities"]} == {"A100", "B200", "C300"}
    assert h.live["version"] == "v3"
    # a full rebuild of the live corpus finds every unit in the cache, two.pdf's too
    h.run("v4")
    assert h.extracted[3:] == []
    assert h.live["version"] == "v4"
    h.q.close()


def _record(con, bid, version, kind, started, publish=True):
    con.execute("INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                "started_at, finished_at, manifest_json, build_kind) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (bid, "kb", "kb", "col", version, "done", started, started + 10,
                 json.dumps({"intent": {"publish": publish, "full_corpus": True}}), kind))


def test_a_version_put_live_by_a_rollback_is_the_baseline(tmp_path):
    """`graph rollback` to a build made without publishing makes it live; its record said publish: false, so the
    baseline stayed on the version before it (review of C16(a))."""
    from kb_pipeline.graph.build import _record_rollback

    db.init_db(tmp_path / "state.db")
    with db.connect(tmp_path / "state.db") as con:
        _record(con, "b1", "v1", "full", 100)
        _record(con, "b2", "trial", "full", 200, publish=False)
        _record_rollback(con, NS(), NS(collection="col", kb_id="kb"), source_key="kb", graph_version="trial",
                         rolled_back_from="v1", chunks=[], output_dir="/w")
        assert db.latest_successful_graph_build(con, "kb")["graph_version"] == "trial"


def test_pruning_keeps_the_live_full_build_when_a_newer_one_was_not_published(tmp_path):
    """The record pruning took an unpublished full build for the latest full rebuild and deleted the live one's
    record; the rebuild policy then counted from appends (review of C16(a))."""
    db.init_db(tmp_path / "state.db")
    with db.connect(tmp_path / "state.db") as con:
        _record(con, "b1", "v1", "full", 100)
        _record(con, "b2", "a1", "append", 200)
        _record(con, "b3", "c1", "full", 300, publish=False)
        _record(con, "b4", "a2", "append", 400)
        db.prune_graph_builds(con, "kb", keep_versions={"a2", "c1", "a1"})
        assert db.latest_successful_graph_build(con, "kb", kind="full")["graph_version"] == "v1"
        assert {r[0] for r in con.execute("SELECT graph_version FROM graph_builds")} == {"v1", "a1", "c1", "a2"}
