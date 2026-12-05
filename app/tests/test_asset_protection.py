"""Graph asset protection (plan block 4): what a forced stop leaves for a resume (C15), a vector write-back of
facts that share an id (A5), a Python file that does not parse (C17(c))."""
from __future__ import annotations

import json
import types

import pytest

from kb_pipeline import db, maintenance


def _running_build(state, version="v1"):
    """A build as build_graph leaves it once the corpus is prepared and two phases are finished."""
    chunks = [{"point_id": f"p{i}", "chunk_uid": f"u{i}", "doc_id": "kb_t:1", "content_version": "cv1",
               "text_sha": f"s{i}"} for i in range(3)]
    with db.connect(state) as con:
        build_id = db.begin_graph_build(con, source_key="kb_t", kb_id="kb_t", source_collection="col_t",
                                        graph_version=version, cache_fingerprint="FP-config")
        db.replace_graph_build_chunks(con, build_id, chunks)
        db.record_graph_build_input(con, build_id, input_rows=1, chunks=chunks, source_content_hash="HASH-corpus")
        db.update_graph_build_manifest(con, build_id, {"intent": {"publish": True, "full_corpus": True},
                                                       "cache_fingerprints": {"extract": {"unit1": "fp"}}})
        db.mark_graph_phase_done(con, build_id, "prepare_input")
        db.mark_graph_phase_done(con, build_id, "extract")
        con.execute("UPDATE graph_builds SET output_dir='/work/v' WHERE graph_build_id=?", (build_id,))
        con.commit()
    return build_id


def _row(state, build_id):
    with db.connect(state) as con:
        return dict(con.execute("SELECT * FROM graph_builds WHERE graph_build_id=?", (build_id,)).fetchone())


@pytest.fixture
def state(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    db.init_db(path)
    monkeypatch.setattr(maintenance, "build_lock_path", lambda settings: tmp_path / "lock")
    monkeypatch.setattr(maintenance, "clear_lock_leftovers", lambda path: False)
    monkeypatch.setattr(maintenance, "_STOP_GRACE_SECONDS", 0.0)
    return path


def test_a_forced_stop_keeps_what_a_resume_decides_by(state, monkeypatch):
    """SIGTERM ignored, SIGKILL sent: the process never wrote its terminal state, so the stop writes it. Only
    status, finish time and reason change; the corpus hash, the counts, the output directory and the manifest stay,
    and the finished phases are still there to resume from (they were all written empty, and the resume redid every
    phase)."""
    build_id = _running_build(state)
    before = _row(state, build_id)
    monkeypatch.setattr(maintenance, "_terminate_pid", lambda pid, timeout=20.0, marker="": "killed")
    out = maintenance.stop_graph_build_now(types.SimpleNamespace(state_db=state), kb_id="kb_t", reason="paused")
    assert out["status"] == "cancelled" and out["stopped"]
    after = _row(state, build_id)
    assert after["status"] == "cancelled" and after["error"] == "paused" and after["finished_at"]
    for column in ("input_rows", "active_chunk_count", "active_doc_count", "source_content_hash", "output_dir",
                   "manifest_json", "cache_fingerprint"):
        assert after[column] == before[column], column
    assert json.loads(after["manifest_json"])["cache_fingerprints"] == {"extract": {"unit1": "fp"}}
    with db.connect(state) as con:
        assert db.graph_phases_done(con, build_id) == ["prepare_input", "extract"]
        assert db.resumable_graph_versions(con, "kb_t") == {"v1"}


def test_a_terminal_state_the_process_wrote_itself_is_not_overwritten(state, monkeypatch):
    """The process finishes its own record (a late SIGTERM handler) after the stop read it as running: the
    fallback must not replace that record. Only a record still running is cancelled by it."""
    build_id = _running_build(state)

    def own_finish(pid, timeout=20.0, marker=""):
        with db.connect(state) as con:
            con.execute("UPDATE graph_builds SET status='cancelled', error='GraphBuildInterrupted', "
                        "manifest_json=? WHERE graph_build_id=?",
                        (json.dumps({"stopped_by": {"signal": 15}}), build_id))
            con.commit()
        return "terminated"

    monkeypatch.setattr(maintenance, "_terminate_pid", own_finish)
    out = maintenance.stop_graph_build_now(types.SimpleNamespace(state_db=state), kb_id="kb_t", reason="paused")
    assert out["status"] == "cancelled"
    after = _row(state, build_id)
    assert after["error"] == "GraphBuildInterrupted"
    assert json.loads(after["manifest_json"]) == {"stopped_by": {"signal": 15}}
    with db.connect(state) as con:
        assert not db.cancel_running_graph_build(con, build_id, error="late fallback")
    assert _row(state, build_id)["error"] == "GraphBuildInterrupted"


def _repo_units(root, files):
    from kb_pipeline.graph.units import ChunkRef, build_units
    from kb_pipeline.parsers.router import parse_native

    refs = []
    for i, (rel, text) in enumerate(files.items(), 1):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        blocks = parse_native(path, "")
        refs += [ChunkRef(point_id=f"p{i}-{k}", chunk_uid=f"c{i}-{k}", doc_id=f"kb_t:{i}", content_version="v",
                          chunk_index=k, block_id=b.block_id, block_type=b.block_type,
                          section_path=list(b.metadata.get("section_path") or []), text=b.text,
                          n_tokens=max(1, len(b.text) // 4), rel_path=rel, filename=rel.rsplit("/", 1)[-1])
                 for k, b in enumerate(blocks)]
    return build_units(refs, kb_id="kb_t", unit_chunks=3)


def test_a_dependency_listed_twice_is_one_fact(tmp_path):
    """requirements.txt names one package twice: the rule route reads two facts with one id, and the build keeps one
    (A5: the two became one point in the vector store and the count check failed every build)."""
    from kb_pipeline.graph.deterministic import DeterministicExtractor
    from kb_pipeline.graph.facts import merge_same_id

    units = _repo_units(tmp_path, {"app/requirements.txt": "requests>=2.28\npyyaml>=6.0\nrequests>=2.28\n"})
    det = DeterministicExtractor(units, file_for=lambda rel: tmp_path / rel, kb_id="kb_t")
    facts = [dict(f, point_ids=[f"pt-{i}"]) for i, f in enumerate(f for u in units for f in det.facts(u))]
    assert len(facts) == 3 and len({f["id"] for f in facts}) == 2
    merged, count = merge_same_id(facts)
    assert count == 1
    assert [f["symbol"] for f in merged] == ["requests", "pyyaml"]
    assert merged[0]["point_ids"] == ["pt-0", "pt-2"]


def test_rows_that_share_an_id_still_fail_the_point_count():
    """The build merges facts that share an id before the vectors are written (A5), so the write-back keeps its strict
    count: two rows with one id reaching it, of any kind, are a bug and stop the build."""
    import pytest
    from types import SimpleNamespace

    from kb_pipeline.graph.vectors import write_graph_vectors

    upserts: dict[str, dict] = {}

    class FakeQ:
        def get_collections(self):
            return SimpleNamespace(collections=[SimpleNamespace(name=n) for n in upserts])

        def create_collection(self, collection_name, vectors_config):
            upserts.setdefault(collection_name, {})

        def get_collection(self, collection_name):
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3))))

        def create_payload_index(self, **kw):
            pass

        def upsert(self, collection_name, points, wait):
            upserts.setdefault(collection_name, {}).update({p.id: p for p in points})

        def scroll(self, collection_name, limit, offset, with_payload, with_vectors):
            return list(upserts.get(collection_name, {}).values()), None

        def delete(self, collection_name, points_selector, wait):
            pass

        def count(self, collection_name, exact):
            return SimpleNamespace(count=len(upserts.get(collection_name, {})))

    fact = {"id": "f1", "subject": "app", "property": "dependency", "symbol": "requests", "value": ">=2.28",
            "conditions": {}, "unit": ""}
    bundle = {"entities": [], "relations": [], "specs": [fact, dict(fact)], "mentions": [], "pages": [], "stats": {}}
    with pytest.raises(RuntimeError, match="point count mismatch"):
        write_graph_vectors(FakeQ(), lambda texts: [[0.1, 0.2, 0.3] for _ in texts], kb_id="kb_t",
                            source_collection="kb_t", graph_version="v1", bundle=bundle, units_by_id={}, vector_size=3)


def test_rows_of_overlapping_table_units_keep_the_evidence_of_both():
    """A table fact's id comes from its cell, so the same row read in two overlapping units shares an id. Merged by
    id before the facts got their sources and before the cells were coalesced, the second unit's evidence was lost
    (review of A5); in the build's order now both units stay."""
    from pathlib import Path
    from kb_pipeline.graph.extract import ExtractionSchema
    from kb_pipeline.graph.facts import link_facts, merge_same_id
    from kb_pipeline.graph.tables import TableExtractor, deduplicate_cells
    from kb_pipeline.graph.units import Unit

    def unit(text, uid):
        return Unit(unit_id=uid, doc_id="sample.csv", rel_path="sample.csv", text=text, section_path=[], block_ids=[],
                    chunk_uids=[uid], point_ids=[uid], n_tokens=100)

    a = unit("SHEET: records\nROWS: 2-3\nHEADER: name | amount\nA | 7\nB | 8", "u1")
    b = unit("SHEET: records\nROWS: 3-4\nHEADER: name | amount\nB | 8\nB | 8", "u2")
    builder = TableExtractor([a, b], schema=ExtractionSchema(entity_types=("Item",)))
    builder.load_profiles({key: {"row_type": "Item", "name_column": "name"}
                           for entries in builder.unit_tables.values() for key, _ in entries})
    facts = builder.facts(a) + builder.facts(b)
    link_facts(facts, [], units_by_id={u.unit_id: u for u in (a, b)})        # the build's order
    facts, _ = deduplicate_cells(facts)
    facts, _ = merge_same_id(facts)
    row_b = sorted((f["point_ids"], f.get("evidence_unit_ids")) for f in facts if f["subject"] == "B")
    # row 3 is in both units and keeps both; row 4, a second "B | 8", is its own fact in u2
    assert row_b == [(["u1", "u2"], ["u1", "u2"]), (["u2"], None)]
    source = (Path(__file__).resolve().parents[1] / "kb_pipeline" / "graph" / "build.py").read_text(encoding="utf-8")
    assert source.index("deduplicate_cells(all_facts)") < source.index("merge_same_id(all_facts)")


def test_a_python_file_that_does_not_parse_goes_to_the_model(tmp_path):
    """A .py file with a syntax error (Python 2 print) has no symbol table: on the code route it gave no node at all,
    not even the module (C17(c)). It goes to the model as plain text, as an unparseable configuration file does; a
    file that parses stays on the code route."""
    from kb_pipeline.graph.deterministic import DeterministicExtractor

    units = _repo_units(tmp_path, {
        "tools/legacy.py": "def report(rows):\n    print \"total\", len(rows)\n    return rows\n",
        "tools/ok.py": "def report(rows):\n    return len(rows)\n",
    })
    det = DeterministicExtractor(units, file_for=lambda rel: tmp_path / rel, kb_id="kb_t")
    by_rel = {}
    for u in units:
        by_rel.setdefault(u.rel_path, []).append(u)
    assert not any(det.wants(u) for u in by_rel["tools/legacy.py"])
    assert "print \"total\"" in "".join(u.text for u in by_rel["tools/legacy.py"])     # the model reads the code
    assert all(det.wants(u) for u in by_rel["tools/ok.py"])
    assert det.route_counts["code_unparsed"] == 1
