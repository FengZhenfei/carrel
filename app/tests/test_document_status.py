"""Document status (the corrections' documents rules): matched by the document's path, in the build ledger and in
the descriptions (C5, C8(c))."""
from __future__ import annotations

from kb_pipeline import db
from kb_pipeline.graph.corrections import parse_corrections, status_fingerprint


def _file(con, file_key, rel_path, collection="col_t"):
    con.execute(
        "INSERT INTO files(file_id, kb_id, collection, source_root, source_type, file_key, source_path, rel_path, "
        "filename, dir, physical_path, mime_type, size, mtime, content_version, metadata_fingerprint, first_seen_at, "
        "last_seen_at) VALUES (?, 'kb_t', ?, '/r', 'local', ?, ?, ?, ?, '', ?, 'application/pdf', 1, 1, 'cv', 'm', 1, 1)",
        (f"file-{file_key}", collection, file_key, f"/r/{rel_path}", rel_path, rel_path.rsplit("/", 1)[-1],
         f"/r/{rel_path}"))
    con.execute("INSERT INTO chunks(chunk_uid, file_id, content_version, chunk_index, point_id, collection, status, "
                "created_at, text_sha) VALUES (?, ?, 'cv', 0, ?, ?, 'active', 1, 'sha')",
                (f"c{file_key}", f"file-{file_key}", f"p{file_key}", collection))


def test_the_chunk_ledgers_carry_the_document_path(tmp_path):
    """The active chunks and a build's ledger give each chunk's document path, also to a resumed build: the status
    fingerprint read empty paths, and no document ever left the current scope by rule or by date (C5)."""
    state = tmp_path / "state.db"
    db.init_db(state)
    with db.connect(state) as con:
        _file(con, 1, "contracts/frame.pdf")
        _file(con, 2, "notes/plan.pdf")
        refs = db.active_chunk_refs(con, "col_t")
        assert sorted(r["rel_path"] for r in refs) == ["contracts/frame.pdf", "notes/plan.pdf"]
        build_id = db.begin_graph_build(con, source_key="kb_t", kb_id="kb_t", source_collection="col_t",
                                        graph_version="v1", cache_fingerprint="fp")
        db.replace_graph_build_chunks(con, build_id, refs)
        assert sorted(r["rel_path"] for r in db.graph_build_chunk_refs(con, build_id)) == [
            "contracts/frame.pdf", "notes/plan.pdf"]
    corr = parse_corrections({"documents": [{"path": "contracts/frame.pdf", "valid_until": "2026-11-18"}]})
    paths = [r["rel_path"] for r in refs]
    assert status_fingerprint(corr, paths, today="2026-11-18") == ""            # still current that day
    assert status_fingerprint(corr, paths, today="2026-11-19") != ""            # the next day it is not


def test_descriptions_are_kept_or_dropped_by_their_document_path():
    """A documents rule names a path with its folder; the descriptions were filtered by the file name, so every
    such rule missed, and a bare name matched files of that name in any folder (C8(c))."""
    from kb_pipeline.graph.current_view import filter_descriptions

    def row():
        return {"descriptions": ["Costs 100 (2024 list).", "Costs 120 (2025 list).", "Costs 90 (root draft)."],
                "description_sources": [{"source": "price-list.xlsx", "rel_path": "2024/price-list.xlsx"},
                                        {"source": "price-list.xlsx", "rel_path": "2025/price-list.xlsx"},
                                        {"source": "price-list.xlsx", "rel_path": "price-list.xlsx"}]}

    for rule, kept in (("2024/price-list.xlsx", ["Costs 120 (2025 list).", "Costs 90 (root draft)."]),
                       ("2024/**", ["Costs 120 (2025 list).", "Costs 90 (root draft)."]),
                       ("price-list.xlsx", ["Costs 100 (2024 list).", "Costs 120 (2025 list)."])):
        rows = [row()]
        filter_descriptions(rows, parse_corrections({"documents": [{"path": rule, "status": "archived"}]}),
                            today="2026-12-01")
        assert rows[0]["descriptions"] == kept, rule
    legacy = [{"descriptions": ["Old."], "description_sources": [{"source": "price-list.xlsx"}]}]
    filter_descriptions(legacy, parse_corrections({"documents": [{"path": "price-list.xlsx", "status": "archived"}]}),
                        today="2026-12-01")
    assert legacy[0]["descriptions"] == []          # a graph merged before the path was recorded: the file name


def test_merge_records_each_description_with_its_document_path():
    from kb_pipeline.graph.merge import merge_extractions
    from kb_pipeline.graph.units import Unit

    def unit(uid, rel):
        return Unit(unit_id=uid, doc_id=f"kb_t:{uid}", rel_path=rel, section_path=[], block_ids=[],
                    chunk_uids=[uid + "-c"], point_ids=[uid + "-p"], n_tokens=10, text="x", order=int(uid[1:]))

    units = [unit("u1", "2024/price-list.xlsx"), unit("u2", "2025/price-list.xlsx")]
    extractions = {u.unit_id: {"entities": [{"name": "Widget", "type": "product", "description": d}], "relations": []}
                   for u, d in zip(units, ["Costs 100.", "Costs 120."])}
    graph = merge_extractions(units, extractions)
    widget = next(e for e in graph["entities"] if e["title"] == "Widget")
    assert [s["rel_path"] for s in widget["description_sources"]] == ["2024/price-list.xlsx", "2025/price-list.xlsx"]
    assert [s["source"] for s in widget["description_sources"]] == ["price-list.xlsx", "price-list.xlsx"]
