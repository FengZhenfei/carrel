"""Codex's joint review of batches 09 and 10 (2026-12-02): the acceptance side of its reproductions. Each test
states what the review asked for; Codex's reproductions asserted the faulty behaviour the other way round."""
from __future__ import annotations

import json

from kb_pipeline import db
# the real one: the candidate harness replaces it with its stand-in
from kb_pipeline.graph.neo4j_import import active_projection_version as _real_active_projection_version


def _record(con, bid, version, kind, started, publish=True, manifest=None):
    con.execute("INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                "started_at, finished_at, manifest_json, build_kind) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (bid, "kb", "kb", "col", version, "done", started, started + 10,
                 json.dumps(manifest if manifest is not None else {"intent": {"publish": publish, "full_corpus": True}}), kind))


def test_item8_the_published_baseline_is_found_past_a_hundred_newer_trial_builds(tmp_path):
    """Item 8: the baseline query read only the 100 newest finished builds; with 100 newer unpublished trial builds
    (or candidates) kept, the published version was no longer found, by either query."""
    db.init_db(tmp_path / "state.db")
    with db.connect(tmp_path / "state.db") as con:
        _record(con, "a", "actual", "full", 1, True)
        for i in range(250):
            _record(con, f"t{i}", f"trial{i}", "full", i + 2, False)
        assert db.latest_successful_graph_build(con, "kb")["graph_version"] == "actual"
        assert db.latest_successful_graph_build(con, "kb", kind="full")["graph_version"] == "actual"
        assert db.latest_successful_graph_build(con, "kb", kind="incremental") is None
        assert db.latest_successful_graph_build(con, "kb", published_only=False)["graph_version"] == "trial249"
        # a record from before the intent was written counts as published, as before
        _record(con, "old", "historic", "incremental", 500, manifest={"stats": {}})
        assert db.latest_successful_graph_build(con, "kb")["graph_version"] == "historic"
        assert db.latest_successful_graph_build(con, "kb", kind="full")["graph_version"] == "actual"


from test_correction_actions import lib as fact_lib  # noqa: E402,F401 -- fixture


def test_item3_a_confirmed_fact_that_gains_a_source_counts_it_unchecked(fact_lib, monkeypatch):
    """Item 3: a person confirmed a table fact standing on one unit; the next build coalesced a second unit's
    occurrence of the same cell into it (evidence_unit_ids). The record and its replay read unit_ids or unit_id
    only, so the fact still showed nothing unchecked. A record made after it names both units."""
    from kb_pipeline.graph import tables
    from kb_pipeline.graph.build import graph_paths
    from kb_pipeline.graph.units import read_units
    from test_correction_records import submit

    h = fact_lib
    h.run("v1")
    fact = next(f for f in h.graph("v1")["specs"] if f["value"] == "100")
    submit(h, "confirm-me", "fact.confirm", [{"id": fact["id"]}])
    units = read_units(graph_paths(h.settings, h.source, "v1").units_file)
    other = next(u for u in units if u.unit_id != fact["unit_id"])
    dedup = tables.deduplicate_cells

    def second_occurrence(facts):
        row = next(f for f in facts if f["id"] == fact["id"])
        row["source_cell"] = "demo!A2"
        return dedup([*facts, {**row, "unit_id": other.unit_id, "point_ids": other.point_ids}])

    monkeypatch.setattr(tables, "deduplicate_cells", second_occurrence)
    h.run("v2")
    f = next(f for f in h.graph("v2")["specs"] if f["id"] == fact["id"])
    assert len(f["evidence_unit_ids"]) == 2
    assert f["human_verified"]["record"] == "confirm-me" and f["human_verified"]["unchecked_units"] == 1
    # checked again now: the new record names both units, nothing is left unchecked
    submit(h, "confirm-both", "fact.confirm", [{"id": fact["id"]}])
    h.run("v3")
    f = next(f for f in h.graph("v3")["specs"] if f["id"] == fact["id"])
    assert f["human_verified"]["record"] == "confirm-both" and "unchecked_units" not in f["human_verified"]
    assert sorted(f["human_verified"]["units"]) == sorted(f["evidence_unit_ids"])


from test_graph_candidate_publish import lib, candidate, publish, record_of, RETYPE, change_documents  # noqa: E402,F401


def test_item4_a_candidate_is_not_published_once_a_dated_document_rule_turned(lib, monkeypatch):
    """Item 4: a document valid until 2031-04-15, a candidate built on the 15th and published on the 16th. Nothing
    in the corpus, the rules or the labels changed, but the document left current scope: a build checks that before
    it publishes, the candidate publish did not."""
    import time

    import yaml
    from kb_pipeline.graph.corrections import corrections_path

    path = corrections_path(lib.settings, lib.source.kb_id)
    conf = yaml.safe_load(path.read_bytes())
    conf["documents"] = [{"path": "specs/overview.md", "valid_until": "2031-04-15"}]
    path.write_text(yaml.safe_dump(conf))
    actual = time.strftime
    day = ["2031-04-15"]
    monkeypatch.setattr(time, "strftime", lambda fmt, *args: day[0] if fmt == "%Y-%m-%d" and not args else actual(fmt, *args))
    candidate(lib, "candidate-B")
    day[0] = "2031-04-16"
    live = lib.live["version"]
    import pytest
    with pytest.raises(ValueError, match="document_status_changed"):
        publish(lib, "candidate-B")
    assert lib.live["version"] == live
    assert not record_of(lib, "candidate-B")["intent"]["publish"]
    # built and published on the same day: published
    candidate(lib, "candidate-C")
    publish(lib, "candidate-C")
    assert lib.live["version"] == "candidate-C"


def _desc_units(order):
    from kb_pipeline.graph.units import Unit
    return [Unit(unit_id=f"u{i}", doc_id=p, rel_path=p, section_path=[], block_ids=["b"], chunk_uids=[f"c{i}"],
                 point_ids=[f"p{i}"], n_tokens=10, text="Atlas requires Beacon.", order=i) for i, p in enumerate(order)]


def _desc_rows(units):
    return {u.unit_id: {"entities": [{"name": n, "type": "product", "description": f"{n} is a product."} for n in ("Atlas", "Beacon")],
                        "relations": [{"source": "Atlas", "target": "Beacon", "predicate": "requires",
                                       "description": "Atlas requires Beacon."}]} for u in units}


def test_item5_a_description_two_documents_gave_stays_while_either_is_current():
    """Item 5: two documents gave the same entity and relation description; only the first was archived. Merged by
    text, the second source was lost: archived first, nothing was left; current first, one. Now one stays in both
    orders, named after the current document, and none once both are archived."""
    from kb_pipeline.graph.corrections import parse_corrections
    from kb_pipeline.graph.current_view import filter_descriptions
    from kb_pipeline.graph.merge import merge_extractions

    docs = ["archive/manual.pdf", "current/manual.pdf"]
    one = parse_corrections({"documents": [{"path": docs[0], "status": "archived"}]})
    both = parse_corrections({"documents": [{"path": d, "status": "archived"} for d in docs]})
    for order in (docs, docs[::-1]):
        for corr, kept in ((one, 1), (both, 0)):
            units = _desc_units(order)
            g = merge_extractions(units, _desc_rows(units))
            e = next(e for e in g["entities"] if e["title"] == "Atlas")
            r = g["relations"][0]
            assert e["descriptions"] == ["Atlas is a product."] and r["descriptions"] == ["Atlas requires Beacon."]
            filter_descriptions([e, r], corr, today="2030-01-01")
            assert (len(e["descriptions"]), len(r["descriptions"])) == (kept, kept), (order, kept)
            assert "description_also" not in e and "description_also" not in r
            if kept:
                assert e["description_sources"][0]["rel_path"] == r["description_sources"][0]["rel_path"] == docs[1]
    # no documents rules: the row reads exactly as before (one text, its first source)
    units = _desc_units(docs)
    g = merge_extractions(units, _desc_rows(units))
    e = next(e for e in g["entities"] if e["title"] == "Atlas")
    filter_descriptions([e], parse_corrections({}), today="2030-01-01")
    assert e["descriptions"] == ["Atlas is a product."] and e["description_sources"][0]["rel_path"] == docs[0]


def test_item5_the_sources_survive_an_entity_merge():
    """The further sources ride along when resolution merges two entities (and when it rewires their edges)."""
    from kb_pipeline.graph.corrections import parse_corrections
    from kb_pipeline.graph.current_view import filter_descriptions
    from kb_pipeline.graph.resolution import merge_entities

    a = {"key": "a", "title": "Atlas", "descriptions": ["Atlas is a product."],
         "description_sources": [{"rel_path": "archive/manual.pdf"}], "unit_ids": ["u0"], "doc_ids": ["d0"], "frequency": 2}
    b = {"key": "b", "title": "ATLAS", "descriptions": ["Atlas is a product."],
         "description_sources": [{"rel_path": "current/manual.pdf"}], "unit_ids": ["u1"], "doc_ids": ["d1"], "frequency": 1}
    entities, _, _ = merge_entities([a, b], [], [(0, 1)])
    assert len(entities) == 1 and entities[0]["description_also"] == [[{"rel_path": "current/manual.pdf"}]]
    filter_descriptions(entities, parse_corrections({"documents": [{"path": "archive/manual.pdf", "status": "archived"}]}),
                        today="2030-01-01")
    assert entities[0]["descriptions"] == ["Atlas is a product."]
    assert entities[0]["description_sources"] == [{"rel_path": "current/manual.pdf"}]


from test_correction_records import api  # noqa: E402


def test_item6_a_request_that_was_never_dispatched_goes_again(lib, monkeypatch):
    """Item 6, first path: the gate passed, the dispatch was refused (a build already running), the request JSON
    stayed: the candidate list was empty and the same record id was refused as already used."""
    import pytest
    from kb_pipeline import discovery
    from kb_pipeline.graph.candidates import candidate_ids
    from kb_server import service

    state = api(lib)
    payload = {**RETYPE, "submitted_by": "reviewer", "evidence": ["source:synthetic"],
               "library_identity": state["identity"], "base_graph_version": state["last_build_version"]}
    monkeypatch.setattr(service, "settings", lambda: lib.settings)

    def passed_gate(con, cfg, kb):
        row = con.execute("select * from kb_sources where kb_id=?", (kb,)).fetchone()
        return row, discovery.get_config(con, kb), None

    monkeypatch.setattr(service, "_graph_action_gate", passed_gate)

    def failing_dispatch(*a, **kw):
        raise ValueError("A graph build is already running")

    monkeypatch.setattr(service, "_spawn_graph_build", failing_dispatch)
    for _ in range(2):          # the second try is refused for the same reason, not because the id is taken
        with pytest.raises(ValueError, match="already running"):
            service.start_graph_candidate(lib.source.kb_id, records=[payload])
        assert "k1" not in candidate_ids(lib.settings, lib.source)
    monkeypatch.setattr(service, "_spawn_graph_build", lambda *a, **kw: {"started": True})
    started = service.start_graph_candidate(lib.source.kb_id, records=[payload])
    assert started["records"] == ["k1"] and "k1" in candidate_ids(lib.settings, lib.source)


def test_item6_deleting_the_graph_takes_the_librarys_candidate_requests(lib, monkeypatch):
    """Item 6, second path: "delete knowledge graph" left the candidate request (records and evidence) and kept its
    id taken. Another library's queued request and this library's corrections file stay as they are."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from kb_pipeline.graph.corrections import corrections_path

    candidate(lib, "candidate-private", [RETYPE])
    request = candidate_file(lib.settings, lib.source, "candidate-private")
    assert request.is_file()
    other = request.parent.parent / "other_library" / "candidate-queued.json"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text(json.dumps({"kb_id": "kb_999", "graph_version": "candidate-queued", "records": [{"id": "k1"}]}))
    corrections = corrections_path(lib.settings, lib.source.kb_id).read_bytes()
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", lambda *a, **kw: {})
    result = maintenance.delete_graph_now(lib.settings, kb_id=lib.source.kb_id)
    assert not result.get("errors"), result
    assert not request.exists() and not request.parent.exists()
    assert "k1" not in candidate_ids(lib.settings, lib.source)
    assert other.is_file()
    assert corrections_path(lib.settings, lib.source.kb_id).read_bytes() == corrections
    with db.connect(lib.settings.state_db) as con:
        assert con.execute("select count(*) from graph_builds").fetchone()[0] == 0


def test_item7_a_model_edge_between_rule_entities_meets_the_hard_constraint(tmp_path, monkeypatch):
    """Item 7: two SKILL.md declare a skill each; only an ordinary document's model output says one references the
    other. The label set makes references hard, person to person. Both ends were rule entities, so the edge was
    checked against the rule route's ends and kept, skill to skill. Now the model's edge is excluded with its
    reason, while the file reference the rules read in a SKILL.md stays under the same constraint."""
    from _support import _schema_entry
    from kb_pipeline import discovery
    from kb_pipeline.ontology import entry_model, expand_model
    from test_graph_candidates import harness
    from test_graph_file_type_routes import _model, _rel

    def model(u):
        if u.rel_path == "manual/guide.md":
            return [_model("AlphaTool", "skill"), _model("BetaTool", "skill")], [_rel("AlphaTool", "BetaTool", "references")]
        return [], []

    types = [("skill", "entity"), ("person", "agent")]
    pred = {"name": "references", "description": "One person references another person.", "source_parents": ["agent"],
            "target_parents": ["agent"], "hard": True}
    h = harness(tmp_path, monkeypatch, types=types, extract=model)
    entry = _schema_entry("s1", types, predicates=[pred])
    with db.connect(h.settings.state_db) as con:
        discovery.set_config(con, h.source.kb_id, {"graph_schema_versions": [entry], "graph_schema_active": "s1",
                                                   **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
    h.reload()
    docs = {f"{folder}/SKILL.md": f"---\nname: {name}\n---\n# {name}\nThis skill documents standalone operations.{extra}"
            for folder, name, extra in [("first", "AlphaTool", " See first/run.py."), ("second", "BetaTool", "")]}
    docs["first/run.py"] = "def main():\n    return 1\n"
    docs["manual/guide.md"] = "AlphaTool references BetaTool when the auxiliary mode is enabled."
    for path, body in docs.items():
        f = h.settings.mirror_root / "test" / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body)
    h.set_corpus([(p, p, body) for p, body in docs.items()])
    h.run("v-full")
    g = h.graph("v-full")
    kept = {(r["source"], r["target"]) for r in g["relations"] if r["predicate"] == "references"}
    excluded = {(r["source"], r["target"]) for r in g.get("excluded_relations", []) if r.get("predicate") == "references"}
    assert ("AlphaTool", "BetaTool") in excluded and ("AlphaTool", "BetaTool") not in kept
    assert ("AlphaTool", "first/run.py") in kept               # the file reference the rules read stays
    rule_edge = next(r for r in g["relations"] if (r["source"], r["target"]) == ("AlphaTool", "first/run.py"))
    assert rule_edge.get("rule_edge") and not rule_edge["type_violation"]
    h.q.close()


def test_item7_an_edge_of_a_rule_only_unit_is_a_rule_edge():
    """A code unit's edges (rule rows, not marked rule_record) are rule edges by their unit: kept under a hard
    constraint of the same name, as the rule route's ends kept them before; the same edge from a model is checked."""
    from _support import _unit
    from kb_pipeline.graph.deterministic import TYPES, UPPER
    from kb_pipeline.graph.merge import exclude_hard_violations, merge_extractions

    code, doc = _unit("u1", doc="kb:repo/a.py"), _unit("u2", doc="kb:notes.md", order=1)
    exact = lambda n, t: {"name": n, "type": t, "types": {t: 1}, "mentions": 1, "descriptions": [], "exact": True}
    rows = {"u1": {"entities": [exact("repo/a.py", "module"), exact("repo/b.py", "module")],
                   "relations": [{"source": "repo/a.py", "target": "repo/b.py", "predicate": "imports", "strength": 1.0}]},
            "u2": {"entities": [{"name": "repo/b.py", "type": "module", "types": {"module": 1}, "mentions": 1},
                                {"name": "repo/c.py", "type": "module", "types": {"module": 1}, "mentions": 1}],
                   "relations": [{"source": "repo/b.py", "target": "repo/c.py", "predicate": "imports", "strength": 1.0}]}}
    out = merge_extractions([code, doc], rows, entity_types=TYPES, exact_types=UPPER, rule_units=["u1"])
    edges = {(r["source"], r["target"]): r for r in out["relations"]}
    assert edges[("repo/a.py", "repo/b.py")].get("rule_edge") and not edges[("repo/b.py", "repo/c.py")].get("rule_edge")
    strict = {"imports": ({"agent"}, {"agent"})}
    kept, excluded = exclude_hard_violations(out["relations"], out["entities"], strict, {"imports"})
    assert [(r["source"], r["target"]) for r in kept] == [("repo/a.py", "repo/b.py")]
    assert [(r["source"], r["target"]) for r in excluded] == [("repo/b.py", "repo/c.py")]


from test_correction_records import acmes  # noqa: E402


def _rollback(h, version):
    from kb_pipeline.graph.build import rollback_graph_version
    return rollback_graph_version(h.settings, source_key=h.source.kb_id, source=h.source, graph_version=version,
                                  storage=h.store)


def test_item1_a_rollback_to_an_unpublished_candidate_runs_the_publish_checks(lib):
    """Item 1: the candidate's publish was refused (documents_changed), yet a plain rollback switched to it and
    recorded it published: the live graph typed Acme as the candidate's record said, while the corrections file held
    no record. A rollback to a candidate never published is its publish, checks and records included."""
    import pytest

    candidate(lib, "candidate-A", [RETYPE])
    change_documents(lib)
    with pytest.raises(ValueError, match="documents_changed"):
        publish(lib, "candidate-A")
    with pytest.raises(ValueError, match="documents_changed"):
        _rollback(lib, "candidate-A")
    assert lib.live["version"] == "v1"
    assert record_of(lib, "candidate-A")["intent"]["publish"] is False
    assert api(lib)["records"] == []


def test_item1_a_rollback_to_a_current_candidate_publishes_it_with_its_records(lib):
    candidate(lib, "candidate-A", [RETYPE])
    result = _rollback(lib, "candidate-A")
    assert result["via"] == "candidate_publish" and lib.live["version"] == "candidate-A"
    assert record_of(lib, "candidate-A")["intent"]["publish"] is True
    assert [r["id"] for r in api(lib)["records"]] == ["k1"]
    assert acmes(lib, "candidate-A")[0][1] == "customer"
    # once published it is an ordinary earlier version: rolled back to after v1 again, as before
    _rollback(lib, "v1")
    assert lib.live["version"] == "v1"


def test_item1_an_offline_build_that_is_no_candidate_is_rolled_back_to_as_before(lib):
    """A whole-corpus build made without publishing (graph build --no-activate-aliases) is no governance candidate:
    the rollback switches to it, as it did."""
    lib.run("offline", activate_aliases=False)
    assert lib.live["version"] == "v1"
    result = _rollback(lib, "offline")
    assert "via" not in result and lib.live["version"] == "offline"
    assert record_of(lib, "offline")["intent"]["publish"] is True


def test_item1_an_import_does_not_activate_an_unpublished_candidate(lib, monkeypatch, capsys):
    """graph neo4j-import --graph-version activates the version it imports; on Light nothing else stood in the way."""
    from kb_pipeline import cli

    candidate(lib, "candidate-A", [RETYPE])
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    called = []
    monkeypatch.setattr(cli, "get_storage", lambda *a, **kw: called.append(1))
    assert cli.main(["graph", "neo4j-import", "--source", lib.source.kb_id, "--graph-version", "candidate-A"]) == 1
    captured = capsys.readouterr()
    assert "never published" in captured.err + captured.out
    assert not called and lib.live["version"] == "v1"
    # importing it without activating stays possible
    called.clear()
    monkeypatch.setattr(cli, "get_storage", lambda *a, **kw: type("S", (), {"graph": type("G", (), {
        "import_version": staticmethod(lambda **kw: called.append(kw) or {"ok": True})})()})())
    assert cli.main(["graph", "neo4j-import", "--source", lib.source.kb_id, "--graph-version", "candidate-A",
                     "--no-activate"]) == 0
    assert called and called[0]["activate"] is False


class Stop(BaseException):
    """The process stops here: nothing after it runs, its own undo included."""


def _stop(*a, **kw):
    raise Stop()


def _publish_stopped(lib, monkeypatch, version, at):
    """A publish that stops hard at `at`: "vectors" before the first switch, "graph" between the two switches,
    "record" before the publication is recorded. The publish's own undo does not run, as when the process dies."""
    import pytest
    from kb_pipeline.graph import candidates as cand

    graph_cls = type(lib.store.graph)
    with monkeypatch.context() as m:
        if at == "vectors":
            m.setattr(graph_cls, "activate_vectors", _stop)
        elif at == "graph":
            m.setattr(graph_cls, "activate", _stop)
        else:
            m.setattr(cand, "_register_published", _stop)
        m.setattr(cand, "_switch_back", lambda *a, **kw: False)
        m.setattr(cand, "_take_back_locked", lambda *a, **kw: False)
        m.setattr(cand, "recover_publish", lambda *a, **kw: None)
        with pytest.raises(Stop):
            publish(lib, version)


def _alias_versions(lib):
    from kb_pipeline.graph.candidates import _live_versions
    return _live_versions(lib.store, lib.source.collection)


def _recover(lib):
    from kb_pipeline.graph.candidates import recover_publish
    from kb_pipeline.graph.lock import GraphBuildLock
    guard = GraphBuildLock(lib.settings)
    guard.acquire()
    try:
        return recover_publish(lib.settings, lib.source, lib.store)
    finally:
        guard.release()


def test_item2_a_publish_stopped_at_any_point_is_undone_by_the_next_operation(lib, monkeypatch):
    """Item 2: the publish wrote the corrections file, then switched the vector aliases and the graph, then recorded
    the publication. A process that stopped after the first step left the corrections file with the candidate's
    record while v1 stayed published and the candidate unpublished; nothing put it back. Stopped at each point, the
    next operation finds the publish's record and undoes it; the candidate can be published afterwards."""
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.graph.corrections import corrections_path

    path = corrections_path(lib.settings, lib.source.kb_id)
    original = path.read_bytes()
    for n, at in enumerate(("vectors", "graph", "record")):
        version = f"candidate-{at}"
        candidate(lib, version, [{**RETYPE, "id": f"k{n + 1}"}])
        _publish_stopped(lib, monkeypatch, version, at)
        assert [r["id"] for r in api(lib)["records"]] == [f"k{n + 1}"]          # what a stop left
        assert record_of(lib, version)["intent"]["publish"] is False
        assert publishing_file(lib.settings, lib.source).is_file()
        if at != "vectors":
            assert _alias_versions(lib) == {version}
        if at == "record":
            assert lib.live["version"] == version
        done = _recover(lib)
        assert done["outcome"] == "undone" and done["records_taken_back"] == "file_restored", done
        assert path.read_bytes() == original and api(lib)["records"] == []
        assert _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"
        assert record_of(lib, version)["intent"]["publish"] is False
        assert record_of(lib, version)["publish_interrupted"]["previous"] == "v1"
        assert not publishing_file(lib.settings, lib.source).exists()
    publish(lib, "candidate-record")                    # published again, in full this time
    assert lib.live["version"] == "candidate-record" and [r["id"] for r in api(lib)["records"]] == ["k3"]


def test_item2_a_record_accepted_after_the_stop_stays(lib, monkeypatch):
    """The candidate's records go; a record the corrections API accepted after the stop stays."""
    from test_correction_records import submit

    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    submit(lib, "later", "entity.aliases", [{"name": "Falcon gateway"}], ["Falcon"])
    assert [r["id"] for r in api(lib)["records"]] == ["k1", "later"]
    done = _recover(lib)
    assert done["records_taken_back"] == "records_removed"
    assert [r["id"] for r in api(lib)["records"]] == ["later"]
    assert _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"


def test_item2_the_next_build_recovers_first(lib, monkeypatch):
    """The recovery runs at the start of the next graph operation, here a build."""
    from kb_pipeline.graph.candidates import publishing_file

    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "vectors")
    built = lib.run("v2")
    assert built["recovered_publish"]["outcome"] == "undone"
    assert api(lib)["records"] == [] and not publishing_file(lib.settings, lib.source).exists()
    assert lib.live["version"] == "v2"


def test_item2_a_first_publish_stopped_after_its_switch_is_completed(tmp_path, monkeypatch):
    """With no version before the candidate there is nothing to go back to: once its aliases name it, the stopped
    publish is completed and recorded."""
    from kb_pipeline.graph.corrections import ensure_corrections_file
    from kb_pipeline.storage import get_storage
    from test_graph_candidate_publish import DOCS, TYPES, acme
    from test_graph_candidates import harness

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=acme)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, text) for path, text in DOCS.items()])
    h.store = get_storage(h.settings, vector_client=h.q)
    monkeypatch.setattr(type(h.store.graph), "projection_matches", lambda self, *a: True)
    from kb_pipeline.graph.candidates import write_request
    write_request(h.settings, h.source, "first", [])        # as the console starts a candidate without records
    h.run("first", candidate=True)
    assert record_of(h, "first")["candidate"]["baseline"] is None and h.live["version"] is None
    _publish_stopped(h, monkeypatch, "first", "record")
    done = _recover(h)
    assert done["outcome"] == "completed" and record_of(h, "first")["intent"]["publish"] is True
    assert h.live["version"] == "first"


def test_item2_child_stops_hard_and_another_process_recovers(tmp_path):
    """Codex's case as it ran: a child process exits at the first store switch (os._exit, no undo runs); another
    process opens the files on disk and recovers."""
    import subprocess
    import sys
    from pathlib import Path
    from types import SimpleNamespace as NS

    import yaml
    from kb_pipeline import discovery
    from kb_pipeline.graph.candidates import publishing_file, recover_publish

    meta = tmp_path / "child.json"
    runner = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             f"{Path(__file__).resolve()}::test_item2_child_publish_that_exits",
                             "--basetemp", str(tmp_path / "child-work")], capture_output=True,
                            env={**__import__("os").environ, "CARREL_JOINT_REVIEW_CHILD": str(meta)})
    assert runner.returncode == 86, runner.stdout[-2000:] + runner.stderr[-2000:]
    refs = json.loads(meta.read_text())
    settings = NS(state_db=Path(refs["db"]), graph_work_dir=Path(refs["work"]), mirror_root=Path(refs["mirror"]),
                  corrections_dir=Path(refs["corrections"]), graph_neo4j_import_after_build=True)
    assert [r["id"] for r in yaml.safe_load(Path(refs["yaml"]).read_bytes())["records"]] == ["k1"]   # left by the stop
    with db.connect(settings.state_db) as con:
        source = discovery.source_from_row(settings.mirror_root, con.execute("SELECT * FROM kb_sources").fetchone())
    assert publishing_file(settings, source).is_file()
    activated = []
    store = NS(graph=NS(alias_targets=lambda collection: {}, restore_vectors=lambda previous: None,
                       activate=lambda source, graph_version: activated.append(graph_version)))
    done = recover_publish(settings, source, store)
    assert done["outcome"] == "undone" and done["records_taken_back"] == "file_restored"
    assert (yaml.safe_load(Path(refs["yaml"]).read_bytes()) or {}).get("records") in (None, [])
    assert activated == ["v1"] and not publishing_file(settings, source).exists()
    with db.connect(settings.state_db) as con:
        flags = {v: json.loads(m)["intent"]["publish"] for v, m in con.execute("SELECT graph_version, manifest_json FROM graph_builds")}
    assert flags == {"v1": True, "candidate-crash": False}


def test_item2_child_publish_that_exits(lib, monkeypatch):
    import os

    import pytest
    from kb_pipeline.graph.corrections import corrections_path

    out = os.environ.get("CARREL_JOINT_REVIEW_CHILD")
    if not out:
        pytest.skip("run by test_item2_child_stops_hard_and_another_process_recovers in a child process")
    candidate(lib, "candidate-crash", [RETYPE])
    s = lib.settings
    from pathlib import Path
    Path(out).write_text(json.dumps({"db": str(s.state_db), "work": str(s.graph_work_dir), "mirror": str(s.mirror_root),
                                     "corrections": str(s.corrections_dir),
                                     "yaml": str(corrections_path(s, lib.source.kb_id))}))
    monkeypatch.setattr(type(lib.store.graph), "activate_vectors", lambda *a, **kw: os._exit(86))
    publish(lib, "candidate-crash")


# ── the independent reviews of these fixes ──

def _gc_ready(lib, monkeypatch):
    """The GC's settings and stores in the harness: without the retention settings its steps fail and nothing is
    deleted, which made the first version of the next test pass whatever the GC did (round 2). Neo4j is faked."""
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr("kb_pipeline.maintenance.get_storage", lambda *a, **kw: lib.store)
    monkeypatch.setattr("kb_pipeline.graph.build.get_storage", lambda *a, **kw: lib.store)
    monkeypatch.setattr(type(lib.store.graph), "collect_versions", lambda self, **kw: {"neo4j": "faked"})
    lib.settings.graph_gc_retention_days = 1
    lib.settings.neo4j_graph_retention_days = 1


def test_review_the_nightly_gc_settles_an_interrupted_publish_before_it_deletes(lib, monkeypatch):
    """A publish stopped between the switches (the aliases on the candidate) was taken by the nightly GC for the live
    version: it kept the candidate and deleted v1, the version the recovery puts back. The GC recovers first, and
    deletes nothing of a library whose recovery fails."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.vector.qdrant import graph_collection_name

    _gc_ready(lib, monkeypatch)
    v1 = graph_collection_name(lib.source.collection, "entity", "v1")
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    with monkeypatch.context() as m:        # unsettled, the GC takes the candidate for live and v1 for superseded
        m.setattr(cand, "publish_pending", lambda *a, **kw: False)
        dry = maintenance.graph_gc(lib.settings, keep_latest=1, dry_run=True)
    assert dry["sources"][lib.source.kb_id]["active_graph_version"] == "candidate-A"
    assert v1 in {d["collection"] for d in dry["sources"][lib.source.kb_id]["graph_gc"]["deleted"]}
    with monkeypatch.context() as m:
        m.setattr(cand, "_recover", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Neo4j is not up yet")))
        out = maintenance.graph_gc(lib.settings, keep_latest=1)
    assert "not recovered, nothing deleted" in out["errors"][lib.source.kb_id][0]
    assert lib.source.kb_id not in out["sources"]
    assert lib.store.graph.vector_exists(v1) and publishing_file(lib.settings, lib.source).exists()
    out = maintenance.graph_gc(lib.settings, keep_latest=1)
    assert out["recovered_publishes"][lib.source.kb_id]["outcome"] == "undone"
    assert out["sources"][lib.source.kb_id]["active_graph_version"] == "v1" and not out["errors"]
    assert lib.store.graph.vector_exists(v1)
    assert _alias_versions(lib) == {"v1"} and api(lib)["records"] == []


def test_review_a_switch_that_took_effect_though_its_call_failed_is_undone(lib, monkeypatch):
    """activate_vectors moved the aliases and then raised (a lost reply): the publish's own undo thought nothing had
    moved and cleared its record, leaving the aliases on the unpublished candidate. The failed publish now ends with
    the check of the real pointers against its record."""
    import pytest
    from kb_pipeline.graph.candidates import publishing_file

    graph_cls = type(lib.store.graph)
    real = graph_cls.activate_vectors

    def switched_then_lost(self, **kw):
        real(self, **kw)
        raise RuntimeError("the reply was lost")

    candidate(lib, "candidate-A", [RETYPE])
    with monkeypatch.context() as m:
        m.setattr(graph_cls, "activate_vectors", switched_then_lost)
        with pytest.raises(RuntimeError, match="reply was lost"):
            publish(lib, "candidate-A")
    assert _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"
    assert api(lib)["records"] == [] and not publishing_file(lib.settings, lib.source).exists()
    assert record_of(lib, "candidate-A")["intent"]["publish"] is False


def _first_publish_lib(tmp_path, monkeypatch):
    from kb_pipeline.graph.corrections import ensure_corrections_file
    from kb_pipeline.storage import get_storage
    from test_graph_candidate_publish import DOCS, TYPES, acme
    from test_graph_candidates import harness

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=acme)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, text) for path, text in DOCS.items()])
    h.store = get_storage(h.settings, vector_client=h.q)
    monkeypatch.setattr(type(h.store.graph), "projection_matches", lambda self, *a: True)
    deactivated = []
    monkeypatch.setattr("kb_pipeline.graph.neo4j_import.deactivate_neo4j_graph_version",
                        lambda settings, *, source: deactivated.append(source.kb_id) or h.live.update(version=None))
    h.deactivated = deactivated
    from kb_pipeline.graph.candidates import write_request
    write_request(h.settings, h.source, "first", [])        # as the console starts a candidate without records
    h.run("first", candidate=True)
    return h


def test_review_a_first_publish_that_fails_at_its_record_takes_the_graph_down_again(tmp_path, monkeypatch):
    """No version before the candidate: both switches went through, recording the publication failed. The aliases
    went back to none, but the graph kept naming the unpublished candidate while the recovery said undone."""
    import pytest
    from kb_pipeline.graph import candidates as cand

    h = _first_publish_lib(tmp_path, monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(cand, "_register_published", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("database is locked")))
        with pytest.raises(RuntimeError, match="database is locked"):
            publish(h, "first")
    # taken down by the publish's own undo, and again (harmlessly) by the recovery that checks it against the record
    assert _alias_versions(h) == set() and set(h.deactivated) == {h.source.kb_id} and h.live["version"] is None
    assert record_of(h, "first")["intent"]["publish"] is False


def test_review_a_recovery_that_completes_the_candidate_answers_its_publish(tmp_path, monkeypatch):
    """The recovery inside a publish of X completed X: the publish answers so instead of refusing X as no candidate."""
    h = _first_publish_lib(tmp_path, monkeypatch)
    _publish_stopped(h, monkeypatch, "first", "record")
    done = publish(h, "first")
    assert done["steps"] == ["recovered"] and done["recovered"]["outcome"] == "completed"
    assert h.live["version"] == "first" and record_of(h, "first")["intent"]["publish"] is True


def test_review_a_rollback_to_the_version_the_recovery_put_back(lib, monkeypatch):
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    done = _rollback(lib, "v1")
    assert done["steps"] == ["recovered"] and done["recovered"]["outcome"] == "undone"
    assert _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"


def test_review_an_unreadable_publish_record_blocks_with_its_path_but_not_the_deletion(lib, monkeypatch):
    import pytest
    from kb_pipeline import maintenance
    from kb_pipeline.graph.candidates import publishing_file

    record = publishing_file(lib.settings, lib.source)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("{ not json")
    candidate(lib, "candidate-A", [RETYPE]) if False else None
    with pytest.raises(RuntimeError, match=str(record)):
        _rollback(lib, "v1")
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", lambda *a, **kw: {})
    result = maintenance.delete_graph_now(lib.settings, kb_id=lib.source.kb_id)
    assert not result.get("errors") and result["interrupted_publish"]["outcome"] == "unreadable_record_removed"
    assert not record.exists()


def test_review_a_candidate_build_that_never_got_its_record_withdraws_its_request(lib):
    """The scheduler took the build lock between the console's check and the build's start: the build stopped before
    it wrote its build record, and its request kept its ids with no candidate to see. A candidate that has a record
    keeps its request (for a resume)."""
    import pytest
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids, withdraw_request, write_request
    from kb_pipeline.graph.lock import GraphBuildLock
    from kb_server import governance

    state = api(lib)
    payload = {**RETYPE, "base_graph_version": state["last_build_version"], "submitted_by": "reviewer",
               "evidence": ["document:test"], "library_identity": state["identity"]}
    write_request(lib.settings, lib.source, "candidate-late", governance.candidate_records(lib.settings, lib.source.kb_id, [payload]))
    held = GraphBuildLock(lib.settings)
    held.acquire()
    try:
        with pytest.raises(RuntimeError, match="lock"):
            lib.run("candidate-late", candidate=True)
    finally:
        held.release()
    assert not candidate_file(lib.settings, lib.source, "candidate-late").exists()
    assert "k1" not in candidate_ids(lib.settings, lib.source)
    candidate(lib, "candidate-A", [RETYPE])
    assert not withdraw_request(lib.settings, lib.source, "candidate-A")
    assert candidate_file(lib.settings, lib.source, "candidate-A").exists()


def test_review_adopt_current_settles_an_interrupted_publish_first(lib, monkeypatch):
    """adopt-current took no lock and recorded what the aliases named, an unpublished candidate in the middle of a
    stopped publish, as the live version; the recovery then put the stores back on v1 under it."""
    from kb_pipeline.graph.build import adopt_current_graph

    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    assert _alias_versions(lib) == {"candidate-A"}
    monkeypatch.setattr("kb_pipeline.graph.build.get_storage", lambda *a, **kw: lib.store)
    adopted = adopt_current_graph(lib.settings, source_key=lib.source.kb_id, source=lib.source)
    assert adopted["graph_version"] == "v1"
    assert record_of(lib, "candidate-A")["intent"]["publish"] is False and api(lib)["records"] == []


def test_review_the_combined_name_split_keeps_the_rule_mark_and_the_documents():
    """Splitting "Zeta/Beacon" made two edges land on one key; that merge dropped the rule mark (the only exemption
    left) and the second edge's documents, which a document's status reads."""
    from kb_pipeline.graph.merge import dissolve_combined_names

    def ent(key, title):
        return {"key": key, "title": title, "type": "product", "upper": "entity", "scope": "", "unit_ids": [], "doc_ids": [],
                "descriptions": [], "description_sources": [], "aliases": [], "frequency": 1}

    def rel(src, dst, doc, **kw):
        return {"source_key": src, "target_key": dst, "source": src, "target": dst, "predicate": "depends_on",
                "directed": True, "unit_ids": [doc], "doc_ids": [doc], "strength_sum": 1.0, "evidence": 1,
                "descriptions": [], "description_sources": [], "type_violation": False, "boilerplate": False, **kw}

    entities = [ent("zeta/beacon", "Zeta/Beacon"), ent("zeta", "Zeta"), ent("beacon", "Beacon"), ent("requests", "requests")]
    for first_rule in (False, True):
        relations = [rel("zeta/beacon", "requests", "d-model", type_violation=True),
                     rel("zeta", "requests", "d-rule", rule_edge=True)]
        if first_rule:
            relations.reverse()
        _, out, n = dissolve_combined_names([dict(e) for e in entities], relations)
        edge = next(r for r in out if (r["source_key"], r["target_key"]) == ("zeta", "requests"))
        assert n == 1 and edge.get("rule_edge") and not edge["type_violation"], first_rule
        assert sorted(edge["doc_ids"]) == ["d-model", "d-rule"]
        # its sibling from the same combined edge keeps its own documents (round 2: the rows shared one list)
        beacon = next(r for r in out if (r["source_key"], r["target_key"]) == ("beacon", "requests"))
        assert beacon["doc_ids"] == ["d-model"] and not beacon.get("rule_edge"), first_rule


def test_review_the_label_set_decides_a_model_edge_whatever_files_the_library_has(tmp_path, monkeypatch):
    """The soft flag of a model edge with a predicate the rule route also has (references, imports...) was checked
    against the rule route's ends in any library with code, configuration or structured Markdown, and against the
    label set's elsewhere. The label set's ends now decide; the rule route's apply to its own predicates only."""
    from kb_pipeline.graph.build import graph_paths  # noqa: F401
    from test_graph_candidates import harness
    from test_graph_file_type_routes import _model, _rel

    def model(u):
        if u.rel_path == "notes/a.md":
            return [_model("Alice Chen", "person"), _model("Q3 report", "product")], [_rel("Alice Chen", "Q3 report", "references")]
        return [], []

    results = {}
    for with_skill in (False, True):
        h = harness(tmp_path / str(with_skill), monkeypatch, types=[("person", "agent"), ("product", "entity")], extract=model)
        docs = {"notes/a.md": "Alice Chen references the Q3 report."}
        if with_skill:
            docs["skills/demo/SKILL.md"] = "---\nname: demo\n---\n# Demo\n"
        for p, body in docs.items():
            f = h.settings.mirror_root / "test" / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(body)
        h.set_corpus([(p, p, body) for p, body in docs.items()])
        h.run("v1")
        edge = next(r for r in h.graph("v1")["relations"] if r["predicate"] == "references" and r["source"] == "Alice Chen")
        results[with_skill] = edge["type_violation"]
        h.q.close()
    assert results[False] == results[True]


def test_review_rows_kept_beside_the_graph_carry_no_description_also(tmp_path, monkeypatch):
    """Excluded edges and rejected entities kept their description_also (the filter runs on kept rows only)."""
    from kb_pipeline.graph.descriptions import add_description

    row = {}
    add_description(row, "x", {"rel_path": "a"})
    add_description(row, "x", {"rel_path": "b"})
    assert row["description_also"] == [[{"rel_path": "b"}]]
    at = {}
    slot = {}
    for i in range(3):
        add_description(slot, f"t{i % 2}", {"rel_path": str(i)}, at=at)
    assert slot["descriptions"] == ["t0", "t1"] and slot["description_also"] == [[{"rel_path": "2"}], []]


# ── round 2 of the independent reviews ──

def test_review_round2_without_a_graph_projection_the_undo_leaves_neo4j_alone(tmp_path, monkeypatch):
    """Undoing a first publish took the graph down through Neo4j even where no graph projection is configured: there
    that call fails, and every later build, publish and rollback of the library stopped at the recovery. Without a
    projection the aliases are all a publish switches, as retiring a graph already reads it."""
    from kb_pipeline.graph.candidates import publishing_file

    h = _first_publish_lib(tmp_path, monkeypatch)
    h.settings.graph_neo4j_import_after_build = False
    monkeypatch.setattr("kb_pipeline.graph.neo4j_import.deactivate_neo4j_graph_version",
                        lambda settings, *, source: (_ for _ in ()).throw(ConnectionError("no Neo4j here")))
    monkeypatch.setattr("kb_pipeline.graph.neo4j_import.activate_neo4j_graph_version",
                        lambda settings, **kw: (_ for _ in ()).throw(ConnectionError("no Neo4j here")))
    _publish_stopped(h, monkeypatch, "first", "vectors")
    done = _recover(h)
    assert done["outcome"] == "undone" and "graph_deactivated" not in done
    assert not publishing_file(h.settings, h.source).exists() and _alias_versions(h) == set()
    published = publish(h, "first")                  # nothing left in the way
    assert published["steps"] == ["activate_vectors", "record"] and _alias_versions(h) == {"first"}
    assert record_of(h, "first")["intent"]["publish"] is True


def test_review_round2_kb_reset_takes_an_interrupted_publishs_records_out(lib, monkeypatch):
    """kb reset removed the record of an interrupted publish without undoing it: the candidate's records stayed in the
    corrections file, which a reset keeps, and the next build applied them. The graph side is torn down under the
    build lock now, as deleting a graph or a library does, so a reset also waits for a running build or publish."""
    from kb_pipeline import cli, maintenance
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.graph.corrections import corrections_path
    from kb_pipeline.graph.lock import GraphBuildLock

    path = corrections_path(lib.settings, lib.source.kb_id)
    original = path.read_bytes()
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    assert [r["id"] for r in api(lib)["records"]] == ["k1"]
    lib.settings.cache_dir = lib.settings.runtime_dir / "cache"
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    monkeypatch.setattr(cli, "qdrant_client", lambda *a, **kw: lib.q)
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", lambda *a, **kw: {})
    reset = ["reset", "--source", lib.source.kb_id, "--yes", "--keep-collection"]
    held = GraphBuildLock(lib.settings)
    held.acquire()
    try:
        assert cli.main(reset) == 2                                   # a build or publish runs: nothing is reset
    finally:
        held.release()
    assert publishing_file(lib.settings, lib.source).exists() and record_of(lib, "v1")
    assert cli.main(reset) == 0
    assert path.read_bytes() == original and not publishing_file(lib.settings, lib.source).exists()


def test_review_round2_deleting_the_graph_undoes_the_publish_inside_the_shared_teardown(lib, monkeypatch):
    """The undo moved into the teardown every deletion shares (graph, library, reset); its entry reports it."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph.corrections import corrections_path

    path = corrections_path(lib.settings, lib.source.kb_id)
    original = path.read_bytes()
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "record")
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", lambda *a, **kw: {})
    result = maintenance.delete_graph_now(lib.settings, kb_id=lib.source.kb_id)
    assert not result["errors"] and result["interrupted_publish"]["records_taken_back"] == "file_restored"
    assert path.read_bytes() == original


def test_review_round2_a_failed_first_publish_that_its_own_recovery_completed_answers_published(tmp_path, monkeypatch):
    """A first publish whose record failed while neither undo took (the aliases stayed on it): the recovery that ends
    the failed publish completed it, and the caller was still told that it failed."""
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import publishing_file

    h = _first_publish_lib(tmp_path, monkeypatch)
    real, calls = cand._register_published, []

    def locked_once(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return real(*a, **kw)

    with monkeypatch.context() as m:
        m.setattr(cand, "_register_published", locked_once)
        m.setattr(cand, "_switch_back", lambda *a, **kw: False)            # Qdrant did not answer
        done = publish(h, "first")
    assert done["steps"][-1] == "recovered" and done["recovered_after_failure"]["outcome"] == "completed"
    assert "database is locked" in done["error_before_recovery"]
    assert h.live["version"] == "first" and _alias_versions(h) == {"first"}
    assert record_of(h, "first")["intent"]["publish"] is True and not publishing_file(h.settings, h.source).exists()


def _recorded_then(exc):
    from kb_pipeline.graph import candidates as cand
    real = cand._register_published

    def register(*a, **kw):
        real(*a, **kw)
        raise exc
    return register


def test_review_round2_an_error_after_the_publication_was_recorded_leaves_it_published(lib, monkeypatch):
    """An error after the publication was recorded (here as the record's connection closes) made the publish switch the
    stores back and take its records out; its recovery then found the build record saying published and only cleared
    the record of the publish: the stores were on v1 under a build record naming the candidate."""
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import publishing_file

    candidate(lib, "candidate-A", [RETYPE])
    with monkeypatch.context() as m:
        m.setattr(cand, "_register_published", _recorded_then(RuntimeError("connection reset")))
        done = publish(lib, "candidate-A")
    assert done["steps"][-1] == "record" and "connection reset" in done["error_after_record"]
    assert _alias_versions(lib) == {"candidate-A"} and lib.live["version"] == "candidate-A"
    assert [r["id"] for r in api(lib)["records"]] == ["k1"] and record_of(lib, "candidate-A")["intent"]["publish"] is True
    assert not publishing_file(lib.settings, lib.source).exists()


def test_review_round2_a_stop_after_the_publication_was_recorded_leaves_it_published(lib, monkeypatch):
    import pytest
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import publishing_file

    candidate(lib, "candidate-A", [RETYPE])
    with monkeypatch.context() as m:
        m.setattr(cand, "_register_published", _recorded_then(Stop()))
        with pytest.raises(Stop):
            publish(lib, "candidate-A")
    assert _alias_versions(lib) == {"candidate-A"} and lib.live["version"] == "candidate-A"
    assert [r["id"] for r in api(lib)["records"]] == ["k1"] and record_of(lib, "candidate-A")["intent"]["publish"] is True
    assert not publishing_file(lib.settings, lib.source).exists()


def test_review_round2_when_the_build_record_cannot_be_read_the_failed_publish_is_left_to_the_recovery(lib, monkeypatch):
    """Whether the publication was recorded cannot be read: undoing could put the stores back under a record that says
    published, so nothing is undone and the record of the publish stays for the next operation."""
    import pytest
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import publishing_file

    candidate(lib, "candidate-A", [RETYPE])
    with monkeypatch.context() as m:
        m.setattr(cand, "_publish_recorded", lambda *a, **kw: None)
        m.setattr(type(lib.store.graph), "activate", lambda self, **kw: (_ for _ in ()).throw(RuntimeError("Neo4j went away")))
        with pytest.raises(RuntimeError, match="Neo4j went away") as raised:
            publish(lib, "candidate-A")
    assert any("cannot be read" in note for note in raised.value.__notes__)
    assert publishing_file(lib.settings, lib.source).exists() and _alias_versions(lib) == {"candidate-A"}
    done = _recover(lib)
    assert done["outcome"] == "undone" and _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"
    assert api(lib)["records"] == []


def test_review_round2_the_manual_gcs_settle_an_interrupted_publish_first(lib, monkeypatch):
    """qdrant-graph-gc and neo4j-graph-gc did not look for an interrupted publish, so the version before it could be
    taken for an old one. They run under the build lock now, recover first, and leave a library out of the round when
    its recovery fails (and out of a dry run while it is pending)."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import publishing_file

    _gc_ready(lib, monkeypatch)
    monkeypatch.setattr(maintenance, "service_busy", lambda settings: (False, []))
    seen = {"vectors": [], "versions": []}
    graph_cls = type(lib.store.graph)
    monkeypatch.setattr(graph_cls, "collect_vectors",
                        lambda self, **kw: seen["vectors"].append(list(kw["source_collections"])) or {})
    monkeypatch.setattr(graph_cls, "collect_versions",
                        lambda self, **kw: seen["versions"].append([s.kb_id for s in kw["sources"]]) or {})
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    with monkeypatch.context() as m:
        m.setattr(cand, "_recover", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Neo4j is not up yet")))
        vectors = maintenance.qdrant_graph_collection_gc(lib.settings, retention_days=1)
        versions = maintenance.neo4j_graph_gc(lib.settings, retention_days=1)
    assert seen == {"vectors": [[]], "versions": [[]]}
    assert "not recovered" in vectors["interrupted_publishes"][lib.source.kb_id]["left_out"]
    assert "not recovered" in versions["interrupted_publishes"][lib.source.kb_id]["left_out"]
    dry = maintenance.qdrant_graph_collection_gc(lib.settings, retention_days=1, dry_run=True)
    assert seen["vectors"][-1] == [] and "pending" in dry["interrupted_publishes"][lib.source.kb_id]["left_out"]
    assert publishing_file(lib.settings, lib.source).exists() and _alias_versions(lib) == {"candidate-A"}
    out = maintenance.neo4j_graph_gc(lib.settings, retention_days=1)
    assert out["interrupted_publishes"][lib.source.kb_id]["outcome"] == "undone"
    assert seen["versions"][-1] == [lib.source.kb_id]
    assert _alias_versions(lib) == {"v1"} and api(lib)["records"] == []
    assert not publishing_file(lib.settings, lib.source).exists()


# ── round 3 of the independent reviews ──

def _neo4j_dropped_with_the_graph(monkeypatch, h):
    """The harness's fake Neo4j activates any version; once the teardown dropped the projection, activating one fails
    as activate_neo4j_graph_version does (reviewer C's probe). Returns the fake projection drop."""
    from kb_pipeline.graph import neo4j_import as ni
    dropped = {"yes": False}

    def drop(*a, **kw):
        dropped["yes"] = True
        return {}

    def activate(settings, *, source, graph_version):
        if dropped["yes"]:
            raise RuntimeError(f"cannot activate missing Neo4j graph version: {source.kb_id}:{graph_version}")
        h.live["version"] = graph_version
        return {"active": graph_version}

    monkeypatch.setattr(ni, "activate_neo4j_graph_version", activate)
    return drop


def _busy_once(monkeypatch):
    """Taking the candidate's records out of the corrections file fails once, as on a database busy past its
    timeout."""
    from kb_pipeline.graph import candidates as cand
    real, calls = cand._take_back_ids, []

    def busy_once(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("database is locked")
        return real(*a, **kw)

    monkeypatch.setattr(cand, "_take_back_ids", busy_once)


def test_review_round3_a_graph_deletion_whose_undo_fails_deletes_nothing_of_the_graph(lib, monkeypatch):
    """The undo inside the shared teardown failed and the teardown went on: the stores and the build records went,
    the record of the publish stayed, and every later build failed on putting back a version that was gone; only
    another teardown settled it. Now nothing of the graph is deleted: the next operation recovers as after any stop,
    and the deletion can be retried."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.graph.corrections import corrections_path
    from kb_pipeline.vector.qdrant import graph_collection_name

    path = corrections_path(lib.settings, lib.source.kb_id)
    original = path.read_bytes()
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", _neo4j_dropped_with_the_graph(monkeypatch, lib))
    with monkeypatch.context() as m:
        _busy_once(m)
        result = maintenance.delete_graph_now(lib.settings, kb_id=lib.source.kb_id)
    assert "nothing of the graph was deleted" in result["errors"][0] and not result["graph_enabled_cleared"]
    assert result.get("teardown_stopped") and publishing_file(lib.settings, lib.source).exists()
    assert record_of(lib, "v1")["intent"]["publish"] is True
    assert lib.store.graph.vector_exists(graph_collection_name(lib.source.collection, "entity", "v1"))
    done = _recover(lib)                          # the next graph operation recovers, as after any stop
    assert done["outcome"] == "undone" and path.read_bytes() == original
    assert _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"
    again = maintenance.delete_graph_now(lib.settings, kb_id=lib.source.kb_id)       # and the deletion is retried
    assert not again["errors"] and again["graph_enabled_cleared"]
    assert not publishing_file(lib.settings, lib.source).exists()


def test_review_round3_a_reset_whose_undo_fails_leaves_the_library_as_it_was(lib, monkeypatch):
    """kb reset under the same failure: the library is left as it was, its own state included, the reset exits 1, and
    rerun once the undo can be done it resets the library and undoes the publish."""
    from kb_pipeline import cli, maintenance
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.graph.corrections import corrections_path

    path = corrections_path(lib.settings, lib.source.kb_id)
    original = path.read_bytes()
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    with db.connect(lib.settings.state_db) as con:
        con.execute("INSERT INTO jobs (job_id, kb_id, collection, job_type, status, created_at, updated_at) "
                    "VALUES ('parse-1', ?, ?, 'parse', 'done', 0, 0)", (lib.source.kb_id, lib.source.collection))
        con.commit()
    lib.settings.cache_dir = lib.settings.runtime_dir / "cache"
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    monkeypatch.setattr(cli, "qdrant_client", lambda *a, **kw: lib.q)
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", _neo4j_dropped_with_the_graph(monkeypatch, lib))
    reset = ["reset", "--source", lib.source.kb_id, "--yes", "--keep-collection"]
    with monkeypatch.context() as m:
        _busy_once(m)
        assert cli.main(reset) == 1
    with db.connect(lib.settings.state_db) as con:
        assert db.kb_state_counts(con, lib.source.kb_id)["jobs"] == 1          # its own state untouched
    assert publishing_file(lib.settings, lib.source).exists() and record_of(lib, "v1")["intent"]["publish"] is True
    assert cli.main(reset) == 0
    assert path.read_bytes() == original and not publishing_file(lib.settings, lib.source).exists()
    with db.connect(lib.settings.state_db) as con:
        assert db.kb_state_counts(con, lib.source.kb_id)["jobs"] == 0


# ── round 4 of the independent reviews ──

def _kb_delete_ready(lib, monkeypatch):
    """The library deletion's outside services faked (reviewer C's set-up)."""
    from kb_pipeline import maintenance, search_fts
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", lambda *a, **kw: {})
    monkeypatch.setattr(search_fts, "delete_collection", lambda *a, **kw: {"deleted": True})
    lib.settings.cache_dir = lib.settings.runtime_dir / "cache"
    lib.settings.opensearch_url = "unused"


def _delete_library(lib):
    """What the console's library deletion and the retention GC do: the row marked deleting, then the hard delete
    under the build lock."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph.lock import GraphBuildLock
    errors: list[str] = []
    guard = GraphBuildLock(lib.settings)
    guard.acquire()
    try:
        with db.connect(lib.settings.state_db) as con:
            con.execute("UPDATE kb_sources SET status='inactive', inactive_reason='deleting', inactive_at=1 WHERE kb_id=?",
                        (lib.source.kb_id,))
            con.commit()
            entry = maintenance._hard_delete_kb(lib.settings, con, kb_id=lib.source.kb_id,
                                                collection=lib.source.collection, errors=errors)
            con.commit()
    finally:
        guard.release()
    return entry, errors


def test_review_round4_a_library_deletion_is_not_held_up_by_the_corrections_file_it_removes(lib, monkeypatch):
    """The undo parses the corrections file; one that does not parse (a hand edit) made it fail on every try, so the
    library's deletion stopped each round and never completed, its whole graph side kept -- though deleting the
    library removes that file anyway. When the library goes, a failed undo only removes the record."""
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.graph.corrections import corrections_path
    from kb_pipeline.vector.qdrant import graph_collection_name

    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    _kb_delete_ready(lib, monkeypatch)
    path = corrections_path(lib.settings, lib.source.kb_id)
    path.write_text(path.read_text() + "\nmerge: [unclosed\n")                  # a hand edit that does not parse
    entry, errors = _delete_library(lib)
    assert not errors and entry["forgotten"] and not entry.get("teardown_stopped")
    assert entry["interrupted_publish"]["outcome"] == "record_removed_with_the_library"
    assert not publishing_file(lib.settings, lib.source).exists() and not path.exists()
    assert not lib.store.graph.vector_exists(graph_collection_name(lib.source.collection, "entity", "v1"))
    with db.connect(lib.settings.state_db) as con:
        assert con.execute("SELECT COUNT(*) FROM graph_builds").fetchone()[0] == 0


def test_review_round4_a_library_deletion_still_undoes_when_it_can(lib, monkeypatch):
    """With a corrections file that parses, the undo runs as for the other deletions (the records go before the file
    does, in case the deletion stops later and the file stays a while)."""
    from kb_pipeline.graph.candidates import publishing_file

    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    _kb_delete_ready(lib, monkeypatch)
    entry, errors = _delete_library(lib)
    assert not errors and entry["forgotten"] and entry["interrupted_publish"]["outcome"] == "undone"
    assert not publishing_file(lib.settings, lib.source).exists()


def test_review_round4_neo4j_delete_settles_an_interrupted_publish_first(lib, monkeypatch, capsys):
    """graph neo4j-delete deleted a Neo4j version with no lock and no recovery: deleting the version a pending record
    would put back left a record no later operation could settle. It runs under the build lock now and recovers
    first; while a build or a publish holds the lock it refuses."""
    from kb_pipeline import cli
    from kb_pipeline.graph.candidates import publishing_file
    from kb_pipeline.graph.corrections import corrections_path
    from kb_pipeline.graph.lock import GraphBuildLock

    path = corrections_path(lib.settings, lib.source.kb_id)
    original = path.read_bytes()
    candidate(lib, "candidate-A", [RETYPE])
    _publish_stopped(lib, monkeypatch, "candidate-A", "graph")
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    monkeypatch.setattr(cli, "get_storage", lambda *a, **kw: lib.store)
    deleted = []
    monkeypatch.setattr(cli, "delete_neo4j_graph_version", lambda settings, *, source, graph_version, dry_run:
                        deleted.append((graph_version, publishing_file(settings, source).exists())) or {"nodes": 0})
    command = ["graph", "neo4j-delete", "--source", lib.source.kb_id, "--graph-version", "candidate-A"]
    held = GraphBuildLock(lib.settings)
    held.acquire()
    try:
        assert cli.main(command) == 1 and "lock" in capsys.readouterr().err
    finally:
        held.release()
    assert deleted == [] and publishing_file(lib.settings, lib.source).exists()
    assert cli.main(command) == 0
    assert deleted == [("candidate-A", False)]                 # deleted after the record was settled
    assert path.read_bytes() == original and _alias_versions(lib) == {"v1"} and lib.live["version"] == "v1"


# ── round 5 of the independent reviews ──

def test_review_round5_light_neo4j_delete_settles_an_interrupted_publish_first(tmp_path, monkeypatch, capsys):
    """On a real Light store graph neo4j-delete took its own branch, which neither took the build lock nor recovered
    first: with a publish stopped after its single switch (graph_active on the candidate), v1 was not the active
    version and was deleted, and the record that puts v1 back could never be settled (reviewer C's probe). Both stores
    go through the same guard now: refused while the lock is held; otherwise the publish is undone first, after which
    v1 is the active version again and is not deleted."""
    import pytest
    pytest.importorskip("lancedb")
    pytest.importorskip("duckdb")
    from contextlib import ExitStack
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    from _support import _schema_entry
    from kb_pipeline import cli, discovery
    from kb_pipeline.graph import build
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.corrections import corrections_path, ensure_corrections_file
    from kb_pipeline.graph.extract import ExtractionResult
    from kb_pipeline.graph.llm import ChatClient, LLMSpec
    from kb_pipeline.graph.lock import GraphBuildLock
    from kb_pipeline.ontology import entry_model, expand_model
    from kb_pipeline.pipeline import parse_job, worker
    from kb_pipeline.storage import get_storage
    from kb_server import governance
    from test_scanner_worker import _parse_harness

    original_parse = parse_job._parse_blocks
    text = "# Synthetic products\n\nORION operates beside VEGA. Both products require an annual seal inspection."
    spec = LLMSpec(name="fixture", base_url="http://unused", api_key="", model_id="fixture", protocol="openai")

    class Extractor:
        fingerprint = "storage-contract-v1"
        max_tokens = 100

        def __init__(self, *args, **kwargs):
            pass

        def extract(self, unit):
            return ExtractionResult(unit_id=unit.unit_id, entities=[
                {"name": name, "type": "product", "types": {"product": 1}, "mentions": 1, "descriptions": [unit.text]}
                for name in ("ORION", "VEGA")], relations=[
                    {"source": "ORION", "target": "VEGA", "type": "related_to", "description": unit.text, "weight": 1}],
                calls=1, stats={"unit_kind": "body"})

    monkeypatch.setenv("KB_GRAPH_VIEWS_NO_NARRATE", "1")
    monkeypatch.setattr(build, "GraphExtractor", Extractor)
    monkeypatch.setattr(build, "resolve_llm_specs", lambda *a, **kw: {"extract": spec, "summarize": spec})
    monkeypatch.setattr(build, "graph_embedder", lambda *a, **kw: NS(embed=lambda texts: [[1., 0., 0., 0.] for _ in texts]))
    monkeypatch.setattr(build, "_phase_retry_config", lambda: {"retries": 1, "backoff": 0})
    monkeypatch.setattr(ChatClient, "chat", lambda *a, **kw: "1. no\n2. no\n3. no")
    with _parse_harness(str(tmp_path), text=text) as h, ExitStack() as stack:
        stack.enter_context(patch.object(parse_job, "_parse_blocks", original_parse))
        settings = h.settings
        settings.storage_backend, settings.storage_root = "light", tmp_path / "storage"
        settings.vlm_temperature, settings.vlm_top_p, settings.vlm_max_tokens, settings.vlm_structured_output = .1, .8, 64, True
        settings.runtime_dir, settings.graph_work_dir = tmp_path / "runtime", tmp_path / "graph"
        settings.corrections_dir = tmp_path / "corrections"
        settings.graph_neo4j_import_after_build, settings.graph_neo4j_import_batch_size = True, 32
        settings.graph_llm_timeout_seconds, settings.graph_llm_concurrency, settings.graph_circuit_fails = 2, 1, 0
        entry = _schema_entry("s1", ["product"])
        discovery.set_config(h.con, h.kb_id, {
            "graph_enabled": True, "graph_schema_versions": [entry], "graph_schema_active": "s1",
            **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
        h.con.commit()
        assert worker.run_once(h.con, settings=settings).startswith("parse-done:")
        h.con.commit()
        source = discovery.enrolled_sources(settings.state_db, settings.mirror_root)[h.kb_id]
        settings.sources = {h.kb_id: source}
        ensure_corrections_file(settings, h.kb_id, folder="test", fresh=True)
        path = corrections_path(settings, h.kb_id)
        original = path.read_bytes()
        store = get_storage(settings)
        build.build_graph(settings, source_key=h.kb_id, source=source, graph_version="v1", run_gc=False)
        state = governance.corrections(settings, h.kb_id)
        records = governance.candidate_records(settings, h.kb_id, [{
            "id": "a1", "action": "entity.aliases", "targets": [{"name": "ORION"}], "value": ["Orion-7"],
            "base_graph_version": "v1", "submitted_by": "reviewer", "evidence": ["document:synthetic"],
            "library_identity": state["identity"]}])
        cand.write_request(settings, source, "c1", records)
        build.build_graph(settings, source_key=h.kb_id, source=source, graph_version="c1", candidate=True)
        with ExitStack() as stopped:                    # stopped after the single switch, before the record
            stopped.enter_context(patch.object(cand, "_register_published", _stop))
            stopped.enter_context(patch.object(cand, "_switch_back", lambda *a, **kw: False))
            stopped.enter_context(patch.object(cand, "_take_back_locked", lambda *a, **kw: False))
            stopped.enter_context(patch.object(cand, "recover_publish", lambda *a, **kw: None))
            with pytest.raises(Stop):
                cand.publish_candidate(settings, source_key=h.kb_id, source=source, graph_version="c1", storage=store)
        assert store.graph.stats(source.kb_id)[0] == "c1" and cand.publishing_file(settings, source).exists()
        monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: settings)
        delete_v1 = ["graph", "neo4j-delete", "--source", h.kb_id, "--graph-version", "v1"]
        held = GraphBuildLock(settings)
        held.acquire()
        try:
            assert cli.main(delete_v1) == 1 and "lock" in capsys.readouterr().err      # a build or publish runs
        finally:
            held.release()
        assert cand.publishing_file(settings, source).exists()
        assert cli.main(delete_v1) == 1 and "cannot delete the active graph version" in capsys.readouterr().err
        assert store.graph.stats(source.kb_id)[0] == "v1" and not cand.publishing_file(settings, source).exists()
        assert path.read_bytes() == original                                         # the publish was undone first
        assert cli.main(["graph", "neo4j-delete", "--source", h.kb_id, "--graph-version", "c1"]) == 0
        assert store.graph.stats(source.kb_id)[0] == "v1"


# ── round 6 of the independent reviews ──

def test_review_round6_a_candidate_pruned_by_the_gc_takes_its_request_along(lib, monkeypatch):
    """An unpublished candidate outside the keep window lost its collections and its build record to the version GC,
    but its request file stayed: its record ids stayed taken with no candidate to see -- item 6's symptom, reached
    through the GC (reviewer C's probe). The request goes with the record now; a candidate whose record is kept keeps
    its request."""
    from kb_pipeline import maintenance
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from test_correction_records import submit

    _gc_ready(lib, monkeypatch)
    candidate(lib, "c1", [RETYPE])                       # never published
    lib.run("v2")                                        # the live version moves on
    with db.connect(lib.settings.state_db) as con:       # c1 started before v2, as it would by more than a second
        con.execute("UPDATE graph_builds SET started_at = started_at - 100, finished_at = finished_at - 100 "
                    "WHERE graph_version = 'c1'")
        con.commit()
    candidate(lib, "c2", [{**RETYPE, "id": "k2"}])       # after v2: its record stays
    out = maintenance.graph_gc(lib.settings, keep_latest=1)
    assert out["sources"][lib.source.kb_id]["candidate_requests_removed"] == ["c1"]
    with db.connect(lib.settings.state_db) as con:
        assert db.graph_build_by_version(con, lib.source.collection, "c1") is None
        assert db.graph_build_by_version(con, lib.source.collection, "c2") is not None
    assert not candidate_file(lib.settings, lib.source, "c1").exists()
    assert candidate_file(lib.settings, lib.source, "c2").exists()
    assert candidate_ids(lib.settings, lib.source) == {"k2"}
    submit(lib, "k1", "entity.aliases", [{"name": "Falcon gateway"}], ["Falcon"])      # k1 is free again
    assert "k1" in [r["id"] for r in api(lib)["records"]]


# ── round 7 of the independent reviews ──

def test_review_round7_a_named_candidate_without_its_request_is_refused(lib, monkeypatch):
    """Once the version GC pruned candidate c1 and its request, rebuilding c1 by hand read no request and built a
    candidate without its records, without a word (reviewer C's probe). The console writes a request whenever it starts
    a candidate, so a named candidate without one is refused; a candidate under a fresh name (graph build --candidate
    without --graph-version) is built without records as before."""
    import pytest
    from kb_pipeline import maintenance
    from kb_pipeline.graph.candidates import candidate_file

    _gc_ready(lib, monkeypatch)
    candidate(lib, "c1", [RETYPE])
    lib.run("v2")
    with db.connect(lib.settings.state_db) as con:
        con.execute("UPDATE graph_builds SET started_at = started_at - 100, finished_at = finished_at - 100 "
                    "WHERE graph_version = 'c1'")
        con.commit()
    maintenance.graph_gc(lib.settings, keep_latest=1)
    assert not candidate_file(lib.settings, lib.source, "c1").exists()
    with pytest.raises(ValueError, match="has no request"):
        lib.run("c1", candidate=True, allow_existing_graph_version=True)
    with db.connect(lib.settings.state_db) as con:
        assert db.graph_build_by_version(con, lib.source.collection, "c1") is None          # refused before its record
    fresh = lib.run(None, candidate=True)
    assert fresh["intent"]["candidate"] and fresh["candidate"]["records"] == []


# ── Codex's review of these fixes (2026-12-02, 11-09与10联合审核修复-Codex复核报告) ──

def _container_console(lib, tmp_path, monkeypatch):
    """The console in the container runtime, with a real SQLite request queue (Codex's set-up)."""
    from kb_pipeline import discovery
    from kb_pipeline.graph.build import GRAPH_LLM_STEPS, GRAPH_TUNE_STEP
    from kb_server import service

    monkeypatch.setenv("KB_RUNTIME", "container")
    monkeypatch.setenv("KB_RUNTIME_DIR", str(tmp_path / "queue"))
    monkeypatch.setattr(service, "settings", lambda: lib.settings)
    with db.connect(lib.settings.state_db) as con:
        discovery.set_config(con, lib.source.kb_id, {"graph_llm": {s: "synthetic" for s in (*GRAPH_LLM_STEPS, GRAPH_TUNE_STEP)}})
    state = api(lib)
    return {**RETYPE, "base_graph_version": state["last_build_version"], "library_identity": state["identity"],
            "submitted_by": "audit", "evidence": ["synthetic:manual"]}


def test_codex11_item1_a_queued_candidate_cancelled_by_pause_releases_its_ids(lib, tmp_path, monkeypatch):
    """The dispatch succeeded and the request waited in the runtime's queue; "Pause build" cancelled it, the candidate
    list was empty, and its request kept k1 taken: the same id was refused as already used. A cancelled candidate's
    request goes now while it has no build record; a candidate with a record and other libraries' requests stay."""
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from kb_runtime import queue
    from kb_server import service

    candidate(lib, "c-old", [{**RETYPE, "id": "k0"}])                # has a build record: its request stays
    other = lib.settings.graph_work_dir / "candidates" / "999" / "c9.json"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text('{"kb_id": "kb_999", "records": [{"id": "k1"}]}')
    payload = _container_console(lib, tmp_path, monkeypatch)
    reply = service.start_graph_candidate(lib.source.kb_id, records=[payload])
    assert reply["queued"] and queue.active_graph(lib.source.kb_id)
    assert service.pause_graph_build(lib.source.kb_id) == {"stopped": True, "paused": True}
    with queue.connect() as con:
        status = con.execute("SELECT status FROM requests WHERE id=?", (reply["request_id"],)).fetchone()[0]
    assert status == "cancelled" and queue.active_graph(lib.source.kb_id) is None
    assert not candidate_file(lib.settings, lib.source, reply["graph_version"]).exists()
    assert candidate_file(lib.settings, lib.source, "c-old").exists() and other.exists()
    assert candidate_ids(lib.settings, lib.source) == {"k0"}
    again = service.start_graph_candidate(lib.source.kb_id, records=[payload])      # the same id goes again
    assert again["queued"] and again["records"] == ["k1"] and queue.active_graph(lib.source.kb_id)


def test_codex11_item1_turning_the_graph_off_releases_a_queued_candidates_ids(lib, tmp_path, monkeypatch):
    """The other place that cancels the runtime's graph requests, turning the graph off, settles them the same way."""
    from kb_pipeline.graph.candidates import candidate_file
    from kb_runtime import queue
    from kb_server import service

    payload = _container_console(lib, tmp_path, monkeypatch)
    reply = service.start_graph_candidate(lib.source.kb_id, records=[payload])
    assert reply["queued"]
    lib.settings.embedding_base_url = ""                  # what the settings editor reads first
    service.update_kb_config(lib.source.kb_id, {"graph_enabled": False})
    assert queue.active_graph(lib.source.kb_id) is None
    assert not candidate_file(lib.settings, lib.source, reply["graph_version"]).exists()


def _five(h, *, aliases, projection, records, published=(), unpublished=(), journal=False):
    """Codex's five things to check after a recovery: the vector aliases, the graph projection, the state database,
    the corrections file and the record of the publish."""
    from kb_pipeline.graph.candidates import publishing_file
    assert _alias_versions(h) == aliases
    assert h.live["version"] == projection
    assert all(record_of(h, v)["intent"]["publish"] is True for v in published)
    assert all(record_of(h, v)["intent"]["publish"] is False for v in unpublished)
    assert [r["id"] for r in api(h)["records"]] == records
    assert publishing_file(h.settings, h.source).exists() is journal


def test_codex11_item2_the_projection_setting_changed_after_the_stop_does_not_change_the_undo(lib, monkeypatch):
    """v1 live on both sides; the publish of c1 switched both and stopped before its record; the projection setting was
    turned off before the restart. The recovery read the setting: the aliases went back to v1 and the corrections
    file was undone, but the projection stayed on c1 and the record was cleared, so nothing could put it right. The
    record says what the publish switched and what the projection named before; the undo follows it."""
    candidate(lib, "c1", [RETYPE])
    _publish_stopped(lib, monkeypatch, "c1", "record")
    _five(lib, aliases={"c1"}, projection="c1", records=["k1"], published=["v1"], unpublished=["c1"], journal=True)
    lib.settings.graph_neo4j_import_after_build = False
    done = _recover(lib)
    assert done["outcome"] == "undone" and done["graph_restored"] == "v1"
    _five(lib, aliases={"v1"}, projection="v1", records=[], published=["v1"], unpublished=["c1"])
    assert _recover(lib) is None                                     # again: nothing left, the same state
    lib.settings.graph_neo4j_import_after_build = True
    assert _recover(lib) is None
    _five(lib, aliases={"v1"}, projection="v1", records=[], published=["v1"], unpublished=["c1"])


def _vector_only_baseline(tmp_path, monkeypatch):
    """v1 published while the projection was off (vectors only); the projection turned on; c1 built and projected
    (Codex's set-up, with the project's real activation check: only Neo4j's node count is faked)."""
    from kb_pipeline.graph import neo4j_import as neo
    from kb_pipeline.graph.corrections import ensure_corrections_file
    from kb_pipeline.storage import get_storage
    from test_graph_candidate_publish import DOCS, TYPES, acme
    from test_graph_candidates import harness

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=acme)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, text) for path, text in DOCS.items()])
    h.store = get_storage(h.settings, vector_client=h.q)
    projected = set()

    def stage(settings, *, graph_version, **kwargs):
        projected.add(graph_version)
        return {"imported": True}

    harness_activate = neo.activate_neo4j_graph_version
    monkeypatch.setattr(neo, "import_graph_to_neo4j", stage)
    monkeypatch.setattr(type(h.store.graph), "projection_matches", lambda self, k, v, c: v in projected)
    h.settings.graph_neo4j_import_after_build = False
    h.run("v1")
    assert h.live["version"] is None and _alias_versions(h) == {"v1"}
    h.settings.graph_neo4j_import_after_build = True
    candidate(h, "c1", [RETYPE])
    assert projected == {"c1"} and h.live["version"] is None

    def activate(settings, *, source, graph_version):       # the project's check: no nodes, no activation
        if graph_version not in projected:
            raise RuntimeError(f"cannot activate missing Neo4j graph version: {source.kb_id}:{graph_version}")
        return harness_activate(settings, source=source, graph_version=graph_version)

    monkeypatch.setattr(neo, "activate_neo4j_graph_version", activate)
    return h


def test_codex11_item2_a_baseline_published_without_a_projection_goes_back_to_none(tmp_path, monkeypatch):
    """v1 published with vectors only; the publish of c1 stopped before its first switch. The recovery took the state
    database's baseline for the projection's previous version and tried to activate v1, which was never projected:
    every recovery failed, the candidate's record stayed in the corrections file and the record of the publish stayed.
    The projection named none before the publish, so the undo leaves it naming none."""
    h = _vector_only_baseline(tmp_path, monkeypatch)
    _publish_stopped(h, monkeypatch, "c1", "vectors")
    _five(h, aliases={"v1"}, projection=None, records=["k1"], published=["v1"], unpublished=["c1"], journal=True)
    done = _recover(h)
    assert done["outcome"] == "undone" and done["graph_deactivated"] and "graph_restored" not in done
    _five(h, aliases={"v1"}, projection=None, records=[], published=["v1"], unpublished=["c1"])
    assert _recover(h) is None
    _five(h, aliases={"v1"}, projection=None, records=[], published=["v1"], unpublished=["c1"])


def test_codex11_item2_the_same_baseline_stopped_after_both_switches(tmp_path, monkeypatch):
    """The same, stopped after both switches: the aliases go back to v1 and the projection to none."""
    h = _vector_only_baseline(tmp_path, monkeypatch)
    _publish_stopped(h, monkeypatch, "c1", "record")
    _five(h, aliases={"c1"}, projection="c1", records=["k1"], published=["v1"], unpublished=["c1"], journal=True)
    assert _recover(h)["outcome"] == "undone"
    _five(h, aliases={"v1"}, projection=None, records=[], published=["v1"], unpublished=["c1"])
    assert _recover(h) is None


def test_codex11_item2_a_projection_that_cannot_be_reached_keeps_the_record_until_it_can(lib, monkeypatch):
    """The projection the record says to put back cannot be reached: the record stays, and the candidate's record stays
    in the corrections file, until a later recovery can put it back; then it ends as any undo."""
    import pytest
    from kb_pipeline.graph import neo4j_import as neo

    candidate(lib, "c1", [RETYPE])
    _publish_stopped(lib, monkeypatch, "c1", "record")
    with monkeypatch.context() as m:
        m.setattr(neo, "activate_neo4j_graph_version", lambda settings, **kw: (_ for _ in ()).throw(ConnectionError("Neo4j is down")))
        for _ in range(2):
            with pytest.raises(RuntimeError, match="Neo4j is down"):
                _recover(lib)
    _five(lib, aliases={"v1"}, projection="c1", records=["k1"], published=["v1"], unpublished=["c1"], journal=True)
    assert _recover(lib)["outcome"] == "undone"
    _five(lib, aliases={"v1"}, projection="v1", records=[], published=["v1"], unpublished=["c1"])


def test_codex11_item2_the_publishs_own_undo_puts_the_projection_back_on_what_it_named(tmp_path, monkeypatch):
    """In the process: the record of the publication failed after both switches; the publish's own undo put the
    projection back on the state database's baseline, v1, which was never projected. It puts back what the projection
    named before, none here."""
    import pytest
    from kb_pipeline.graph import candidates as cand

    h = _vector_only_baseline(tmp_path, monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(cand, "_register_published", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("database is locked")))
        with pytest.raises(RuntimeError, match="database is locked") as raised:
            publish(h, "c1")
    assert not any("inconsistent" in note for note in getattr(raised.value, "__notes__", []))
    _five(h, aliases={"v1"}, projection=None, records=[], published=["v1"], unpublished=["c1"])


def test_codex11_item3_a_refused_reset_leaves_the_label_task_running(lib, monkeypatch):
    """The teardown dropped a running label extraction before it tried to undo the interrupted publish: the reset was
    then refused, the graph kept, but the task was gone from the console and its worker could not renew its lease. The
    task is dropped only once the teardown goes on; a reset that succeeds afterwards still fences it."""
    from types import SimpleNamespace

    from kb_pipeline import cli, maintenance
    from kb_pipeline.graph import schema_flow
    from kb_pipeline.graph.candidates import publishing_file
    from kb_server import schema_tasks

    kb = lib.source.kb_id
    candidate(lib, "c1", [RETYPE])
    _publish_stopped(lib, monkeypatch, "c1", "graph")
    monkeypatch.setattr(schema_tasks, "_active", {})     # the never-started task must not outlive this test
    with monkeypatch.context() as m:                     # the task as the console registers it; no model call
        m.setattr(schema_tasks.threading.Thread, "start", lambda self: None)
        claim = schema_tasks.start(lib.settings, lib.source, SimpleNamespace(max_input_tokens=32768))["task_id"]
    lib.settings.cache_dir = lib.settings.runtime_dir / "cache"
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    monkeypatch.setattr(cli, "qdrant_client", lambda *a, **kw: lib.q)
    monkeypatch.setattr("kb_pipeline.vector.qdrant.client", lambda *a, **kw: lib.q)
    monkeypatch.setattr(maintenance, "_drop_neo4j_projection", lambda *a, **kw: {})
    reset = ["reset", "--source", kb, "--yes", "--keep-collection"]
    with monkeypatch.context() as m:
        _busy_once(m)
        assert cli.main(reset) == 1
    with db.connect(lib.settings.state_db) as con:
        assert schema_tasks.summary(con, kb)["status"] == "running"
    assert schema_flow.renew_suggest(lib.settings, kb, claim) and publishing_file(lib.settings, lib.source).exists()
    assert cli.main(reset) == 0                                       # retried once the undo can be done
    with db.connect(lib.settings.state_db) as con:
        assert schema_tasks.summary(con, kb) is None
    assert not schema_flow.renew_suggest(lib.settings, kb, claim)    # the old task cannot write back
    assert not publishing_file(lib.settings, lib.source).exists()


def _dangling_marker(lib, monkeypatch):
    """Reviewer C's round-9 probe: the live version's nodes deleted by hand (graph neo4j-delete did not refuse the active
    version on Standard), the library's active marker left on it. Only Neo4j's own queries are faked: the marker is
    lib.live, the node counts below; the project's reading of them and its activation check run as they are."""
    from kb_pipeline.graph import neo4j_import as ni

    nodes = {"v1": 0, "c1": 1}

    def activate(settings, *, source, graph_version):          # activate_neo4j_graph_version's own check
        if nodes.get(graph_version, 0) <= 0:
            raise RuntimeError(f"cannot activate missing Neo4j graph version: {source.kb_id}:{graph_version}")
        lib.live["version"] = graph_version
        return {"active": graph_version}

    monkeypatch.setattr(ni, "active_projection_version", _real_active_projection_version)
    monkeypatch.setattr(ni, "active_neo4j_graph_version", lambda driver, kb_id: lib.live["version"])
    monkeypatch.setattr(ni, "count_version_nodes", lambda driver, kb_id, version: nodes.get(version, 0))
    monkeypatch.setattr(ni, "activate_neo4j_graph_version", activate)
    return nodes


def test_codex11_item2_a_marker_left_on_a_version_without_nodes_names_none(lib, monkeypatch):
    """The record took the marker on v1 for the version to put back, and every undo failed activating a version with no
    nodes: the record stayed, the candidate's record stayed in the corrections file and every later build stopped on
    the recovery. A marker on a version without nodes serves nothing: it is read as none, and the undo takes it down."""
    from kb_pipeline.graph.candidates import publishing_file

    candidate(lib, "c1", [RETYPE])
    nodes = _dangling_marker(lib, monkeypatch)
    assert lib.live["version"] == "v1"
    _publish_stopped(lib, monkeypatch, "c1", "record")
    assert json.loads(publishing_file(lib.settings, lib.source).read_text())["projection"] == {"switched": True,
                                                                                            "before": None}
    done = _recover(lib)
    assert done["outcome"] == "undone" and done["graph_deactivated"]
    _five(lib, aliases={"v1"}, projection=None, records=[], published=["v1"], unpublished=["c1"])
    assert _recover(lib) is None
    nodes["v2"] = 1                                          # what the build imports
    built = lib.run("v2")                                    # nothing left in a build's way
    assert not built.get("recovered_publish") and _alias_versions(lib) == {"v2"}


def test_codex11_item2_the_same_marker_in_a_publishs_own_undo(lib, monkeypatch):
    """The same marker, the candidate's activation refused in the process: the publish's own undo took the projection
    down instead of activating v1, and the recovery agreed."""
    import pytest
    from kb_pipeline.graph import neo4j_import as ni

    candidate(lib, "c1", [RETYPE])
    _dangling_marker(lib, monkeypatch)
    real = ni.activate_neo4j_graph_version
    refused = []

    def refuse_once(settings, *, source, graph_version):
        if graph_version == "c1" and not refused:
            refused.append(graph_version)
            raise RuntimeError("Neo4j refused the activation")
        return real(settings, source=source, graph_version=graph_version)

    monkeypatch.setattr(ni, "activate_neo4j_graph_version", refuse_once)
    with pytest.raises(RuntimeError, match="refused the activation") as raised:
        publish(lib, "c1")
    assert not any("inconsistent" in note for note in getattr(raised.value, "__notes__", []))
    _five(lib, aliases={"v1"}, projection=None, records=[], published=["v1"], unpublished=["c1"])


def test_codex11_item2_neo4j_delete_refuses_the_active_version_on_standard_too(lib, monkeypatch, capsys):
    """What left the marker: on Standard graph neo4j-delete deleted the active version's nodes. It refuses the active
    version now, as on the Light store; other versions are deleted as before."""
    from kb_pipeline import cli

    deleted = []
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    monkeypatch.setattr(cli, "delete_neo4j_graph_version",
                        lambda settings, *, source, graph_version, dry_run: deleted.append(graph_version) or {"nodes": 1})
    command = ["graph", "neo4j-delete", "--source", lib.source.kb_id, "--graph-version"]
    assert lib.live["version"] == "v1"
    assert cli.main(command + ["v1"]) == 1 and "cannot delete the active graph version" in capsys.readouterr().err
    candidate(lib, "c1", [RETYPE])
    assert cli.main(command + ["c1"]) == 0 and deleted == ["c1"]


# ── Codex's review of batch 12 (2026-12-02, 12-第11批Codex复核修复-Codex复核报告) ──

def test_codex12_closing_the_library_releases_a_queued_candidates_ids(lib, tmp_path, monkeypatch):
    """Closing the whole library while a candidate waited in the runtime's queue left the request queued: the runtime
    then started it on the closed library, the build command failed on the unknown source before the build, and the
    candidate's request stayed. After reopening, the candidate list was empty and the same id was refused as already
    used. Closing the library now settles the queue as a pause does: the request is cancelled, the candidate's request
    withdrawn, and the same id goes again after reopening. A candidate that has a build record keeps its request, and
    other libraries' requests stay."""
    from types import SimpleNamespace

    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from kb_runtime import queue
    from kb_server import service

    candidate(lib, "c-old", [{**RETYPE, "id": "k0"}])               # has a build record: its request stays
    other = lib.settings.graph_work_dir / "candidates" / "999" / "c9.json"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text('{"kb_id": "kb_999", "records": [{"id": "k1"}]}')
    payload = _container_console(lib, tmp_path, monkeypatch)
    # what closing and reopening touch outside the graph (Codex's set-up): no parse or scan wake-ups, no index service
    lib.settings.qdrant_inactive_retention_days = 30
    lib.settings.vector_layout = getattr(lib.settings, "vector_layout", {})
    monkeypatch.setattr(service, "kick_worker", lambda: None)
    monkeypatch.setattr(service, "kick_scan", lambda: None)
    resources = SimpleNamespace(ensure=lambda *args: None)
    monkeypatch.setattr(service, "get_storage", lambda settings: SimpleNamespace(chunks=resources, keywords=resources))
    reply = service.start_graph_candidate(lib.source.kb_id, records=[payload])
    assert reply["queued"]
    closed = service.unenroll(lib.source.kb_id)
    with queue.connect() as con:
        status = con.execute("SELECT status FROM requests WHERE id=?", (reply["request_id"],)).fetchone()[0]
    assert status == "cancelled" and queue.active_graph(lib.source.kb_id) is None
    assert not candidate_file(lib.settings, lib.source, reply["graph_version"]).exists()
    assert candidate_file(lib.settings, lib.source, "c-old").exists() and other.exists()
    assert closed["graph_queue_cancelled"]
    assert service.enroll(lib.source.source_root)["outcome"] == "reactivated"
    assert candidate_ids(lib.settings, lib.source) == {"k0"}
    again = service.start_graph_candidate(lib.source.kb_id, records=[payload])       # the same id goes again
    assert again["queued"] and again["records"] == ["k1"] and queue.active_graph(lib.source.kb_id)


def test_codex12_a_candidate_the_runtime_starts_for_a_library_no_longer_listed_withdraws_its_request(lib, tmp_path,
                                                                                                    monkeypatch):
    """Reviewer C's probe: the same stranding through the scan's vanish pass, which made the library inactive while its
    directory was gone for a round and never touched the runtime's queue. The runtime started the candidate, the build
    command failed on the unknown source before the build, and the request stayed. The build command now withdraws the
    request of a named candidate whose library it cannot select (no build record), whatever made the library go: the
    real runtime and the real build command run here, as in Codex's case."""
    import time
    from types import SimpleNamespace

    from kb_pipeline import discovery
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from kb_runtime import queue
    from kb_runtime.__main__ import Runtime
    from kb_server import service

    cfg, source = lib.settings, lib.source
    payload = _container_console(lib, tmp_path, monkeypatch)
    cfg.qdrant_inactive_retention_days = 30
    cfg.vector_layout = getattr(cfg, "vector_layout", {})
    monkeypatch.setattr(service, "kick_worker", lambda: None)
    monkeypatch.setattr(service, "kick_scan", lambda: None)
    resources = SimpleNamespace(ensure=lambda *args: None)
    monkeypatch.setattr(service, "get_storage", lambda settings: SimpleNamespace(chunks=resources, keywords=resources))
    env_file = tmp_path / "isolated.env"                 # what the build command run by the runtime reads
    env_file.write_text(f"KB_STATE_DB={cfg.state_db}\nKB_MIRROR_ROOT={cfg.mirror_root}\n"
                        f"KB_GRAPH_WORK_DIR={cfg.graph_work_dir}\n")
    monkeypatch.setenv("KB_ENV_FILE", str(env_file))
    monkeypatch.setenv("KB_LOCAL_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("KB_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("KB_EXTRA_SOURCES_JSON", "[]")

    def status(request_id):
        with queue.connect() as con:
            return con.execute("SELECT status FROM requests WHERE id=?", (request_id,)).fetchone()[0]

    reply = service.start_graph_candidate(source.kb_id, records=[payload])
    rid, version = reply["request_id"], reply["graph_version"]
    assert status(rid) == "queued"
    with db.connect(cfg.state_db) as con:                # the scan's vanish pass: the directory was gone for a round
        discovery.mark_inactive(con, source.kb_id)
        con.commit()
    runtime = Runtime()
    runtime.retry_at.update(web=float("inf"), search=float("inf"))
    now = time.time()
    runtime.tick(now)
    job, _ = runtime.children["job:" + str(rid)]
    code = job.wait(timeout=60)
    runtime.tick(now + 1)
    job_log = (runtime.log_dir / "runtime-graph-build.log").read_text()
    assert code != 0 and f"unknown source '{source.kb_id}'" in job_log, job_log
    assert not candidate_file(cfg, source, version).exists() and candidate_ids(cfg, source) == set()
    assert service.enroll(source.source_root)["outcome"] == "reactivated"       # the directory is back, reopened
    again = service.start_graph_candidate(source.kb_id, records=[payload])       # the same id goes again
    assert again["queued"] and again["records"] == ["k1"]


def test_codex12_a_candidate_started_while_the_graph_is_off_withdraws_its_request(lib):
    """The build's own refusal before its record, a library whose graph is off, withdraws the request as its other
    failures before the record do."""
    import pytest
    from kb_pipeline import discovery
    from kb_pipeline.graph.candidates import candidate_file, write_request

    write_request(lib.settings, lib.source, "c-off", [])
    with db.connect(lib.settings.state_db) as con:
        discovery.set_config(con, lib.source.kb_id, {"graph_enabled": False})
        con.commit()
    lib.reload()
    with pytest.raises(ValueError, match="graph_enabled=false"):
        lib.run("c-off", candidate=True)
    assert not candidate_file(lib.settings, lib.source, "c-off").exists()


def test_codex12_a_dry_run_for_an_unlisted_library_keeps_the_request(lib, monkeypatch, capsys):
    """Reviewer C: the withdraw ran for a dry run too, so previewing a queued candidate while its library was briefly
    unlisted deleted the request the real build would read once the library was back. A dry run withdraws nothing."""
    from kb_pipeline import cli, discovery
    from kb_pipeline.graph.candidates import candidate_file, write_request

    write_request(lib.settings, lib.source, "cx", [])
    with db.connect(lib.settings.state_db) as con:
        discovery.mark_inactive(con, lib.source.kb_id)
        con.commit()
    lib.settings.sources = {}                     # the settings list active libraries only (the harness lists any)
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: lib.settings)
    command = ["graph", "build", "--source", lib.source.kb_id, "--graph-version", "cx", "--candidate"]
    assert cli.main(command + ["--dry-run"]) == 1 and "unknown source" in capsys.readouterr().err
    assert candidate_file(lib.settings, lib.source, "cx").exists()
    assert cli.main(command) == 1                                  # the real build withdraws it
    assert not candidate_file(lib.settings, lib.source, "cx").exists()


# ── Codex's review of batch 13 (2026-12-02, 13-第12批Codex复核修复-Codex复核报告) ──

class _QuickQueueLock:
    """The runtime queue's sqlite3, its 15-second wait for a held write lock cut to half a second (the lock itself is
    real: another connection holds it)."""

    def __getattr__(self, name):
        import sqlite3
        return getattr(sqlite3, name)

    @staticmethod
    def connect(path, timeout=15, **kw):
        import sqlite3
        return sqlite3.connect(path, timeout=0.5, **kw)


def test_codex13_a_close_whose_runtime_queue_cannot_be_written_still_finishes(lib, tmp_path, monkeypatch):
    """The cancel of the runtime's graph queue came first in the close and raised when the queue's write lock was held
    past its timeout: the library was already closed, but its parse job stayed queued and the close's run record
    stayed running, and a close tried again returned at once as already closed. The queue's failure is reported and the
    rest of the close runs; the candidate left queued is withdrawn when the runtime starts it on the closed library."""
    import sqlite3

    import pytest
    from kb_pipeline import cli, discovery
    from kb_pipeline.graph.candidates import candidate_file
    from kb_runtime import queue
    from kb_server import service

    cfg, source = lib.settings, lib.source
    payload = _container_console(lib, tmp_path, monkeypatch)
    cfg.qdrant_inactive_retention_days = 30
    monkeypatch.setattr(service, "_last_kick", {})
    monkeypatch.setattr(queue, "sqlite3", _QuickQueueLock())
    reply = service.start_graph_candidate(source.kb_id, records=[payload])
    version = reply["graph_version"]
    with db.connect(cfg.state_db) as con:
        con.execute("INSERT INTO jobs(job_id,kb_id,collection,job_type,status,created_at,updated_at) "
                    "VALUES ('parse-1',?,?,'parse','queued',100,100)", (source.kb_id, source.collection))
        con.commit()
    with queue.connect() as holder:
        holder.execute("BEGIN IMMEDIATE")                # another process holds the queue's write lock
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            service.unenroll(source.kb_id)              # the close's last step, the worker's wake-up, reports it
    with db.connect(cfg.state_db) as con:
        assert con.execute("SELECT status FROM kb_sources WHERE kb_id=?", (source.kb_id,)).fetchone()[0] == "inactive"
        assert con.execute("SELECT status FROM jobs WHERE job_id='parse-1'").fetchone()[0] == "cancelled"
        assert con.execute("SELECT status FROM ingest_runs WHERE trigger_type='web-unenroll'").fetchone()[0] == "done"
    assert queue.active_graph(source.kb_id)["status"] == "queued" and candidate_file(cfg, source, version).exists()
    # the runtime starts it later: the build command, on the closed library, withdraws the request
    cfg.sources = discovery.enrolled_sources(cfg.state_db, cfg.mirror_root)
    assert source.kb_id not in cfg.sources
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: cfg)
    assert cli.main(["graph", "build", "--source", source.kb_id, "--graph-version", version,
                     "--allow-existing-graph-version", "--candidate"]) == 1
    assert not candidate_file(cfg, source, version).exists()


def test_codex13_a_close_reports_a_queue_it_could_not_settle(lib, tmp_path, monkeypatch):
    """The same failure where only the queue's cancel meets it (the worker's wake-up gets through): the close returns
    and says so."""
    from kb_runtime import queue
    from kb_server import service

    _container_console(lib, tmp_path, monkeypatch)
    lib.settings.qdrant_inactive_retention_days = 30
    monkeypatch.setattr(service, "kick_worker", lambda: None)
    monkeypatch.setattr(queue, "cancel_graph", lambda kb_id, settle=None: (_ for _ in ()).throw(
        __import__("sqlite3").OperationalError("database is locked")))
    closed = service.unenroll(lib.source.kb_id)
    assert "database is locked" in closed["graph_queue_error"] and "graph_queue_cancelled" not in closed
    with db.connect(lib.settings.state_db) as con:
        assert con.execute("SELECT status FROM ingest_runs WHERE trigger_type='web-unenroll'").fetchone()[0] == "done"


def test_graph_off_warns_only_when_the_queue_cannot_be_settled(lib, tmp_path, monkeypatch):
    from kb_runtime import queue
    from kb_server import service

    _container_console(lib, tmp_path, monkeypatch)
    lib.settings.embedding_base_url = ""
    monkeypatch.setattr(queue, "sqlite3", _QuickQueueLock())
    with queue.connect() as holder:
        holder.execute("BEGIN IMMEDIATE")
        result = service.update_kb_config(lib.source.kb_id, {"graph_enabled": False})
    assert result["config"]["graph_enabled"] is False
    assert result["warnings"] == ["The graph is off, but cancellation of queued builds could not be confirmed. Check the queue before turning the graph back on."]
    assert service.update_kb_config(lib.source.kb_id, {"graph_enabled": False})["warnings"] == []


def _parametrize_bad_selector(fn):
    import pytest
    return pytest.mark.parametrize("bad_selector", ["--source", "--collection"])(fn)


@_parametrize_bad_selector
def test_codex13_a_command_that_also_names_a_wrong_library_keeps_the_good_ones_request(lib, tmp_path, monkeypatch,
                                                                                       bad_selector):
    """A hand-run candidate build naming the good library and a wrong source or collection failed on the wrong one, and
    the withdraw then took every named source: the good library's queued request went, and the corrected command found
    no request. Only a candidate whose one library, named alone, cannot be selected withdraws."""
    from kb_pipeline import cli
    from kb_pipeline.graph.candidates import candidate_file
    from kb_runtime import queue
    from kb_server import service

    cfg, source = lib.settings, lib.source
    payload = _container_console(lib, tmp_path, monkeypatch)
    reply = service.start_graph_candidate(source.kb_id, records=[payload])
    version = reply["graph_version"]
    path = candidate_file(cfg, source, version)
    original = path.read_bytes()
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: cfg)
    command = ["graph", "build", "--candidate", "--graph-version", version, "--source", source.kb_id]
    assert cli.main(command + [bad_selector, "not-registered"]) == 1
    assert path.read_bytes() == original and queue.active_graph(source.kb_id)["status"] == "queued"
    assert cli.main(command + ["--allow-existing-graph-version"]) == 0          # corrected, it builds the candidate
    with db.connect(cfg.state_db) as con:
        built = db.graph_build_by_version(con, source.collection, version)
    assert built["status"] == "done" and json.loads(built["manifest_json"])["candidate"]["records"] == ["k1"]


def test_codex13_a_withdraw_that_fails_cancels_nothing(lib, tmp_path, monkeypatch):
    """Reviewer C: the cancel was committed in the runtime's queue before the candidate's request was withdrawn, so a
    withdraw that failed left a request no longer queued, which no build would ever start and settle: after reopening,
    the same id was refused as already used. The withdraw now runs under the queue's write lock before anything is
    cancelled: when it fails nothing is cancelled, and the build the runtime starts on the closed library withdraws it."""
    from types import SimpleNamespace

    from kb_pipeline import cli, discovery
    from kb_pipeline.graph import candidates as cand
    from kb_pipeline.graph.candidates import candidate_file
    from kb_runtime import queue
    from kb_server import service

    cfg, source = lib.settings, lib.source
    payload = _container_console(lib, tmp_path, monkeypatch)
    cfg.qdrant_inactive_retention_days = 30
    cfg.vector_layout = getattr(cfg, "vector_layout", {})
    monkeypatch.setattr(service, "kick_worker", lambda: None)
    monkeypatch.setattr(service, "kick_scan", lambda: None)
    resources = SimpleNamespace(ensure=lambda *args: None)
    monkeypatch.setattr(service, "get_storage", lambda settings: SimpleNamespace(chunks=resources, keywords=resources))
    reply = service.start_graph_candidate(source.kb_id, records=[payload])
    version = reply["graph_version"]
    with monkeypatch.context() as m:
        m.setattr(cand, "withdraw_request", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("cannot remove")))
        closed = service.unenroll(source.kb_id)
    assert "cannot remove" in closed["graph_queue_error"]
    assert queue.active_graph(source.kb_id)["status"] == "queued" and candidate_file(cfg, source, version).exists()
    cfg.sources = discovery.enrolled_sources(cfg.state_db, cfg.mirror_root)       # the runtime starts it later
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: cfg)
    assert cli.main(["graph", "build", "--source", source.kb_id, "--graph-version", version,
                     "--allow-existing-graph-version", "--candidate"]) == 1
    assert not candidate_file(cfg, source, version).exists()
    with queue.connect() as con:                         # what the runtime records when the build command fails
        con.execute("UPDATE requests SET status='failed' WHERE id=?", (reply["request_id"],))
    assert service.enroll(source.source_root)["outcome"] == "reactivated"
    cfg.sources = discovery.enrolled_sources(cfg.state_db, cfg.mirror_root)       # read again, as after any reopen
    assert service.start_graph_candidate(source.kb_id, records=[payload])["queued"]   # the same id goes again


def test_codex13_a_cancel_that_fails_after_the_withdraw_leaves_a_request_the_build_refuses(lib, tmp_path, monkeypatch):
    """The other way round: the withdraw went through and the cancel itself failed (here a pause). The ids are free, and
    the request still queued is refused cleanly by the build it starts, with no build record."""
    from types import SimpleNamespace

    import pytest
    from kb_pipeline import cli
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from kb_runtime import queue
    from kb_server import service

    cfg, source = lib.settings, lib.source
    payload = _container_console(lib, tmp_path, monkeypatch)
    reply = service.start_graph_candidate(source.kb_id, records=[payload])
    version = reply["graph_version"]
    with monkeypatch.context() as m:                      # the queue's cancel fails after the settle step
        m.setattr(queue, "time", SimpleNamespace(time=lambda: (_ for _ in ()).throw(RuntimeError("queue write failed"))))
        with pytest.raises(RuntimeError, match="queue write failed"):
            service.pause_graph_build(source.kb_id)
    assert queue.active_graph(source.kb_id)["status"] == "queued"
    assert not candidate_file(cfg, source, version).exists() and candidate_ids(cfg, source) == set()
    monkeypatch.setattr(cli, "load_settings", lambda *a, **kw: cfg)
    assert cli.main(["graph", "build", "--source", source.kb_id, "--graph-version", version,
                     "--allow-existing-graph-version", "--candidate"]) == 1       # "has no request"
    with db.connect(cfg.state_db) as con:
        assert db.graph_build_by_version(con, source.collection, version) is None


def test_codex13_a_library_deletion_refused_after_its_cancel_leaves_no_request_behind(lib, tmp_path, monkeypatch):
    """Reviewer C: deleting the library cancelled its queue with the plain cancel, counting on the deletion to remove
    the candidates folder; the deletion can still be refused before any teardown (here another library's build holds
    the build lock), and the library then stayed as it was with its queued candidate cancelled, its request kept and k1
    taken. The deletion settles the queue as a pause does: the request goes with the cancel."""
    import pytest
    from kb_pipeline.graph.candidates import candidate_file, candidate_ids
    from kb_pipeline.graph.lock import GraphBuildLock
    from kb_runtime import queue
    from kb_server import service

    cfg, source = lib.settings, lib.source
    payload = _container_console(lib, tmp_path, monkeypatch)
    reply = service.start_graph_candidate(source.kb_id, records=[payload])
    other = GraphBuildLock(cfg)                            # another library's build is running
    other.acquire()
    try:
        with pytest.raises(ValueError, match="building its graph"):
            service.delete_kb(source.kb_id)
    finally:
        other.release()
    with queue.connect() as con:
        status = con.execute("SELECT status FROM requests WHERE id=?", (reply["request_id"],)).fetchone()[0]
    with db.connect(cfg.state_db) as con:
        assert con.execute("SELECT status FROM kb_sources WHERE kb_id=?", (source.kb_id,)).fetchone()[0] == "active"
    assert status == "cancelled" and not candidate_file(cfg, source, reply["graph_version"]).exists()
    assert candidate_ids(cfg, source) == set()
    assert service.start_graph_candidate(source.kb_id, records=[payload])["queued"]   # the same id goes again
