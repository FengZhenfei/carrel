"""The correction actions added for the governance loop (governance foundation, items 5 and 6), through the real build
and the corrections API: turn a relation the extraction read the wrong way round, record that a person checked a
relation or a fact against its source, mark a checked group of facts as no conflict, and set a document's status."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from kb_pipeline.graph.corrections import ensure_corrections_file
from test_correction_records import TYPES, _entity, api, revoke, submit
from test_graph_candidates import harness

EMPLOYS = {"name": "employs", "description": "The organization employs the person.", "source_parents": ["organization"],
           "target_parents": ["person"]}
TEXTS = {"hr/acme.md": "Kim employs Acme. Acme lists the Falcon gateway at 100 EUR.",
         "hr/beta.md": "Beta employs Kim. Beta lists the Falcon gateway at 120 EUR.",
         "hr/notes.md": "Kim and Beta are related; Acme employs Kim since 2020."}


def extract(u):
    """hr/acme.md reads "Kim employs Acme" the wrong way round; hr/notes.md says it the right way."""
    if u.rel_path == "hr/acme.md":
        return ([_entity("Kim", "person", u.text), _entity("Acme", "organization", u.text)],
                [{"source": "Kim", "target": "Acme", "predicate": "employs", "description": u.text, "strength": 6}])
    if u.rel_path == "hr/beta.md":
        return ([_entity("Beta", "organization", u.text), _entity("Kim", "person", u.text)],
                [{"source": "Beta", "target": "Kim", "predicate": "employs", "description": u.text, "strength": 6}])
    return ([_entity("Kim", "person", u.text), _entity("Beta", "organization", u.text), _entity("Acme", "organization", u.text)],
            [{"source": "Kim", "target": "Beta", "predicate": "related_to", "description": u.text, "strength": 3},
             {"source": "Acme", "target": "Kim", "predicate": "employs", "description": u.text, "strength": 7}])


PRICES = {"hr/acme.md": "100", "hr/beta.md": "120", "hr/extra.md": "90"}


class Facts:
    """The fact extraction, faked: the Falcon gateway's price, as each document lists it."""
    def __init__(self, client):
        self.fingerprint = "synthetic-facts-v1"

    def extract(self, unit, **kw):
        from kb_pipeline.graph.facts import FactResult
        value = PRICES.get(unit.rel_path)
        facts = [{"subject": "Falcon gateway", "property": "price", "value": value, "unit": "EUR",
                  "quote": unit.text}] if value else []
        return FactResult(unit_id=unit.unit_id, facts=facts, calls=1, stats={"facts": len(facts)})


@pytest.fixture
def lib(tmp_path, monkeypatch):
    import json
    from _support import _schema_entry
    from kb_pipeline import db, discovery
    from kb_pipeline.graph import facts as gf
    from kb_pipeline.ontology import entry_model, expand_model

    h = harness(tmp_path, monkeypatch, types=TYPES + [("thing", "entity")], extract=extract)
    entry = _schema_entry("s1", TYPES + [("thing", "entity")], predicates=[EMPLOYS])
    with db.connect(h.settings.state_db) as con:
        discovery.set_config(con, h.source.kb_id, {"graph_schema_versions": [entry], "graph_schema_active": "s1",
                                                   **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
    h.reload()
    monkeypatch.setattr(gf, "FactExtractor", Facts)
    monkeypatch.setattr(gf, "wants_facts", lambda unit, kind=None: unit.rel_path in PRICES)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, text) for path, text in TEXTS.items()])
    return h


def edges(h, version):
    return sorted((r["source"], r["predicate"], r["target"], bool(r.get("type_violation")), len(r.get("unit_ids") or []))
                  for r in h.graph(version)["relations"])


def test_a_relation_read_the_wrong_way_round_is_turned_and_joins_the_one_that_says_it_right(lib):
    """Kim employs Acme (an organization employs a person: the ends are swapped) becomes Acme employs Kim, which
    another document states: one edge with both documents' evidence. It used to be possible only to reject it."""
    lib.run("v1")
    assert ("Kim", "employs", "Acme", True, 1) in edges(lib, "v1") and ("Acme", "employs", "Kim", False, 1) in edges(lib, "v1")
    preview = submit(lib, "rv1", "relation.reverse", [{"source": "Kim", "target": "Acme", "predicate": "employs"}])
    assert preview["named"] == [{"source": "Kim", "predicate": "employs", "target": "Acme"}]
    lib.run("v2")
    got = [e for e in edges(lib, "v2") if e[2] in ("Acme", "Kim") and e[1] == "employs" and "Beta" not in e]
    assert got == [("Acme", "employs", "Kim", False, 2)]
    state = api(lib)
    assert state["last_build_outcomes"] == {"rv1": "applied"} and state["last_build_effects"]["rv1"]["joined"] is True
    revoke(lib, "rv1")
    lib.run("v3")
    assert ("Kim", "employs", "Acme", True, 1) in edges(lib, "v3")


def test_a_relation_without_direction_is_not_turned(lib):
    lib.run("v1")
    with pytest.raises(ValueError, match="undirected"):
        submit(lib, "rv2", "relation.reverse", [{"source": "Beta", "target": "Kim", "predicate": "related_to"}],
               commit=False)


def test_a_checked_relation_or_fact_is_marked_and_keeps_what_the_source_says(lib):
    lib.run("v1")
    submit(lib, "ok1", "relation.confirm", [{"source": "Beta", "target": "Kim", "predicate": "employs"}])
    fact = next(f for f in lib.graph("v1")["specs"] if f["value"] == "100")
    submit(lib, "ok2", "fact.confirm", [{"id": fact["id"]}])
    lib.run("v2")
    graph = lib.graph("v2")
    edge = next(r for r in graph["relations"] if (r["source"], r["target"]) == ("Beta", "Kim"))
    assert edge["human_verified"]["record"] == "ok1" and edge["polarity"] == "affirmed"
    checked = next(f for f in graph["specs"] if f["id"] == fact["id"])
    assert checked["human_verified"]["record"] == "ok2" and checked["value"] == "100"
    assert api(lib)["last_build_outcomes"] == {"ok1": "applied", "ok2": "applied"}
    # search reads the mark from the vector payloads (and the graph projection) as well
    from kb_pipeline.vector.qdrant import graph_collection_name
    marks = {kind: sorted(p.payload.get("human_verified") for p in lib.q.scroll(
                 graph_collection_name(lib.source.collection, kind, "v2"), limit=100)[0] if p.payload.get("human_verified"))
             for kind in ("relation", "spec")}
    assert marks == {"relation": ["ok1"], "spec": ["ok2"]}


def test_facts_checked_as_no_conflict_are_not_marked_until_new_evidence_comes(lib):
    """Two prices of two documents conflict; a person checked both and found no conflict. A third price makes it a
    conflict again: the record covered only the facts it named."""
    lib.run("v1")
    graph = lib.graph("v1")
    assert [len(c["values"]) for c in graph["conflicts"]] == [2]
    ids = [v["fact_id"] for v in graph["conflicts"][0]["values"]]
    submit(lib, "nc1", "fact.not_conflict", [{"id": i} for i in ids])
    lib.run("v2")
    graph = lib.graph("v2")
    assert graph["conflicts"] == [] and [c["resolved_by"] for c in graph["resolved_conflicts"]] == ["nc1"]
    assert not any(f.get("conflict_group") for f in graph["specs"])
    assert api(lib)["last_build_outcomes"] == {"nc1": "applied"}
    lib.set_corpus([(path, path, text) for path, text in {**TEXTS, "hr/extra.md": "The Falcon gateway costs 90 EUR."}.items()])
    lib.run("v3")
    graph = lib.graph("v3")
    assert [len(c["values"]) for c in graph["conflicts"]] == [3]
    state = api(lib)
    assert state["last_build_outcomes"] == {"nc1": "not_effective"}
    assert state["last_build_effects"]["nc1"]["reason"] == "new_evidence"
    with pytest.raises(ValueError, match="as a whole"):          # a conflict is checked with all of its facts
        submit(lib, "nc2", "fact.not_conflict", [{"id": i} for i in ids], commit=False)


def test_a_document_status_set_through_the_api_takes_effect_and_stands_before_the_file_rules(lib):
    from kb_pipeline.graph.corrections import document_status, load_corrections, corrections_path

    lib.run("v1")
    with pytest.raises(ValueError, match="superseded_by"):
        submit(lib, "d0", "document.status", [{"path": "hr/acme.md"}],
               {"status": "superseded", "superseded_by": "hr/missing.md"}, commit=False)
    with pytest.raises(ValueError, match="unmatched"):
        submit(lib, "d0", "document.status", [{"path": "hr/missing.md"}], {"status": "archived"}, commit=False)
    preview = submit(lib, "d1", "document.status", [{"path": "hr/acme.md"}],
                     {"status": "superseded", "superseded_by": "hr/beta.md"})
    assert preview["named"] == [{"path": "hr/acme.md", "status": "current"}]
    corr = load_corrections(corrections_path(lib.settings, lib.source.kb_id))
    assert document_status("hr/acme.md", corr)["status"] == "superseded"          # retrieval reads the same file
    lib.run("v2")
    graph = lib.graph("v2")
    axis = {item["rel_path"]: item for item in graph["documents"].values()}
    assert (axis["hr/acme.md"]["status"], axis["hr/acme.md"]["superseded_by"]) == ("superseded", "hr/beta.md")
    assert api(lib)["last_build_outcomes"] == {"d1": "applied"}
    # a later record for the same document wins; the earlier one says so
    submit(lib, "d2", "document.status", [{"path": "hr/acme.md"}], {"status": "current", "valid_until": "2030-12"})
    lib.run("v3")
    state = api(lib)
    assert state["last_build_outcomes"] == {"d1": "not_effective", "d2": "applied"}
    assert state["last_build_effects"]["d1"]["reason"] == "later_record"


@pytest.mark.parametrize("value", [{"status": "gone"}, {"status": "archived", "valid_from": "2026-13-01"},
                                   {"valid_from": "2027", "valid_until": "2026-05"}, {"status": "archived", "owner": "x"}])
def test_a_document_status_value_is_checked(value):
    from kb_pipeline.graph.governance import validate_record

    with pytest.raises(ValueError):
        validate_record({"id": "d", "action": "document.status", "targets": [{"path": "a.md"}], "value": value})


def test_a_relation_left_out_by_a_hard_constraint_can_be_turned(tmp_path, monkeypatch):
    """With employs hard, the wrong-way edge is left out of the graph; the person finds it among the excluded ones
    and turns it, and it is in the graph."""
    import json
    from _support import _schema_entry
    from kb_pipeline import db, discovery
    from kb_pipeline.ontology import entry_model, expand_model

    def only_acme(u):
        return ([_entity("Kim", "person", u.text), _entity("Acme", "organization", u.text)],
                [{"source": "Kim", "target": "Acme", "predicate": "employs", "description": u.text, "strength": 6}])

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=only_acme)
    entry = _schema_entry("s1", TYPES, predicates=[{**EMPLOYS, "hard": True}])
    with db.connect(h.settings.state_db) as con:
        discovery.set_config(con, h.source.kb_id, {"graph_schema_versions": [entry], "graph_schema_active": "s1",
                                                   **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
    h.reload()
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([("hr/acme.md", "acme", "Kim employs Acme.")])
    h.run("v1")
    assert [(r["source"], r["target"]) for r in h.graph("v1")["excluded_relations"]] == [("Kim", "Acme")]
    submit(h, "rv", "relation.reverse", [{"source": "Kim", "target": "Acme", "predicate": "employs"}])
    h.run("v2")
    assert [(r["source"], r["target"], r["type_violation"]) for r in h.graph("v2")["relations"]] == [("Acme", "Kim", False)]
    assert "excluded_relations" not in h.graph("v2") and api(h)["last_build_outcomes"] == {"rv": "applied"}


def test_turning_or_confirming_an_edge_does_not_cover_evidence_nobody_checked(tmp_path, monkeypatch):
    """A reviewer turned an edge one document had misread; a later document that really says it that way joined the
    same edge and was turned too, and the record still said "applied" (review of item 5). The record now stops,
    reporting new_evidence, until someone looks again; the same for a confirmation."""
    import json
    from _support import _schema_entry
    from kb_pipeline import db, discovery
    from kb_pipeline.ontology import entry_model, expand_model

    supplies = {"name": "supplies", "description": "The organization supplies the other.",
                "source_parents": ["organization"], "target_parents": ["organization"]}

    def supply(u):
        ents = [_entity("Acme", "organization", u.text), _entity("Beta", "organization", u.text)]
        # a.md is misread ("Acme supplies Beta" read the other way); b.md really says Beta supplies Acme
        return ents, [{"source": "Beta", "target": "Acme", "predicate": "supplies", "description": u.text, "strength": 6}]

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=supply)
    entry = _schema_entry("s1", TYPES, predicates=[supplies])
    with db.connect(h.settings.state_db) as con:
        discovery.set_config(con, h.source.kb_id, {"graph_schema_versions": [entry], "graph_schema_active": "s1",
                                                   **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
    h.reload()
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([("a.md", "a", "Acme supplies Beta with steel.")])
    h.run("v1")
    submit(h, "rv", "relation.reverse", [{"source": "Beta", "target": "Acme", "predicate": "supplies"}])
    h.run("v2")
    show = lambda v: sorted((r["source"], r["target"], len(r["unit_ids"])) for r in h.graph(v)["relations"])
    assert show("v2") == [("Acme", "Beta", 1)] and api(h)["last_build_outcomes"] == {"rv": "applied"}
    h.set_corpus([("a.md", "a", "Acme supplies Beta with steel."), ("b.md", "b", "Since 2026 Beta supplies Acme with coal.")])
    h.run("v3")
    assert show("v3") == [("Beta", "Acme", 2)]
    state = api(h)
    assert state["last_build_outcomes"] == {"rv": "new_evidence"} and state["last_build_effects"]["rv"]["unchecked_units"] == 1
    # a confirmation keeps its mark when the edge gains evidence, and says what was not checked (a weekly report
    # saying it again must not undo it every week)
    revoke(h, "rv")
    h.set_corpus([("a.md", "a", "Acme supplies Beta with steel.")])
    h.run("v4")
    submit(h, "ok", "relation.confirm", [{"source": "Beta", "target": "Acme", "predicate": "supplies"}])
    h.set_corpus([("a.md", "a", "Acme supplies Beta with steel."), ("b.md", "b", "Since 2026 Beta supplies Acme with coal.")])
    h.run("v5")
    mark = next(r for r in h.graph("v5")["relations"] if r["source"] == "Beta")["human_verified"]
    assert mark["record"] == "ok" and len(mark["units"]) == 1 and mark["unchecked_units"] == 1
    assert api(h)["last_build_outcomes"] == {"ok": "applied"}
