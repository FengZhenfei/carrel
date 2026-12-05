"""Correction records through the real build and the corrections API: the object a preview names is the object the
build changes and the object the outcome reports on (C8(a)(b)). Preview -> commit -> build -> read back -> revoke ->
build again, on entities that resolution merges and on two employees of the same name."""
from __future__ import annotations

import pytest

from kb_pipeline.graph.corrections import ensure_corrections_file
from test_graph_candidates import harness

TYPES = [("organization", "agent"), ("customer", "agent"), ("person", "agent"), ("product", "entity")]
DOCS = {"specs/overview.md": "Acme builds the Falcon gateway. Acme is based in Oslo.",
        "notes/meeting.md": "Acme Inc confirmed the Falcon gateway schedule."}


def _entity(name, etype, text, **extra):
    return {"name": name, "type": etype, "types": {etype: 1}, "mentions": 1, "descriptions": [text], **extra}


def acme(u):
    """Acme in one document, Acme Inc in the other: resolution merges them by rule, no model needed."""
    if u.rel_path == "specs/overview.md":
        return ([_entity("Acme", "organization", "Company that builds the Falcon gateway."),
                 _entity("Falcon gateway", "product", "A gateway product.")],
                [{"source": "Acme", "target": "Falcon gateway", "predicate": "builds", "description": u.text, "strength": 8}])
    return ([_entity("Acme Inc", "organization", "Confirmed the schedule."),
             _entity("Falcon gateway", "product", "Schedule confirmed.")],
            [{"source": "Acme Inc", "target": "Falcon gateway", "predicate": "builds", "description": u.text, "strength": 5}])


@pytest.fixture
def lib(tmp_path, monkeypatch):
    h = harness(tmp_path, monkeypatch, types=TYPES, extract=acme)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, text) for path, text in DOCS.items()])
    return h


def api(h, **kw):
    from kb_server import governance
    return governance.corrections(h.settings, h.source.kb_id, **kw)


def submit(h, rid, action, targets, value=None, *, commit=True):
    state = api(h)
    payload = {"id": rid, "action": action, "targets": targets, "base_graph_version": state["last_build_version"],
               "submitted_by": "reviewer", "evidence": ["document:test"], "revision": state["revision"],
               "library_identity": state["identity"]}
    if value is not None:
        payload["value"] = value
    preview = api(h, payload=payload)
    if commit:
        api(h, payload=payload, commit=True)
    return preview


def revoke(h, rid):
    state = api(h)
    api(h, payload={"library_identity": state["identity"], "revision": state["revision"], "submitted_by": "reviewer",
                    "reason": "decided otherwise"}, revoke=rid)


def acmes(h, version):
    return sorted((e["title"], e["type"], sorted(e.get("aliases") or []))
                  for e in h.graph(version)["entities"] if "acme" in e["title"].casefold())


def test_rejecting_a_merged_entity_removes_all_of_it_and_a_revocation_brings_it_back(lib):
    """The preview named Acme, which resolution had merged with Acme Inc. The record used to be applied before
    resolution, to the Acme part alone: it said "applied" and Acme Inc stayed, with its relation."""
    lib.run("v1")
    assert acmes(lib, "v1") == [("Acme", "organization", ["Acme Inc"])]
    preview = submit(lib, "r1", "entity.reject", [{"name": "Acme"}])
    assert preview["named"] == [{"title": "Acme", "type": "organization", "scope": "", "parts": 2, "documents": 2}]
    lib.run("v2")
    assert acmes(lib, "v2") == []
    assert not [r for r in lib.graph("v2")["relations"] if "acme" in (r["source"] + r["target"]).casefold()]
    state = api(lib)
    assert state["last_build_version"] == "v2" and state["last_build_outcomes"] == {"r1": "applied"}
    assert state["last_build_effects"]["r1"]["named"][0]["title"] == "Acme"
    revoke(lib, "r1")
    lib.run("v3")
    assert acmes(lib, "v3") == [("Acme", "organization", ["Acme Inc"])]
    assert api(lib)["last_build_outcomes"] == {}


def test_a_type_set_on_a_merged_entity_keeps_it_whole(lib):
    """The record used to retype the Acme part before resolution, which then would not merge an organization with a
    customer: one entity became two, and the outcome said "applied"."""
    lib.run("v1")
    submit(lib, "r2", "entity.type", [{"name": "Acme Inc"}], "customer")
    lib.run("v2")
    assert acmes(lib, "v2") == [("Acme", "customer", ["Acme Inc"])]
    state = api(lib)
    assert state["last_build_outcomes"] == {"r2": "applied"}
    assert state["last_build_effects"]["r2"]["now"] == [
        {"title": "Acme", "type": "customer", "extracted_type": "organization", "scope": "", "parts": 2, "documents": 2}]


def test_a_selector_true_of_the_merged_entity_finds_it_at_build(lib):
    """Acme Inc with the overview's document id is true of the merged entity the preview showed, not of the Acme Inc
    part, which only the meeting notes mention: the build reported "unmatched"."""
    lib.run("v1")
    doc = f"{lib.source.kb_id}:specs/overview.md"
    submit(lib, "r3", "entity.aliases", [{"name": "Acme Inc", "doc_id": doc}], ["ACME AS"])
    lib.run("v2")
    assert acmes(lib, "v2") == [("Acme", "organization", ["ACME AS", "Acme Inc"])]
    assert api(lib)["last_build_outcomes"] == {"r3": "applied"}


def test_separate_names_the_parts_of_a_merged_entity_and_reports_when_a_merge_joins_them_again(lib):
    """Both names are one entity in the published graph, so the preview refused the record (duplicate target), and
    the keys of the parts were not in the graph at all (unmatched): a merge could not be undone by a record."""
    lib.run("v1")
    preview = submit(lib, "r4", "entity.separate", [{"name": "Acme"}, {"name": "Acme Inc"}])
    assert preview["named"] == [{"title": "Acme", "type": "organization", "scope": "", "part_of": "Acme"},
                                {"title": "Acme Inc", "type": "organization", "scope": "", "part_of": "Acme"}]
    lib.run("v2")
    assert acmes(lib, "v2") == [("Acme", "organization", []), ("Acme Inc", "organization", [])]
    assert api(lib)["last_build_outcomes"] == {"r4": "applied"}
    # a later record that merges them again wins, and the separation says it no longer holds
    submit(lib, "r5", "entity.merge", [{"name": "Acme"}, {"name": "Acme Inc"}])
    lib.run("v3")
    assert len(acmes(lib, "v3")) == 1
    state = api(lib)
    assert state["last_build_outcomes"] == {"r4": "not_effective", "r5": "applied"}
    assert state["last_build_effects"]["r4"]["reason"] == "merged"


def test_a_revoked_separation_is_undone_by_the_next_append(tmp_path, monkeypatch):
    """A merge the model judged: kept apart by a separation, the pair was stored as judged "no", and an append after
    the revocation replayed it as one (review of C8(a)). It is judged again, and merged."""
    from kb_pipeline.graph.llm import ChatClient

    def falcon(u):
        name = "Falcon Gateway" if "a.md" in u.rel_path else "Falcon Gatway"
        return [_entity(name, "product", f"{name} is a gateway product.")], []

    asked = []

    def judge(*args, **kw):
        prompt = args[1] if len(args) > 1 else kw.get("prompt") or ""
        if "deduplicating entities" in str(prompt):
            asked.append(1)
            return "1: yes spelling"
        return "1. no"

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=falcon)
    monkeypatch.setattr(ChatClient, "chat", judge)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([("a.md", "a", "Falcon Gateway is a gateway product."), ("b.md", "b", "Falcon Gatway is a gateway product.")])
    falcons = lambda v: sorted(e["title"] for e in h.graph(v)["entities"] if "falcon" in e["title"].casefold())
    h.run("v1")
    assert falcons("v1") == ["Falcon Gatway"]
    submit(h, "s1", "entity.separate", [{"name": "Falcon Gateway"}, {"name": "Falcon Gatway"}])
    h.run("v2")
    assert falcons("v2") == ["Falcon Gateway", "Falcon Gatway"]
    asked.clear()
    h.run("v2b", incremental=True)
    assert falcons("v2b") == ["Falcon Gateway", "Falcon Gatway"] and not asked     # held apart, not asked again
    revoke(h, "s1")
    h.run("v3", incremental=True)                  # the scheduler appends after a corrections change
    assert falcons("v3") == ["Falcon Gatway"]


def test_a_name_that_now_leads_to_another_thing_is_not_applied(tmp_path, monkeypatch):
    """Kim is a person in three documents and a product in two; the record rejects the person. Three more product
    documents later, the plain key "kim" is the product's: a record that named the key changed the product and said
    "applied" (review of C8(a)). A record now names Kim by name and type, keeps what its preview named, and is refused
    when the name leads to something else."""
    docs = {f"p{i}.md": "person" for i in range(3)} | {f"q{i}.md": "product" for i in range(2)}

    def kim(u):
        return [_entity("Kim", docs[u.rel_path], f"Kim ({docs[u.rel_path]}) in {u.rel_path}.")], []

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=kim)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, f"Kim in {path}.") for path in docs])
    h.run("v1")
    kims = lambda v: sorted(e["type"] for e in h.graph(v)["entities"] if e["title"] == "Kim")
    assert kims("v1") == ["person", "product"]
    with pytest.raises(ValueError, match="keys change"):
        submit(h, "k0", "entity.reject", [{"key": "kim"}], commit=False)
    preview = submit(h, "k1", "entity.reject", [{"name": "Kim", "type": "person"}])
    assert preview["named"][0]["type"] == "person"
    docs.update({f"r{i}.md": "product" for i in range(3)})
    h.set_corpus([(path, path, f"Kim in {path}.") for path in docs])
    h.run("v2")
    assert kims("v2") == ["product"] and api(h)["last_build_outcomes"] == {"k1": "applied"}


def test_separate_takes_a_part_by_its_own_name_only(lib):
    """An alias is not a part's own name: the build could not tell which part it belongs to."""
    lib.run("v1")
    with pytest.raises(ValueError, match="unmatched"):
        submit(lib, "r6", "entity.separate", [{"name": "Acme"}, {"name": "Falcon"}], commit=False)
    with pytest.raises(ValueError, match="own name"):
        submit(lib, "r7", "entity.separate", [{"name": "Acme"}, {"name": "Acme Inc", "doc_id": "x"}], commit=False)


def staff(u):
    """Two employees named 王伟, told apart by their employee number (the table route's identity), each mentioned in
    a document of their own."""
    number = "E1" if "sales" in u.rel_path else "E2"
    return ([_entity("王伟", "person", u.text, identity=f"工号:{number}",
                     external_ids=[{"scheme": "工号", "value": number}])], [])


def test_two_employees_of_one_name(tmp_path, monkeypatch):
    h = harness(tmp_path, monkeypatch, types=TYPES, extract=staff)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([("hr/sales.md", "sales", "王伟 leads the sales team."),
                  ("hr/rd.md", "rd", "王伟 writes the gateway firmware.")])
    h.run("v1")

    def wangs(version):
        return sorted((e["external_ids"][0]["value"], sorted(e.get("aliases") or []))
                      for e in h.graph(version)["entities"] if e["title"] == "王伟")

    assert wangs("v1") == [("E1", []), ("E2", [])]
    with pytest.raises(ValueError, match="ambiguous"):             # the name alone is either of them
        submit(h, "w0", "entity.aliases", [{"name": "王伟"}], ["王经理"], commit=False)
    submit(h, "w1", "entity.aliases", [{"name": "王伟", "external_id": {"scheme": "工号", "value": "E1"}}], ["王经理"])
    h.run("v2")
    assert wangs("v2") == [("E1", ["王经理"]), ("E2", [])]
    assert api(h)["last_build_outcomes"] == {"w1": "applied"}
    revoke(h, "w1")
    h.run("v3")
    assert wangs("v3") == [("E1", []), ("E2", [])]



def _row(key, title, etype="product", aliases=(), scope=""):
    return {"key": key, "title": title, "type": etype, "upper": "entity", "type_path": [etype, "entity"], "scope": scope,
            "aliases": list(aliases), "descriptions": [], "description_sources": [], "frequency": 1, "unit_ids": [],
            "doc_ids": []}


def test_a_corrected_type_is_what_the_endpoint_check_reads():
    """An edge flagged because the extraction typed an end wrongly is no violation once a correction sets the type,
    and an edge the corrected type does not fit is one. Edges at entities nobody corrected keep their flag."""
    from kb_pipeline.graph.merge import recheck_endpoint_types

    ends = {"employs": ({"organization"}, {"person"})}
    entities = [_row("acme", "Acme", "organization"), {**_row("kim", "Kim", "person"), "type_path": ["person", "agent"]},
                {**_row("lee", "Lee", "product"), "type_corrected": True, "type_path": ["person", "agent"]},
                {**_row("ann", "Ann", "person"), "type_corrected": True, "type_path": ["product", "entity"]},
                _row("bob", "Bob", "product")]
    relations = [{"source_key": "acme", "target_key": k, "predicate": "employs", "type_violation": flag}
                 for k, flag in (("lee", True), ("ann", False), ("bob", True), ("kim", False))]
    assert recheck_endpoint_types(relations, entities, ends) == 2
    assert [r["type_violation"] for r in relations] == [False, True, True, False]


# ── the corrections file's name rules (C8(b)) ──

def test_a_rejected_name_that_is_an_alias_removes_its_entity_and_its_facts():
    """The rule found Widget A by its alias and then dropped nothing; a name found nowhere was not reported; and the
    facts of a rejected entity stayed, though the file says a rejection takes them too."""
    from kb_pipeline.graph.corrections import apply_entity_rules, apply_fact_corrections, parse_corrections

    corr = parse_corrections({"entities": {"reject": ["P-100", "Nowhere"]}})
    kept, _, stats = apply_entity_rules([_row("widget a", "Widget A", aliases=["P-100"]), _row("gamma", "Gamma")], [], corr)
    assert [e["title"] for e in kept] == ["Gamma"]
    assert stats["rejected_entities"] == 1 and stats["unknown_names"] == ["Nowhere"]
    facts = [{"subject": "Widget A", "subject_key": "widget a", "property": "price", "value": "1"},
             {"subject": "Gamma", "subject_key": "gamma", "property": "price", "value": "2"}]
    left, dropped = apply_fact_corrections(facts, corr)
    assert left == facts[1:] and dropped == 1


def test_rules_that_were_skipped_are_reported():
    from kb_pipeline.graph.corrections import apply_fact_corrections, apply_relation_corrections, parse_corrections

    entities = [_row("phoenix", "Phoenix", "project"), _row("phoenix||agent", "Phoenix", "organization"),
                _row("atlas", "Atlas")]
    relations = [{"source_key": "phoenix", "target_key": "atlas", "source": "Phoenix", "target": "Atlas", "predicate": "uses"}]
    corr = parse_corrections({"relations": {"reject": [{"source": "Phoenix", "predicate": "uses", "target": "Atlas"},
                                                       {"source": "Nobody", "target": "Atlas"}]},
                              "facts": {"reject": [{"subject": "Phoenix", "property": "budget"}]}})
    left, dropped = apply_relation_corrections(relations, entities, corr)
    assert left == relations and dropped == 0                    # still never one of two same-named ends...
    facts = [{"subject": "Phoenix", "subject_key": k, "property": "budget", "value": v}
             for k, v in (("phoenix", "10"), ("phoenix||agent", "20"))]
    assert apply_fact_corrections(facts, corr) == (facts, 0)
    assert [(r["section"], r["reason"]) for r in corr["_skipped_rules"]] == [      # ...but now said
        ("relations.reject", "ambiguous"), ("relations.reject", "unknown"), ("facts.reject", "ambiguous")]


@pytest.mark.parametrize("path", ["reports/plan [final].pdf", "reports/计划[终版].pdf", "reports/what next?.md"])
def test_a_document_path_is_read_as_written_first(path):
    from kb_pipeline.graph.corrections import document_status, parse_corrections, status_on

    corr = parse_corrections({"documents": [{"path": path, "status": "superseded"}]})
    assert status_on(document_status(path, corr), today="2026-12-01") == "superseded"
    wildcard = parse_corrections({"documents": [{"path": "reports/*.pdf", "status": "archived"}]})
    assert status_on(document_status("reports/plan [final].pdf", wildcard), today="2026-12-01") == "archived"


@pytest.mark.parametrize("doc", [{"reject": ["Gamma"]}, {"entities": {"rejects": ["Gamma"]}},
                                 {"entity": {"reject": ["Gamma"]}}, {"relations": {"remove": []}}])
def test_a_section_the_format_does_not_have_is_an_error(doc):
    """Rules under a misspelled section were read as no rules at all; an error stops the build until it is fixed."""
    from kb_pipeline.graph.corrections import TEMPLATE, parse_corrections

    assert parse_corrections(doc)["errors"]
    import yaml
    template = yaml.safe_load(TEMPLATE.format(kb_id="kb_t", identity="x", folder="f", folder_yaml='"f"'))
    assert not parse_corrections({**template, "records": []})["errors"]


# ── a record goes stale only when the ontology parts it relies on change (governance foundation, item 2) ──

def _schema(types=(("object", "entity"), ("person", "agent")), definitions=None, scopes=None, predicates=()):
    from kb_pipeline.graph.extract import ExtractionSchema
    from kb_pipeline.ontology import UPPER_CLASSES

    names = tuple(t for t, _ in types)
    return ExtractionSchema(
        names, predicates=tuple(predicates),
        parent_types={t: (p if p in UPPER_CLASSES else "entity") for t, p in types},
        type_parents={t: p for t, p in types},
        type_definitions={t: f"A {t}." for t in names} | dict(definitions or {}),
        type_scopes={t: "global" for t in names} | dict(scopes or {}))


MANAGES = {"name": "manages", "description": "The source runs the target.", "source_parents": ["person"],
           "target_parents": ["object"], "multivalued": True, "core": False}


def _decided(record_payload, graph, schema):
    """A record previewed on the graph under `schema`; returns a checker: the outcome under another schema."""
    from dataclasses import replace
    from kb_pipeline.graph.corrections import parse_corrections
    from kb_pipeline.graph.governance import applicable, context, prepare_record
    from _support import _unit

    units = [replace(_unit("ua", "a"), text="Kim manages the Falcon gateway.")]
    corr = parse_corrections({"kb": {"identity": "lib"}})
    record = prepare_record({"base_graph_version": "v1", "submitted_by": "reviewer", "evidence": ["document:a"],
                             **record_payload}, graph, corr, graph_version="v1", schema=schema, units=units)

    def outcome(other):
        return applicable(record, {**corr, "_context": context(other, units)})
    return record, outcome


GRAPH = {"entities": [{"key": "kim", "title": "Kim", "type": "person", "unit_ids": ["ua"], "doc_ids": ["a"]},
                      {"key": "falcon", "title": "Falcon gateway", "type": "object", "unit_ids": ["ua"], "doc_ids": ["a"]}],
         "relations": [{"source_key": "kim", "target_key": "falcon", "source": "Kim", "target": "Falcon gateway",
                        "predicate": "manages", "unit_ids": ["ua"], "doc_ids": ["a"]}],
         "specs": [{"id": "f1", "subject": "Kim", "property": "role", "value": "lead", "unit_id": "ua"}]}


def test_an_entity_record_outlives_unrelated_ontology_changes_and_stops_at_related_ones():
    base = _schema(predicates=[MANAGES])
    record, outcome = _decided({"id": "t1", "action": "entity.type", "targets": [{"name": "Falcon gateway"}],
                                "value": "person"}, GRAPH, base)
    assert record["basis"]["schema_uses"] == {"types": ["object", "person"], "predicates": []}
    assert outcome(base) == "ready"
    # unrelated: a new type, another type's definition, the order of the menu, a predicate, the examples
    assert outcome(_schema(types=(("object", "entity"), ("person", "agent"), ("place", "entity")),
                           predicates=[MANAGES])) == "ready"
    assert outcome(_schema(types=(("person", "agent"), ("object", "entity")), predicates=[])) == "ready"
    from dataclasses import replace
    assert outcome(replace(base, examples="other examples")) == "ready"
    # related: the target type's definition, the entity's type's ancestors or scope, a type removed
    assert outcome(_schema(definitions={"person": "A person on the payroll."}, predicates=[MANAGES])) == "stale_schema"
    assert outcome(_schema(types=(("object", "concept"), ("person", "agent")), predicates=[MANAGES])) == "stale_schema"
    assert outcome(_schema(scopes={"object": "document"}, predicates=[MANAGES])) == "stale_schema"
    assert outcome(_schema(types=(("object", "entity"),), predicates=[MANAGES])) == "stale_schema"


def test_a_relation_record_stops_when_its_predicate_changes_direction_or_meaning():
    base = _schema(predicates=[MANAGES])
    record, outcome = _decided({"id": "r1", "action": "relation.reject",
                                "targets": [{"source": "Kim", "target": "Falcon gateway", "predicate": "manages"}]},
                               GRAPH, base)
    assert record["basis"]["schema_uses"] == {"types": [], "predicates": ["manages"]}
    other = {"name": "owns", "description": "x", "source_parents": ["*"], "target_parents": ["*"]}
    assert outcome(_schema(predicates=[MANAGES, other])) == "ready"
    assert outcome(_schema(predicates=[{**MANAGES, "source_parents": ["object"], "target_parents": ["person"]}])) == "stale_schema"
    assert outcome(_schema(predicates=[{**MANAGES, "description": "The source owns the target."}])) == "stale_schema"
    assert outcome(_schema(predicates=[{**MANAGES, "multivalued": False}])) == "stale_schema"
    assert outcome(_schema(predicates=[])) == "stale_schema"
    # making the constraint hard does not change what the record is about
    assert outcome(_schema(predicates=[{**MANAGES, "hard": True}])) == "ready"


def test_a_fact_record_relies_on_no_ontology_part():
    record, outcome = _decided({"id": "f1", "action": "fact.reject", "targets": [{"id": "f1"}]}, GRAPH,
                               _schema(predicates=[MANAGES]))
    assert record["basis"]["schema_uses"] == {"types": [], "predicates": []}
    assert outcome(_schema(types=(("thing2", "entity"),))) == "ready"


def test_a_record_made_before_keeps_the_whole_schema_as_its_basis():
    """A record without the parts it uses (written before this change) still reads: it is checked against the whole
    schema, list order aside."""
    base = _schema(predicates=[MANAGES])
    record, outcome = _decided({"id": "t1", "action": "entity.type", "targets": [{"name": "Falcon gateway"}],
                                "value": "person"}, GRAPH, base)
    for key in ("schema_uses", "schema_parts"):
        record["basis"].pop(key)
    assert outcome(_schema(types=(("person", "agent"), ("object", "entity")), predicates=[MANAGES])) == "ready"
    assert outcome(_schema(types=(("object", "entity"), ("person", "agent"), ("place", "entity")),
                           predicates=[MANAGES])) == "stale_schema"


def test_an_unrelated_ontology_change_keeps_a_record_through_the_build(lib):
    """End to end: a new label version that adds a type leaves the record applied; one that redefines the record's
    type stops it, and the entity is back as extracted."""
    import json
    from _support import _schema_entry
    from kb_pipeline import db, discovery
    from kb_pipeline.ontology import entry_model, expand_model

    def activate(vid, types, definitions=None):
        entry = _schema_entry(vid, types, definitions=definitions)
        with db.connect(lib.settings.state_db) as con:
            versions = json.loads(con.execute("SELECT config_json FROM kb_sources").fetchone()[0])["graph_schema_versions"]
            discovery.set_config(con, lib.source.kb_id, {
                "graph_schema_versions": [entry, *versions], "graph_schema_active": vid,
                **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
        lib.reload()

    lib.run("v1")
    submit(lib, "c1", "entity.type", [{"name": "Acme"}], "customer")
    activate("s2", TYPES + [("place", "entity")])
    lib.run("v2")
    assert acmes(lib, "v2") == [("Acme", "customer", ["Acme Inc"])]
    assert api(lib)["last_build_outcomes"] == {"c1": "applied"}
    activate("s3", TYPES, definitions={**{t: f"A {t} as the test corpus uses it." for t, _ in TYPES},
                                       "customer": "A buyer under a signed frame contract."})
    lib.run("v3")
    assert acmes(lib, "v3") == [("Acme", "organization", ["Acme Inc"])]
    assert api(lib)["last_build_outcomes"] == {"c1": "stale_schema"}


def test_a_hit_that_is_not_what_the_preview_named_is_refused():
    """The record keeps what its preview named; a build whose hit has another type or scope does not apply it."""
    from kb_pipeline.graph.governance import apply_records

    record = {"id": "t1", "action": "entity.type", "targets": [{"name": "Kim"}], "value": "customer", "state": "active",
              "named": [{"title": "Kim", "type": "person", "scope": ""}], "basis": {}}
    rows = [{"key": "kim", "title": "Kim", "type": "product", "scope": "", "aliases": [], "unit_ids": ["u"]}]
    corr = {"records": [record], "identity": "lib", "_context": {"schema_sha": "s", "source_units": {"u": "d"}}}
    record["basis"] = {"kb_identity": "lib", "graph_version": "v1", "schema_sha": "s", "source_units": {"u": "d"}}
    out, _, _, _ = apply_records(rows, [], [], corr, phase="entity", known_types=("customer", "person", "product"))
    assert out[0]["type"] == "product" and corr["_outcomes"] == {"t1": "target_changed"}
    rows[0]["type"] = "person"
    out, _, _, _ = apply_records(rows, [], [], corr, phase="entity", known_types=("customer", "person", "product"))
    assert out[0]["type"] == "customer" and corr["_outcomes"] == {"t1": "applied"}


def test_the_files_name_rules_act_on_the_merged_entity(lib):
    """entities.reject and entities.types acted on the unmerged parts: rejecting Acme left Acme Inc, which
    resolution had merged with it, and a type rule split the merged entity (review of C8(b)). They now act on the
    merged entity, like the records."""
    import yaml
    from kb_pipeline.graph.corrections import corrections_path

    path = corrections_path(lib.settings, lib.source.kb_id)
    template = yaml.safe_load(path.read_text())
    lib.run("v1")
    path.write_text(yaml.safe_dump({**template, "entities": {**template["entities"], "types": {"Acme Inc": "customer"}}},
                                   allow_unicode=True))
    lib.run("v2")
    assert acmes(lib, "v2") == [("Acme", "customer", ["Acme Inc"])]
    path.write_text(yaml.safe_dump({**template, "entities": {**template["entities"], "reject": ["Acme"]}}, allow_unicode=True))
    lib.run("v3")
    assert acmes(lib, "v3") == []
    assert lib.graph("v3")["stats"]["merge"]["corrections"]["rejected_entities"] == 1


def test_records_name_things_by_what_they_were_extracted_as(lib):
    """Two records on one entity in one review: the type record runs first at build, and the aliases record, which
    its preview saw with the extracted type, was refused as target_changed at every build (second review)."""
    lib.run("v1")
    submit(lib, "r1", "entity.type", [{"name": "Acme"}], "customer")
    submit(lib, "r2", "entity.aliases", [{"name": "Acme"}], ["ACME AS"])
    submit(lib, "r3", "entity.separate", [{"name": "Acme"}, {"name": "Acme Inc"}], commit=False)   # parts too
    lib.run("v2")
    assert acmes(lib, "v2") == [("Acme", "customer", ["ACME AS", "Acme Inc"])]
    assert api(lib)["last_build_outcomes"] == {"r1": "applied", "r2": "applied"}
    submit(lib, "r3", "entity.separate", [{"name": "Acme"}, {"name": "Acme Inc"}])                # after the type
    lib.run("v3")
    assert api(lib)["last_build_outcomes"]["r3"] == "applied"


def test_a_relation_of_one_of_two_same_named_employees_is_named_by_number():
    """With keys refused, a relation at one of two employees of one name could not be named (second review): by name
    it is ambiguous, and by name and document too when one table lists both. Their numbers tell them apart."""
    from kb_pipeline.graph.governance import end_names, resolve

    entities = [{"key": "王伟||工号:E1", "title": "王伟", "type": "person", "external_ids": [{"scheme": "工号", "value": "E1"}]},
                {"key": "王伟||工号:E2", "title": "王伟", "type": "person", "external_ids": [{"scheme": "工号", "value": "E2"}]},
                {"key": "研发部", "title": "研发部", "type": "organization"}]
    rows = [{"source_key": k, "target_key": "研发部", "source": "王伟", "target": "研发部", "predicate": "works_in",
             "doc_ids": ["staff"]} for k in ("王伟||工号:E1", "王伟||工号:E2")]
    ends = end_names(rows, entities)
    assert resolve({"targets": [{"source": "王伟", "target": "研发部", "doc_id": "staff"}]}, rows, ends=ends)[1] == "ambiguous"
    picked, status = resolve({"targets": [{"source": "王伟", "source_external_id": {"scheme": "工号", "value": "E2"},
                                           "target": "研发部"}]}, rows, ends=ends)
    assert status == "ready" and picked[0]["source_key"] == "王伟||工号:E2"


def test_a_type_record_holds_when_extraction_comes_to_agree_with_it():
    """The record set Acme from organization to customer; later documents make the extraction call Acme a customer
    itself. That is the same thing, not another one (third review): the record stays applied."""
    from kb_pipeline.graph.governance import apply_records

    basis = {"kb_identity": "lib", "graph_version": "v1", "schema_sha": "s", "source_units": {"u": "d"}}
    record = {"id": "t1", "action": "entity.type", "targets": [{"name": "Acme"}], "value": "customer", "state": "active",
              "named": [{"title": "Acme", "type": "organization", "scope": ""}], "basis": basis}
    rows = [{"key": "acme", "title": "Acme", "type": "customer", "scope": "", "aliases": [], "unit_ids": ["u"]}]
    corr = {"records": [record], "identity": "lib", "_context": {"schema_sha": "s", "source_units": {"u": "d"}}}
    apply_records(rows, [], [], corr, phase="entity", known_types=("customer", "organization"))
    assert corr["_outcomes"] == {"t1": "applied"}
