"""F19 (2026-12-02): which file types go to the model.

- Structured markdown (SKILL.md and the like, or any md opening with frontmatter): the model reads the body like any
  document, and the rules add their records (the document entity, references to files of the KB); its facts stay the
  rules' (frontmatter fields). On the rules alone the body never reached the graph.
- Web pages (.html / .htm): the parser reads their text, which goes to the model like any document.
- XML schemas (.xsd): only a file entity, like other XML; sent to the model they gave type names only.
"""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

from kb_pipeline import db
from test_graph_candidates import harness

SKILL = ("---\nname: demo-skill\ndescription: Runs the demo pipeline.\nversion: 1.2\n---\n"
         "# Demo\nUse run.py to remove doublets with Scrublet before clustering.\n")
FILES = {
    "skills/demo/SKILL.md": SKILL,
    "skills/demo/run.py": "def main():\n    return 1\n",
    "site/page.html": "<html><body><p>Gauge blocks rest on the surface plate.</p></body></html>",
    "site/old.htm": "<html><body><p>Dial indicator readings.</p></body></html>",
    "schemas/types.xsd": "<xsd:schema><xsd:simpleType name=\"ST_Percentage\"/></xsd:schema>",
    "notes/plain.md": "Plain notes about the surface plate.\n",
}
# unit text as the parser gives it: a web page as its text, everything else as written
TEXTS = {**FILES, "site/page.html": "Gauge blocks rest on the surface plate.", "site/old.htm": "Dial indicator readings."}
MODEL = {"skills/demo/SKILL.md": "Scrublet", "site/page.html": "Gauge blocks", "site/old.htm": "Dial indicator",
         "notes/plain.md": "surface plate"}


def _harness(tmp_path, monkeypatch, *, model=None):
    model = model or (lambda u: ([{"name": MODEL[u.rel_path], "type": "product", "types": {"product": 1}, "mentions": 1,
                                    "descriptions": [u.text[:80]]}], []))
    h = harness(tmp_path, monkeypatch, extract=model)
    for rel, text in FILES.items():
        path = h.settings.mirror_root / "test" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    h.set_corpus([(rel, "x", TEXTS[rel]) for rel in FILES])
    h.facts_sent = []

    class Facts:
        fingerprint = "synthetic-facts-v1"

        def __init__(self, *a, **kw):
            pass

        def extract(self, unit, **kw):
            h.facts_sent.append(unit.rel_path)
            return NS(facts=[], calls=1, stats={})

    monkeypatch.setattr("kb_pipeline.graph.facts.FactExtractor", Facts)
    # every unit the facts phase may send to the model is sent: what stays out is kept out by its route
    monkeypatch.setattr("kb_pipeline.graph.facts.wants_narrative_facts", lambda unit, kind=None: True)
    return h


def test_routes_by_file_type():
    from kb_pipeline.graph.deterministic import route_for

    assert [route_for(p) for p in ("a/page.html", "a/old.htm", "a/types.xsd", "a/data.xml", "a/SKILL.md", "a/notes.md")] == \
        ["llm", "llm", "code_plain", "code_plain", "structured_md", "llm"]
    assert route_for("a/notes.md", first_line="---") == "structured_md"
    assert route_for("a/TYPES.XSD") == "code_plain" and route_for("a/Index.HTML") == "llm"


def test_structured_markdown_body_goes_to_the_model_and_the_rule_records_stay(tmp_path, monkeypatch):
    h = _harness(tmp_path, monkeypatch)
    h.run("v1")
    sent = {rel for rel, _ in h.extracted}
    # the body of SKILL.md and both web pages reach the model; the schema, the code and nothing else do not
    assert sent == {"skills/demo/SKILL.md", "site/page.html", "site/old.htm", "notes/plain.md"}
    graph = h.graph("v1")
    ents = {e["title"]: e for e in graph["entities"]}
    assert ents["Scrublet"]["type"] == "product"                       # the model's record from the body
    assert ents["demo-skill"]["type"] == "skill" and ents["demo-skill"]["exact"]     # the rules' document entity
    assert ents["schemas/types.xsd"]["type"] == "module"              # a schema builds its file entity only
    assert "ST_Percentage" not in ents
    assert {"Gauge blocks", "Dial indicator", "surface plate"} <= set(ents)
    by_key = {e["key"]: e["title"] for e in graph["entities"]}
    triples = {(by_key[r["source_key"]], r["predicate"], by_key[r["target_key"]]) for r in graph["relations"]}
    assert ("demo-skill", "references", "skills/demo/run.py") in triples
    assert graph["stats"]["merge"]["rule_records_added"] == {"units": 1, "entities": 2, "relations": 1}
    # facts: the frontmatter by rule; the body of SKILL.md, the code and the schema are not sent to fact extraction
    assert ("demo-skill", "version", "1.2") in {(f.get("subject"), f.get("property"), f.get("value")) for f in graph["specs"]}
    assert set(h.facts_sent) == {"site/page.html", "site/old.htm", "notes/plain.md"}
    # the stored row of SKILL.md is the model's own output: the rule records are added when a build reads it
    from kb_pipeline.graph.build import graph_paths
    from kb_pipeline.graph.units import read_units

    skill = next(u for u in read_units(graph_paths(h.settings, h.source, "v1").units_file)
                 if u.rel_path == "skills/demo/SKILL.md")
    with db.connect(h.settings.state_db) as con:
        rows = con.execute("SELECT entities_json, model FROM graph_extractions WHERE kb_id=? AND unit_id=?",
                           (h.source.kb_id, skill.unit_id)).fetchall()
    assert len(rows) == 1 and rows[0]["model"] == "synthetic"
    assert [e["name"] for e in json.loads(rows[0]["entities_json"])] == ["Scrublet"]
    h.q.close()


def test_a_malformed_reply_on_structured_markdown_is_still_retried(tmp_path, monkeypatch):
    """The rule records are not stored with the model's row: a reply that left no records and was malformed is not
    taken for a finished unit because the rules gave the unit a document entity."""
    from kb_pipeline.graph import unit_cache
    from kb_pipeline.graph.deterministic import DeterministicExtractor

    h = _harness(tmp_path, monkeypatch)
    h.run("v1")
    from kb_pipeline.graph.build import graph_paths
    from kb_pipeline.graph.units import read_units

    units = read_units(graph_paths(h.settings, h.source, "v1").units_file)
    det = DeterministicExtractor(units, file_for=lambda rel: h.settings.mirror_root / "test" / rel, kb_id=h.source.kb_id)
    skill = next(u for u in units if u.rel_path == "skills/demo/SKILL.md")
    assert (det.wants(skill), det.adds(skill), det.uses_rules(skill)) == (False, True, True)
    malformed = {"entities": [], "relations": [], "stats": {"malformed": 1}}
    assert unit_cache.valid_ids({skill.unit_id: malformed}) == set()
    added = det.with_rule_records(skill, malformed)
    assert malformed == {"entities": [], "relations": [], "stats": {"malformed": 1}}     # the row itself is untouched
    assert [e["name"] for e in added["entities"]] == ["demo-skill", "skills/demo/run.py"]
    assert added["stats"]["malformed"] == 1 and added["stats"]["rule_records"]["builder"] == "structured_md"
    code = next(u for u in units if u.rel_path == "skills/demo/run.py")
    xsd = next(u for u in units if u.rel_path == "schemas/types.xsd")
    page = next(u for u in units if u.rel_path == "site/page.html")
    assert [(det.wants(u), det.adds(u), det.uses_rules(u)) for u in (code, xsd, page)] == \
        [(True, False, True), (True, False, True), (False, False, False)]
    h.q.close()


def _rule(name, etype, desc="", *, title=False):
    """A rule record as with_rule_records adds it; title: the document's own entity (not a file it references)."""
    return {"name": name, "type": etype, "types": {etype: 1}, "mentions": 1, "descriptions": [desc] if desc else [],
            "exact": True, "rule_record": True, **({"document_title": True} if title else {})}


def _model(name, etype, n=1):
    return {"name": name, "type": etype, "types": {etype: n}, "mentions": n, "descriptions": [f"{name}, as the body puts it"]}


def _rel(source, target, predicate="related_to", *, rule=False):
    return {"source": source, "target": target, "predicate": predicate, "descriptions": [f"{source} {predicate} {target}"],
            "strength": 1.0, **({"rule_record": True} if rule else {})}


def _merge(rows, units, *, upper=None, **kw):
    from kb_pipeline.graph.deterministic import ALLOWED_ENDS, TYPES, UPPER
    from kb_pipeline.graph.merge import merge_extractions

    parents = {"workflow": "process", "product": "entity", "technique": "concept", "meeting": "event",
               "decision": "concept", "person": "agent", "topic": "concept", **(upper or {})}
    return merge_extractions(units, rows, entity_types=tuple(parents) + TYPES, upper_parents=parents,
                             allowed_ends=dict(ALLOWED_ENDS), exact_types=UPPER, **kw)


def _triples(out):
    title = {e["key"]: e["title"] for e in out["entities"]}
    return {(title[r["source_key"]], r["predicate"], title[r["target_key"]]) for r in out["relations"]}


def test_the_model_naming_a_rule_entity_under_another_key_keeps_every_edge():
    """2026-12-02 reviews: the model reads the body of SKILL.md and names the skill itself, typed as a workflow (a
    type keyed per document); the rules key their document entity globally. In one key table the name had two keys,
    turned ambiguous, and every edge naming it was lost -- the rule's references edge and the model's own edges.
    Each origin now keys and resolves its own names, as in a row of its own: both nodes and every edge stay."""
    from _support import _unit

    u1, u2 = _unit("u1", doc="kb:skill", order=0), _unit("u2", doc="kb:skill", order=1)
    rows = {
        "u1": {"entities": [_model("demo-skill", "workflow"), _model("Scrublet", "product"),
                            _rule("demo-skill", "skill", "Runs the demo pipeline.", title=True), _rule("skills/demo/run.py", "module")],
               "relations": [_rel("demo-skill", "Scrublet"), _rel("demo-skill", "skills/demo/run.py", "references", rule=True)]},
        "u2": {"entities": [_model("demo-skill", "workflow", n=2), _model("FlowIO", "product")],
               "relations": [_rel("FlowIO", "demo-skill")]},
    }
    out = _merge(rows, [u1, u2], unit_kinds={"u1": "body", "u2": "body"})
    nodes = {(e["type"], e["scope"]): e for e in out["entities"] if e["title"] == "demo-skill"}
    assert set(nodes) == {("skill", ""), ("workflow", "kb:skill")}
    assert nodes[("skill", "")]["exact"] and not nodes[("workflow", "kb:skill")]["exact"]
    keys = {r["predicate"]: r for r in out["relations"]}
    assert keys["references"]["source_key"] == nodes[("skill", "")]["key"]
    model_edges = [r for r in out["relations"] if r["predicate"] == "related_to"]
    assert len(model_edges) == 2
    assert all(nodes[("workflow", "kb:skill")]["key"] in (r["source_key"], r["target_key"]) for r in model_edges)
    assert "rule_mentions_joined" not in out["stats"]


def test_recurring_notes_sharing_a_title_keep_their_meetings_apart():
    """Round 2 of the reviews: two minutes whose frontmatter title is the same. The rules key both document entities
    to one global node (as before F19); the model reads each note as an undated meeting, keyed per document. Joined
    to the rule's key, both meetings' content pooled on that one node; each meeting now keeps its own node."""
    from dataclasses import replace

    from _support import _unit

    u1 = replace(_unit("u1", doc="kb:m1"), doc_date="2024-03-01")
    u2 = replace(_unit("u2", doc="kb:m2", order=1), doc_date="2024-03-08")
    rows = {uid: {"entities": [_model("Weekly sync", "meeting"), _model(decision, "decision"), _rule("Weekly sync", "document", title=True)],
                  "relations": [_rel("Weekly sync", decision, "results_in")]}
            for uid, decision in (("u1", "Budget freeze"), ("u2", "Hiring pause"))}
    out = _merge(rows, [u1, u2], unit_kinds={"u1": "body", "u2": "body"})
    meetings = {e["scope"]: e for e in out["entities"] if e["title"] == "Weekly sync" and e["type"] == "meeting"}
    assert set(meetings) == {"kb:m1", "kb:m2"}
    rule_node = next(e for e in out["entities"] if e["title"] == "Weekly sync" and e["type"] == "document")
    assert rule_node["scope"] == "" and not rule_node["descriptions"]          # the rules' node holds no meeting
    by_key = {e["key"]: e for e in out["entities"]}
    decided = {(by_key[r["source_key"]]["scope"], by_key[r["target_key"]]["title"]) for r in out["relations"]}
    assert decided == {("kb:m1", "Budget freeze"), ("kb:m2", "Hiring pause")}


def test_the_model_does_not_retype_a_rule_entity_nor_flag_its_references():
    """The model typed the skill twice as a technique (a concept): voting, it used to retype the rule's entity, and
    the references edge (whose source must be an entity or a document) was flagged as a type violation."""
    from _support import _unit

    u1 = _unit("u1", doc="kb:skill")
    rows = {"u1": {"entities": [_model("demo-skill", "technique", n=2), _rule("demo-skill", "skill", title=True),
                                _rule("skills/demo/run.py", "module")],
                   "relations": [_rel("demo-skill", "skills/demo/run.py", "references", rule=True)]}}
    out = _merge(rows, [u1], unit_kinds={"u1": "body"})
    skill = [e for e in out["entities"] if e["title"] == "demo-skill"]
    assert len(skill) == 1             # a concept is keyed globally, as the rules key the skill: one node
    assert (skill[0]["type"], skill[0]["upper"], skill[0]["kind"]) == ("skill", "entity", "instance")
    ref = next(r for r in out["relations"] if r["predicate"] == "references")
    assert not ref["type_violation"]
    assert out["stats"]["rule_mentions_joined"] == 1


def test_what_a_document_title_names_is_typed_by_the_model():
    """Round 3 of the reviews: a rule entity typed only as a document (the title of a README, a note, the minutes of a
    meeting) names whatever the title names. Where the model keys that name to the same node, its reading types the
    node -- a dated meeting, a README's product, a note about a person -- and the rule's type is the fallback; the
    rule's references edge from it is not flagged, whatever the node became. A skill stays a skill (test above)."""
    from _support import _unit

    cases = [("2024-03-01 Weekly sync", "meeting", "event", "document"), ("Toolkit", "product", "entity", "readme"),
             ("Alice Chen", "person", "agent", "document")]
    for title, mtype, upper, rtype in cases:
        u1 = _unit("u1", doc="kb:note")
        rows = {"u1": {"entities": [_model(title, mtype), _rule(title, rtype, title=True), _rule("notes/agenda.md", "document")],
                       "relations": [_rel(title, "notes/agenda.md", "references", rule=True)]}}
        out = _merge(rows, [u1], unit_kinds={"u1": "body"})
        node = [e for e in out["entities"] if e["title"] == title]
        assert len(node) == 1 and (node[0]["type"], node[0]["upper"], node[0]["exact"]) == (mtype, upper, True), title
        ref = next(r for r in out["relations"] if r["predicate"] == "references")
        assert not ref["type_violation"], title
        assert out["stats"]["rule_mentions_joined"] == 1
    # nobody else typed the title: the rule's type stands
    u1 = _unit("u1", doc="kb:note")
    out = _merge({"u1": {"entities": [_rule("Toolkit", "readme", title=True)], "relations": []}}, [u1], unit_kinds={"u1": "body"})
    assert [(e["title"], e["type"]) for e in out["entities"]] == [("Toolkit", "readme")]


def test_a_skill_body_does_not_decide_how_other_documents_key_the_skill():
    """Round 3 of the reviews: the body of SKILL.md typed the skill's name as a workflow three times, a note typed it
    once as a product. Counted together, the workflow won, every document keyed the name per document, and the note's
    edge about the skill no longer reached the skill. A document outside the rule documents keys the name without
    their votes, as before their bodies were read."""
    from _support import _unit

    u1, u2 = _unit("u1", doc="kb:skill", order=0), _unit("u2", doc="kb:note", order=1)
    rows = {"u1": {"entities": [_model("demo-skill", "workflow", n=3), _rule("demo-skill", "skill", title=True), _rule("skills/demo/run.py", "module")],
                   "relations": [_rel("demo-skill", "skills/demo/run.py", "references", rule=True)]},
            "u2": {"entities": [_model("demo-skill", "product"), _model("Analytics team", "person")],
                   "relations": [_rel("Analytics team", "demo-skill", "uses")]}}
    out = _merge(rows, [u1, u2], unit_kinds={"u1": "body", "u2": "body"})
    by_key = {e["key"]: e for e in out["entities"]}
    uses = next(r for r in out["relations"] if r["predicate"] == "uses")
    refs = next(r for r in out["relations"] if r["predicate"] == "references")
    assert uses["target_key"] == refs["source_key"] == "demo-skill"           # the note reaches the rules' skill node
    assert by_key["demo-skill"]["exact"] and sorted(by_key["demo-skill"]["doc_ids"]) == ["kb:note", "kb:skill"]
    # the body's own reading keeps its node in the skill's document
    assert ("workflow", "kb:skill") in {(e["type"], e["scope"]) for e in out["entities"] if e["title"] == "demo-skill"}


def test_a_boilerplate_verdict_of_the_model_leaves_the_rule_records_as_they_were():
    """The model judged the first unit of a README boilerplate (badges, a licence header): that applies to what the
    model extracted there, not to the rule's document entity and its references, which keep the kind a rule row had."""
    from _support import _unit

    u1 = _unit("u1", doc="kb:readme")
    rows = {"u1": {"entities": [_model("Badge", "product"), _rule("demo", "readme", title=True), _rule("docs/guide.md", "document")],
                   "relations": [_rel("demo", "docs/guide.md", "references", rule=True)]}}
    out = _merge(rows, [u1], unit_kinds={"u1": "boilerplate"}, rule_unit_kinds={"u1": "body"})
    ents = {e["title"]: e for e in out["entities"]}
    assert ents["Badge"]["boilerplate"] and not ents["demo"]["boilerplate"] and not ents["docs/guide.md"]["boilerplate"]
    ref = next(r for r in out["relations"] if r["predicate"] == "references")
    assert not ref["boilerplate"] and ref["strength_sum"] == 1.0


def test_rows_without_rule_records_merge_as_before():
    """Code rows (exact records, no rule_record mark) and plain model rows: nothing joins, nothing changes."""
    from _support import _unit

    u1, u2 = _unit("u1", doc="kb:code"), _unit("u2", doc="kb:code", order=1)
    rows = {"u1": {"entities": [{"name": "helper", "type": "function", "types": {"function": 1}, "mentions": 1,
                                 "descriptions": [], "exact": True}], "relations": []},
            "u2": {"entities": [_model("helper", "workflow")], "relations": []}}
    out = _merge(rows, [u1, u2], unit_kinds={"u1": "body", "u2": "body"})
    # Identical rows produce one document-scoped node.
    assert sorted((e["key"], e["title"], e["type"], e["exact"]) for e in out["entities"]) == \
        [("kb:code::helper", "helper", "function", True)]
    assert "rule_mentions_joined" not in out["stats"]


def test_structured_markdown_whose_body_gave_nothing_still_builds(tmp_path, monkeypatch):
    """A corpus of structured markdown only, where the model found nothing in the body: the rule records count for
    the "extraction returned nothing" check, as they did when they were stored rows of their own."""
    h = harness(tmp_path, monkeypatch, extract=lambda u: ([], []))
    path = h.settings.mirror_root / "test" / "skills/demo/SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SKILL, encoding="utf-8")
    h.set_corpus([("skills/demo/SKILL.md", "x", SKILL)])
    h.run("v1")
    assert {e["title"] for e in h.graph("v1")["entities"]} == {"demo-skill"}
    h.q.close()


def test_round_four_details_of_the_rules_own_records():
    """Round 4 of the reviews (no bug left, five details):
    - an off-schema reading of a title does not beat the rule's known type;
    - only the rules' own edges are free of the endpoint check: the model's references edge is checked as before, and
      the rules' edge keeps no flag after a correction and stays under a hard constraint;
    - a model type named like a rule type keeps the label set's parent;
    - a file the document references is not a title: the model's reading of its path does not retype it."""
    from _support import _unit
    from kb_pipeline.graph.deterministic import ALLOWED_ENDS
    from kb_pipeline.graph.merge import exclude_hard_violations, recheck_endpoint_types

    u1 = _unit("u1", doc="kb:note")
    out = _merge({"u1": {"entities": [_model("Design review", "meeting minutes"), _rule("Design review", "document", title=True)],
                         "relations": []}}, [u1], unit_kinds={"u1": "body"})
    assert [(e["title"], e["type"]) for e in out["entities"]] == [("Design review", "document")]

    rows = {"u1": {"entities": [_model("2024-03-01 Weekly sync", "meeting"), _rule("2024-03-01 Weekly sync", "document", title=True),
                                _rule("notes/agenda.md", "document"), _model("Alice Chen", "person"), _model("Q3 report", "product")],
                   "relations": [_rel("2024-03-01 Weekly sync", "notes/agenda.md", "references", rule=True),
                                 _rel("Alice Chen", "Q3 report", "references")]}}
    out = _merge(rows, [u1], unit_kinds={"u1": "body"})
    edges = {(r["source"], r["target"]): r for r in out["relations"]}
    rule_edge, model_edge = edges[("2024-03-01 Weekly sync", "notes/agenda.md")], edges[("Alice Chen", "Q3 report")]
    assert (rule_edge["type_violation"], rule_edge.get("rule_edge")) == (False, True)
    assert model_edge["type_violation"] is True and "rule_edge" not in model_edge
    meeting = next(e for e in out["entities"] if e["title"] == "2024-03-01 Weekly sync")
    assert meeting["upper"] == "event"
    meeting["type_corrected"] = True
    recheck_endpoint_types(out["relations"], out["entities"], dict(ALLOWED_ENDS))
    assert rule_edge["type_violation"] is False
    kept, excluded = exclude_hard_violations(out["relations"], out["entities"], dict(ALLOWED_ENDS), {"references"})
    assert rule_edge in kept and [r["source"] for r in excluded] == ["Alice Chen"]

    rows = {"u1": {"entities": [_model("Starter Package", "package"), _rule("Starter Package", "readme", title=True)],
                   "relations": []}}
    out = _merge(rows, [u1], upper={"package": "entity"}, unit_kinds={"u1": "body"})
    assert [(e["type"], e["upper"]) for e in out["entities"]] == [("package", "entity")]

    rows = {"u1": {"entities": [_rule("Agent guide", "instructions", title=True), _rule("notes.txt", "document"),
                                _model("notes.txt", "topic")],
                   "relations": [_rel("Agent guide", "notes.txt", "references", rule=True)]}}
    out = _merge(rows, [u1], unit_kinds={"u1": "body"})
    target = next(e for e in out["entities"] if e["title"] == "notes.txt")
    assert (target["type"], target["upper"]) == ("document", "document")
    assert not next(r for r in out["relations"] if r["predicate"] == "references")["type_violation"]


def test_a_homonym_split_is_decided_once_for_a_name_the_rules_give():
    """Round 4: decided once over every mention and once outside the rule documents, one reading of a skill's name
    (the product) landed on two nodes. The split of such a name is decided outside the rule documents, for all."""
    from _support import _unit

    units = [_unit("u1", doc="kb:skill"), _unit("u2", doc="kb:skill", order=1), _unit("u3", doc="kb:n1", order=2),
             _unit("u4", doc="kb:n2", order=3)]
    rows = {"u1": {"entities": [_model("Mercury", "technique", n=4), _rule("Mercury", "skill", title=True)], "relations": []},
            "u2": {"entities": [_model("Mercury", "product")], "relations": []},
            "u3": {"entities": [_model("Mercury", "product")], "relations": []},
            "u4": {"entities": [_model("Mercury", "product")], "relations": []}}
    out = _merge(rows, units, unit_kinds={u.unit_id: "body" for u in units})
    nodes = [e for e in out["entities"] if e["title"] == "Mercury"]
    assert [e["key"] for e in nodes] == ["mercury"] and sorted(nodes[0]["unit_ids"]) == ["u1", "u2", "u3", "u4"]
    assert out["stats"]["homonyms_split"] == 0


def test_round_five_details():
    """Round 5 of the reviews (three details):
    - the reference the rules read stays a rule edge when the model states it too (no flag, kept under a hard
      constraint);
    - a rule name with no mentions outside the rule documents is still split by its readings there;
    - a code node keeps the rule route's parent for a model's type of a rule type's name, as before F19."""
    from _support import _unit
    from kb_pipeline.graph.deterministic import ALLOWED_ENDS
    from kb_pipeline.graph.merge import exclude_hard_violations

    u1 = _unit("u1", doc="kb:minutes")
    rows = {"u1": {"entities": [_model("2024-03-01 Weekly sync", "meeting"), _rule("2024-03-01 Weekly sync", "document", title=True),
                                _rule("notes/agenda.md", "document"), _model("notes/agenda.md", "document")],
                   "relations": [_rel("2024-03-01 Weekly sync", "notes/agenda.md", "references", rule=True),
                                 _rel("2024-03-01 Weekly sync", "notes/agenda.md", "references")]}}
    out = _merge(rows, [u1], upper={"document": "document"}, unit_kinds={"u1": "body"})
    ref = next(r for r in out["relations"] if r["predicate"] == "references")
    assert (ref["type_violation"], ref.get("rule_edge"), ref["evidence"]) == (False, True, 1)
    kept, excluded = exclude_hard_violations(out["relations"], out["entities"], dict(ALLOWED_ENDS), {"references"})
    assert ref in kept and not excluded

    units = [_unit(uid, doc=doc, order=i) for i, (uid, doc) in
             enumerate([("u1", "kb:readme1"), ("u2", "kb:readme1"), ("u3", "kb:readme2"), ("u4", "kb:readme2")])]
    rows = {"u1": {"entities": [_model("Carrel", "person", n=3), _rule("Carrel", "readme", title=True)], "relations": []},
            "u2": {"entities": [_model("Carrel", "product")], "relations": []},
            "u3": {"entities": [_model("Carrel", "person", n=3), _rule("Carrel", "readme", title=True)], "relations": []},
            "u4": {"entities": [_model("Carrel", "product")], "relations": []}}
    out = _merge(rows, units, unit_kinds={u.unit_id: "body" for u in units})
    assert out["stats"]["homonyms_split"] == 1
    assert sorted(e["key"] for e in out["entities"] if e["title"] == "Carrel") == ["carrel", "carrel||entity"]

    u1, u2 = _unit("u1", doc="kb:code"), _unit("u2", doc="kb:doc", order=1)
    rows = {"u1": {"entities": [{"name": "requests", "type": "module", "types": {"module": 1}, "mentions": 1,
                                 "descriptions": [], "exact": True}], "relations": []},
            "u2": {"entities": [_model("requests", "package", n=2)], "relations": []}}
    out = _merge(rows, [u1, u2], upper={"package": "entity"}, unit_kinds={"u1": "body", "u2": "body"})
    node = next(e for e in out["entities"] if e["title"] == "requests")
    assert (node["type"], node["upper"]) == ("package", "concept")          # the rule route's parent, as before F19
    # round 6: the same for a code file a SKILL.md references (its reference target is a rule record, not a title)
    u3 = _unit("u3", doc="kb:skill", order=2)
    rows = {"u1": {"entities": [{"name": "src/core.py", "type": "module", "types": {"module": 1}, "mentions": 1,
                                 "descriptions": [], "exact": True}], "relations": []},
            "u2": {"entities": [_model("src/core.py", "package", n=3)], "relations": []},
            "u3": {"entities": [_rule("demo-skill", "skill", title=True), _rule("src/core.py", "module")],
                   "relations": [_rel("demo-skill", "src/core.py", "references", rule=True)]}}
    out = _merge(rows, [u1, u2, u3], upper={"package": "entity"}, unit_kinds={"u1": "body", "u2": "body", "u3": "body"})
    node = next(e for e in out["entities"] if e["title"] == "src/core.py")
    assert (node["type"], node["upper"]) == ("package", "concept")


def test_a_turned_or_absorbed_rule_edge():
    """Round 5: a person's relation.reverse turns a rule edge into a reading of their own -- it loses the rule-edge
    mark and is checked like any edge; two edges that are one assertion keep the mark if either is a rule edge."""
    from _support import _unit
    from kb_pipeline.graph.deterministic import ALLOWED_ENDS
    from kb_pipeline.graph.governance import reverse_relation
    from kb_pipeline.graph.resolution import absorb_edge

    u1 = _unit("u1", doc="kb:minutes")
    rows = {"u1": {"entities": [_model("2024-03-01 Weekly sync", "meeting"), _rule("2024-03-01 Weekly sync", "document", title=True),
                                _rule("notes/agenda.md", "document")],
                   "relations": [_rel("2024-03-01 Weekly sync", "notes/agenda.md", "references", rule=True)]}}
    out = _merge(rows, [u1], unit_kinds={"u1": "body"})
    row = next(r for r in out["relations"] if r["predicate"] == "references")
    assert row.get("rule_edge") and not row["type_violation"]
    relations, _, joined = reverse_relation(out["relations"], row, {"id": "rec-1"}, out["entities"], dict(ALLOWED_ENDS))
    turned = next(r for r in relations if r.get("reversed_by") == "rec-1")
    assert not joined and "rule_edge" not in turned and turned["type_violation"]     # a meeting is no reference target
    edge = {"type_violation": True, "evidence": 1, "strength_sum": 1.0, "descriptions": [], "description_sources": []}
    slot = dict(edge)
    absorb_edge(slot, {**edge, "rule_edge": True, "type_violation": False})
    assert slot["rule_edge"] and not slot["type_violation"]
