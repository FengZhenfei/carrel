"""Hard endpoint constraints (governance foundation, item 4): a label file can mark a predicate's endpoint constraint
hard; an edge outside it then leaves the graph instead of being only marked, and is kept beside the graph with the
reason. Correcting an endpoint's type that the extraction got wrong keeps a correct edge."""
from __future__ import annotations

from kb_pipeline import ontology
from kb_pipeline.graph.corrections import ensure_corrections_file
from test_correction_records import TYPES, _entity, api, submit
from test_graph_candidates import harness

EMPLOYS = {"name": "employs", "description": "The organization employs the person.", "source_parents": ["organization"],
           "target_parents": ["person"]}
OWNS = {"name": "owns", "description": "The organization owns the thing.", "source_parents": ["organization"],
        "target_parents": ["product"]}


def test_the_flag_is_kept_by_the_label_file_and_the_config():
    from kb_pipeline.graph.extract import ExtractionSchema
    from kb_pipeline.limits import normalize_predicates

    model, _ = ontology.normalize_model({"types": [{"name": t, "is_a": p} for t, p in TYPES],
                                         "predicates": [{**EMPLOYS, "hard": True}, OWNS], "profile": {"axis": "none"}})
    text = ontology.dump_linkml(ontology.to_linkml(model, name="kb_x", version="v1"))
    assert "carrel_hard_ends: 'true'" in text or 'carrel_hard_ends: "true"' in text or "carrel_hard_ends: true" in text
    back, _ = ontology.from_linkml(ontology.load_linkml(text))
    assert {p["name"]: p.get("hard", False) for p in back["predicates"]} == {"employs": True, "owns": False}
    assert "hard" not in next(p for p in back["predicates"] if p["name"] == "owns")      # absent unless set
    config = ontology.expand_model(back)
    assert [p.get("hard", False) for p in normalize_predicates(config["graph_predicates"])] == [True, False]
    assert ExtractionSchema.from_model(back).hard_predicates() == {"employs"}


def staff(u):
    """Acme employs Kim (fits), employs the Falcon gateway (a product: outside the constraint), owns Kim (a person
    owned: outside a soft constraint); Beta employs Lee, whom the extraction typed as a product by mistake."""
    if u.rel_path == "hr/acme.md":
        return ([_entity("Acme", "organization", u.text), _entity("Kim", "person", u.text),
                 _entity("Falcon gateway", "product", u.text)],
                [{"source": "Acme", "target": "Kim", "predicate": "employs", "description": u.text, "strength": 8},
                 {"source": "Acme", "target": "Falcon gateway", "predicate": "employs", "description": u.text, "strength": 4},
                 {"source": "Acme", "target": "Kim", "predicate": "owns", "description": u.text, "strength": 3}])
    return ([_entity("Beta", "organization", u.text), _entity("Lee", "product", u.text)],
            [{"source": "Beta", "target": "Lee", "predicate": "employs", "description": u.text, "strength": 7}])


def build_library(tmp_path, monkeypatch, *, hard):
    import json
    from _support import _schema_entry
    from kb_pipeline import db, discovery
    from kb_pipeline.ontology import entry_model, expand_model

    h = harness(tmp_path, monkeypatch, types=TYPES, extract=staff)
    entry = _schema_entry("s1", TYPES, predicates=[{**EMPLOYS, **({"hard": True} if hard else {})}, OWNS])
    with db.connect(h.settings.state_db) as con:
        discovery.set_config(con, h.source.kb_id, {"graph_schema_versions": [entry], "graph_schema_active": "s1",
                                                   **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
    h.reload()
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([("hr/acme.md", "acme", "Acme employs Kim and makes the Falcon gateway; Acme owns Kim."),
                  ("hr/beta.md", "beta", "Beta employs Lee.")])
    return h


def edges(graph):
    return sorted((r["source"], r["predicate"], r["target"], bool(r.get("type_violation"))) for r in graph["relations"])


def test_an_edge_outside_a_hard_constraint_leaves_the_graph_with_its_reason(tmp_path, monkeypatch):
    h = build_library(tmp_path, monkeypatch, hard=True)
    h.run("v1")
    graph = h.graph("v1")
    assert edges(graph) == [("Acme", "employs", "Kim", False), ("Acme", "owns", "Kim", True)]   # soft: kept, marked
    assert sorted((r["source"], r["target"], r["excluded"]["reason"], r["excluded"]["target_type"])
                  for r in graph["excluded_relations"]) == [("Acme", "Falcon gateway", "endpoint_types", "product"),
                                                            ("Beta", "Lee", "endpoint_types", "product")]
    assert graph["stats"]["merge"]["hard_excluded"] == 2
    # Lee is a person: once the type is corrected, the correct edge is in the graph again
    submit(h, "t1", "entity.type", [{"name": "Lee"}], "person")
    h.run("v2")
    graph = h.graph("v2")
    assert ("Beta", "employs", "Lee", False) in edges(graph)
    assert [(r["source"], r["target"]) for r in graph["excluded_relations"]] == [("Acme", "Falcon gateway")]
    assert api(h)["last_build_outcomes"] == {"t1": "applied"}


def test_without_a_hard_constraint_the_graph_is_as_before(tmp_path, monkeypatch):
    h = build_library(tmp_path, monkeypatch, hard=False)
    h.run("v1")
    graph = h.graph("v1")
    assert ("Acme", "employs", "Falcon gateway", True) in edges(graph) and ("Beta", "employs", "Lee", True) in edges(graph)
    assert "excluded_relations" not in graph and "hard_excluded" not in graph["stats"]["merge"]


def test_label_induction_never_sets_a_hard_constraint():
    """Only a label file marks a constraint hard: a model that answers with the flag does not."""
    from kb_pipeline.graph import schema as graph_schema
    from test_graph_schema import _client

    answers = ["Synthetic module specifications", "English", "You are an expert.",
               '{"entity_types": ["sample module", "pin"]}',
               '{"parent_types": {"sample module": "component", "pin": "interface"}}',
               '{"predicates": [{"name": "has_pin", "description": "d", "source_parents": ["component"],'
               ' "target_parents": ["interface"], "hard": true}]}',
               '{"types": {"sample module": {"definition": "a module", "scope": "global"},'
               ' "pin": {"definition": "a terminal", "scope": "document"}}}',
               '{"axis": "version"}']
    out = graph_schema.suggest(_client(answers), ["sample text"])
    assert [p.get("hard", False) for p in out["model"]["predicates"] if p["name"] == "has_pin"] == [False]


def test_making_a_constraint_hard_is_a_label_change(tmp_path, monkeypatch):
    """The flag was in no fingerprint: adopting the same labels plus hard looked like no change, so nothing was
    rebuilt and a resumed build kept its merge (review of item 4). Labels without the flag keep their fingerprint."""
    from kb_pipeline.graph.build import graph_cache_fingerprint

    prints = []
    for hard in (False, True, False):
        h = build_library(tmp_path / str(len(prints)), monkeypatch, hard=hard)
        prints.append(graph_cache_fingerprint(h.settings, h.source))
    assert prints[0] != prints[1] and prints[0] == prints[2]


def test_label_reinduction_keeps_a_hard_constraint_as_people_set_it():
    """A threshold rebuild induces labels again and adopts them: a hard predicate the documents no longer support was
    replaced by the model's proposal and lost the flag, and a composition predicate kept as hard was widened to any
    type at either end (review of item 4). It is kept as it was, with the types its ends name."""
    from kb_pipeline.graph.schema_reuse import reuse_supported_model

    old, _ = ontology.normalize_model({"types": [{"name": t, "is_a": p} for t, p in TYPES + [("module", "part")]],
                                       "predicates": [{**EMPLOYS, "hard": True},
                                                      {"name": "part_of", "description": "x", "source_parents": ["module"],
                                                       "target_parents": ["product"], "hard": True}],
                                       "profile": {"axis": "none"}})
    proposal = {"types": [{"name": "organization", "is_a": "agent", "description": "An organization."}],
                "predicates": [{"name": "employs", "description": "loosely", "source_parents": ["*"], "target_parents": ["*"]}],
                "profile": {"axis": "none"}}
    model, guard = reuse_supported_model(proposal, {"schema_model": old, "source_support": {}})
    ontology.widen_composition(model)
    kept = {p["name"]: p for p in model["predicates"]}
    assert (kept["employs"]["source_parents"], kept["employs"]["target_parents"], kept["employs"].get("hard")) == (
        ["organization"], ["person"], True)
    assert (kept["part_of"]["source_parents"], kept["part_of"]["target_parents"]) == (["module"], ["product"])
    assert {"person", "module", "product"} <= {t["name"] for t in model["types"]}
