"""Structural predicates for newly induced label versions (2026-11-27): based_on, part_of and has_part are added by the
label induction (ontology.add_structural_predicates), outside the induced quota. A stored version read back, re-selected
or rolled back, and an uploaded LinkML keep exactly the predicates and ends they were saved with (Codex's review of
2026-11-27: added in normalize_model, an old version with only part_of(Widget, Device) gained an open has_part when it
was selected again, and "team has_part person" passed as composition). The experiment behind them is in
ontology.STRUCTURAL_PREDICATES."""
from kb_pipeline import ontology
from kb_pipeline.ontology import STRUCTURAL_PREDICATES, add_structural_predicates, normalize_model

BUILT_IN = [p["name"] for p in STRUCTURAL_PREDICATES]
TYPES = [{"name": "widget", "is_a": "part", "description": "a part"}, {"name": "device", "is_a": "entity", "description": "a thing"},
         {"name": "person", "is_a": "agent", "description": "a person"}, {"name": "team", "is_a": "agent", "description": "a team"}]
CONSTRAINED = {"name": "part_of", "description": "a widget of a device", "source_parents": ["widget"], "target_parents": ["device"]}
LINKML = """
id: https://example.org/hand
name: hand
default_range: string
classes:
  widget:
    description: a part
  device:
    description: a thing
  person:
    description: a person
  team:
    description: a team
slots:
  part_of:
    description: a widget of a device
    domain: widget
    range: device
"""


def _model(predicates=(), types=TYPES):
    return normalize_model({"types": list(types), "predicates": [dict(p) for p in predicates]})[0]


def _names(model, core=None):
    return [p["name"] for p in model["predicates"] if core is None or bool(p.get("core")) == core]


def test_normalizing_a_version_adds_none_of_them():
    """The read, re-select, roll back and upload paths all normalize: what was saved is what takes effect."""
    assert _names(_model([CONSTRAINED])) == ["part_of"]
    assert _names(_model()) == []


def test_a_new_version_gets_them_with_open_ends_where_it_has_no_composition():
    model = _model([{"name": "uses", "description": "x uses y", "source_parents": ["widget"], "target_parents": ["device"]}])
    assert add_structural_predicates(model) == BUILT_IN
    assert _names(model) == ["uses", *BUILT_IN] and _names(model, core=True) == BUILT_IN
    for p, spec in zip(model["predicates"][1:], STRUCTURAL_PREDICATES):
        assert (p["source_parents"], p["target_parents"], p["description"]) == (["*"], ["*"], spec["description"])
    assert add_structural_predicates(model) == []                       # a second call adds nothing


def test_an_added_inverse_takes_the_ends_of_the_version_s_own_composition():
    """part_of(widget, device) of the version itself: the added has_part runs device -> widget, so "team has_part
    person" is as much a type violation as "person part_of team" is; part_of itself stays as the version wrote it."""
    model = _model([CONSTRAINED])
    assert add_structural_predicates(model) == ["based_on", "has_part"]
    by = {p["name"]: p for p in model["predicates"]}
    assert (by["part_of"]["source_parents"], by["part_of"]["target_parents"], by["part_of"].get("core")) == (["widget"], ["device"], False)
    assert (by["has_part"]["source_parents"], by["has_part"]["target_parents"]) == (["device"], ["widget"])
    assert (by["based_on"]["source_parents"], by["based_on"]["target_parents"]) == (["*"], ["*"])
    # a whole-to-part synonym gives both added ends; a broad one (contains) is no guide to them
    other = _model([{"name": "has_component", "description": "d", "source_parents": ["device"], "target_parents": ["widget"]},
                    {"name": "contains", "description": "d", "source_parents": ["team"], "target_parents": ["person"]}])
    add_structural_predicates(other)
    by = {p["name"]: p for p in other["predicates"]}
    assert (by["part_of"]["source_parents"], by["part_of"]["target_parents"]) == (["widget"], ["device"])
    assert (by["has_part"]["source_parents"], by["has_part"]["target_parents"]) == (["device"], ["widget"])


def test_an_uploaded_hand_made_ontology_is_used_as_it_was_written():
    from kb_pipeline.graph.extract import ExtractionSchema, parse_records

    model, _ = ontology.from_linkml(ontology.load_linkml(LINKML))
    assert _names(model) == ["part_of"]
    schema = ExtractionSchema.from_model(model)
    _, rels, _ = parse_records('("relationship"<|>Team A<|>Alice<|>has_part<|>Alice is in team A<|>7)<|COMPLETE|>', schema)
    assert [r["predicate"] for r in rels] == ["related_to"]             # no composition predicate the ontology lacks


def test_selecting_an_old_version_again_keeps_its_predicates():
    from kb_pipeline.limits import apply_schema_version

    old = _model([CONSTRAINED])
    entry = {"id": "v1", "linkml": ontology.to_linkml(old, name="kb", version="v1")}
    config = {"graph_schema_versions": [entry]}
    apply_schema_version(config, updates := {"graph_schema_active": "v1"})
    effective = updates.get("graph_predicates") or config.get("graph_predicates")
    assert [(p["name"], p["source_parents"], p["target_parents"]) for p in effective] == [("part_of", ["widget"], ["device"])]


def test_the_label_induction_adds_them_to_the_new_version():
    from kb_pipeline.graph import schema as graph_schema
    from test_graph_schema import _client

    answers = ["Synthetic module specifications", "English", "You are an expert.",
               '{"entity_types": ["sample module", "pin"]}',
               '{"parent_types": {"sample module": "component", "pin": "interface"}}',
               '{"predicates": [{"name": "has_pin", "description": "d", "source_parents": ["component"], "target_parents": ["interface"]}]}',
               '{"types": {"sample module": {"definition": "a module the specification describes", "scope": "global"},'
               ' "pin": {"definition": "a terminal of a module", "scope": "document"}}}',
               '{"axis": "version"}']
    model = graph_schema.suggest(_client(list(answers)), ["sample text"], examples=False)["model"]
    assert _names(model, core=False) == ["has_pin"] and _names(model, core=True) == BUILT_IN
    # stored as LinkML and read back, the version keeps them as they were added
    again, _ = ontology.from_linkml(ontology.to_linkml(model, name="kb", version="v2"))
    assert again["predicates"] == model["predicates"]


def test_the_extraction_prompt_offers_them_and_the_parser_keeps_them():
    from kb_pipeline.graph.extract import ExtractionSchema, parse_records, render_extract_prompt

    model = _model()
    add_structural_predicates(model)
    schema = ExtractionSchema.from_model(model)
    assert all(name in render_extract_prompt("A pin of the module.", section="", schema=schema) for name in BUILT_IN)
    _, rels, stats = parse_records('("relationship"<|>Pin<|>Module<|>part_of<|>a pin of the module<|>8)##'
                                   '("relationship"<|>Module<|>Board<|>based_on<|>built on the board<|>7)##'
                                   '("relationship"<|>Board<|>Pin<|>has_part<|>the board has the pin<|>7)<|COMPLETE|>', schema)
    assert [(r["source"], r["predicate"], r["target"]) for r in rels] == [
        ("Pin", "part_of", "Module"), ("Module", "based_on", "Board"), ("Board", "has_part", "Pin")]
    assert not stats.get("unknown_predicates")
    assert all(schema.allowed_ends()[name] == ({"*"}, {"*"}) for name in BUILT_IN)


def test_composition_is_told_apart_from_belonging_to_a_group():
    """The topic pages compile a whole from its parts and leave membership out (WHOLE_TO_PART_PREDICATES)."""
    by = {p["name"]: p["description"] for p in STRUCTURAL_PREDICATES}
    assert "belonging to a group is not a part of it" in by["part_of"]
    assert "members of a group or organisation are not its parts" in by["has_part"]
    assert "member" not in " ".join(by[n].split("(")[0] for n in ("part_of", "has_part"))   # the first wording had it
