"""Type-unverified edges keep a lower traversal weight before the per-node cut in both stores.
A weight of zero disables traversal."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import duckdb
import pytest

from kb_pipeline.graph.quality import (edge_factor, relation_label, relation_quality, traversable_relation,
                                       violation_weight)

ROOT = Path(__file__).resolve().parents[1]


def no_walk():
    return mock.patch.dict("os.environ", {"KB_GRAPH_VIOLATION_WEIGHT": "0"})


# ── the mark ──

def test_a_violation_alone_is_walked_labelled_and_weighted():
    row = {"predicate": "has_part", "type_violation": True}
    assert relation_quality(row) == "extracted" and traversable_relation(row)
    assert relation_label(row) == "has_part [type_unverified]"
    assert edge_factor(row) == violation_weight() == 0.5 and edge_factor({"predicate": "x"}) == 1.0
    # what still keeps an edge out of walks
    for other in ({"derived": True}, {"evidence_conflict": True}, {"modality": "planned"}, {"polarity": "negated"},
                  {"conditions_json": '{"if": "warm"}'}, {"quality_state": "needs_review"}):
        assert not traversable_relation({**row, **other}), other
    with no_walk():
        assert not traversable_relation(row) and violation_weight() == 0.0
    with mock.patch.dict("os.environ", {"KB_GRAPH_VIOLATION_WEIGHT": "7"}):
        assert violation_weight() == 1.0                     # clamped to 0..1
    with mock.patch.dict("os.environ", {"KB_GRAPH_VIOLATION_WEIGHT": "half"}):
        assert violation_weight() == 0.5                     # unreadable: the default


# ── before the per-node cut: Light ──

def light(edges):
    """A Light generation in memory: entity a with neighbours; edges = [(neighbour, weight, violation)]."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE nodes (uid VARCHAR, kind VARCHAR, id VARCHAR, payload VARCHAR)")
    con.execute("CREATE TABLE edges (kind VARCHAR, src VARCHAR, dst VARCHAR, rel VARCHAR, predicate VARCHAR, payload VARCHAR)")
    con.execute("INSERT INTO nodes VALUES ('ua', 'Entity', 'a', ?)", [json.dumps({"id": "a", "title": "A"})])
    for i, (name, weight, violation) in enumerate(edges):
        con.execute("INSERT INTO nodes VALUES (?, 'Entity', ?, ?)", [f"u{name}", name, json.dumps({"id": name, "title": name.upper()})])
        rel = {"id": f"r{i}", "type": "has_part", "weight": weight, "traversable": True, "type_violation": violation}
        con.execute("INSERT INTO nodes VALUES (?, 'Relation', ?, ?)", [f"ur{i}", f"r{i}", json.dumps(rel)])
        con.execute("INSERT INTO edges VALUES ('RELATED_TO', 'ua', ?, ?, 'has_part', '{}')", [f"u{name}", f"ur{i}"])
    from kb_pipeline.storage.light_reader import LightReader
    return LightReader(store=None, source=NS(collection="kb_x"), version="v1", con=con)


SCOPE = {"mode": "history", "day": "2026-11-26"}


def test_light_ranks_unverified_edges_at_their_effective_weight_before_the_cut():
    # two unverified edges with a high raw weight, one ordinary edge below them: cut at two per node, the
    # ordinary edge used to lose its place to both
    reader = light([("x", 9.0, True), ("y", 8.0, True), ("z", 5.0, False)])
    picked = reader.expand(["a"], 2, SCOPE)[0]["neighbours"]
    assert [n["nid"] for n in picked] == ["z", "x"]
    assert [n["weight"] for n in picked] == [5.0, 4.5]           # the weight downstream scores read is the effective one
    with no_walk():
        assert [n["nid"] for n in reader.expand(["a"], 3, SCOPE)[0]["neighbours"]] == ["z"]
    with mock.patch.dict("os.environ", {"KB_GRAPH_VIOLATION_WEIGHT": "1"}):
        assert [n["nid"] for n in reader.expand(["a"], 2, SCOPE)[0]["neighbours"]] == ["x", "y"]
    # neighbourhood listings read the same order and say which edges are unverified
    rows = reader.adjacent(["a"], SCOPE, traversable=True)
    assert [(n["id"], bool(r["type_violation"])) for _, r, n, _ in rows] == [("z", False), ("x", True), ("y", True)]
    # a plain listing (not a walk) shows the stored weight
    assert [r["weight"] for _, r, _, _ in reader.adjacent(["a"], SCOPE)] == [9.0, 8.0, 5.0]


# ── before the per-node cut: Standard (Cypher) ──

def test_standard_queries_rank_by_the_effective_weight_and_can_leave_violations_out():
    recall_src = (ROOT / "kb_pipeline/graph/recall.py").read_text(encoding="utf-8")
    walk_src = (ROOT / "kb_search/graphwalk.py").read_text(encoding="utf-8")
    effective = "(CASE WHEN coalesce(r.type_violation, false) THEN $vf ELSE 1.0 END)"
    for src, order in ((recall_src, "ORDER BY w DESC\n"), (walk_src, "ORDER BY w DESC, coalesce(n.pagerank, 0) DESC, r.id, n.id")):
        assert effective in src and order in src
        assert "AND ($vf > 0 OR coalesce(r.type_violation, false) = false)" in src
    assert "ORDER BY r.weight DESC" not in recall_src
    # the one-hop listing (neighbor_rows) is not a walk: every edge with its stored weight and its flag, as before
    assert walk_src.count("ORDER BY coalesce(r.weight, 0) DESC") == 1
    assert "collect({rid: r.id, type: r.type, weight: w, type_violation: coalesce(r.type_violation, false)," in recall_src
    # what is reached through such an edge, and the ends of such a relation seed, score lower
    assert 'hub_penalty * (vf if nb.get("type_violation") else 1.0)' in recall_src
    assert 'contribution = seed["_score"] / 2 * edge_factor(seed)' in recall_src


# ── build side ──

def test_pagerank_counts_an_unverified_edge_at_its_effective_weight():
    from kb_pipeline.graph.merge import compute_weights

    def ranks(violation):
        entities = [{"key": k, "unit_ids": ["u"]} for k in ("hub", "p", "q")]
        relations = [{"source_key": "p", "target_key": "hub", "strength_sum": 8.0, "type_violation": violation},
                     {"source_key": "q", "target_key": "hub", "strength_sum": 8.0},
                     {"source_key": "p", "target_key": "q", "strength_sum": 1.0}]
        compute_weights(entities, relations, n_units=4)
        return {e["key"]: e["pagerank"] for e in entities}

    plain, unverified = ranks(False), ranks(True)
    assert unverified["hub"] < plain["hub"]                  # half the pull through the unverified edge
    with no_walk():
        cut = ranks(True)
    assert cut["hub"] < unverified["hub"]                    # the control leaves it out of PageRank altogether


def test_a_value_on_an_unverified_edge_is_not_folded_this_round():
    from kb_pipeline.graph.merge import admit_entities

    def run(violation):
        entities = [{"key": "chip", "title": "Chip X", "type": "product", "unit_ids": ["u"], "descriptions": ["a chip"]},
                    {"key": "v", "title": "1.3V", "type": "parameter", "unit_ids": ["u"], "descriptions": ["supply"]}]
        relations = [{"source_key": "chip", "target_key": "v", "source": "Chip X", "target": "1.3V", "predicate": "has_voltage",
                      "type_violation": violation, "descriptions": ["supply voltage"], "unit_ids": ["u"], "doc_ids": ["d"],
                      "strength_sum": 1.0, "evidence": 1}]
        kept_e, kept_r, stats = admit_entities(entities, relations)
        return {e["key"] for e in kept_e}, stats

    folded, _ = run(False)
    kept, _ = run(True)
    assert "v" not in folded and "v" in kept


def test_topic_page_parts_put_verified_composition_first():
    from kb_pipeline.graph.compile import parts_index

    entities = [{"key": k, "title": k, "kind": "instance"} for k in ("plat", "a", "b", "c")]
    relations = [{"source_key": "plat", "target_key": "a", "predicate": "has_part", "type_violation": True, "evidence": 9},
                 {"source_key": "plat", "target_key": "b", "predicate": "has_part", "evidence": 1},
                 {"source_key": "c", "target_key": "plat", "predicate": "part_of", "evidence": 3}]
    unverified: set = set()
    assert parts_index(relations, entities, unverified=unverified) == {"plat": ["c", "b", "a"]}
    assert unverified == {("plat", "a")}
    # the same pair through a verified edge as well counts as verified
    unverified = set()
    parts_index(relations + [{"source_key": "a", "target_key": "plat", "predicate": "part_of", "evidence": 1}], entities,
                unverified=unverified)
    assert unverified == set()
    with no_walk():
        assert parts_index(relations, entities) == {"plat": ["c", "b"]}


# ── endpoint widening (induced versions only) ──

def test_induced_composition_predicates_take_any_type_and_uploads_keep_their_ends():
    from kb_pipeline.ontology import from_linkml, load_linkml, normalize_model, to_linkml, widen_composition

    model, _ = normalize_model({"types": [{"name": "system", "is_a": "entity"}, {"name": "module", "is_a": "part"},
                                          {"name": "meeting", "is_a": "event"}, {"name": "procedure", "is_a": "process"}],
                                "predicates": [{"name": "has_part", "description": "d", "source_parents": ["part"], "target_parents": ["part"]},
                                               {"name": "consists_of", "description": "d", "source_parents": ["entity"], "target_parents": ["part"]},
                                               {"name": "owned_by", "description": "d", "source_parents": ["part"], "target_parents": ["agent"]}]})
    assert sorted(widen_composition(model)) == ["consists_of", "has_part"]
    ends = {p["name"]: (p["source_parents"], p["target_parents"]) for p in model["predicates"]}
    assert ends["has_part"] == (["*"], ["*"]) and ends["consists_of"] == (["*"], ["*"])
    assert ends["owned_by"] == (["part"], ["agent"])
    # built-in event predicates take processes; an induced one of the same name keeps its own ends
    assert ends["precedes"] == (["event", "process"], ["event", "process"]) and ends["causes"][1] == ["event", "process"]
    own, _ = normalize_model({"types": [{"name": "meeting", "is_a": "event"}],
                              "predicates": [{"name": "precedes", "description": "d", "source_parents": ["event"], "target_parents": ["event"]}]})
    assert [(p["source_parents"], p["target_parents"]) for p in own["predicates"] if p["name"] == "precedes"] == [(["event"], ["event"])]
    # an uploaded LinkML keeps the ends it writes, through import and export
    narrow, _ = normalize_model({"types": [{"name": "module", "is_a": "part"}],
                                 "predicates": [{"name": "has_part", "description": "d", "source_parents": ["part"], "target_parents": ["part"]}]})
    back, _ = from_linkml(load_linkml(to_linkml(narrow, name="kb", version="u1")))
    assert [(p["source_parents"], p["target_parents"]) for p in back["predicates"] if p["name"] == "has_part"] == [(["part"], ["part"])]
    again, _ = from_linkml(load_linkml(to_linkml(back, name="kb", version="u2")))
    assert [(p["source_parents"], p["target_parents"]) for p in again["predicates"] if p["name"] == "has_part"] == [(["part"], ["part"])]


def test_induction_widens_and_records_it():
    from kb_pipeline.graph import schema as graph_schema
    from _support import _client

    answers = ["Synthetic module specifications", "English", "You are an expert.",
               '{"entity_types": ["system", "module"]}',
               '{"parent_types": {"system": "entity", "module": "part"}}',
               '{"predicates": [{"name": "has_part", "description": "d", "source_parents": ["part"], "target_parents": ["part"]}]}',
               '{"types": {"system": {"definition": "a system", "scope": "global"}, "module": {"definition": "a part of a system", "scope": "document"}}}',
               '{"axis": "version"}']
    out = graph_schema.suggest(_client(list(answers)), ["sample text"], examples=False)
    has_part = next(p for p in out["model"]["predicates"] if p["name"] == "has_part")
    assert (has_part["source_parents"], has_part["target_parents"]) == (["*"], ["*"])
    assert out["guard"]["widened_composition"] == ["has_part"]


def test_merge_walks_released_edges_and_counts_them():
    from kb_pipeline.graph.merge import merge_extractions
    from _support import _ext, _unit

    ext = {"u1": _ext([("Widget", "product", "a widget"), ("Ada", "person", "an engineer")],
                      [("Widget", "Ada", "designed_by", "Ada designed the widget", 5)])}
    out = merge_extractions([_unit("u1")], ext, entity_types=("product", "person"),
                            upper_parents={"product": "entity", "person": "agent"},
                            allowed_ends={"designed_by": ({"agent"}, {"agent"})})
    rel = next(r for r in out["relations"] if r["predicate"] == "designed_by")
    assert rel["type_violation"] is True and traversable_relation(rel)
    assert out["stats"]["type_violations"] == 1 and out["stats"]["type_violations_walked"] == 1
