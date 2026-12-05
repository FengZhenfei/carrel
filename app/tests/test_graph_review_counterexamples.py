"""Counterexamples an independent review found in the fix round (2026-11-26), each run against the old code
and the updated code: shapes where the new rules did worse. Synthetic inputs."""
from __future__ import annotations

import pytest

from kb_pipeline.graph.extract import ExtractionSchema, entity_name_ok, parse_records
from kb_pipeline.graph.merge import admit_entities, slash_path_like
from kb_pipeline.graph.quality import traversable_relation


def ent(key, title, etype="drug"):
    return {"key": key, "title": title, "type": etype, "unit_ids": ["u"], "descriptions": [title], "doc_ids": ["d"]}


def rel(source, target, title_s, title_t, predicate, **extra):
    return {"source_key": source, "target_key": target, "source": title_s, "target": title_t, "predicate": predicate,
            "descriptions": ["x"], "unit_ids": ["u"], "doc_ids": ["d"], "strength_sum": 1.0, "evidence": 1, **extra}


def test_a_value_in_a_common_unit_is_folded_and_joins_nothing():
    """500 mg, 512 KB, 5 nm, 3 个月 were kept as shared nodes when only the unit table counted as evidence: two drugs
    of the same dose became neighbours."""
    for value in ("500 mg", "512 KB", "5 nm", "3 个月", "10 mL"):
        entities = [ent("a", "Metformin"), ent("b", "Amoxicillin"), ent("v", value, "parameter")]
        relations = [rel("a", "v", "Metformin", value, "has_dose"), rel("b", "v", "Amoxicillin", value, "has_dose")]
        kept, kept_rels, _ = admit_entities(entities, relations)
        assert "v" not in {e["key"] for e in kept} and kept_rels == [], value


def test_a_value_on_a_type_violating_edge_stays_a_node_but_is_not_walked():
    """R1 made violating edges walkable; a protected value node then joined every chip of the same voltage."""
    entities = [ent(f"c{i}", f"Chip {i}", "chip") for i in range(3)] + [ent("v", "3.3 V", "parameter")]
    relations = [rel(f"c{i}", "v", f"Chip {i}", "3.3 V", "operates_at", type_violation=True) for i in range(3)]
    kept, kept_rels, _ = admit_entities(entities, relations)
    assert "v" in {e["key"] for e in kept}
    assert kept_rels and all(r.get("value_edge") and not traversable_relation(r) for r in kept_rels)


@pytest.mark.parametrize("name", ["高血压/糖尿病/冠心病", "HTTP/HTTPS/FTP", "Node.js/Deno", "Vue.js/React", "ASP.NET/PHP", "Windows/Linux"])
def test_lists_in_chinese_and_dotted_product_names_are_still_split(name):
    assert not slash_path_like(name)


SCHEMA = ExtractionSchema(entity_types=("org",), predicates=({"name": "acquired", "source_parents": ["*"], "target_parents": ["*"]},))
META = '{"polarity":"affirmed"}'


@pytest.mark.parametrize("record", [
    f'("relationship"<|>A<|>B<|>acquired<|>bought it<|>8/10<|>{META})',            # an odd strength, the empty period left out
    f'("relationship"<|>A<|>B<|>acquired<|>bought it<|>high<|>{META})',
    f'("relationship"<|>A<|>B<|>acquired<|>bought it<|>8 (strong)<|>{META})',
    f'("relationship"<|>A<|>B<|>acquired<|>bought it<|>2021..<|>{META})',         # the strength left out, the period kept
])
def test_a_record_with_one_lenient_field_is_kept(record):
    from kb_pipeline.graph.extract import extraction_response_ok

    _, rels, stats = parse_records(record + "<|COMPLETE|>", SCHEMA)
    assert [(r["source"], r["target"], r["predicate"]) for r in rels] == [("A", "B", "acquired")] and stats["malformed"] == 0
    assert extraction_response_ok(record + "<|COMPLETE|>", SCHEMA)                 # a gleaning reply of such records passes


def test_with_recursive_is_a_code_statement():
    assert not entity_name_ok("WITH RECURSIVE t AS (SELECT 1)")


def test_contains_and_includes_keep_their_ends():
    from kb_pipeline.ontology import normalize_model, widen_composition

    model, _ = normalize_model({"types": [{"name": "report", "is_a": "document"}, {"name": "module", "is_a": "part"}],
                                "predicates": [{"name": "includes", "description": "d", "source_parents": ["document"], "target_parents": ["document"]},
                                               {"name": "contains", "description": "d", "source_parents": ["part"], "target_parents": ["part"]},
                                               {"name": "has_part", "description": "d", "source_parents": ["part"], "target_parents": ["part"]}]})
    assert widen_composition(model) == ["has_part"]
    ends = {p["name"]: (p["source_parents"], p["target_parents"]) for p in model["predicates"]}
    assert ends["includes"] == (["document"], ["document"]) and ends["contains"] == (["part"], ["part"])


def test_narration_leaves_out_relations_whose_types_are_unverified():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "kb_pipeline/graph/compile.py").read_text(encoding="utf-8")
    assert 'if "needs_review" not in line and "type_unverified" not in line' in src
