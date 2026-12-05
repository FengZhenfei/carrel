"""R3 (names and merging, fix round 2026-11-26): slash names that may be paths stay whole; a document's title may be
long and may be a question; a code statement needs the shape of one; a bare abbreviation joins a side that states a
full name only when it states the same one; candidate pairs are unordered; blocked merges are counted by reason.
Value and page-reference names (F5, F6) are covered next to the older cases in test_graph_extract and
test_tier1_graph. Synthetic inputs."""
from __future__ import annotations

import pytest

from kb_pipeline.graph import prompts
from kb_pipeline.graph.extract import ExtractionSchema, GraphExtractor, entity_name_ok, parse_records
from kb_pipeline.graph.merge import dissolve_combined_names, slash_path_like
from kb_pipeline.graph.resolution import merge_entities, unordered_pairs

# ── F8: slash names ──

# Distinguish repository identifiers, paths and code from lists of names or product codes.
PATHS = ["ExampleOrg/ExampleOrg-Embed-0.5B", "vendor/vendor-v1.5", "catalog/models/compact", "workspace/.venv",
         "demo/index.html", "notebooks/sample_data.ipynb", "sample_output/view.html", "router/validate()",
         "hands-on/examples", "puzzles/replay.html", "sample-org/Model-3.2-7B", "open/read/close"]
LISTS = ["Grid Demo / 棋盘", "示例服务器/测试 GPU", "Calibration diagram / ABC", "open / read / close", "mean A/B",
         "制造业/交通行业", "ZX1A2345KV12/ZX1A6789KV12", "MODEL-4/MODEL-4o", "CPU/GPU"]


@pytest.mark.parametrize("name", PATHS)
def test_a_slash_that_may_be_a_path_or_namespace_keeps_the_name(name):
    assert slash_path_like(name)


@pytest.mark.parametrize("name", LISTS)
def test_a_list_of_things_is_still_split(name):
    assert not slash_path_like(name)


def ent(key, title, etype="model"):
    return {"key": key, "title": title, "type": etype, "upper": "entity", "scope": "", "descriptions": [], "description_sources": [],
            "unit_ids": ["u"], "doc_ids": ["d"], "frequency": 1, "aliases": []}


def test_dissolve_keeps_a_model_id_whole_and_splits_a_list():
    entities = [ent("example", "Example"), ent("example-2.0-fast", "example-2.0-fast"), ent("example/example-2.0-fast", "example/example-2.0-fast"),
                ent("cpu", "CPU"), ent("gpu", "GPU"), ent("cpu/gpu", "CPU/GPU")]
    kept, _, split = dissolve_combined_names(entities, [])
    assert split == 1 and {e["key"] for e in kept} == {"example", "example-2.0-fast", "example/example-2.0-fast", "cpu", "gpu"}


# ── F7: the name gate ──

TITLE = "How Does a Test Device Respond? A Study of Timing and Calibration in a Synthetic Sensor Array"
SCHEMA = ExtractionSchema(entity_types=("paper", "person"), parent_types={"paper": "document", "person": "agent"},
                          predicates=({"name": "authored_by", "source_parents": ["document"], "target_parents": ["agent"]},))


def test_a_document_title_may_be_long_and_a_question():
    assert len(TITLE) > 60 and not entity_name_ok(TITLE) and entity_name_ok(TITLE, document=True)
    ents, _, stats = parse_records(f'("entity"<|>{TITLE}<|>paper<|>a survey<|>instance)##("entity"<|>{TITLE}<|>person<|>x<|>instance)<|COMPLETE|>', SCHEMA)
    assert [e["type"] for e in ents] == ["paper"] and stats["bad_names"] == 1         # as a person it is not a name
    assert not entity_name_ok("x" * 201, document=True) and not entity_name_ok("a = b", document=True)


def test_a_relation_named_by_a_title_stands_when_the_unit_types_it_as_a_document():
    rel = f'("relationship"<|>{TITLE}<|>Ada Smith<|>authored_by<|>wrote it<|>8<|><|>{{"polarity":"affirmed"}})'
    paper = f'("entity"<|>{TITLE}<|>paper<|>a survey<|>instance)'
    person = '("entity"<|>Ada Smith<|>person<|>an author<|>instance)'
    # the relation before the entity, in one reply
    _, rels, _ = parse_records(f"{rel}##{person}##{paper}<|COMPLETE|>", SCHEMA)
    assert len(rels) == 1 and "_document_ends" not in rels[0]
    # never typed as a document: the relation goes
    _, rels, stats = parse_records(f"{rel}##{person}<|COMPLETE|>", SCHEMA)
    assert rels == [] and stats["bad_names"] == 1
    # typed in a later reply of the same unit (gleaning): decided once every reply is read
    from kb_pipeline.graph.extract import GLEANING_MIN_TOKENS
    from kb_pipeline.graph.llm import ChatClient, LLMCache, LLMSpec
    from kb_pipeline.graph.units import Unit

    def chat(spec, messages, max_tokens=None, meta=None, **_):
        if meta is not None:
            meta.update(finish_reason="stop", truncated=False, cached=False)
        last = str(messages[-1]["content"])
        if last == prompts.LOOP_PROMPT:
            return "N"
        return f"{paper}<|COMPLETE|>" if last.startswith(prompts.CONTINUE_PROMPT) else f'("unit"<|>body<|>x)##{rel}##{person}<|COMPLETE|>'

    client = ChatClient(LLMSpec(name="m", base_url="http://x", api_key="", model_id="m"), chat=chat, cache=LLMCache(None),
                        backoff_base=0.0, backoff_max=0.0)
    unit = Unit(unit_id="u", doc_id="d", rel_path="a.pdf", section_path=["S"], block_ids=["b"], chunk_uids=["c"], point_ids=["p"],
                n_tokens=GLEANING_MIN_TOKENS + 10, text=f"{TITLE} by Ada Smith. " * 5)
    res = GraphExtractor(client, SCHEMA, max_gleanings=1).extract(unit)
    assert [(r["source"], r["target"]) for r in res.relations] == [(TITLE, "Ada Smith")]


@pytest.mark.parametrize("name", ["Create ML", "Update Manager", "Select Committee", "Delete key", "With Love", "Drop Shipping",
                                  "Alter Ego"])
def test_a_name_that_starts_like_sql_is_a_name(name):
    assert entity_name_ok(name)


@pytest.mark.parametrize("name", ["SELECT id FROM users", "insert into t", "UPDATE t SET a", "DELETE FROM logs",
                                  "CREATE TABLE orders", "drop index idx_a", "WITH x AS (SELECT 1"])
def test_a_code_statement_is_not_a_name(name):
    assert not entity_name_ok(name)


# ── F8: abbreviations ──

def abbreviation_entities():
    return [{**ent("llm-full", "Large Language Model (LLM)", "concept"), "descriptions": ["a model trained on text"]},
            {**ent("llm-law", "Logic Learning Machine (LLM)", "concept"), "descriptions": ["a rule-learning method"]},
            {**ent("llm-said", "LLM", "concept"), "descriptions": ["LLM (Large Language Model) generates text"]},
            {**ent("llm-bare", "LLM", "concept"), "descriptions": ["used for chat"]}]


def merged_groups(pairs):
    entities = abbreviation_entities()
    merged, _, stats = merge_entities(entities, [], pairs, require_compatible_identity=True)
    return sorted(sorted(m.get("member_keys") or [m["key"]]) for m in merged), stats


def test_a_bare_abbreviation_joins_only_a_side_that_states_the_same_full_name():
    groups, stats = merged_groups([(0, 2)])                     # LLM, saying "Large Language Model", with that full name
    assert ["llm-full", "llm-said"] in groups and stats["blocked_by"]["abbreviation_unsupported"] == 0
    groups, stats = merged_groups([(0, 3)])                     # a bare LLM says nothing about which meaning it has
    assert ["llm-bare"] in groups and stats["blocked_by"]["abbreviation_unsupported"] == 1
    groups, stats = merged_groups([(1, 2)])                     # two different full names: a conflict
    assert ["llm-said"] in groups and stats["blocked_by"]["abbreviation_conflict"] == 1
    assert stats["external_id_conflicts_blocked"] == sum(stats["blocked_by"].values())


# ── B5: unordered candidate pairs ──

def test_a_pair_from_two_routes_is_one_candidate():
    assert unordered_pairs([(3, 1), (1, 3), (2, 5), (5, 5), (5, 2), (0, 4)]) == [(1, 3), (2, 5), (0, 4)]


# ── B7, B8, B9: the statistics the review relies on ──

def test_b9_a_relation_record_with_a_missing_field_is_malformed():
    schema = ExtractionSchema(entity_types=("org",), predicates=({"name": "has_part", "source_parents": ["*"], "target_parents": ["*"]},))
    meta = '{"polarity":"affirmed"}'
    cases = {f'("relationship"<|>A<|>B<|>has_part<|>desc<|>8<|><|>{meta})': ("A", "B"),       # the current format
             f'("relationship"<|>A<|>B<|>has_part<|>desc<|>8<|>{meta})': ("A", "B"),          # the empty period left out
             f'("relationship"<|>A<|>B<|>has_part<|>desc<|>8)': ("A", "B"),                    # the six-field older format
             f'("relationship"<|>has_part<|>B<|>has_part<|>desc<|>8<|><|>{meta})': ("has_part", "B"),   # an entity of that name
             f'("relationship"<|>A<|>has_part<|>mentions<|>desc<|>8<|><|>{meta})': ("A", "has_part"),  # ... as the target
             f'("relationship"<|>A<|>has_part<|>A holds B as one part<|>8<|><|>{meta})': None,  # the target is missing
             f'("relationship"<|>A<|>has_part<|>A 由多个部分组成<|>8<|>{meta})': None,            # ... in Chinese
             f'("relationship"<|>A<|>has_part<|>A holds B as one part<|>8)': ("A", "has_part"),  # the old format, no predicate
             f'("relationship"<|>A<|>has_part<|>desc<|>8<|><|>{meta})': None,                  # slid, a short description
             f'("relationship"<|>A<|>has_part<|>is the maker of<|>A makes it<|>8<|><|>{meta})': ("A", "has_part"),  # a phrase as predicate
             f'("relationship"<|>A<|>B |>x<|>has_part<|>desc<|>8<|><|>{meta})': ("A", "B |>x"),    # a pipe in a name
             f'("relationship"<|>A<|><|endoftext|><|>has_part<|>desc<|>8<|><|>{meta})': ("A", "<|endoftext|>")}
    for record, ends in cases.items():
        _, rels, stats = parse_records(record, schema)
        assert [(r["source"], r["target"]) for r in rels] == ([ends] if ends else []), record
        assert stats["malformed"] == (0 if ends else 1), record


def test_b8_only_pairs_outside_the_declared_ends_are_put_up_for_review():
    from kb_pipeline.graph.merge import endpoint_observation

    ents = [{"key": "a", "upper": "agent"}, {"key": "b", "upper": "part"}, {"key": "c", "upper": "process"}]
    rels = ([{"source_key": "a", "target_key": "b", "predicate": "owns"} for _ in range(30)]                       # declared
            + [{"source_key": "a", "target_key": "c", "predicate": "owns", "type_violation": True} for _ in range(30)]
            + [{"source_key": "b", "target_key": "c", "predicate": "related_to", "type_violation": True} for _ in range(30)])
    out = endpoint_observation(rels, ents)
    assert out["suggested"] == [{"predicate": "owns", "source_parent": "agent", "target_parent": "process", "count": 30}]
    assert out["pairs"]["owns"] == {"agent->part": 30, "agent->process": 30}         # usage itself is still reported


def test_b7_the_build_totals_the_names_dropped_while_parsing():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "kb_pipeline/graph/build.py").read_text(encoding="utf-8")
    assert '"records", "malformed", "malformed_metadata", "bad_names", "ungrounded", "unknown_types",' in src
