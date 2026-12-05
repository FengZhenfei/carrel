"""Units with no source time records get a short time block after the output instructions."""
from __future__ import annotations

import inspect

from kb_pipeline.graph import prompts
from kb_pipeline.graph.extract import ExtractionSchema, prompt_hash, render_extract_prompt
from kb_pipeline.graph.facts import facts_prompt_hash, render_facts_prompt
from kb_pipeline.graph.time_context import BASE_INSTRUCTIONS, INSTRUCTIONS, NO_RECORDS_LINE, extraction_context, prompt_context
from kb_pipeline.graph.units import Unit

RECORD = {"id": "t1", "scope": "section", "kind": "snapshot", "quote": "截至2025年12月31日", "dates": ["2025-12-31"]}


def unit(contexts=()):
    return Unit(unit_id="u", doc_id="d", rel_path="a.pdf", section_path=["S"], block_ids=["b"], chunk_uids=["c"],
                point_ids=["p"], n_tokens=50, text="Acme 的营收是 10 亿元。", time_contexts=list(contexts))


def test_the_extraction_block_follows_the_prompt_as_before():
    prompt = render_extract_prompt("Acme 的营收是 10 亿元。", section="S", schema=ExtractionSchema(entity_types=("organization",)))
    assert prompt.rstrip().endswith("Output:") and "Time semantics:" not in prompt.split("-Real Data-", 1)[1]
    src = inspect.getsource(__import__("kb_pipeline.graph.extract", fromlist=["GraphExtractor"]).GraphExtractor)
    assert src.count('"\\n" + extraction_context(unit)') == 2          # the first call and the table recovery


def test_a_unit_without_source_time_gets_the_short_base_and_the_no_records_line():
    block = extraction_context(unit())
    assert block == BASE_INSTRUCTIONS.strip() + "\n" + NO_RECORDS_LINE
    assert "context records" not in block and "period_ends" not in block and '"records"' not in block
    assert "reporting/experimental period is NOT a validity period" in block      # the distinctions that hold anywhere
    assert len(block) < len(INSTRUCTIONS) / 2


def test_a_unit_with_source_time_keeps_the_full_rules_and_its_records():
    block = extraction_context(unit([RECORD]))
    assert block == prompt_context(unit([RECORD]))
    assert block.startswith(INSTRUCTIONS) and '"quote": "截至2025年12月31日"' in block


def test_fact_prompts_keep_their_block():
    prompt = render_facts_prompt(unit(), document="a.pdf", subjects=["Acme"])
    assert prompt_context(unit()) in prompt and '"records": []' in prompt
    assert prompt.index("Time semantics:") < prompt.index("Text:\nAcme")
    assert "BASE_INSTRUCTIONS" not in inspect.getsource(facts_prompt_hash)


def test_the_change_reaches_the_cache_fingerprints():
    assert "{time_context}" not in prompts.GRAPH_EXTRACTION_PROMPT and "{time_context}" not in prompts.TABLE_GRAPH_EXTRACTION_PROMPT
    src = inspect.getsource(prompt_hash)
    assert "BASE_INSTRUCTIONS" in src and "NO_RECORDS_LINE" in src
