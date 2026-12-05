"""Only a unit's own heading supplies profile-based boilerplate evidence. Explicit model body and
conclusion verdicts override a weak heading match."""
from __future__ import annotations

from pathlib import Path

from kb_pipeline.graph.extract import parse_records
from kb_pipeline.graph.merge import combine_unit_kind
from kb_pipeline.graph.units import Unit, classify_unit, classify_unit_text, heading_word_hit, own_heading

BODY = ("本节说明样本的采集方法:每个站点连续采样三天,每天两次,样本在四小时内送达实验室并按标准流程处理,"
        "检测结果按批次整理后再做统计分析,异常值在复核后保留。")
PROFILE = {"boilerplate_headings": ["报告说明", "Legal Information"], "listing_headings": ["Index"],
           "conclusion_headings": ["综合结论"]}


def kind(text, sections, **extra):
    return classify_unit(text, sections, **{**PROFILE, **extra})


def test_a_profile_word_on_a_parent_heading_or_in_the_opening_does_not_make_body_boilerplate():
    assert kind(BODY, ["报告说明 > 3.1 采样方法"]) == ("body", False)            # parent level
    assert kind(BODY, ["一、报告说明"], boilerplate_headings=["1. 报告说明"]) == ("boilerplate", True)   # numbered profile word
    assert kind("报告说明里提到的采样方法如下。" + BODY, ["3.1 采样方法"]) == ("body", False)     # opening of the text
    assert kind(BODY, ["用户报告说明会纪要"]) == ("body", False)                     # inside a longer heading


def test_the_units_own_heading_is_a_weak_boilerplate_call():
    assert kind(BODY, ["第一章 > 报告说明"]) == ("boilerplate", True)
    assert kind(BODY, ["7 Legal Information"]) == ("boilerplate", False)        # a strong generic word too: not weak
    assert kind(BODY, ["三、报告说明"]) == ("boilerplate", True)                  # its section number aside
    assert kind(BODY, ["报告说明及免责条款"]) == ("boilerplate", False)            # 免责 is a strong generic word
    assert kind(BODY, ["报告说明(第二版)"]) == ("boilerplate", True)              # the word starts the heading


def test_word_boundaries_for_latin_headings():
    assert heading_word_hit("Subject Index", ["Index"]) and heading_word_hit("Index of Terms", ["Index"])
    assert not heading_word_hit("Indexing Strategy", ["Index"]) and not heading_word_hit("Reindex", ["Index"])
    assert heading_word_hit("A.2 Legal Information:", ["legal information"])


def test_a_unit_of_mixed_sections_has_no_heading_of_its_own():
    assert own_heading(["报告说明", "3.1 采样方法"]) == ""
    assert own_heading(["第一章 > 报告说明", "第二章 > 报告说明"]) == "报告说明"
    assert own_heading(["(no section)"]) == ""
    assert kind(BODY, ["报告说明", "3.1 采样方法"]) == ("body", False)


def test_hard_structural_evidence_still_counts_anywhere():
    toc = "\n".join(f"{i} 第{i}章 内容 ........ {i * 3}" for i in range(1, 7))
    assert kind(toc, ["3.1 采样方法"]) == ("boilerplate", False)
    assert kind("Copyright 2026 Example Corp. All rights reserved. " + BODY, ["3.1 采样方法"]) == ("boilerplate", False)
    assert kind("尊敬的张女士,您好:" + BODY, ["3.1 采样方法"]) == ("boilerplate", False)


def test_the_structural_conclusion_reads_the_section_path_and_the_opening_as_before():
    """A conclusion unit gets its facts extracted, so under-calling one loses content (independent review of the fix
    round, and the replay): every level of the section path counts, and the first 160 characters of the text."""
    assert kind(BODY, ["3.1 采样方法"]) == ("body", False)
    assert kind(BODY, ["结论 > 4.2 采样误差"]) == ("conclusion", False)            # a conclusion chapter's subsection
    assert kind(BODY, ["总检结论及建议 > 1. 血脂异常"]) == ("conclusion", False)
    assert kind(BODY, ["第四章 实验结果", "第五章 结论"]) == ("conclusion", False)   # spanning into the conclusion chapter
    assert kind("摘要：" + BODY, ["3.1 采样方法"]) == ("conclusion", False)         # an opening label
    assert kind("本章小结\n" + BODY, ["3.1 采样方法"]) == ("conclusion", False)
    assert kind(BODY, ["4 结论与建议"]) == ("conclusion", False)
    assert kind(BODY, ["五、综合结论"]) == ("conclusion", False)                  # a profile word
    assert classify_unit_text(BODY, ["6 Conclusions > 6.1 Main results"]) == "conclusion"
    assert classify_unit_text(BODY, ["Key findings"]) == "conclusion"
    assert kind(BODY.replace("整理", "汇总"), ["3.1 采样方法"]) == ("conclusion", False)  # further into the opening, as before
    assert kind(BODY * 3 + "检测结果汇总如下。", ["3.1 采样方法"]) == ("body", False)     # past the first 160 characters
    assert kind(BODY, ["5.2 综合结论"], conclusion_headings=["五、综合结论"]) == ("conclusion", False)


def test_only_an_explicit_valid_verdict_overturns_a_weak_call():
    assert combine_unit_kind("boilerplate", "body", weak=True, explicit=True) == "body"
    assert combine_unit_kind("boilerplate", "conclusion", weak=True, explicit=True) == "conclusion"
    assert combine_unit_kind("boilerplate", "body", weak=True, explicit=False) == "boilerplate"     # read as body by default
    assert combine_unit_kind("boilerplate", None, weak=True, explicit=False) == "boilerplate"
    assert combine_unit_kind("boilerplate", "body", weak=False, explicit=True) == "boilerplate"     # hard evidence stays
    assert combine_unit_kind("boilerplate", "listing", weak=True, explicit=True) == "boilerplate"
    assert combine_unit_kind("body", "boilerplate", weak=False, explicit=True) == "boilerplate"     # the model's own call


def test_the_parser_says_whether_the_reply_named_a_kind():
    _, _, valid = parse_records('("unit"<|>body<|>prose)##("entity"<|>A<|>org<|>x)<|COMPLETE|>')
    _, _, invalid = parse_records('("unit"<|>main text<|>prose)##("entity"<|>A<|>org<|>x)<|COMPLETE|>')
    _, _, none = parse_records('("entity"<|>A<|>org<|>x)<|COMPLETE|>')
    assert (valid["unit_kind"], valid["unit_kind_explicit"]) == ("body", 1)
    assert (invalid["unit_kind"], invalid["unit_kind_explicit"]) == ("body", 0)
    assert "unit_kind_explicit" not in none


def test_the_weak_mark_survives_the_units_file():
    unit = Unit(unit_id="u", doc_id="d", rel_path="a.pdf", section_path=["报告说明"], block_ids=["b"], chunk_uids=["c"],
                point_ids=["p"], n_tokens=10, text="t", kind="boilerplate", kind_weak=True)
    back = Unit.from_json(unit.to_json())
    assert (back.kind, back.kind_weak) == ("boilerplate", True)
    assert Unit.from_json({k: v for k, v in unit.to_json().items() if k != "kind_weak"}).kind_weak is False


# ── B4: the record budget follows how sure the boilerplate call is ──

def extracted_with(unit_kind: str, weak: bool):
    from kb_pipeline.graph import prompts
    from kb_pipeline.graph.extract import GLEANING_MIN_TOKENS, ExtractionSchema, GraphExtractor
    from kb_pipeline.graph.llm import ChatClient, LLMCache, LLMSpec

    seen: list[list[dict]] = []

    def chat(spec, messages, max_tokens=None, meta=None, **_kw):
        seen.append(list(messages))
        if meta is not None:
            meta.update(finish_reason="stop", truncated=False, cached=False)
        last = str(messages[-1]["content"])
        if last == prompts.LOOP_PROMPT:
            return "N"
        return '("unit"<|>body<|>prose)##("entity"<|>Acme<|>organization<|>a company<|>instance)<|COMPLETE|>'

    client = ChatClient(LLMSpec(name="m", base_url="http://x", api_key="", model_id="m"), chat=chat, cache=LLMCache(None),
                        backoff_base=0.0, backoff_max=0.0)
    unit = Unit(unit_id="u", doc_id="d", rel_path="a.pdf", section_path=["报告说明"], block_ids=["b"], chunk_uids=["c"],
                point_ids=["p"], n_tokens=GLEANING_MIN_TOKENS + 10, text="Acme " * 50, kind=unit_kind, kind_weak=weak)
    GraphExtractor(client, ExtractionSchema(entity_types=("organization",)), max_gleanings=1).extract(unit)
    return seen


def test_a_weak_boilerplate_call_gets_the_body_budget_in_its_first_call():
    first = str(extracted_with("boilerplate", True)[0][0]["content"])
    assert "output at most 120 records in total and at most 50 entity records" in first
    hard = str(extracted_with("boilerplate", False)[0][0]["content"])
    assert "output at most 8 records in total and at most 5 entity records" in hard


def test_gleaning_restates_the_limit_of_hard_boilerplate_only():
    from kb_pipeline.graph import prompts

    hard = extracted_with("boilerplate", False)
    glean = str(hard[1][-1]["content"])
    assert glean.startswith(prompts.CONTINUE_PROMPT) and "at most 8 records in total and at most 5 entity records" in glean
    for kind, weak in (("boilerplate", True), ("body", False), ("listing", False)):
        assert str(extracted_with(kind, weak)[1][-1]["content"]) == prompts.CONTINUE_PROMPT, kind


def test_the_extraction_fingerprint_changed_with_the_budget_rule():
    from kb_pipeline.graph import extract

    src = Path(extract.__file__).read_text(encoding="utf-8")
    assert '"extract-v8", spec.model_id' in src
