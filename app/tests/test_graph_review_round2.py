"""Counterexamples the second independent review found in the fix round (2026-11-26), after the first round's fixes:
shapes where the new rules still did worse than the old code. Synthetic inputs, no external services."""
from __future__ import annotations

import pytest

from kb_pipeline.graph.extract import ExtractionSchema, extraction_response_ok, parse_records
from kb_pipeline.graph.merge import is_value_name, slash_path_like
from kb_pipeline.graph.quality import traversable_relation
from kb_pipeline.graph.units import classify_unit, heading_word_hit


# ── 1: values written with a measure word, an approximation, a label or a currency are values again ──

@pytest.mark.parametrize("value", ["1 片", "2 粒", "120 例", "10 单位", "3 疗程", "6.1 英寸", "8 核", "100 美元", "20 余年", "300 多人",
                                   "约 150", "超过 100", "约 150 名", "3 小时左右", "DC 12V", "VCC 3.3V", "Max 100 mA", "USD 100",
                                   "人民币 50", "2 L", "500 mg", "3 个月"])
def test_a_measured_value_is_a_value(value):
    assert is_value_name(value)


@pytest.mark.parametrize("value", ["12 道题", "128 题", "8个百分点", "4 帧/决策", "3 元/人", "ALT 35 U/L", "LDL-C 2.6 mmol/L",
                                   "血糖 5.6 mmol/L", "Glucose 5.6 mmol/L", "3 年多", "1 万多", "100 以上", "3 级", "2 个小时",
                                   "about 5 mg", "5 部门"])
def test_measure_words_and_rates_the_old_code_folded_are_values(value):
    """Recognize measure words and preserve both the numerator and denominator of compound units."""
    assert is_value_name(value)


@pytest.mark.parametrize("name", ["10 个问题", "16 项设备兼容测试", "108 条示例数据", "0.6 / 0.85 双阈值", "4 帧/决策点",
                                  "Windows 10/11", "RFC 9110 §9.2.2", "5 个部门", "3 个部分", "12 项条款", "4 帧/时间点", "4帧粒度"])
def test_a_counted_noun_stays_a_name_as_before(name):
    """A counted collection the model names (a data set, a test suite, 5 个部门) was a node in the old code and stays
    one: a Chinese unit is at most two measure words or characters (third review round)."""
    assert not is_value_name(name)


@pytest.mark.parametrize("name", ["Under 5", "Under 18", "Over 65s", "Under 16s", "65 岁以上", "18 岁以下", "3 天以上"])
def test_population_groups_and_bands_stay_names(name):
    """Third review round: English over / under and 以上 / 以下 after a unit name groups, as in the old code."""
    assert not is_value_name(name)


@pytest.mark.parametrize("name", ["小米 14", "百度 5", "华为 5", "个人 3", "GPT 4", "ISO 9001", "USB 3.0", "Qwen 2.5", "Llama 3",
                                  "麒麟 9000", "5G", "10 飞书", "华为 5G", "第 1 章 认识 Widget", "2 型糖尿病", "1 号线", "3 层架构",
                                  "1 人公司", "7天酒店", "36氪", "500 错误", "系统 1 思维", "80/95/99规律"])
def test_a_name_whose_own_words_come_first_stays_a_name(name):
    """小 and 米 are both measure characters: 小米 used to pass as a unit word written in front of the number."""
    assert not is_value_name(name)


# ── 2: a name holding <| or |> is a name; a gleaning reply of such a record passes ──

def test_a_special_token_name_is_kept_and_its_reply_passes():
    schema = ExtractionSchema(entity_types=("model", "token"),
                              predicates=({"name": "uses", "source_parents": ["*"], "target_parents": ["*"]},))
    reply = ('("relationship"<|>GPT-2<|><|endoftext|><|>uses<|>marks the end of each document<|>8<|><|>'
             '{"polarity":"affirmed"})<|COMPLETE|>')
    _, rels, stats = parse_records(reply, schema)
    assert [(r["source"], r["target"], r["predicate"]) for r in rels] == [("GPT-2", "<|endoftext|>", "uses")]
    assert stats["malformed"] == 0 and extraction_response_ok(reply, schema)


# ── 3: an inline conclusion label at the opening of the text ──

@pytest.mark.parametrize("text", ["Abstract—We study how the dose changes the response in 120 patients.",
                                  "【摘要】目的 观察某药物的疗效。方法 随机分组。结论 有效。",
                                  "**Summary** The module meets the target in all tests.",
                                  "5 Conclusions and Future Work\nThe method holds on both data sets."])
def test_an_opening_conclusion_label_makes_a_conclusion(text):
    assert classify_unit(text, ["A study of dose response"])[0] == "conclusion"


def test_the_conclusion_window_is_the_old_one():
    """Every narrowing of the old window (section path + the first 160 characters) lost conclusions on the replay."""
    assert classify_unit("本节说明样本的采集方法:各中心按批次汇总后再做统计分析。", ["2 方法"])[0] == "conclusion"
    assert classify_unit("本节说明样本的采集方法。" * 20 + "各中心按批次汇总。", ["2 方法"])[0] == "body"


# ── 4: Part / Section / Chapter / Appendix words are a number only with a numeral ──

@pytest.mark.parametrize("heading, words", [("Part Numbering", ["Part Numbering"]), ("3.2 Part Numbering", ["Part Numbering"]),
                                            ("Section Overview", ["Section Overview"]), ("Section Civil Works", ["Civil Works"]),
                                            ("Part II Results", ["Results"]), ("Appendix A References", ["References"]),
                                            ("Chapter 4. Summary", ["Summary"])])
def test_profile_words_after_part_or_section_keep_their_words(heading, words):
    assert heading_word_hit(heading, words)


@pytest.mark.parametrize("sections, word", [(["健康建议（总检）"], "健康建议（总检）"), (["Part IV"], "Part IV"),
                                            (["Discussion"], "4. Discussion"), (["六、健康建议"], "五、健康建议")])
def test_profile_conclusion_words_match_their_heading(sections, word):
    """Third review round: a full-width bracket in the word, a word that is only a label, a numbered word."""
    text = "本节介绍系统的整体架构与各模块之间的接口约定。" * 3
    assert classify_unit(text, sections, conclusion_headings=[word])[0] == "conclusion"


def test_only_a_well_formed_roman_numeral_is_a_number():
    from kb_pipeline.graph.units import _bare_heading

    assert _bare_heading("Section Civil Works") == "section civil works"         # C-I-V-I-L is not a numeral
    assert _bare_heading("Part IV Results") == "results" and _bare_heading("Appendix C") == ""


# ── 5: the value mark reaches the relation payloads, and the walked count is taken after it ──

def test_a_value_edge_payload_stays_unwalked():
    from kb_pipeline.graph.vectors import relation_payload

    r = {"source_key": "c", "target_key": "v", "source": "Chip", "target": "3.3 V", "predicate": "operates_at",
         "descriptions": ["x"], "unit_ids": ["u"], "doc_ids": ["d"], "type_violation": True, "value_edge": True}
    payload = relation_payload(r, kb_id="kb", source_collection="kb", graph_version="v1", point_ids=["p"])
    assert payload["value_edge"] is True and payload["traversable"] is False
    assert not traversable_relation(payload)                     # a relation seed recomputes it from the payload


def test_the_walked_count_leaves_out_edges_to_value_nodes():
    from kb_pipeline.graph.merge import merge_extractions
    from _support import _ext, _unit

    ext = {"u1": _ext([("Chip A", "chip", "a chip"), ("3.3 V", "parameter", "the supply voltage")],
                      [("Chip A", "3.3 V", "operates_at", "Chip A runs at 3.3 V", 5)])}
    out = merge_extractions([_unit("u1")], ext, entity_types=("chip", "parameter"),
                            upper_parents={"chip": "entity", "parameter": "property"},
                            allowed_ends={"operates_at": ({"agent"}, {"agent"})})
    rel = next(r for r in out["relations"] if r["predicate"] == "operates_at")
    assert rel["type_violation"] and rel.get("value_edge") and not traversable_relation(rel)
    assert out["stats"]["type_violations"] == 1 and out["stats"]["type_violations_walked"] == 0


# ── 6: a part known only through a type-unverified edge is listed on the page but not narrated ──

def test_the_narration_input_sees_no_unverified_part_at_all():
    """Third review round: a part with its own page, the parts count and the parts' documents came from unverified
    parts too. The narration input now reads as the old code built it, where those parts did not exist."""
    from kb_pipeline.graph import compile as C

    whole = {"key": "gw", "title": "Gateway X1", "type": "product", "description": "a gateway", "doc_ids": ["d1"]}
    parts = {"pm": {"key": "pm", "title": "Power module", "type": "module", "doc_ids": ["d1"], "kind": "instance"},
             "wifi": {"key": "wifi", "title": "WiFi chip Q9", "type": "chip", "doc_ids": ["d2"], "kind": "instance"}}
    rels = [{"source_key": "gw", "target_key": k, "source": "Gateway X1", "target": p["title"], "predicate": "has_part",
             "directed": True, "type_violation": True, "evidence": 2, "weight": 3.0, "description": "includes it",
             "polarity": "affirmed", "target_polarity": "affirmed", "modality": "actual", "conditions": {}, "doc_ids": ["d1"]}
            for k, p in parts.items()]
    facts = {k: [{"id": f"f{k}", "subject_key": k, "subject_keys": [k], "property": "Power", "value": "5 W", "value_num": 5.0,
                  "unit": "W", "doc_id": parts[k]["doc_ids"][0], "point_ids": [f"p{k}"], "flag": "", "conditions": {}}] for k in parts}
    unverified: set = set()
    index = C.parts_index(rels, [whole, *parts.values()], unverified=unverified)
    listed = [{**parts[k], "_unverified": ("gw", k) in unverified} for k in index.get("gw", [])]
    page = C.build_subject_page(whole, [], rels, L=C.labels_for("en"), documents={"d1": {"rel_path": "x1.pdf"}, "d2": {"rel_path": "q9.pdf"}},
                                mention_points={}, profile={}, entity_titles={"gw": "Gateway X1", "pm": "Power module", "wifi": "WiFi chip Q9"},
                                parts=listed, facts_by_subject=facts, paged={"wifi"})
    assert "WiFi chip Q9" in page["text"] and "q9.pdf" in page["text"]                  # the page lists them, labelled
    narration = page["narrate_text"]
    assert "WiFi chip Q9" not in narration and "Power module" not in narration and "q9.pdf" not in narration
    assert C.labels_for("en")["parts"] not in narration and C.labels_for("en")["parts_n"] not in narration


def test_an_unverified_part_stays_out_of_the_narration():
    from kb_pipeline.graph.compile import _parts_section, labels_for

    L = labels_for("en")
    fact = dict(id="f", subject="Module M", subject_key="m", subject_keys=["m"], property="Power", concept="Power",
                concept_key="power", value="5", value_num=5.0, kinds={"value": "scalar"}, conditions={},
                valid_from="2024-01-01", doc_id="d", rel_path="r.pdf", point_ids=["p"])
    part = {"key": "m", "title": "Module M", "type": "module", "_unverified": True}
    lines, narration, _ = _parts_section([part], {"m": [fact]}, set(), L=L)
    assert any("Module M" in line for line in lines) and not any("Module M" in line for line in narration)
    _, narration, _ = _parts_section([{**part, "_unverified": False}], {"m": [fact]}, set(), L=L)
    assert any("Module M" in line for line in narration)


# ── 7: lists with a dotted product or a bracketed brand are split; paths and code stay whole ──

@pytest.mark.parametrize("name", ["Java/.NET", "C#/.NET", "阿司匹林（拜阿司匹灵）/氯吡格雷（波立维）"])
def test_lists_with_a_dotted_product_or_a_bracketed_brand_are_split(name):
    assert not slash_path_like(name)


@pytest.mark.parametrize("name", ["workspace/.venv", "router/validate()", "demo/index.html", "data/sample.ipynb"])
def test_paths_and_code_stay_whole(name):
    assert slash_path_like(name)
