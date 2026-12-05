"""Synthetic section ownership checks independent of chunk-size policy."""
from copy import deepcopy
from dataclasses import replace

import pytest

from kb_pipeline.models import ParsedBlock
from kb_pipeline.parsers.pdf_enhanced import merge_mineru_text_blocks
from kb_pipeline.chunking.chunker import blocks_to_chunks
from kb_pipeline.chunking.sections import SectionSources, resolve_sections
from kb_pipeline.graph.units import ChunkRef, build_units, dedupe_overlap


def block(text, bid, section, page=1, kind="text"):
    return ParsedBlock("fixture", "fixture-v1", "pdf", kind, text, bid, page_idx=page,
                       metadata={"section_path": section})


def chunks(blocks, size=64, overlap=12):
    return blocks_to_chunks(kb_id="fixture", file_key=1, content_version="v1", parser_profile="v1",
                            blocks=blocks, max_tokens=size, overlap_tokens=overlap)


@pytest.mark.parametrize("overlap", [0, 12, 24])
def test_late_section_does_not_inherit_first_section(overlap):
    raw = [block("Alpha statement. " * 35, "a", ["Manual", "Alpha"]),
           block("Beta statement. " * 35, "b", ["Manual", "Beta"], page=2)]
    merged = merge_mineru_text_blocks(raw, target_tokens=1024)
    assert len(merged) == 1
    baseline = deepcopy(merged)
    for b in baseline: b.metadata.pop("section_spans")
    before, after = chunks(baseline, overlap=overlap), chunks(merged, overlap=overlap)
    assert [c.text for c in before] == [c.text for c in after]
    assert {c.chunk_uid for c in before}.isdisjoint(c.chunk_uid for c in after)  # provenance changes invalidate references
    for c in after:
        paths = c.block.metadata["section_paths"]
        if "Alpha" in c.text: assert ["Manual", "Alpha"] in paths
        if "Beta" in c.text: assert ["Manual", "Beta"] in paths
        if "Beta" in c.text and "Alpha" not in c.text:
            assert c.block.metadata["section_path"] == ["Manual", "Beta"]


def test_packed_mixed_sections_retain_all_paths_through_graph_input():
    raw = [block("Alpha uses the red route.", "a", ["Manual", "Alpha"]),
           block("Beta uses the blue route.", "b", ["Manual", "Beta"])]
    cs = chunks(merge_mineru_text_blocks(raw, target_tokens=512), size=128)
    assert len(cs) == 1
    m = cs[0].block.metadata
    assert m["section_path"] == ["Manual"]
    ref = ChunkRef("p", "c", "d", "v", 0, "b", "text", m["section_path"], cs[0].text, 30,
                   section_paths=m["section_paths"])
    u = build_units([ref], kb_id="fixture")[0]
    assert "Manual > Alpha" in u.section_label and "Manual > Beta" in u.section_label
    assert u.text == cs[0].text
    changed = build_units([replace(ref, section_paths=[["Manual", "Other"]])], kb_id="fixture")[0]
    assert changed.unit_id != u.unit_id  # stale section-dependent graph output cannot be reused


def test_identical_passages_in_different_sections_match_in_source_order():
    raw = [block("Repeat this procedure.", "a", ["A"]),
           block("Repeat this procedure.", "b", ["B"])]
    merged = merge_mineru_text_blocks(raw, target_tokens=512)[0]
    sources = SectionSources([merged])
    a = resolve_sections(sources.locate(merged, raw[0].text))
    b = resolve_sections(sources.locate(merged, raw[1].text))
    assert a.metadata["section_path"] == ["A"]
    assert b.metadata["section_path"] == ["B"]


def test_unknown_section_is_not_assigned_to_neighbor_and_unmatched_is_explicit():
    raw = [block("Known paragraph.", "a", ["Known"]), block("Unlabelled paragraph.", "b", [])]
    merged = merge_mineru_text_blocks(raw, target_tokens=512)[0]
    sources = SectionSources([merged])
    unknown = resolve_sections(sources.locate(merged, raw[1].text))
    assert unknown.metadata["section_path"] == []
    unresolved = resolve_sections(sources.locate(merged, "Unmatched transformation"))
    assert unresolved.metadata["section_path"] == []
    assert unresolved.metadata["section_match"] == "ambiguous"
    assert unresolved.metadata["section_paths"] == [["Known"], []]


def test_fenced_code_keeps_literal_body_and_its_own_section():
    raw = [block("Earlier explanation.", "a", ["A"]),
           block("```python\nanswer = 42\n```", "b", ["B"])]
    cs = chunks(merge_mineru_text_blocks(raw, target_tokens=512))
    code = next(c for c in cs if c.block.block_type == "code")
    assert code.text == "answer = 42\n"
    assert code.block.metadata["section_path"] == ["B"]
    assert not code.block.metadata.get("code_context")
    assert any(c.text == "Earlier explanation." for c in cs)


def test_same_section_cross_page_continuation_and_source_blocks_are_preserved():
    raw = [block("First sentence.", "a", ["A"]), block("Second sentence.", "b", ["A"], page=2)]
    old = deepcopy(raw)
    cs = chunks(merge_mineru_text_blocks(raw, target_tokens=512))
    assert raw == old and len(cs) == 1
    assert cs[0].block.metadata["section_path"] == ["A"]
    assert cs[0].block.metadata["page_end"] == 2
    assert cs[0].text.split() == "First sentence. Second sentence.".split()


def test_crossed_boilerplate_heading_does_not_suppress_adjacent_body():
    refs = [ChunkRef("p1", "c1", "d", "v", 0, "b1", "text", [],
                     "Copyright 2025. All rights reserved.", 10, section_paths=[["Copyright"]]),
            ChunkRef("p2", "c2", "d", "v", 1, "b2", "text", ["Method"],
                     "The actuator moves the gate after the sensor confirms clearance.", 20,
                     section_paths=[["Method"]])]
    # (the document's first unit, which R7 does not cut: it is the first page the document's date is read from)
    u = build_units(refs, kb_id="fixture")[0]
    assert u.kind == "body" and "actuator" in u.text
    assert set(u.chunk_uids) == {"c1", "c2"}
    assert build_units(refs[:1], kb_id="fixture")[0].kind == "boilerplate"


def test_boilerplate_and_body_sections_are_not_one_unit():
    """R7: one chapter's acknowledgements or references and the next chapter's start were cut into one unit, judged
    boilerplate as a whole, and the next chapter lost its facts. The cut goes by the section headings only: a body
    chunk with a few promotion words is not cut off on its own, where it would be called boilerplate."""
    preface = [ChunkRef(f"q{i}", f"f{i}", "d", "v", i, f"bf{i}", "text", ["Preface"], f"Preface part {i} of the manual.", 20)
               for i in range(4)]                                  # the document's first unit, which is not cut
    refs = preface + [
        ChunkRef("p1", "c1", "d", "v", 4, "b1", "text", ["Chapter 1"], "The pump feeds the valve at 10 L/min.", 20),
        ChunkRef("p2", "c2", "d", "v", 5, "b2", "text", ["Chapter 1", "References"], "[1] A. Author. Pumps. 2020.", 10),
        ChunkRef("p3", "c3", "d", "v", 6, "b3", "text", ["Chapter 2"], "The valve closes when the sensor trips.", 20),
        ChunkRef("p4", "c4", "d", "v", 7, "b4", "text", ["Chapter 2", "Interview"],
                 "扫码关注 下载App 我们的做法是先梳理业务链路，再把订单分层。", 20)]
    units = build_units(refs, kb_id="fixture", unit_chunks=4, boilerplate_headings=("References",))   # a profile word
    assert [u.chunk_uids for u in units] == [["f0", "f1", "f2", "f3"], ["c1"], ["c2"], ["c3", "c4"]]
    assert [u.kind for u in units][1:3] == ["body", "boilerplate"]


def test_a_unit_the_boilerplate_cut_makes_is_weak_boilerplate():
    """A body section whose heading has a boilerplate word (Item 3. Legal Proceedings of an annual report) is cut off
    from its neighbours by R7. Among them it was body (PDF and Word chunks with section_paths are rescued by a
    substantive neighbour) or took them down with it (other chunks); alone it is weak boilerplate, which the model's
    explicit body verdict overturns, as a profile heading word's (a second review found it strong, never overturned)."""
    body = "The company is party to lawsuits on patent claims; the court ruled that damages of 12 million are payable."
    rows = [(["Item 2. Properties"], "Our headquarters occupy 120,000 square feet in Austin. " + body),
            (["Item 3. Legal Proceedings"], body), (["Item 3. Legal Proceedings"], body),
            (["Item 4. Mine Safety"], "Not applicable; the company operates no mines. " + body)]
    rows = [(["Item 1. Business"], "The company makes batteries for cars and buses. " + body)] * 3 + rows   # first unit
    for paths in (True, False):
        refs = [ChunkRef(f"p{i}", f"c{i}", "d", "v", i, f"b{i}", "text", sec, text, 30,
                         section_paths=[sec] if paths else []) for i, (sec, text) in enumerate(rows)]
        units = build_units(refs, kb_id="fixture", unit_chunks=3)
        assert [(u.chunk_uids, u.kind, u.kind_weak) for u in units] == [
            (["c0", "c1", "c2"], "body", False), (["c3"], "body", False), (["c4", "c5"], "boilerplate", True),
            (["c6"], "body", False)]


def test_a_unit_the_old_cutting_made_too_keeps_its_kind():
    """Codex's review: acknowledgements that the old cutting already made a unit of their own stay strong boilerplate,
    so a unit id never changes its extraction budget (the cache key does not tell budgets apart); only a unit the
    boilerplate cut made is weak."""
    refs = []
    for i, sec in enumerate(["A", "A", "Acknowledgements", "Acknowledgements", "B", "B"]):
        refs.append(ChunkRef(f"p{i}", f"c{i}", "d", "v", i, f"b{i}", "text", [sec],
                             f"Section {sec}, part {i}: the pump feeds the valve at {i + 1} L/min.", 20))
    for paths in (False, True):
        rows = [replace(r, section_paths=[r.section_path]) if paths else r for r in refs]
        units = build_units(rows, kb_id="fixture", unit_chunks=2)
        assert [(u.chunk_uids, u.kind, u.kind_weak) for u in units] == [
            (["c0", "c1"], "body", False), (["c2", "c3"], "boilerplate", False), (["c4", "c5"], "body", False)]


def test_the_boilerplate_cut_leaves_the_first_page_whole():
    """R7 does not cut within a document's first unit: it is the first page axis_for_units reads the document's date
    and version from, and a cut left a leading disclaimer as the whole first page (a third review)."""
    from kb_pipeline.graph.temporal import axis_for_units
    refs = [ChunkRef("p0", "c0", "d", "v", 0, "b0", "text", ["免责声明"], "本报告仅供参考，不构成任何投资建议。", 20),
            ChunkRef("p1", "c1", "d", "v", 1, "b1", "text", ["一、报告概况"], "报告日期：2024-03-01\n本报告覆盖 2023 年的市场。", 20),
            ChunkRef("p2", "c2", "d", "v", 2, "b2", "text", ["二、市场"], "市场规模达到 120 亿元。", 20)]
    units = build_units(refs, kb_id="fixture", unit_chunks=3)
    assert units[0].chunk_uids[:2] == ["c0", "c1"]
    assert axis_for_units(units, kind="date", chunks=refs)["d"]["date"] == "2024-03-01"


def test_repeated_ambiguous_fragment_does_not_guess_a_later_section():
    raw = [block("Intro. Repeat this. Repeat this.", "a", ["A"]),
           block("Repeat this.", "b", ["B"])]
    merged = merge_mineru_text_blocks(raw, target_tokens=512)[0]
    out = resolve_sections(SectionSources([merged]).locate(merged, "Repeat this."))
    assert out.metadata["section_path"] == []
    assert out.metadata["section_paths"] == [["A"], ["B"]]
    assert out.metadata["section_match"] == "ambiguous"


# ── Graph units for chunks that span sibling chapters (parse patch 10, plan 2B-A) ──

def _ref(i, path, text, paths=None, doc="d1"):
    return ChunkRef(f"p{doc}{i}", f"c{doc}{i}", doc, "v", i, f"b{i}", "text", list(path), text, 40,
                    section_paths=[list(p) for p in (paths or [])])


ORDINARY = [
    _ref(0, [], "Preface without any heading describes the scope of this manual."),
    _ref(1, ["Manual", "Alpha"], "Alpha uses the red route and reports every hour."),
    _ref(2, ["Manual", "Alpha"], "Alpha keeps a log of each route it takes.", paths=[["Manual", "Alpha"]]),
    _ref(3, ["Manual"], "Both routes share one controller.", paths=[["Manual", "Alpha"], ["Manual", "Beta"]]),
    _ref(4, ["Manual", "Beta"], "Beta uses the blue route and reports daily."),
    _ref(5, [], "Repeat this procedure.", paths=[["Known"], []]),
    _ref(6, ["Revision history"], "Rev 1.0 2024-01-01 initial. Rev 1.1 2024-02-01 fixes. Rev 1.2 2024-03-01 more."),
    _ref(7, ["Conclusion"], "The red route is faster than the blue route by ten minutes."),
]
# unit ids built by 2adec39 (before the change) from ORDINARY with 1, 2 and 3 chunks per unit
ORDINARY_IDS = {
    1: [("2eaee6d3d00b7ee474c76a36b0c5ec38", ["cd10"]), ("dceaaf0a347266c2ca0dea49d4638571", ["cd11"]),
        ("f1996e816218cdc8c53f6ab25d402545", ["cd12"]), ("14d20fce2008989f5a1e54d628ceb62b", ["cd13"]),
        ("b6b72c251084fa612688997883bfec70", ["cd14"]), ("29b716a67758fc5ef3b0782092f96876", ["cd15"]),
        ("cd8e1b9c4bbe3fce8c4bfdf3a0ccea1d", ["cd16"]), ("ebaf7c909d19d5e840998209179231e4", ["cd17"])],
    2: [("2eaee6d3d00b7ee474c76a36b0c5ec38", ["cd10"]), ("8994c45f8b318a6f96ddc17242f4ea99", ["cd11", "cd12"]),
        ("14d20fce2008989f5a1e54d628ceb62b", ["cd13"]), ("b6b72c251084fa612688997883bfec70", ["cd14"]),
        ("29b716a67758fc5ef3b0782092f96876", ["cd15"]), ("cd8e1b9c4bbe3fce8c4bfdf3a0ccea1d", ["cd16"]),
        ("ebaf7c909d19d5e840998209179231e4", ["cd17"])],
    # (R7 cuts the revision history off the conclusion after it: their unit is two units, each as with one per unit)
    3: [("a9dfc504ff691ce8196f5fdbc107a8f1", ["cd10", "cd11"]), ("182ad5efcbbedafd16f8a8a235ac9a13", ["cd12", "cd13"]),
        ("332a783996f65e7eda4690f8edfd381c", ["cd14", "cd15"]), ("cd8e1b9c4bbe3fce8c4bfdf3a0ccea1d", ["cd16"]),
        ("ebaf7c909d19d5e840998209179231e4", ["cd17"])],
}
SPANNING = [
    _ref(0, ["第一章"], "第一章介绍系统的组成和用途。", doc="d2"),
    _ref(1, [], "1.2 节说明接口。第二章开始说明安装步骤。", paths=[["第一章", "1.2"], ["第二章"]], doc="d2"),
    _ref(2, [], "2.3 节说明校准。第三章说明维护。", paths=[["第二章", "2.3"], ["第三章"]], doc="d2"),
    _ref(3, ["第三章"], "第三章列出维护周期。", doc="d2"),
]


@pytest.mark.parametrize("per_unit", [1, 2, 3])
def test_units_without_a_chapter_spanning_chunk_keep_their_ids(per_unit):
    units = build_units(ORDINARY, kb_id="kb", unit_chunks=per_unit)
    assert [(u.unit_id, u.chunk_uids) for u in units] == [(i, list(c)) for i, c in ORDINARY_IDS[per_unit]]
    assert not any(u.spans_chapters for u in units)
    # a chunk with a part outside any section keeps its "(no section)"
    assert build_units([ORDINARY[5]], kb_id="kb")[0].section_label == "(no section) | Known"


def test_a_unit_starting_with_a_chapter_spanning_chunk_lists_its_chapters_without_a_placeholder():
    units = build_units(SPANNING, kb_id="kb", unit_chunks=1)
    assert [u.section_label for u in units] == ["第一章", "第一章 > 1.2 | 第二章", "第二章 > 2.3 | 第三章", "第三章"]
    assert [u.spans_chapters for u in units] == [False, True, True, False]
    assert all(u.section_path in ([], ["第一章"], ["第三章"]) for u in units)      # no chapter is made its owner
    # the section context is part of the unit id: the corrected units are extracted again, the others are not
    assert units[0].unit_id == "6bdf39effb2345411876363809855787" and units[3].unit_id == "52bd3c0acb77fd0c8ba701042b9bf0e3"
    assert units[1].unit_id != "ad41ef8103c1047f23af49c725f12a21"
    # the flag survives units.jsonl
    from kb_pipeline.graph.units import Unit
    assert Unit.from_json(units[1].to_json()).section_label == "第一章 > 1.2 | 第二章"
    assert Unit.from_json({**units[1].to_json(), "spans_chapters": None}).section_label.startswith("(no section)")


def test_adjacent_chapter_spanning_chunks_are_cut_by_the_chapters_they_cover():
    # they used to compare as the same empty section and were merged
    assert [u.chunk_uids for u in build_units(SPANNING, kb_id="kb", unit_chunks=2)] == [["cd20"], ["cd21"], ["cd22"], ["cd23"]]
    # the first unit starts in a real chapter: unchanged
    assert [u.chunk_uids for u in build_units(SPANNING, kb_id="kb", unit_chunks=3)] == [["cd20", "cd21"], ["cd22", "cd23"]]
    # chunks spanning the same chapters still share a unit
    twin = replace(SPANNING[1], point_id="px", chunk_uid="cx", chunk_index=9, block_id="bx", text="另一段同样横跨两章的说明。")
    assert [u.chunk_uids for u in build_units([SPANNING[1], twin], kb_id="kb", unit_chunks=2)] == [["cd21", "cx"]]


def test_a_chapter_spanning_chunk_is_judged_under_its_own_headings_when_the_unit_reads_as_boilerplate():
    text = "Changes are listed per release and apply to every model."
    both = _ref(0, [], text, paths=[["Revision history"], ["Legal notice"]], doc="d3")
    # under both of its headings the chunk is boilerplate; it used to be judged under no heading and kept as body
    assert build_units([both], kb_id="kb")[0].kind == "boilerplate"
    # one substantive heading among them keeps it
    mixed = _ref(0, [], text, paths=[["Revision history"], ["Operation"]], doc="d4")
    assert build_units([mixed], kb_id="kb")[0].kind == "body"


def test_heading_topic_of_a_chapter_spanning_unit_needs_its_chapters_to_agree():
    from kb_pipeline.graph.facts import HeadingTopics
    from kb_pipeline.graph.units import Unit

    entities = [{"title": t, "aliases": [], "scope": "", "upper": "entity", "kind": "instance"}
                for t in ("Alpha Pump", "Beta Valve")]
    topics = HeadingTopics(entities)

    def unit(path, extra, spans):
        return Unit(unit_id="u", doc_id="d", rel_path="a.pdf", section_path=list(path), block_ids=[], chunk_uids=[],
                    point_ids=[], n_tokens=10, text="t", extra_sections=list(extra), spans_chapters=spans)

    assert topics.topic(unit([], ["Alpha Pump > Specs", "Beta Valve > Specs"], True)) == ""      # two subjects: none
    assert topics.topic(unit([], ["Alpha Pump > Specs", "Appendix"], True)) == "Alpha Pump"
    assert topics.topic(unit([], ["Alpha Pump > Specs", "Alpha Pump > Wiring"], True)) == "Alpha Pump"
    # a unit that starts outside any section has no first chapter either
    assert topics.topic(unit([], ["Alpha Pump > Specs", "Beta Valve > Specs"], False)) == ""
    # units with a lead section keep the lead-section-first rule
    assert topics.topic(unit(["Alpha Pump"], ["Beta Valve"], False)) == "Alpha Pump"


def test_a_part_outside_any_section_keeps_its_placeholder_in_a_spanning_unit():
    """A unit that starts with a chapter-spanning chunk and goes on with a chunk outside any section: that part has
    no section, so the label keeps "(no section)" in front."""
    loose = _ref(2, [], "Unlabelled closing remark.", doc="d2")
    units = build_units([SPANNING[1], loose], kb_id="kb", unit_chunks=3)
    assert len(units) == 1
    assert units[0].section_label.startswith("(no section)") and not units[0].spans_chapters
    ambiguous = _ref(2, [], "Repeat this procedure.", paths=[["Known"], []], doc="d2")
    assert build_units([SPANNING[1], ambiguous], kb_id="kb", unit_chunks=3)[0].section_label.startswith("(no section)")
    # another spanning chunk after it is no such part
    other = replace(SPANNING[2], chunk_index=1)
    assert not build_units([SPANNING[1], other], kb_id="kb", unit_chunks=3)[0].section_label.startswith("(no section)")


def test_a_section_date_passes_on_only_from_a_chunk_in_one_section():
    """"This section, as of <date>" is passed on along the section it was written in. A chunk that covers several
    sections mostly does not say which one that is, so its statement applies to that chunk only -- unless it stands
    in the parent's own text ahead of the heading line of the first subsection. It used to be passed on with the
    chunk's block, which may run on into later sections, or held at the sections' common parent; both gave later
    chapters the date, which the model could then cite for their facts (Codex re-check of batch 1)."""
    from kb_pipeline.chunking.sections import common_path
    from kb_pipeline.graph.time_context import apply_time_context

    def ref(i, path, text, paths=None, block=None):
        return ChunkRef(f"p{i}", f"c{i}", "d", "v", i, block or f"b{i}", "text", list(path), text, 40,
                        section_paths=[list(p) for p in (paths or [])])

    def quotes(chunks, per_unit=1):
        return [[r["quote"] for r in u.time_contexts] for u in build_units(chunks, kb_id="kb", unit_chunks=per_unit)]

    statement = "本节截至2024年3月31日，数据如下。"
    # sibling chapters in one chunk: the next chunk of the same block, still spanning them, does not inherit it either
    spanning = [ref(0, [], "甲章说明。" + statement, paths=[["甲"], ["乙"]], block="B"),
                ref(1, [], "续表说明，仍在同一块。", paths=[["甲"], ["乙"]], block="B"),
                ref(2, ["丙"], "丙章说明营业收入。"), ref(3, ["丁"], "丁章说明成本。")]
    assert quotes(spanning) == [[statement], [], [], []]
    units = build_units(spanning, kb_id="kb", unit_chunks=1)
    record = units[0].time_contexts[0]
    row = {"observed_at": "2024-03-31"}
    apply_time_context(row, {"time_source_id": record["id"], "time_source_quote": record["quote"]}, units[2])
    assert "observed_at" not in row                     # a fact of a later chapter citing it is not given its date
    # the block runs on into a later section; a parent with two of its sections; a chapter and its first subsection;
    # two subsections; a part outside any section
    for paths, later in (([["甲"], ["乙"], ["丙"]], ["丙"]), ([["手册"], ["手册", "甲"], ["手册", "乙"]], ["手册", "丙"]),
                         ([["甲"], ["甲", "1.1"]], ["甲", "1.2"]), ([["甲", "1.1"], ["甲", "1.2"]], ["甲", "1.3"]),
                         ([[], ["一"]], ["二"])):
        mixed = [ref(0, common_path(paths), statement, paths=paths, block="B"),
                 ref(1, later, "后续说明。", paths=[later], block="B"), ref(2, later, "再后续的说明。", block="C")]
        assert quotes(mixed) == [[statement], [], []], paths
        assert quotes(mixed, per_unit=3) == [[statement], []], paths
    # a chunk covering several sections places a statement by the heading lines in its text. Ahead of the first
    # subsection's heading it is the chapter's and reaches all its subsections; behind it, the subsection's, which
    # goes on into the subsection's next chunk only; on both sides of it, each place is its own section's. Without a
    # heading line, where it stands is not known: it stays in its chunk
    def intro(text):
        return [ref(0, ["甲"], text, paths=[["甲"], ["甲", "1.1 组成"]]), ref(1, ["甲", "1.1 组成"], "组成说明。"),
                ref(2, ["甲", "1.2"], "细项。"), ref(3, ["乙"], "乙章说明。")]

    for text, expected in (("甲章说明。" + statement + "\n1.1 组成\n组成说明。", [[statement]] * 3 + [[]]),
                           ("甲章说明。\n1.1 组成\n" + statement, [[statement]] * 2 + [[], []]),
                           ("甲章说明。" + statement + "\n组成说明。", [[statement], [], [], []]),
                           (statement + "\n1.1 组成\n" + statement, [[statement]] * 3 + [[]])):
        assert quotes(intro(text)) == expected, text
    # a heading written as a Markdown heading, or in another spacing or width, is the same heading
    for line in ("## 1.1 组成", "1.1  组成", "１.１ 组成", "**1.1 组成**"):
        chunks_ = [ref(0, ["甲"], "甲章说明。" + statement + "\n" + line + "\n组成说明。", paths=[["甲"], ["甲", "1.1 组成"]]),
                   ref(1, ["甲", "1.2"], "细项。")]
        assert quotes(chunks_) == [[statement], [statement]], line
    # a chapter that begins inside a chunk, its statement behind its heading line: its later chunks and subsections
    # have it, the next chapter has not (Codex's re-check asks to pass on what can be placed)
    later_chapter = "本章数据截至2023年12月31日。"
    begins = [ref(0, [], "甲章结尾。\n乙 财务\n" + later_chapter, paths=[["甲"], ["乙 财务"]]),
              ref(1, ["乙 财务"], "乙章说明。"), ref(2, ["乙 财务", "2.1 收入"], "收入说明。"), ref(3, ["丙"], "丙章说明。")]
    assert quotes(begins) == [[later_chapter]] * 3 + [[]]
    # the subsection's own date wins over the chapter's in the subsection; where the subsection's statement cannot be
    # placed, the chapter's date alone is not offered there or after it in the chapter (it may be overridden)
    chapter = "本章数据截至2022年12月31日。"
    for heading_line, expected in (("\n1.1 组成\n", [[chapter], [statement], [statement], [chapter], []]),
                                   ("\n", [[chapter], [statement], [], [], []])):
        nested = [ref(0, ["甲"], "甲章说明。" + chapter),
                  ref(1, ["甲"], "甲章续。" + heading_line + statement, paths=[["甲"], ["甲", "1.1 组成"]]),
                  ref(2, ["甲", "1.1 组成"], "组成说明。"), ref(3, ["甲", "1.2"], "细项。"), ref(4, ["乙"], "乙章说明。")]
        assert quotes(nested) == expected, heading_line
    # nor is a statement about the whole report offered in place of a chapter statement that cannot be placed
    report = "本报告截至2024年12月31日，各章如下。"
    for heading_line, expected in (("\n乙 财务\n", [[report], [later_chapter], [later_chapter], [later_chapter], [report]]),
                                   ("\n", [[report], [later_chapter], [], [], [report]])):
        doc = [ref(0, ["前言"], report), ref(1, [], "甲章结尾。" + heading_line + later_chapter, paths=[["甲"], ["乙 财务"]]),
               ref(2, ["乙 财务"], "乙章说明。"), ref(3, ["乙 财务", "2.1 收入"], "收入说明。"), ref(4, ["丙"], "丙章说明。")]
        assert quotes(doc) == expected, heading_line
    # a dated heading the chunk enters still dates the rest of that section; a subsection's own statement wins in it
    dated = [ref(0, ["2024年3月31日"], "说明。\n1.1\n" + statement, paths=[["2024年3月31日"], ["2024年3月31日", "1.1"]]),
             ref(1, ["2024年3月31日", "1.1"], "其余。"), ref(2, ["2024年3月31日", "1.2"], "1.2 说明。")]
    assert quotes(dated) == [[statement], [statement], ["2024年3月31日"]]
    # a statement ahead of the first heading, outside any section, applies to what follows, as one in a chunk outside
    # any section always did
    front = [ref(0, [], "本研究数据截至2021年6月30日。\n一 概况\n概况说明。", paths=[[], ["一 概况"]]),
             ref(1, ["一 概况"], "概况续。"), ref(2, ["二 方法"], "方法说明。")]
    assert quotes(front) == [["本研究数据截至2021年6月30日。"]] * 3
    # a chunk in one section passes it on to that section's later chunks and subsections, not to the next chapter,
    # also past a chunk that covers the section and a subsection and repeats the statement as overlap
    ordinary = [ref(0, ["甲"], "甲章说明。" + statement), ref(1, ["甲"], statement + "1.1 开头。", paths=[["甲"], ["甲", "1.1"]]),
                ref(2, ["甲", "1.1"], "甲章 1.1 的细项。"), ref(3, ["甲", "1.2"], "甲章 1.2 的细项。"), ref(4, ["乙"], "乙章说明。")]
    assert quotes(ordinary) == [[statement]] * 4 + [[]]
    # a later chunk with a section date of its own, or under a dated heading, keeps its own
    block = [ref(0, [], "In this section all figures are as of 2024-03-31. End of A. Start of B.", paths=[["A"], ["B"]], block="X"),
             ref(1, ["B"], "In this section all figures are as of 2023-12-31.", block="X"),
             ref(2, ["B"], "Revenue was 5.", block="X")]
    units = build_units(block, kb_id="kb", unit_chunks=1)
    assert [[r["dates"] for r in u.time_contexts] for u in units] == [[["2024-03-31"]], [["2023-12-31"]], [["2023-12-31"]]]
    headed = [block[0], ref(1, ["2023年12月31日"], "Revenue was 5.", block="X")]
    units = build_units(headed, kb_id="kb", unit_chunks=1)
    assert [r["dates"] for r in units[1].time_contexts] == [["2023-12-31"]]
    # a statement about the whole report still applies everywhere, wherever it was written
    whole = [ref(0, [], "本报告截至2024年12月31日，甲乙两章如下。", paths=[["甲"], ["乙"]]), ref(1, ["丙"], "丙章说明。")]
    units = build_units(whole, kb_id="kb", unit_chunks=1)
    assert all(any("本报告" in r["quote"] for r in u.time_contexts) for u in units)


@pytest.mark.parametrize("size", [128, 400])
@pytest.mark.parametrize("headed", [False, True])
def test_a_section_date_reaches_only_its_own_section_through_merging_and_chunking(size, headed):
    """Codex's construction for the re-check: known sections are merged into text blocks, chunked, put into units of
    3 chunks, and the time sources offered for the last section are checked; with and without heading blocks. A
    statement in the first or second section does not reach the third (a fact there that cites it anyway is not
    given its date); one in the manual's own overview, or in a chapter's introduction, reaches its subsections."""
    from kb_pipeline.graph.time_context import apply_time_context

    statement = "本节截至2024年3月31日，数据如下。"
    long = "丙节说明营业收入和成本的构成。" * 40

    def section(name, path, text, key):
        heading = [block(name, "h" + key, path, kind="title")] if headed else []
        return heading + [block(text, key, path)]

    table = block("| 列 | 值 |\n| --- | --- |\n| a | 1 |", "t", ["手册", "乙"], kind="table")
    shapes = {
        # one merged block: the chunks after the first one lie in the third section only, in the same block
        "merged": ([*section("甲", ["甲"], "甲节说明。" + statement, "a"), *section("乙", ["乙"], "乙节说明，内容简短。", "b"),
                    *section("丙", ["丙"], long, "c")], ["丙"], False),
        # an overview first: the first chunk covers the manual and two of its sections, and a table puts the third
        # section into a block of its own
        "parent": ([*section("手册", ["手册"], "手册总述，说明本手册的用途。", "o"),
                    *section("甲", ["手册", "甲"], "甲节说明。" + statement, "a"),
                    *section("乙", ["手册", "乙"], "乙节说明，内容简短。", "b"), table,
                    *section("丙", ["手册", "丙"], long, "c")], ["手册", "丙"], False),
        # the same with the statement in the manual's own overview: the manual's statement, for all its sections --
        # placed only where the heading lines show where the overview ends
        "overview": ([*section("手册", ["手册"], "手册总述。" + statement, "o"),
                      *section("甲", ["手册", "甲"], "甲节说明。", "a"),
                      *section("乙", ["手册", "乙"], "乙节说明，内容简短。", "b"), table,
                      *section("丙", ["手册", "丙"], long, "c")], ["手册", "丙"], headed),
        # a short chapter introduction chunked with the start of its first subsection
        "introduction": ([*section("第一章", ["第一章"], "本章介绍系统。" + statement, "i"),
                          *section("1.1 组成", ["第一章", "1.1 组成"], "组成部分说明。" * 120, "a"),
                          *section("1.2 参数", ["第一章", "1.2 参数"], "参数说明。" * 120, "b")], ["第一章", "1.2 参数"], headed),
    }
    for name, (raw, last, reaches) in shapes.items():
        cs = chunks(merge_mineru_text_blocks(raw, target_tokens=1024), size=size)
        refs = [ChunkRef(f"p{i}", c.chunk_uid, "d", "v", i, c.block.block_id, c.block.block_type,
                         c.block.metadata.get("section_path") or [], c.text, c.token_count or 10,
                         section_paths=c.block.metadata.get("section_paths") or []) for i, c in enumerate(cs)]
        later = [r for r in refs if r.section_paths and all(p == last for p in r.section_paths)]
        # the shape under test: the statement in a chunk covering several sections, later chunks in the last only
        assert statement in refs[0].text and len(refs[0].section_paths) >= 2 and later, name
        if name == "merged":
            assert all(r.block_id == refs[0].block_id for r in later)
        units = build_units(refs, kb_id="kb", unit_chunks=3)
        record = units[0].time_contexts[0]
        assert record["quote"] == statement, name          # the chunk it was written in keeps it
        checked = 0
        for u in units:
            if set(u.chunk_uids) & {r.chunk_uid for r in later}:
                assert [r["quote"] for r in u.time_contexts] == ([statement] if reaches else []), name
                if not reaches:
                    row = {"observed_at": "2024-03-31"}
                    apply_time_context(row, {"time_source_id": record["id"], "time_source_quote": record["quote"]}, u)
                    assert "observed_at" not in row, name
                checked += 1
        assert checked, name


def test_a_statement_word_for_word_one_in_force_for_another_section_is_its_own():
    """A subsection's statement, written in a chunk that starts in its parent, word for word its grandparent's: it was
    taken for a chunk-overlap copy of the one in force and dropped, so the subsection's later chunks were offered the
    parent's date, which a fact there citing it was then given (Codex re-check of v3). Two places of one sentence are
    one statement only in the same section; where the place cannot be told, a section whose inherited date the
    statement could change is given none."""
    from kb_pipeline.graph.time_context import apply_time_context

    def ref(i, path, text, paths=None):
        return ChunkRef(f"p{i}", f"c{i}", "d", "v", i, f"b{i}", "text", list(path), text, 40,
                        section_paths=[list(p) for p in (paths or [])])

    outer, middle = "本节数据截至2023年12月31日。", "本节数据截至2024年3月31日。"
    top, mid, sub = ["运营"], ["运营", "部门"], ["运营", "部门", "专项"]
    for own in (outer, "本节统计截至2023年12月31日。"):
        # with the subsection's heading line; the same with the parent's statement repeated ahead of it as chunk
        # overlap (a copy in its own section adds nothing); without the heading line the place cannot be told, and
        # the statement's date is not the parent's: the parent and its subsections get none, the grandparent keeps its
        for start, expected in (("部门续。\n专项\n", [[own], [own], [own], [middle]]),
                                (middle + "\n专项\n", [[middle, own], [own], [own], [middle]]),
                                ("部门续。\n", [[own], [], [], []])):
            doc = [ref(0, top, "运营说明。" + outer), ref(1, mid, middle + "部门说明。"),
                   ref(2, mid, start + own + "交付记录。", paths=[mid, sub]),
                   ref(3, sub, "交付设备六台。"), ref(4, sub, "交付设备八台。"),
                   ref(5, mid + ["收尾"], "收尾说明。"), ref(6, top + ["其他"], "其他说明。")]
            units = build_units(doc, kb_id="kb", unit_chunks=1)
            assert [[r["quote"] for r in u.time_contexts] for u in units] == [[outer], [middle]] + expected + [[outer]], (own, start)
            # a fact in the subsection's next chunk citing what that chunk is offered, or the parent's statement
            for record in units[3].time_contexts + units[1].time_contexts:
                row = {}
                apply_time_context(row, {"time_source_id": record["id"], "time_source_quote": record["quote"]}, units[3])
                assert row.get("observed_at") == ("2023-12-31" if record in units[3].time_contexts else None), (own, start)


@pytest.mark.parametrize("size", [128, 256])
@pytest.mark.parametrize("overlap", [0, 12])
@pytest.mark.parametrize("per_unit", [1, 3])
def test_a_subsection_restating_its_grandparents_sentence_keeps_its_date_through_chunking(size, overlap, per_unit):
    """Codex's construction for the re-check of v3: three nested sections, each with a "this section, as of" statement,
    the innermost's word for word the outermost's or in other words, merged, chunked and put into units. Every unit
    in the innermost section after its statement is offered that statement only, and a fact there citing it gets
    2023-12-31. At 128 tokens the statement falls into a chunk that starts in the middle section (the shape that
    went wrong); at 256 into one of its own."""
    from kb_pipeline.graph.time_context import apply_time_context

    outer, middle = "本节数据截至2023年12月31日。", "本节数据截至2024年3月31日。"
    for own in (outer, "本节统计截至2023年12月31日。"):
        sections = [(["运营"], outer, "各区域按周汇总交付进度。" * 6), (["运营", "部门"], middle, "部门按合同核对收入。" * 6),
                    (["运营", "部门", "专项"], own, "本项目交付设备六台。" * 100)]
        raw = []
        for i, (path, statement, body) in enumerate(sections):
            raw += [block(path[-1], f"{i}-title", path, kind="title"), block(statement + body, f"{i}-text", path)]
        cs = chunks(merge_mineru_text_blocks(raw, target_tokens=1024), size=size, overlap=overlap)
        refs = [ChunkRef(f"p{i}", c.chunk_uid, "d", "v", i, c.block.block_id, c.block.block_type,
                         c.block.metadata.get("section_path") or [], c.text, c.token_count or 10,
                         section_paths=c.block.metadata.get("section_paths") or []) for i, c in enumerate(cs)]
        written = [r for r in refs if "专项\n" + own in r.text]
        assert len(written) == 1 and (len(written[0].section_paths) > 1) == (size == 128), own
        by_id = {r.chunk_uid: r for r in refs}
        checked = 0
        for u in build_units(refs, kb_id="kb", unit_chunks=per_unit):
            if all(by_id[x].section_path == sections[-1][0] and x != written[0].chunk_uid for x in u.chunk_uids):
                assert [(r["quote"], r["chunk_uid"]) for r in u.time_contexts] == [(own, written[0].chunk_uid)], own
                row = {}
                record = u.time_contexts[0]
                apply_time_context(row, {"time_source_id": record["id"], "time_source_quote": record["quote"]}, u)
                assert row.get("observed_at") == "2023-12-31", own
                checked += 1
        assert checked, own


def test_a_copy_is_told_by_the_chunk_overlap_and_a_section_entered_keeps_its_date():
    """The independent review of v4 and its differential fuzz against the known section structure: a chunk-overlap
    copy is told by the start of the chunk repeating the chunk before it in the same block, and only when that start
    lies in the section the chunk before it ended in; a second chunk over the same sections (its overlap reaching back
    over a heading) does not end the section it goes on in; a sentence quoted inside another is no place of it; a
    dated heading passed on the way to a subsection counts; a part outside any section counts among the sections an
    unplaced statement may belong to; and a statement of another kind with the same date is not the same."""
    def ref(i, path, text, paths=None, block=None):
        return ChunkRef(f"p{i}", f"c{i}", "d", "v", i, block or f"b{i}", "text", list(path), text, 40,
                        section_paths=[list(p) for p in (paths or [])])

    def quotes(chunks):
        return [[r["quote"] for r in u.time_contexts] for u in build_units(chunks, kb_id="kb", unit_chunks=1)]

    A, H, other = ["A"], ["A", "2024年3月31日"], ["A", "其他"]
    D23, D24, S = "本节数据截至2023年12月31日。", "本节数据截至2024年3月31日。", "本节统计截至2023年12月31日。"
    # the parent's statement repeated by overlap ahead of a dated subsection with no heading line: a copy, and the
    # subsection keeps its date; the same start in another block is no overlap and may be the subsection's own
    for block, expected in (("B", ["2024年3月31日"]), (None, [])):
        doc = [ref(0, A, "A说明。\n" + D23, block=block), ref(1, A, D23 + "\nA尾。\n子节正文。", paths=[A, H], block=block),
               ref(2, H, "子节续。", block=block), ref(3, other, "其他。", block=block)]
        assert quotes(doc) == [[D23], [D23], expected, [D23]], block
    # no overlap: a chunk starting in a new section with the sentence that ended the chunk before it is that section's
    report, s22 = "本报告数据截至2024年12月31日。", "本节统计截至2022年6月30日。"
    doc = [ref(0, ["前言"], report, block="B"), ref(1, ["甲"], "甲章说明。\n" + s22, block="B"),
           ref(2, ["乙"], s22 + "\n乙章说明。\n乙一正文。", paths=[["乙"], ["乙", "乙一"]], block="B"),
           ref(3, ["乙", "乙一"], "乙一续。", block="B")]
    assert quotes(doc) == [[report], [s22], [s22], []]
    # a second chunk over the parent and the dated subsection keeps the subsection's date, and its withheld time
    doc = [ref(0, A, "A说明。" + D23, block="B"), ref(1, A, "A尾一。A尾二。\n2024年3月31日\n子节一。", paths=[A, H], block="B"),
           ref(2, A, "A尾二。\n2024年3月31日\n子节一。子节二。", paths=[A, H], block="B"),
           ref(3, H, "子节三。", block="B"), ref(4, other, "其他。", block="B")]
    assert quotes(doc) == [[D23], [D23], ["2024年3月31日"], ["2024年3月31日"], [D23]]
    doc = [ref(0, A, "A说明。" + D23, block="B"), ref(1, A, "A尾一。" + S + "\n子节一。", paths=[A, H], block="B"),
           ref(2, A, S + "\n子节一。子节二。", paths=[A, H], block="B"), ref(3, H, "子节三。", block="B"),
           ref(4, other, "其他。", block="B")]
    assert quotes(doc) == [[D23], [S], [S], [], [D23]]
    # the statement quoted inside another sentence of the next section is not written there
    doc = [ref(0, A, "A说明。" + D23), ref(1, A, "1正文。" + D24 + "\n2\n上一节写明：" + D24 + "2正文。", paths=[A + ["1"], A + ["2"]]),
           ref(2, A + ["2"], "2续。"), ref(3, A + ["3"], "3正文。")]
    assert quotes(doc) == [[D23], [D24], [D23], [D23]]
    # a dated section entered on the way to its first subsection dates its subsections
    mid = ["甲", "2023年12月31日"]
    doc = [ref(0, ["甲"], "甲章说明。" + s22), ref(1, ["甲"], "甲章尾。\n2023年12月31日\n本期说明。\n节二\n节二正文。",
                                                paths=[["甲"], mid, mid + ["节二"]]),
           ref(2, mid + ["节二"], "节二续。"), ref(3, mid + ["节三"], "节三正文。"), ref(4, ["甲", "其他"], "其他。")]
    assert quotes(doc) == [[s22], [s22], ["2023年12月31日"], ["2023年12月31日"], [s22]]
    # an unplaced statement next to a part outside any section may be about all that follows: nothing is inherited
    # after it, not even the report's date, where its date differs
    study = "本研究数据截至2021年6月30日。"
    doc = [ref(0, [], study + "\n概况说明。", paths=[[], ["一 概况"]]), ref(1, ["一 概况"], "概况续。"),
           ref(2, ["二 方法"], "方法说明。"), ref(3, ["三 结果"], "三章说明。" + D23), ref(4, ["附录"], "附录。" + report)]
    assert quotes(doc) == [[study], [], [], [D23], []]
    # "in force from" a date is not "as of" the same date
    valid = "本节自2023年12月31日起生效。"
    doc = [ref(0, A, "A说明。" + D23), ref(1, A, "A尾。\n" + valid + "\n子节正文。", paths=[A, A + ["1"]]),
           ref(2, A + ["1"], "子节续。"), ref(3, A + ["2"], "2正文。")]
    assert quotes(doc) == [[D23], [valid], [], []]


def test_a_dated_subsection_after_the_parents_statement_never_gets_the_parents_date():
    """Through the real merging and chunking, with overlap: the parent's statement at the end of its text, then a
    subsection titled with a date. The subsection's chunks get its date, or none where the statement is new text in a
    chunk with no heading lines (it may be the subsection's own); never the parent's. With heading lines, or with the
    statement only in the overlap, they get the date (the review of v4 found both lost, and the date lost again when
    a second chunk covered the same two sections)."""
    statement = "本节数据截至2023年12月31日。"
    seen = {}
    for headed in (False, True):
        for size in (64, 96, 128):
            for overlap in (12, 24, 40):
                for pad in range(0, 12, 2):
                    sections = [(["运营"], "各区域按周汇总交付进度。" * (3 + pad) + statement),
                                (["运营", "2024年3月31日"], "".join(f"本季度交付第{i}批设备。" for i in range(40))),
                                (["运营", "其他"], "其他说明。" * 10)]
                    raw = []
                    for i, (path, text) in enumerate(sections):
                        raw += [block(path[-1], f"{i}-title", path, kind="title")] if headed else []
                        raw.append(block(text, f"{i}-text", path))
                    cs = chunks(merge_mineru_text_blocks(raw, target_tokens=1024), size=size, overlap=overlap)
                    refs = [ChunkRef(f"p{i}", c.chunk_uid, "d", "v", i, c.block.block_id, c.block.block_type,
                                     c.block.metadata.get("section_path") or [], c.text, c.token_count or 10,
                                     section_paths=c.block.metadata.get("section_paths") or []) for i, c in enumerate(cs)]
                    entering = next((i for i, r in enumerate(refs) if len(r.section_paths) > 1 and statement in r.text), 0)
                    if not entering:
                        continue
                    e = refs[entering]
                    copy = e.text.find(statement) < len(e.text) - len(dedupe_overlap(refs[entering - 1].text, e.text))
                    shape = "heading lines" if headed else "overlap copy" if copy else "new text, no heading line"
                    units = build_units(refs, kb_id="kb", unit_chunks=1)
                    for r, u in zip(refs, units):
                        if r.section_paths == [["运营", "2024年3月31日"]]:
                            got = [x["quote"] for x in u.time_contexts]
                            assert got == ([] if shape.startswith("new") else ["2024年3月31日"]), (shape, size, overlap, pad)
                            seen[shape] = seen.get(shape, 0) + 1
    assert set(seen) == {"heading lines", "overlap copy", "new text, no heading line"}, seen


def test_a_section_met_again_a_copy_left_unplaced_and_the_part_before_the_first_heading():
    """The second independent review of v4: a later section with the same title under the same parent, met without a
    chunk overlap, is a section of its own and does not keep the first one's statement; a statement the chunk before
    could not place is still unplaced when its copy comes back in the overlap (its section may state two dates); the
    part before the first heading, once it has its own statement, is not withheld as a whole by one chunk that cannot
    be told; a block title written into merged text ("TITLE: x") is a heading line; and a dated section entered on the
    way to a chunk's own section dates it."""
    def ref(i, path, text, paths=None, block=None):
        return ChunkRef(f"p{i}", f"c{i}", "d", "v", i, block or f"b{i}", "text", list(path), text, 40,
                        section_paths=[list(p) for p in (paths or [])])

    def quotes(chunks):
        return [[r["quote"] for r in u.time_contexts] for u in build_units(chunks, kb_id="kb", unit_chunks=1)]

    s22, d23, d24 = "本节统计截至2022年6月30日。", "本节数据截至2023年12月31日。", "本节数据截至2024年3月31日。"
    chapter = ["第二章"]
    doc = [ref(0, chapter, "第二章\n" + s22, block="b"), ref(1, chapter + ["说明"], "说明\n" + d23 + "\n记录一。", block="b"),
           ref(2, chapter, "分地区\n记录二。\n说明\n记录三。", paths=[chapter + ["分地区"], chapter + ["说明"]], block="b"),
           ref(3, chapter + ["说明"], "记录四。", block="b")]
    assert quotes(doc) == [[s22], [d23], [s22], [s22]]
    doc = [ref(0, [], "记录一。\n记录二细细细。\n" + d23, paths=[["甲"], ["乙"]], block="b"),
           ref(1, [], "记录二细细细。\n" + d23 + "\n记录三。\n" + d24, paths=[["甲"], ["乙"]], block="b"),
           ref(2, ["乙"], "记录四。", block="b")]
    assert quotes(doc) == [[d23], [d23, d24], []]
    study = "本研究数据截至2021年6月30日。"
    doc = [ref(0, [], "摘要。" + study), ref(1, [], "目录\n引言\n方法\n引言\n" + s22 + "\n引言说明。", paths=[[], ["引言"]]),
           ref(2, ["引言"], "引言续。"), ref(3, ["方法"], "方法说明。"), ref(4, ["结果"], "结果说明。")]
    assert quotes(doc) == [[study], [s22], [], [study], [study]]
    A = ["A"]
    doc = [ref(0, A, "A说明。" + d23), ref(1, A, "A尾。\nTITLE: 2.1 收入\n" + d24 + "收入说明。", paths=[A, A + ["2.1 收入"]]),
           ref(2, A + ["2.1 收入"], "收入续。"), ref(3, A + ["2.2"], "其他。")]
    assert quotes(doc) == [[d23], [d24], [d24], [d23]]
    doc = [ref(0, ["甲"], "甲章说明。" + s22), ref(1, ["2023年", "小结"], "小结说明。"), ref(2, ["2023年", "附注"], "附注。")]
    assert quotes(doc) == [[s22], ["2023年"], ["2023年"]]
