"""Narrative facts are selected per unit, independently of the corpus time axis.
Boilerplate, listings and short or otherwise covered units stay out. A version is never the document date."""
from __future__ import annotations

import dataclasses
import json

import pytest

from kb_pipeline.graph import facts as facts_mod, prompts
from kb_pipeline.graph.facts import render_facts_prompt

from test_graph_unit_failures import build_env, facts_transport, unit

PROSE = "Okay Corp opened a second plant in Ohio and now employs 1,200 people there. " * 6


@pytest.mark.parametrize("axis", ["date", "none", "version"])
def test_a_prose_unit_gets_narrative_facts_whatever_the_axis(tmp_path, monkeypatch, axis):
    from _support import _schema_entry

    asked = []
    inner = facts_transport({})

    def transport(spec, messages, **kw):
        if "narrative text in a document" in str(messages[0]["content"]):
            asked.append(str(messages[0]["content"]))
        return inner(spec, messages, **kw)

    run, record = build_env(tmp_path, monkeypatch, [("prose", PROSE, 90)], transport, config={
        "graph_schema_versions": [_schema_entry("s1", ["organization"], profile={"axis": axis})],
        "graph_profile": {"axis": axis}})
    assert run.source.graph_profile["axis"] == axis
    assert run() is None
    status, manifest = record()
    assert status == "done" and manifest["facts"]["narrative_units"] == 1
    assert asked and all("in a dated document" not in a for a in asked)


def test_short_boilerplate_and_table_units_stay_out_of_the_narrative_path():
    prose = unit("p", text=PROSE, tokens=90)
    short = unit("s", text="Okay Corp.", tokens=3)
    table = unit("t", text="| plant | staff |\n| Ohio | 1,200 |\n| Utah | 300 |", tokens=90)
    table.block_types = ["table"]
    assert facts_mod.wants_narrative_facts(prose)
    assert not facts_mod.wants_narrative_facts(short)
    assert not facts_mod.wants_narrative_facts(prose, "boilerplate") and not facts_mod.wants_narrative_facts(prose, "listing")
    assert not facts_mod.wants_narrative_facts(table)                    # the table path covers it


@pytest.mark.parametrize("version", ["2024.10", "2025", "Rev *L", "v2.1"])
def test_a_version_is_never_the_document_date(version):
    """A version library writes the document's version as its axis value; 2024.10 and 2025 have the shape of a date and
    used to become the document date when the date detector found none."""
    u = unit("v", text=PROSE, tokens=90)
    u.axis, u.doc_date = version, ""
    narrative = render_facts_prompt(u, document="manual.pdf", subjects=[], narrative=True)
    table = render_facts_prompt(u, document="manual.pdf", subjects=[])
    assert "Document date, if known: (unknown)" in narrative and "Document date, if known: (unknown)" in table
    assert f"Document version, if known: {version}" in table


def test_a_date_library_keeps_its_document_date():
    u = unit("d", text=PROSE, tokens=90)
    u.axis = u.doc_date = "2026-03-14"
    assert "Document date, if known: 2026-03-14" in render_facts_prompt(u, document="report.pdf", subjects=[], narrative=True)
    table = render_facts_prompt(u, document="report.pdf", subjects=[])
    assert "Document date, if known: 2026-03-14" in table and "Document version, if known: (unknown)" in table
    # a version library's document that has a date and no version: the date is the axis value, and no version
    u.axis = u.doc_date = "2025-01-02"
    assert "Document version, if known: (unknown)" in render_facts_prompt(u, document="sheet.pdf", subjects=[])


def test_the_narrative_prompt_is_for_documents_with_or_without_a_date():
    text = prompts.NARRATIVE_FACTS_PROMPT
    assert "with or without a date of its own" in text and "in a dated document" not in text
    assert "A fact needs no date" in text and "are not dates: never put them in observed_at, valid_from or valid_until" in text


# ── a number written as a version never dates the document (Codex's review, 2026-11-27) ──
# The test above sets the unit's axis and date by hand; these go through the build's own entry: the file name and the
# first page -> axis_for_units -> the narrative prompt -> link_facts, whose observation time comes from the document date.

@pytest.mark.parametrize("name,head,date,axis", [
    ("User Guide Version 2025", "Version 2025\n", "", "v2025"),                       # gave the date 2025, no version
    ("产品手册_版本2024.10", "产品手册\n", "", "v2024.10"),                              # gave the date 2024-10 and v202
    ("产品-v2.1", "产品说明\n发布日期：2024-10-18\n", "2024-10-18", "v2.1"),          # a release date apart: kept
    ("2025年年报", "2025年年度报告\n", "2025", "2025"),                                  # a year in a report's title: kept
    ("2024_产品手册", "版本2024.10\n", "2024", "v2024.10"),                              # the version no longer completes it
    # Codex's second review: a lone V takes no number from the next line, and full labels take a field separator
    ("Report", "Section V\n2025-10-01\n", "2025-10-01", "2025-10-01"),                    # gave v2025 and lost the date
    ("2024年报", "Version: 2024.10\n", "2024", "v2024.10"),                                # gave the date 2024-10
    ("手册_版本号2024.10", "手册\n", "", "v2024.10"),                                         # gave the date 2024-10
    ("Guide", "Version\n2025.10\n", "", "v2025.10"),                                       # a full label's own field, next line
    ("Guide B", "Version\n2025-10-01\n", "2025-10-01", "2025-10-01"),                      # a date after the label stays a date
])
def test_a_labelled_version_is_not_the_document_date_from_file_name_to_fact(tmp_path, monkeypatch, name, head, date, axis):
    from _support import _schema_entry

    asked = []
    inner = facts_transport({})

    def transport(spec, messages, **kw):
        if "narrative text in a document" in str(messages[0]["content"]):
            asked.append(str(messages[0]["content"]))
        return inner(spec, messages, **kw)

    run, record = build_env(tmp_path, monkeypatch, [(name, head + PROSE, 90)], transport, config={
        "graph_schema_versions": [_schema_entry("s1", ["organization"], profile={"axis": "version"})],
        "graph_profile": {"axis": "version"}})
    assert run() is None and record()[0] == "done"
    assert len(asked) == 1 and f"Document date, if known: {date or '(unknown)'}\n" in asked[0]
    graph = json.loads(next((tmp_path / "graph").rglob("graph.json")).read_text(encoding="utf-8"))
    assert graph["specs"]                                    # the synthetic reply's fact has no time of its own
    assert all((f.get("observed", ""), f.get("axis", "")) == (date, axis) for f in graph["specs"])


@pytest.mark.parametrize("text,name,expected", [
    ("Version 2025", False, ["v2025"]), ("版本2024.10", False, ["v2024.10"]), ("版本：2024.10.3", False, ["v2024.10.3"]),
    ("Rev 2024.10", False, ["rev 2024.10"]), ("版本 12345", False, []),             # five digits are no version part
    ("Supply 3.3 V 2025 units", False, []),                                           # still a voltage after a number
    ("Section V\n2025-10-01", False, []), ("Model X V\n2", False, []), ("v.\n2", False, []),   # a lone v: its own line only
    ("Version: 2024.10", False, ["v2024.10"]), ("Version：2.1", False, ["v2.1"]), ("Version = 3.2", False, ["v3.2"]),
    ("版本号2024.10", False, ["v2024.10"]), ("版本号：3", False, ["v3"]), ("Version\n2025.10", False, ["v2025.10"]),
    ("Version 2025-10-01", False, []), ("Version\n2025-10-01", False, []), ("版本：2025-10-01", False, []),
    ("Rev 2025-10-01", False, []),                    # a year that goes on as a date is the date (was cut to rev 2025)
    ("手册_版本号2024.10.pdf", True, ["v2024.10"]),
    ("User Guide Version 2025.pdf", True, ["v2025"]), ("产品手册_版本2024.10.pdf", True, ["v2024.10"]),
    ("Manual_v2024.10.pdf", True, ["v2024.10"]), ("LM317V2025.pdf", True, []),
    # C3: a voltage cut off by a line break, told by the number after the v having a unit of its own
    ("Supply 3.3\nV 100 MHz", False, []), ("Supply 3.3\n  V 100 MHz", False, []), ("Firmware 1.0\nV 2 mA", False, []),
    ("Document 1234\nV 2.1", False, ["v2.1"]), ("Model X 2000\nV 2.1 a new release", False, ["v2.1"]),
    # C3: a code of capitals after Rev. is no revision where a cell boundary and column heads in capitals follow it on
    # its line (a revision table's head); any other note keeps it a code. Without a cell boundary the head cannot be told
    # from a note in capitals (REV. ABCD CONFIDENTIAL), so it stays a code
    ("Rev. DATE ｜ DESCRIPTION", False, []), ("Rev. DATE | DESCRIPTION", False, []), ("Rev. DATE\tDESCRIPTION", False, []),
    ("Rev. DATE DESCRIPTION", False, ["rev DATE"]), ("REV. ABCD CONFIDENTIAL", False, ["rev ABCD"]),
    ("Rev. ABC", False, ["rev ABC"]), ("Datasheet\nRev. ABC\n2024-01-02", False, ["rev ABC"]),
    ("Document 001-12345 Rev. ABC", False, ["rev ABC"]), ("Rev. ABC | Page 1 of 10", False, ["rev ABC"]),
    ("Rev. ABC Preliminary", False, ["rev ABC"]), ("| Rev. ABC | Initial release | J. Smith |", False, ["rev ABC"]),
    ("Rev. ABC 草案", False, ["rev ABC"]), ("Datasheet Rev. ABC.pdf", True, ["rev ABC"]),
    # ...and a unit after the v's number is a physical one spelt as the table spells it, not a word that is an alias
    ("Model 2000\nV 1.0 US English", False, ["v1.0"]), ("Item 12\nV 1.3 MS Office", False, ["v1.3"]),
    ("Item 12\nV 2.0 min", False, ["v2.0"]), ("Updated 2024\nV 2.1 Hz", False, ["v2.1"]),        # (a year is no voltage)
    ("Edition 3\nV 4.0 bit", False, ["v4.0"]),
])
def test_a_labelled_version_is_read_whole(text, name, expected):
    from kb_pipeline.graph.temporal import find_versions
    assert find_versions(text, name=name) == expected


@pytest.mark.parametrize("name,expected", [
    ("User Guide Version 2025.pdf", None), ("产品手册_版本2024.10.pdf", None), ("Manual_v2024.10.pdf", None),
    ("手册_版本号2024.10.pdf", None),
    ("2025年年报.pdf", "2025"), ("report_2024_v2.pdf", "2024"), ("v2.1-2024-03-05 纪要.docx", "2024-03-05"),
])
def test_a_file_name_date_is_never_inside_its_version(name, expected):
    from kb_pipeline.graph.temporal import name_date
    assert name_date(name) == expected


# ── which version names the document (Codex's third review, 2026-11-27) ──
# Synthetic Markdown through the native parse, the production chunker, the fields the graph reads back from a chunk's
# payload (ChunkRef) and build_units, as prepare_graph_input has them; then the axis, and link_facts on a fact that has
# no time of its own (one fixed fact, so no extraction noise).

def _refs(name, blocks, doc_id):
    from kb_pipeline.chunking.chunker import blocks_to_chunks
    from kb_pipeline.graph.units import ChunkRef

    chunks = blocks_to_chunks(kb_id="kb", file_key=1, content_version="c1", parser_profile="p", blocks=blocks,
                              max_tokens=800, overlap_tokens=0)
    return [ChunkRef(point_id=f"{doc_id}-{c.chunk_index}", chunk_uid=f"{doc_id}-{c.chunk_uid}", doc_id=doc_id, content_version="c1",
                     chunk_index=c.chunk_index, block_id=c.block.block_id, block_type=c.block.block_type,
                     section_path=list(c.block.metadata.get("section_path") or []), text=c.text, n_tokens=c.token_count,
                     rel_path=name, filename=name, embedded=bool(c.block.metadata.get("embedded_source"))) for c in chunks]


def _markdown_inputs(name, md, *, doc_id="kb:1", unit_chunks=3):
    from kb_pipeline.graph.units import build_units
    from kb_pipeline.parsers.common import markdown_to_blocks

    refs = _refs(name, markdown_to_blocks(md, parser="native", parser_profile="md", doc_type="md"), doc_id)
    return refs, build_units(refs, kb_id="kb", unit_chunks=unit_chunks)


def _file_inputs(path, *, doc_id="kb:1", unit_chunks=3):
    """A file through the native parse route (parse_native), the production chunker and build_units."""
    from kb_pipeline.graph.units import build_units
    from kb_pipeline.parsers.router import parse_native

    refs = _refs(path.name, parse_native(path), doc_id)
    return refs, build_units(refs, kb_id="kb", unit_chunks=unit_chunks)


DEPLOY = ("# 部署手册\n\n使用下面的 Compose 配置启动服务：\n\n```yaml\nversion: 3.8\nservices:\n  app:\n    image: demo\n```\n\n"
          + PROSE + "\n")
MANUALS = [
    ("install.md", "# 安装手册\n\n本软件需要 Python version: 3.12 或更高版本。\n\n" + PROSE + "\n", ""),   # Python's version
    ("deploy.md", DEPLOY, ""),                                                                   # the example's format version
    ("SKILL.md", "---\nname: demo\ndescription: a demo skill\nversion: 1.4.0\n---\n\n# Demo\n\n" + PROSE + "\n", "v1.4.0"),
]


@pytest.mark.parametrize("name,md,expected", MANUALS)
def test_only_the_document_s_own_version_names_it(name, md, expected):
    from kb_pipeline.graph.facts import link_facts, when_text
    from kb_pipeline.graph.temporal import axis_for_units

    refs, units = _markdown_inputs(name, md)
    axes = axis_for_units(units, kind="version", chunks=refs)
    for u in units:                                                          # as prepare_graph_input sets them
        u.axis, u.doc_date = axes[u.doc_id]["value"], axes[u.doc_id]["date"]
    assert (axes["kb:1"]["version"], axes["kb:1"]["value"]) == (expected, expected)
    fact = {"unit_id": units[0].unit_id, "subject": "the system", "property": "clients", "value": "5"}
    link_facts([fact], [], units_by_id={u.unit_id: u for u in units})
    assert (fact.get("axis", ""), when_text(fact)) == (expected, expected)


def test_the_code_example_is_found_by_its_chunk_not_by_its_text():
    """Once chunked, the Compose example is a code chunk of its own, ahead of the manual's title, and its fences are
    gone: read as the unit's text it starts with "version: 3.8"; the build passes its chunks, which say it is code."""
    from kb_pipeline.graph.temporal import axis_for_units

    refs, units = _markdown_inputs("deploy.md", DEPLOY)
    assert [c.block_type for c in refs][:1] == ["code"] and units[0].text.startswith("version: 3.8")
    assert axis_for_units(units, kind="version")["kb:1"]["version"] == "v3.8"           # the text alone cannot tell
    assert axis_for_units(units, kind="version", chunks=refs)["kb:1"]["version"] == ""
    # whether code is the document is the parse's verdict on the whole file, not on the first unit: a file whose every
    # chunk the parse read as code is code as a whole, and a version written there names it
    all_code = [dataclasses.replace(c, block_type="code", embedded=False) for c in refs]
    assert axis_for_units(units, kind="version", chunks=all_code)["kb:1"]["version"] == "v3.8"
    # code the chunker lifted out of the text is the document's example, however much of the file it is
    lifted = [dataclasses.replace(c, block_type="code", embedded=True) for c in refs]
    assert axis_for_units(units, kind="version", chunks=lifted)["kb:1"]["version"] == ""


LONG_OPENING = ("```yaml\nversion: 3.8\nservices:\n"
                + "".join(f"  svc{i}:\n    image: demo{i}\n    ports:\n      - \"80{i:02d}:80\"\n" for i in range(60))
                + "```\n\n# 部署手册\n\n" + PROSE + "\n\n## 运维\n\n" + PROSE + "\n")


@pytest.mark.parametrize("md,unit_chunks", [(DEPLOY, 3), (DEPLOY, 1), (LONG_OPENING, 3), (LONG_OPENING, 1)])
def test_a_manual_whose_first_unit_is_code_takes_no_version_from_it(md, unit_chunks):
    """Codex's fourth review: one chunk per unit (a console setting), or an example long enough to fill the first unit,
    made that unit all code, and the manual was taken for a script: v3.8 went to every unit, and to a fact of the text."""
    from kb_pipeline.graph.facts import link_facts, when_text
    from kb_pipeline.graph.temporal import axis_for_units

    refs, units = _markdown_inputs("deploy.md", md, unit_chunks=unit_chunks)
    assert set(units[0].block_types) == {"code"} or unit_chunks == 3 and md is DEPLOY
    axes = axis_for_units(units, kind="version", chunks=refs)
    for u in units:
        u.axis, u.doc_date = axes[u.doc_id]["value"], axes[u.doc_id]["date"]
    assert (axes["kb:1"]["version"], axes["kb:1"]["date"]) == ("", "")
    prose = next(u for u in units if "code" not in u.block_types or len(u.block_types) > 1)
    fact = {"unit_id": prose.unit_id, "subject": "the system", "property": "concurrent clients", "value": "5"}
    link_facts([fact], [], units_by_id={u.unit_id: u for u in units})
    assert (fact.get("axis", ""), when_text(fact)) == ("", "")


@pytest.mark.parametrize("name,content,expected", [
    ("tool.py", "# version: 1.2\n\ndef run():\n    return 1\n", "v1.2"),                  # a script's own version
    ("docker-compose.yml", "version: 3.8\nservices:\n  app:\n    image: demo\n", "v3.8"),  # the file's own field
    ("manual_v2.1.md", "```yaml\nversion: 3.8\n```\n\n# Manual\n\n" + PROSE + "\n", "v2.1"),  # a manual's name
])
@pytest.mark.parametrize("unit_chunks", [1, 3])
def test_a_script_s_name_and_own_fields_still_give_its_version(tmp_path, name, content, expected, unit_chunks):
    from kb_pipeline.graph.temporal import axis_for_units

    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    refs, units = _file_inputs(path, unit_chunks=unit_chunks)
    assert axis_for_units(units, kind="version", chunks=refs)["kb:1"]["version"] == expected


SCRIPT = "#!/usr/bin/env bash\n# Updated: 2024-07-19\n# Version 1.2\nset -e\necho publishing\n"


@pytest.mark.parametrize("name,md,version,date", [
    # Codex's sixth review: a title and one example, nothing else; the chunker lifts the fence out of the text and folds
    # the short title into it, so the file ends up as code chunks alone and passed for a script
    ("compose-example.md", "# Compose configuration example\n\n```yaml\nversion: 3.8\nservices:\n  worker: {image: example}\n```\n",
     "", ""),
    ("publish-example.md", "# 发布脚本示例\n\n```bash\n" + SCRIPT + "```\n", "", ""),
    ("examples_v2.1.md", "# Compose configuration example\n\n```yaml\nversion: 3.8\n```\n", "v2.1", ""),   # its name still names it
])
@pytest.mark.parametrize("unit_chunks", [1, 3])
def test_a_manual_of_examples_only_is_not_a_script(tmp_path, name, md, version, date, unit_chunks):
    from kb_pipeline.graph.facts import link_facts
    from kb_pipeline.graph.temporal import axis_for_units

    path = tmp_path / name
    path.write_text(md, encoding="utf-8")
    refs, units = _file_inputs(path, unit_chunks=unit_chunks)
    assert refs and all(c.block_type == "code" for c in refs) and all(c.embedded for c in refs)
    axes = axis_for_units(units, kind="version", chunks=refs)
    for u in units:
        u.axis, u.doc_date = axes[u.doc_id]["value"], axes[u.doc_id]["date"]
    assert (axes["kb:1"]["version"], axes["kb:1"]["date"]) == (version, date)
    fact = {"unit_id": units[0].unit_id, "subject": "worker", "property": "replicas", "value": "2"}
    link_facts([fact], [], units_by_id={u.unit_id: u for u in units})
    assert (fact.get("axis", ""), fact.get("observed", "")) == (version, date)


@pytest.mark.parametrize("name,inside_a_manual,version,date", [
    ("publish", False, "v1.2", "2024-07-19"),          # no suffix: the parse tells it by its first line, the name cannot
    ("publish.sh", False, "v1.2", "2024-07-19"),
    ("publish.md", True, "", ""),                      # the same script as a fenced example in a manual
])
@pytest.mark.parametrize("unit_chunks", [1, 3])
def test_a_script_without_a_suffix_keeps_its_own_version_and_date(tmp_path, name, inside_a_manual, version, date, unit_chunks):
    """Codex's fifth review: told by its name, a script without a suffix passed for a manual, and its own version, its
    update date and the observation time of its facts were dropped with its code (publish.sh kept all three)."""
    from kb_pipeline.graph.facts import link_facts
    from kb_pipeline.graph.temporal import axis_for_units

    path = tmp_path / name
    path.write_text("# 发布说明\n\n下面是发布脚本：\n\n```bash\n" + SCRIPT + "```\n\n" + PROSE + "\n" if inside_a_manual else SCRIPT,
                    encoding="utf-8")
    refs, units = _file_inputs(path, unit_chunks=unit_chunks)
    assert all(c.block_type == "code" for c in refs) != inside_a_manual
    axes = axis_for_units(units, kind="version", chunks=refs)
    for u in units:
        u.axis, u.doc_date = axes[u.doc_id]["value"], axes[u.doc_id]["date"]
    assert (axes["kb:1"]["version"], axes["kb:1"]["date"]) == (version, date)
    fact = {"unit_id": units[-1].unit_id, "subject": "publish", "property": "targets", "value": "2"}
    link_facts([fact], [], units_by_id={u.unit_id: u for u in units})
    assert (fact.get("axis", ""), fact.get("observed", "")) == (version, date)


@pytest.mark.parametrize("text,expected", [
    ("本软件需要 Python version: 3.12 或更高版本。", []), ("请确认固件版本号：2.1 以上", []), ("Document version: 2.1", []),
    ("version: 1.4.0", ["v1.4.0"]), ("- version: 1.0", ["v1.0"]), ("Version: 2024.10\n年度报告", ["v2024.10"]),
    ("metadata: version: 1.4.0 skill-author: A. Author", ["v1.4.0"]), ("产品型号：X-100 版本号：V2.1", ["v2.1"]),
    ("Requires Python v3.12", ["v3.12"]), ("Python 版本：3.12", ["v3.12"]),     # forms read before: as they were read
])
def test_a_version_field_names_the_document_only_where_it_is_a_field(text, expected):
    from kb_pipeline.graph.temporal import document_versions, find_versions
    assert document_versions(text) == expected
    assert find_versions(text)                     # a mention is still a version where versions are looked for


@pytest.mark.parametrize("unit_chunks", [3, 1])
def test_the_build_reads_the_first_page_without_its_code_chunks(tmp_path, monkeypatch, unit_chunks):
    """Through build_graph: prepare_graph_input hands its chunks to axis_for_units, and the units it writes carry no
    version from the Compose example, with the default three chunks per unit and with one."""
    from kb_pipeline import db as kb_db
    from kb_pipeline.graph import units as gu

    run, record = build_env(tmp_path, monkeypatch, [], facts_transport({}),
                            config={"graph_profile": {"axis": "version"}, "graph_unit_chunks": unit_chunks})
    assert run.source.graph_unit_chunks == unit_chunks
    refs, _ = _markdown_inputs("deploy.md", DEPLOY, doc_id=f"{run.source.kb_id}:deploy")
    ledger = [{"point_id": c.point_id, "chunk_uid": c.chunk_uid, "doc_id": c.doc_id, "rel_path": c.rel_path,
               "content_version": c.content_version, "text_sha": kb_db.chunk_text_sha(c.text)} for c in refs]
    monkeypatch.setattr(kb_db, "active_chunk_refs", lambda *a, **kw: list(ledger))
    monkeypatch.setattr(gu, "fetch_chunk_payloads", lambda *a, **kw: list(refs))
    assert run() is None and record()[0] == "done"
    written = [json.loads(line) for line in next((tmp_path / "graph").rglob("units.jsonl")).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert written and all(u.get("axis", "") == "" for u in written)
