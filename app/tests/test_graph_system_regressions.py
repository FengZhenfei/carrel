"""Generic graph fidelity and gradual schema evolution scenarios."""
from copy import deepcopy
from types import SimpleNamespace
import json

import pytest

from kb_pipeline.graph.units import Unit


def unit(text, uid="u", path="sample.csv", **kw):
    return Unit(unit_id=uid, doc_id=path, rel_path=path, text=text, section_path=[],
                block_ids=[], chunk_uids=[uid], point_ids=[uid], n_tokens=100, **kw)


def test_version_words_and_total_natural_order():
    from kb_pipeline.graph.temporal import find_versions, axis_sort_key
    assert not find_versions("reverse revenue review revisionism versioned")
    assert find_versions("Rev. *L / revision 03 / v2.10 / Version 3") == ["rev *L", "rev 03", "v2.10", "v3"]
    values = ["rev *L", "rev 03", "rev A", "v2.10", "v2.2", "2026-01-01", ""]
    assert sorted(values, key=axis_sort_key)[-1] == ""
    assert axis_sort_key("v2.2") < axis_sort_key("v2.10")


@pytest.mark.parametrize("path,text,expected", [
    ("schema.xml", '<x xmlns="https://example.org/2015/9/8/a"/>', ""),
    ("observations.csv", "date,value\n2025-01-01,12\n2025-02-01,13", ""),
    ("notes.md", "Based on the specification (December 2024).\nLast Updated: 2026-01-07", "2026-01-07"),
    ("notes.md", "Example:\n```python\ndate = '2025-02-01'\n```", ""),
    ("2025-record.pdf", "报告日期：2025年3月2日", "2025-03-02"),
    ("notes.md", "Published: May 12, 2025", "2025-05-12"),
    ("notes.md", "Published: May 12, 2025\nLast Updated: 2026-01-07", "2026-01-07"),
    ("sample.py", "date = '2025-02-01'\nprint(date)", ""),
    ("settings.yaml", "date: 2025-02-01", ""),
    ("sample.py", "# Updated: 2025-03-01\ndate = '2025-02-01'", "2025-03-01"),
    ("article.pdf", "TITLE: Process planning\n原创 编辑甲 示例刊物 2025年4月3日 10:20\nArticle text", "2025-04-03"),
    ("article.md", "Process planning\nBy Example Editor, April 3, 2025\nArticle text", "2025-04-03"),
    # F10: a date of birth is a person's, not the document's
    ("profile.pdf", "姓名：甲\n出生日期：1980-05-01\n科室：内科", ""),
    ("profile.pdf", "Name: A\nDate of Birth: 1980-05-01\nUnit: B", ""),
    ("profile.pdf", "Name: A\nBirth Date: May 1, 1980", ""),
    ("profile.pdf", "Name: A | birth_date: 1980-05-01", ""),          # (never matched; kept as a guard)
    # a form on one line: the label after the date of birth is still read
    ("profile.pdf", "| 姓名 | 甲 | 出生日期 | 1980-05-01 | 报告日期 | 2024-03-02 |", "2024-03-02"),
    ("profile.pdf", "Name: A | Date of Birth: 1980-05-01 | Report Date: 2024-03-02", "2024-03-02"),
    ("profile.pdf", "姓名：甲 性别：男 出生日期：1980-05-01  检查日期：2024-03-02 科室：内科", "2024-03-02"),
    # label and value on lines of their own: the value is not taken by a later fallback either
    ("profile.pdf", "姓名\n甲\n出生日期\n1980-05-01\n科室\n内科", ""),
    ("profile.pdf", "Name\nA\nDate of Birth\n1980-05-01\nUnit\nB", ""),
    ("2024-profile.pdf", "姓名：甲\n出生日期：2024-02-29", "2024"),          # the file name's year is not completed with it
    ("2024-profile.pdf", "出生日期\n2024-02-29\n发布日期：2024-06-01", "2024-06-01"),
    # a labelled date equal to the birth date is still the document's (a record made on the day of birth)
    ("record.pdf", "出生日期：2024-03-02\n报告日期：2024-03-02", "2024-03-02"),
    ("2024-newborn.pdf", "出生日期：2024-03-02\n入院日期：2024-03-02", "2024-03-02"),
    ("record.pdf", "Date of Birth: 2024-03-02\nIssued: 2024-03-02", "2024-03-02"),
    ("2024体检.pdf", "出生日期：2024-01-05\n体检日期：2024-01-05", "2024-01-05"),
    # a birth label whose value is no date does not claim the date of the next field
    ("2024-record.pdf", "| 姓名:甲 出生日期:不详 年龄:35岁 登记日期:2024/01/15 10:30 |", "2024-01-15"),
    ("2024-record.pdf", "出生日期\n登记日期：2024-01-15", "2024-01-15"),
    ("profile.pdf", "出生日期：1980-05-01\n报告日期：2024-03-02", "2024-03-02"),
    ("profile.pdf", "Date of Birth: 1980-05-01\nPublished: May 12, 2025", "2025-05-12"),
    # a label with no value of its own does not take the next field's (F10 window): its value ends at the next cell
    # or the next label
    ("profile.pdf", "报告日期 未填写 | 出生日期 1980-05-01", ""),
    ("profile.pdf", "| 报告日期 | | 出生日期 | 1980-05-01 |", ""),
    ("profile.pdf", "Report date: n/a  Date of birth: 1980-05-01", ""),
    ("profile.pdf", "报告日期 未填写 姓名 甲 出生日期 1980-05-01", ""),
    ("2024-profile.pdf", "报告日期 未填写 | 出生日期 2024-02-29", "2024"),
    # ...and a label's own value is read wherever it stands, a label inside another's window included
    ("notes.md", "日期 | 报告日期 2024-03-02", "2024-03-02"),
    ("notes.md", "Published date: 2024-03-02", "2024-03-02"),
    ("notes.md", "Last updated on March 3, 2024", "2024-03-03"),
    ("notes.md", "日期：2024 年  3 月 2 日", "2024-03-02"),          # spaces inside a date taken from a PDF
    ("notes.md", "Date of issue: 2024-03-02", "2024-03-02"),
    ("notes.md", "| 报告日期 | 2024-03-02 |", "2024-03-02"),
    # a label's cell may hold more words than the label, or its neighbour be empty (a merged cell): the value is read
    # past them (an independent review of the first version, which stopped at the next cell)
    ("report.pdf", "| Date of Issue | 2024-03-01 |", "2024-03-01"),
    ("report.pdf", "| 报告日期(Report Date) | 2024-03-01 |", "2024-03-01"),
    ("report.pdf", "| Date (YYYY-MM-DD) | 2024-03-01 |", "2024-03-01"),
    ("report.pdf", "| [COLS: 项目 / 内容] 检查日期 |  | 2024年3月1日 |", "2024-03-01"),
    ("report.pdf", "| Date of Receipt | 2024-02-20 |\n| Date of Issue | 2024-03-01 |", "2024-02-20"),
    ("report.pdf", "Report Date:\tMarch 1,\t2024", "2024-03-01"),
    # heads over one row of values (a form): each label reads the cell under it, a date of birth never dates the report
    ("report.pdf", "报告日期    出生日期\n2024-03-01    1980-05-01", "2024-03-01"),
    ("report.pdf", "出生日期    报告日期\n1980-05-01    2024-03-01", "2024-03-01"),
    ("checkup.pdf", "姓名    性别    年龄    出生日期    体检日期\n张三    男    35    1980-05-01    2024 年  3 月 1 日", "2024-03-01"),
    ("report.pdf", "Date of birth    Date of birth\n2023-12-31    2024年3月1日", ""),
    ("report.pdf", "Date of birth    发布日期\n1980-05-01    2024-03-01", "2024-03-01"),   # a cell gap is no Birth Date
    ("report.pdf", "Exam date / Date of birth\n2024-03-01 / 1980-05-01", "2024-03-01"),   # cells that do not line up
    # under the heads of a table of many rows (a revision history) the first row is not the document's
    ("report.pdf", "| Date | Rev | Description |\n| 2023-01-01 | A | Initial |\n| 2024-03-01 | B | Update |", ""),
    # a second review of the column rule and the label gate:
    # a date read under a column head ranks after the dates written after their labels (a one-row product, sample or
    # instrument table is no report date)...
    ("report.pdf", "| Product Name | Lot No. | Mfg. Date | Exp. Date |\n|---|---|---|---|\n| Widget A | L-2301 | 2023-01-10 | "
                   "2026-01-09 |\n\nTest results are given below.\n\nReport Date: 2024-03-01", "2024-03-01"),
    ("2024 test report.pdf", "| Product Name | Lot No. | Mfg. Date | Exp. Date |\n|---|---|---|---|\n| Widget A | L-2301 | "
                             "2023-01-10 | 2026-01-09 |\n\nReport Date: 2024-03-01", "2024-03-01"),
    ("report.pdf", "| 样品名称 | 商标 | 生产日期/批号 | 保质期 |\n| --- | --- | --- | --- |\n| 牛奶 | 某牌 | 2024-02-01/B12 | 6个月 |\n\n"
                   "检验日期：2024-02-10\n签发日期：2024-02-20", "2024-02-10"),
    ("cert.pdf", "| Instrument | Serial | Last Calibration Date | Next Due Date |\n|---|---|---|---|\n| Balance | S-88 | "
                 "2023-03-01 | 2024-03-01 |\n\nDate of Calibration: 2024-02-28", "2024-02-28"),
    # ...an update label's priority is its own, not that of a label in its window...
    ("control.pdf", "| Issue Date | 2023-01-05 | Effective Date | 2023-02-01 | Approval Date | 2023-01-20 | Revised | "
                    "2024-06-01 |", "2024-06-01"),
    # ...lines of fields with their values are no heads over values...
    ("report.pdf", "报告编号：R-001    报告日期：见封面\n姓名：张三    出生日期：1980-05-01", ""),
    ("report.pdf", "Report No.: R-001    Report Date: N/A\nName: Zhang San    Date of Birth: 1980-05-01", ""),
    ("report.pdf", "Revision: B    Date:\n1 March 2024    Approved: J. Smith", "2024-03-01"),
    ("report.pdf", "姓名：张三\n出生  日期：1980-05-01", ""),
    ("report.pdf", "Name: Zhang San\nBirth  Date: 1980-05-01", ""),
    ("report.pdf", "Name: Zhang San\nBirth\tDate: 1980-05-01", ""),
    ("2024体检报告.pdf", "姓名：张三\n出生  日期：1980-05-01\n2024-03-01 体检", "2024-03-01"),
    ("report.pdf", "Place of birth  Date: 2024-03-01", "2024-03-01"),
    # ...a label is held by the one before it on its line only within that one's window...
    ("std.pdf", "Issued by: National Standards Committee of the People's Republic    Date:\nMarch 1, 2024", "2024-03-01"),
    ("std.pdf", "Published by the Ministry of Industry and Information Technology, Beijing    Date:\n1 March 2024",
     "2024-03-01"),
    # ...and the date nearest to a head is measured in display columns; a tie gives none, and another field's date
    # (Exam: ...) is not the one a head stands over
    ("report.pdf", "报告日期 出生日期\n2024-03-01    1980-05-01", "2024-03-01"),
    ("report.pdf", "Name: John    Date of Birth\n1980-05-01    Exam: 2024-03-01", ""),
    # a row of heads names a column only where it is clear: the heads with label words of their own, else one bare
    # date word whose cell holds a date; a cell under a head is a value, not a sentence; a second row with a date of
    # its own makes a table of many rows whatever its cell count
    ("report.pdf", "| Product | Mfg. Date | Exp. Date |\n|---|---|---|\n| A | 2023-01-10 | 2026-01-09 |", ""),
    ("report.pdf", "DOB 出生日期\u3000\u3000修订日期\u3000\u3000Updated\n1961-10-12\u3000\u30002024-12-23\u3000\u30002021-09-21",
     ""),                                 # held by 修订日期, whose own value is not on its line; no date of birth
    ("report.pdf", "Report Date    Version\nThe values in this report were measured on 2024-02-20    in the main lab.", ""),
    ("ds.pdf", "Rev    Date          Description\nA      2019-05-01    Initial release\nB      2021-02-10    Added  thermal  "
               "data", ""),
    ("report.pdf", "报告日期    出生日期\f2024-03-01    1980-05-01", "2024-03-01"),     # a form feed is a line break
    # an update label wins wherever it stands on its line (it used to lose to a label whose window swallowed it)
    ("control.pdf", "Date: 2024-03-01, last updated 2024-05-02", "2024-05-02"),
    ("control.pdf", "发布日期：2023-06-15  实施日期：2023-10-01  修订日期：2024-01-10", "2024-01-10"),
    # a third review: an update label is told by the words of its run, written as a label, not in a sentence...
    ("report.pdf", "发布日期 Issue Date：2023-01-05\n修订日期 Revision Date：2024-06-01", "2024-06-01"),
    ("report.pdf", "| 发布日期（Issue Date） | 2023-01-05 |\n| 修订日期（Revision Date） | 2024-06-01 |", "2024-06-01"),
    ("report.pdf", "Issue Date: 2023-01-05\nLast Revised Date: 2024-06-01", "2024-06-01"),
    ("report.pdf", "Date of Issue 2021-08-12\nUpdate Date 2021-11-20", "2021-11-20"),
    ("report.pdf", "Published：2023-01-05\nLast updated on：2024-06-01", "2024-06-01"),
    ("bulletin.pdf", "Date: 2024-03-01. This update replaces the bulletin of 2023-11-15.", "2024-03-01"),
    ("std.pdf", "Effective Date: 2024-03-01 (supersedes the edition revised 2019-05-01)", "2024-03-01"),
    ("notice.pdf", "Published: 2024-03-01 - prices updated 2023-12-01 apply until June.", "2024-03-01"),
    # ...a head the old reading reached (one ending its line) ranks by position; one it did not reach is used only
    # when it names the document's own date...
    ("report.pdf", "Report No.    Date\nR-001    2024-03-01\nSample: Soil\nSampling date: 2024-02-20", "2024-03-01"),
    ("report.pdf", "报告编号    报告日期\nR-001    2024-03-01\n\n生产日期：2023-11-02", "2024-03-01"),
    ("report.pdf", "姓名    性别    年龄    体检日期\n张三    男    45    2024-03-01\n\n上次体检日期：2023-03-01", "2024-03-01"),
    ("lab.pdf", "| 项目 | 上次检查日期 | 上次结果 |\n| --- | --- | --- |\n| 血糖 | 2023-03-01 | 5.6 |\n\n报告日期：2024-03-05",
     "2024-03-05"),
    ("coa.pdf", "| Product | Lot No. | Mfg. Date | Qty |\n| --- | --- | --- | --- |\n| Vitamin C | B2301 | 2023-01-10 | 25 kg |",
     ""),
    ("hr.pdf", "| 姓名 | 入职日期 | 部门 |\n| --- | --- | --- |\n| 张三 | 2019-07-01 | 研发部 |", ""),
    ("report.pdf", "| Product | Lot No. | Date received |\n| --- | --- | --- |\n| Widget A | L-2301 | June 18, 2019 |\n姓名    Date\n"
                   "张三    2018-10-25", "2018-10-25"),
    # ...a table ends at a blank line or at a line of another kind...
    ("report.pdf", "| 报告编号 | 报告日期 | 页码 |\n| --- | --- | --- |\n| R-001 | 2024-03-01 | 1 |\n\n| 样品名称 | 生产日期 | 数量 |\n"
                   "| --- | --- | --- |\n| 钢板 | 2023-11-02 | 3 |", ""),
    # ...a value cell may open with a weekday or "on"; the gate replays the old search; a birth label may span lines
    ("report.pdf", "No.    Report Date\nR-001    Monday, March 4, 2024", "2024-03-04"),
    ("report.pdf", "编号    报告日期\nR-001    周一 2024-03-04", "2024-03-04"),
    ("std.pdf", "Issued by: QA    Date: see cover    Revised by: Engineering    Date:\nJune 1, 2024", "2024-06-01"),
    ("report.pdf", "出生\n\n日期：1980-05-01", ""),
    # a fourth review: a head reads its column only where the old reading read the line under it, and only among the
    # dates that reading saw, so a one-row table of an item never dates the document over its own label...
    ("report.pdf", "| 事项 | 日期 |\n| --- | --- |\n| 报名截止 | 2024-03-31 |\n\n发布日期：2024-03-01", "2024-03-01"),
    ("report.pdf", "| 合同编号 | 生效日期 |\n| --- | --- |\n| HT-01 | 2022-05-01 |\n\n报告日期：2024-03-01", "2024-03-01"),
    ("report.pdf", "| Product | Last Updated |\n| --- | --- |\n| Widget | 2021-06-10 |\n\nReport Date: 2024-03-01", "2024-03-01"),
    ("report.pdf", "报告日期：2024-03-01\n| 法规名称 | 更新日期 |\n| --- | --- |\n| 安全生产法 | 2021-06-10 |", "2024-03-01"),
    ("report.pdf", "发布日期：2024-03-01\n\n| 版本 | 修订日期 | 修订内容 |\n| --- | --- | --- |\n| A | 2023-01-05 | 初版 |", "2024-03-01"),
    ("report.pdf", "报告编号    生产日期\n--------    --------\nR-001    2023-11-02\n\n报告日期：2024-03-01", "2024-03-01"),
    # ...and an update note ranks first however it is written, not in a sentence
    ("page.html", "Issue Date: 2023-01-05\nUpdated June 2024", "2024-06"),
    ("page.html", "Published: 2020-01-10\nPage last updated 12 March 2024", "2024-03-12"),
    ("policy.html", "Effective Date: January 1, 2023\nThis Privacy Policy was last updated on March 12, 2024.", "2024-03-12"),
    ("page.html", "Date: 2023-11-05\nCreated by John Doe, last modified by Jane Roe on Mar 12, 2024", "2024-03-12"),
    ("report.pdf", "发布日期：2023-01-05\n最近更新时间 2024-06-01", "2024-06-01"),
    ("report.pdf", "发布日期：2023-01-05\n本次修订日期2024年6月1日", "2024-06-01"),
    ("report.pdf", "发布日期：2023-01-05\n更新日期为2024-06-01", "2024-06-01"),
    ("page.html", "Issue Date: 2023-01-05\nUpdated as of 2024-06-01", "2024-06-01"),
    ("guide.pdf", "Date: 2024-03-01\nThe guidance was updated 2023-11-15 to add section 4.", "2024-03-01"),
    # only the document's own update ranks first: another subject's update is a date of that subject (Codex's review)
    ("report.pdf", "Report Date: 2024-08-01 | Dataset updated: 2020-03-01", "2024-08-01"),
    ("report.pdf", "报告日期：2024-08-01，供应商资料更新日期：2021-06-20", "2024-08-01"),
    ("report.pdf", "发布日期：2023-01-05\n数据更新日期2024-04-24", "2023-01-05"),
    ("report.pdf", "Report Date: 2024-08-01\nLast updated: 2024-09-01", "2024-09-01"),
    ("std.pdf", "发布日期：2023-01-05\n本标准最近一次修订日期为2024-06-01", "2024-06-01"),
    # ...this or 本 alone does not name the document (This dataset, 本设备: Codex's re-check), and another subject's update
    # ranks after the report's own date whichever comes first; with nothing else on the page it still dates the document
    ("report.pdf", "Report Date: 2024-08-01\nThis dataset was updated: 2020-03-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "报告日期：2024-08-01\n本设备更新日期：2021-06-20", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "Dataset updated: 2020-03-01 | Report Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "供应商资料更新日期：2021-06-20，报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "Summary\nThis dataset was updated: 2020-03-01", "2020-03-01"),
    # ...while the document named, with or without this or 本, still ranks first in either order
    ("report.pdf", "Last updated: 2024-09-01\nReport Date: 2024-08-01", "2024-09-01"),
    ("report.pdf", "Report Date: 2024-08-01\nThis document was last updated: 2024-09-01", "2024-09-01"),
    ("report.pdf", "This document was last updated: 2024-09-01\nReport Date: 2024-08-01", "2024-09-01"),
    ("std.pdf", "本标准最近一次修订日期为2024-06-01\n发布日期：2023-01-05", "2024-06-01"),
    ("std.pdf", "发布日期：2023-01-05\n本技术规范修订日期：2024-06-01", "2024-06-01"),
    # ...an update it cannot confirm gives way only to the report's own date (independent reviews of ranking it after
    # every label, and of giving way to more labels): a roster's, a ledger's or a supplier profile's update still dates
    # it over a founding, a purchase or an expiry date, a log's entry, a date received or another report's date
    ("equip.pdf", "设备档案\n设备信息更新日期：2024-01-01\n出厂日期：2015-03-01", "2024-01-01"),
    ("supplier.pdf", "| 项目 | 内容 |\n| --- | --- |\n| 供应商资料更新日期 | 2024-06-20 |\n| 成立日期 | 1998-05-01 |", "2024-06-20"),
    ("inv.pdf", "Inventory list updated: 2024-03-01\nItem    Qty    Expiry Date\nWidget    5    2026-01-01",
     "2024-03-01"),
    ("fund.pdf", "Factsheet updated: 2024-06-30\nInception Date: 2010-03-15", "2024-06-30"),
    ("report.pdf", "Dataset updated: 2020-03-01\nDate received: 2024-08-01", "2020-03-01"),
    ("ledger.pdf", "台账更新日期：2024-03-01\n维修记录\n日期：2019-05-01  内容：更换轴承", "2024-03-01"),
    ("readme.md", "Dataset updated: 2024-12-01\nNext report date: 2025-01-15", "2024-12-01"),
    ("leaflet.pdf", "Information last updated: 2024-03-01\nDate of marketing authorisation: 2010-05-01", "2024-03-01"),
    ("manual.pdf", "质量手册（V3.0）修订日期：2024-06-01\n日期：2020-01-05", "2024-06-01"),
    # ...a bare document word or one after "the" may be another's, these, 此 and a long name after 本 point back at
    # what the text named, a version only right after this or 本 is the document's, 上次 is the revision before, and a
    # note in brackets does not hide the subject
    ("audit.pdf", "Audit Report\nFinding 1: The policy was last updated on 2021-06-20.\nReport Date: 2024-08-01",
     "2024-08-01"),
    ("report.pdf", "合同修订日期：2023-05-10\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "此设备版本更新日期：2021-06-20\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "This device's firmware version was updated: 2021-06-20\nReport Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "Supersedes: the edition revised 2019-05-01\nReport Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "Report Date: 2024-08-01\nThese regulations were last revised on 2019-05-01.", "2024-08-01"),
    ("report.pdf", "此合同修订日期：2023-05-10\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "本项目施工合同修订日期：2023-05-10\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "This 3rd party policy was last updated: 2021-06-20\nReport Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "上次修订日期：2019-05-01\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset (v2) was updated: 2020-03-01\nReport Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "本设备（V2.1）更新日期：2021-06-20\n报告日期：2024-08-01", "2024-08-01"),
    # ...while the document's own update still ranks first: a document word after this or 本, the head of "X of Y", and
    # an abbreviation in a bilingual label
    ("g.pdf", "发布日期：2023-01-05\n本指引修订日期：2024-06-01", "2024-06-01"),
    ("npp.html", "Report Date: 2024-08-01\nThis Notice of Privacy Practices was last revised on 2024-09-01",
     "2024-09-01"),
    ("page.html", "Most Recent Update: 2024-03-01\nIssue Date: 2020-01-10", "2024-03-01"),
    ("std.pdf", "实施日期：2023-01-05\n修订日期 Rev. Date：2024-06-01", "2024-06-01"),
    # ...and the label check knows a weekday or a month after Date, an item's event and a column head over a row
    ("profile.pdf", "人员信息更新日期：2024-03-01\n姓名：张三\n护照签发日期：2015-07-01", "2024-03-01"),
    ("profile.pdf", "Vendor profile updated: 2024-06-20\nCertificate issue date: 2019-03-01", "2024-06-20"),
    ("report.pdf", "Report Date: 2024-08-01\nSource: World Bank (updated 2023-12-15)", "2024-08-01"),
    ("report.pdf", "供应商资料（更新日期：2021-06-20）\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "报告日期：2024-08-01\n数据 更新日期：2020-03-01", "2024-08-01"),
    ("report.pdf", "Revision Date: 2024-06-01\nData last updated: 2020-03-01", "2024-06-01"),
    ("report.pdf", "Dataset updated: 2020-03-01\nDate of report: 2024-08-01", "2024-08-01"),
    # ...only to a field that is the report's date and nothing else: a report's due date, a contract the report cites,
    # a period, another report's date keep their place by position, in either order
    ("equip.pdf", "设备台账\n设备台账更新日期：2024-03-01\n报告所引合同生效日期：2022-04-05", "2024-03-01"),
    ("inv.pdf", "Inventory register\nInventory list updated: 2024-03-01\nReport due date: 2024-07-20", "2024-03-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport due date: 2024-07-20\nReport Date: 2024-08-01",
     "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date: 2024-08-01\nReport due date: 2024-07-20",
     "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告所引合同生效日期：2022-04-05\n报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期：2024-08-01\n报告所引合同生效日期：2022-04-05", "2024-08-01"),
    ("report.pdf", "Dataset updated: 2020-03-01\nReport Date Requested: 2024-07-20", "2020-03-01"),
    ("report.pdf", "数据更新日期：2020-03-01\n报告时间段：2024-01-01 至 2024-06-30", "2020-03-01"),
    ("report.pdf", "Dataset updated: 2020-03-01\nLast report date: 2024-02-01", "2020-03-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n最近报告日期：2024-02-01", "2021-06-20"),
    ("report.pdf", "Dataset updated: 2020-03-01\nReporting date: 2024-06-30", "2020-03-01"),
    # ...while the report's date with its translation, a note, a time or 本次 before it still wins
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期（Report Date）：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date/Time: 2024-08-01 10:00", "2024-08-01"),
    ("report.pdf", "Dataset updated: 2020-03-01\n本次报告日期 2024年8月1日", "2024-08-01"),
    ("report.pdf", "Dataset updated: 2020-03-01\n报告日期 Date of Report：2024-08-01", "2024-08-01"),
    ("report.pdf", "Dataset updated: 2020-03-01\n| Report Date (UTC) | 2024-08-01 |", "2024-08-01"),
    # ...and so does the report's date with a translation, a second name, a note on its state, a time, written as a
    # sentence or on the next line (an independent review of the first version, which stopped at a separator)
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期 Date of Issue：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nDate of Issue 报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n| 报告日期<br>Report Date | 2024-08-01 |", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期（签发日期）：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date (final): 2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date Time: 2024-08-01 10:00", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告时间/日期：2024-08-01 10:00", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date\n2024-08-01", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n本报告的日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nDate of this report: 2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date: Monday, 1 August 2024", "2024-08-01"),
    # ...while a note or a value naming another event, a word after a gap or a line break, a date in Chinese numerals
    # before the separator, and a remark keep their place
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date (Due): 2024-07-20", "2020-03-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期（要求）：2024-07-20", "2021-06-20"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date: no later than 2024-07-20", "2020-03-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期\u3000要求：2024-07-20", "2021-06-20"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告时间\n段：2024-07-20 至 2024-12-31", "2021-06-20"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期一年：2024-07-20", "2021-06-20"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期（注：以盖章为准）：2024-08-01", "2021-06-20"),
    # ...a label ending its line after more than its own words heads a column (a schedule's Phase 1 Report Date over
    # its date), a list's number does not; another field before the label on its line is no word of its field
    ("plan.pdf", "Schedule last updated: 2024-03-01\nPhase 1 Report Date\n2024-07-20", "2024-03-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\n1. Report Date\n2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\n1. Report Date: 2024-08-01", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告编号：R-001 报告日期：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport No. R-001 Report Date: 2024-08-01", "2024-08-01"),
    # ...a second report date does not stop the first, and a weekday, a date in Chinese numerals, a word leading to the
    # date, a time zone or a state may stand in the field; a note in angle brackets is no markup, and This or 本 may
    # stand in either half of a bilingual label
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date: 2024-08-01\nReport Date (amended): 2024-09-15",
     "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\n报告日期：2024年8月1日\nReport Date: August 1, 2024", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date: Thursday  1 August 2024", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date Thursday  1 August 2024", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date UTC+8: 2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date (est.): 2024-07-20", "2020-03-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期：二〇二四年八月一日\u3000（2024-08-01）", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期为：2024年8月1日", "2024-08-01"),
    ("report.pdf", "本设备更新日期：2021-06-20\n报告日期（最终版）：2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date (CET): 2024-08-01", "2024-08-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nReport Date <due>: 2024-07-20", "2020-03-01"),
    ("report.pdf", "This dataset was updated: 2020-03-01\nDate of this report 本报告日期：2024-08-01", "2024-08-01"),
    # labels that are about the document are taken as before
    ("notes.md", "修订日期：2024-02-01", "2024-02-01"),
    ("notes.md", "Revised: 2024-02-01", "2024-02-01"),
    ("notes.md", "Date: 2024-02-01", "2024-02-01"),
    ("notes.md", "编制日期：2024-02-01", "2024-02-01"),
    ("notes.md", "Issue Date: 2024-02-01", "2024-02-01"),
    # a date mentioned in the prose still does not date the document
    ("notes.md", "The plant opened on 2019-04-01 and was expanded later.", ""),
])
def test_document_dates_have_document_evidence(path, text, expected):
    from kb_pipeline.graph.temporal import document_axis
    assert document_axis(path, text)["date"] == expected


@pytest.mark.parametrize("name,expected", [
    ("2024-03-15会议纪要.docx", "2024-03-15"),           # C3: next to Chinese the date is whole, not just its year
    ("周报2024-03-15.md", "2024-03-15"),
    ("周报2024.03.15.md", "2024-03-15"),
    ("会议纪要20240315.docx", "2024-03-15"),
    ("ABC2024-03.pdf", None),                          # glued to Latin letters it is part of a code, as before
    ("X2024-03-15Y.pdf", None),
    ("2025-波形图.pdf", "2025"),
])
def test_dates_in_file_names_next_to_chinese_are_whole(name, expected):
    from datetime import date
    from kb_pipeline.graph.temporal import name_date
    assert name_date(name, today=date(2026, 11, 23)) == expected


@pytest.mark.parametrize("text,expected", [
    ("Revision Date: 2024-01-01", []),                 # C3: a word after Rev is no revision
    ("Revision History", []), ("REVISION HISTORY", []), ("rev abc", []),
    # capitals after REV or REVISION are words of a heading; three or four capitals count after "Rev." only
    ("REVISION DATE: 2024-01-01", []), ("REVISION DATE", []), ("REVISION DATE 2024-01-01", []),
    ("REVISION DATE\n2024-01-01", []), ("REV DATE DESCRIPTION", []), ("REVISION LOG", []),
    ("NOTICE OF REVISION FOR PART 7", []), ("Rev ABCD", []),
    ("Rev. ABC", ["rev ABC"]), ("Rev. ABCD", ["rev ABCD"]),
    # one or two letters in any case, also before a colon and a date
    ("Rev B: initial release", ["rev B"]), ("Rev B: 2024-01-01", ["rev B"]), ("Rev. B: 3/2019 updated pinout", ["rev B"]),
    ("Revision A: 2024-01-10, initial release", ["rev A"]), ("REV A:\n2024-01-01", ["rev A"]),
    ("rev b", ["rev b"]), ("Rev. a", ["rev a"]), ("manual rev c", ["rev c"]),
    # No and # mark the number after them and are never the code
    ("Rev No. 3", ["rev 3"]), ("REVISION NO: 3", ["rev 3"]), ("Rev. NO. B", ["rev B"]), ("Rev #2", ["rev 2"]),
    ("Rev No | Date | Description", []), ("REV NO DATE DESCRIPTION", []), ("Revision Notes", []), ("Rev No.", []),
    ("Supply 3.3 V 100 MHz", []),                      # a V after a number is a unit
    ("Supply 3.3  V  100 MHz", []), ("Input 5   V 2 A", []),          # however many spaces apart
    ("Doc no. 12345\n\nV 2.1", ["v2.1"]), ("See the notes.  V 2.0 adds", ["v2.0"]),   # not across lines or a full stop
    ("Document 1234\nV 2.1", ["v2.1"]),               # the next line too: the check used to match before the line break
    ("Supply 3.3 V\n100 MHz", []),
    ("Input 5 V 2 A", []),
    ("Rev A", ["rev A"]), ("Rev. B", ["rev B"]), ("REV *L", ["rev *L"]), ("Rev AB", ["rev AB"]),
    ("Revision C1", ["rev C1"]), ("Rev A01", ["rev A01"]), ("Rev 1A2", ["rev 1A2"]), ("Rev.2.3", ["rev 2.3"]),
    ("V 2.0", ["v2.0"]), ("Model X V 2", ["v2"]), ("Version 3", ["v3"]), ("v. 2.1", ["v2.1"]),
    ("LM317V2.1 regulator", []),                       # part numbers: the v is inside a code
    ("ZX8C2048KV17", []),
    ("data_value3", []),
    ("版本：2.1", ["v2.1"]), ("版本:2.1", ["v2.1"]),   # the full-width colon was missing from the class
    ("版本：V1.2", ["v1.2"]), ("版本:V1.2", ["v1.2"]), ("文档版本：v2.0", ["v2.0"]),   # not vV1.2
    # in the text an underscore does not start a version: these are identifiers, not the document's version
    ("model = inception_v3.ckpt", []), ("FEATURE_V2=1", []), ("weights: resnet_v2.1_weights.h5", []),
])
def test_version_numbers_need_a_version_shape(text, expected):
    from kb_pipeline.graph.temporal import find_versions
    assert find_versions(text) == expected


@pytest.mark.parametrize("name,expected", [
    ("manual_v2.1.pdf", ["v2.1"]),                     # C3: after an underscore, which used to be missed
    ("spec_V3.docx", ["v3"]),
    ("spec_v2.1_final.pdf", ["v2.1"]),                 # and not cut short by what follows it
    ("manual_v1.2_cn.pdf", ["v1.2"]),
    ("产品说明书_v2.1_中文版.pdf", ["v2.1"]),
    ("API_v2.1.3_en.md", ["v2.1.3"]),
    ("datasheet Rev. B.pdf", ["rev B"]),
    ("LM317V2.1.pdf", []),
])
def test_version_numbers_in_file_names(name, expected):
    from kb_pipeline.graph.temporal import find_versions
    assert find_versions(name, name=True) == expected


def test_a_version_in_the_text_is_not_taken_from_an_identifier():
    from kb_pipeline.graph.temporal import document_axis
    assert document_axis("notes.md", "model = inception_v3.ckpt\nFEATURE_V2=1")["version"] == ""
    assert document_axis("spec_v2.1_final.pdf", "Version 2.0")["version"] == "v2.1"     # the name comes first, whole
    assert document_axis("spec_final.pdf", "Version 2.0")["version"] == "v2.0"


def test_packed_code_keeps_all_symbols_and_external_targets(tmp_path):
    from kb_pipeline.parsers.code_python import python_symbol_blocks
    from kb_pipeline.chunking.chunker import blocks_to_chunks
    from kb_pipeline.graph.deterministic import DeterministicExtractor, UPPER, ALLOWED_ENDS
    text = '''from example_sdk.reader import fetch as load
class Counter:
    def __init__(self):
        self.value = 0
    def read(self):
        return self.value
    def clear(self):
        self.value = 0
    def remote(self):
        return load()
'''
    path = tmp_path / "sample.py"; path.write_text(text)
    blocks = python_symbol_blocks(text)
    chunks = blocks_to_chunks(kb_id="sample", file_key=1, content_version="a", parser_profile="py-symbols-v2",
                              blocks=blocks, max_tokens=400, overlap_tokens=80)
    u = unit("\n".join(c.text for c in chunks), path="sample.py")
    u.block_ids = [c.block.block_id for c in chunks]
    u.source_locations = [{"locator": c.block.metadata.get("source_locator", {})} for c in chunks]
    out = DeterministicExtractor([u], file_for=lambda _: path).extract(u)
    names = {e["name"]: e["type"] for e in out.entities}
    assert {"Counter", "Counter.__init__", "Counter.read", "Counter.clear", "Counter.remote"} <= names.keys()
    assert len([r for r in out.relations if r["predicate"] == "has_method"]) == 4
    calls = [r for r in out.relations if r["predicate"] == "calls"]
    assert any(r["target"] == "example_sdk.reader.fetch" for r in calls)
    assert all(UPPER[names[r["target"]]] in ALLOWED_ENDS["calls"][1] for r in calls)


def test_derived_candidates_are_preserved_but_not_traversed():
    from kb_pipeline.graph.quality import relation_quality, traversable_relation
    row = {"predicate": "variant_of", "derived": True, "evidence": 0}
    assert relation_quality(row) == "needs_review"
    assert not traversable_relation(row)
    assert traversable_relation({"predicate": "variant_of", "evidence": 2})


def test_series_query_uses_explicit_time_scope():
    from kb_search.graphwalk import series_members, time_scope, in_effect
    class Session:
        def run(self, query, **params):
            self.query, self.params = query, params
            return SimpleNamespace(data=lambda: [])
    s = Session(); scope = time_scope(as_of="2025-06-01")
    series_members(s, "kb", "v", ["series"], scope=scope)
    assert in_effect("f", observed="observed", scope=scope) in s.query
    assert s.params["day"] == "2025-06-01"
    series_members(s, "kb", "v", ["series"])
    assert in_effect("f", observed="observed", scope=time_scope()) in s.query


def test_overlapping_cells_keep_distinct_rows_and_all_evidence():
    from kb_pipeline.graph.tables import TableExtractor, deduplicate_cells
    from kb_pipeline.graph.extract import ExtractionSchema
    from kb_pipeline.graph.facts import link_facts
    a = unit("SHEET: records\nROWS: 2-3\nHEADER: name | amount\nA | 7\nB | 8", "u1")
    b = unit("SHEET: records\nROWS: 3-4\nHEADER: name | amount\nB | 8\nB | 8", "u2")
    builder = TableExtractor([a, b], schema=ExtractionSchema(entity_types=("Item",)))
    builder.load_profiles({key: {"row_type": "Item", "name_column": "name"}
                           for entries in builder.unit_tables.values() for key, _ in entries})
    facts = builder.facts(a) + builder.facts(b)
    link_facts(facts, [], units_by_id={u.unit_id: u for u in [a, b]})
    out, merged = deduplicate_cells(facts)
    assert (len(out), merged) == (3, 1)
    shared = next(f for f in out if set(f["point_ids"]) == {"u1", "u2"})
    assert set(shared["evidence_unit_ids"]) == {"u1", "u2"}
    assert len({f["id"] for f in out}) == 3
    from kb_pipeline.graph.tables import parse_table_text
    sparse = parse_table_text("ROWS: 2-6\nHEADER: name | amount\nA | 7\nB | 8")
    assert all("row_number" not in r for r in sparse[0]["rows"])


def test_response_budget_never_discards_already_extracted_facts():
    from kb_pipeline.graph.facts import FactExtractor
    response = json.dumps({"facts": [{"subject": "Sample", "property": f"field{i}", "value": str(i)} for i in range(167)]})
    client = SimpleNamespace(chat=lambda *a, **kw: response)
    out = FactExtractor(client, max_facts=50).extract(unit("data", path="table.pdf"))
    assert len(out.facts) == 167
    assert out.stats["partial"] == out.stats["capped"] == 0


def test_dense_native_tables_partition_with_column_context():
    from kb_pipeline.graph.tables import fact_request_parts
    from kb_pipeline.graph.facts import FactExtractor
    text = "SHEET: readings\nROWS: 2-31\nHEADER: item | pressure | speed\n" + "\n".join(
        f"Item{i} | {100+i} | {200+i}" for i in range(30))
    u = unit(text)
    parts = fact_request_parts(u, 20)
    assert len(parts) == 5
    assert all("pressure:" in p and "speed:" in p for p in parts)
    assert all(f"item: Item{i} | pressure: {100+i} | speed: {200+i}" in "\n".join(parts) for i in range(30))
    assert all(not fact_request_parts(unit(p), 20) for p in parts)
    responses = iter(json.dumps({"facts": [{"subject": f"Item{i}", "property": prop, "value": str(base+i)}
                        for i in range(j*6, j*6+6) for prop,base in [("pressure",100),("speed",200)]]}) for j in range(5))
    result = FactExtractor(SimpleNamespace(chat=lambda *a, **kw: next(responses)), max_facts=20).extract(u)
    assert len(result.facts) == 60
    assert result.calls == 5
    assert result.stats["partial"] == 0


def test_gradual_topics_keep_registry_identity_without_blocking_new_types():
    from kb_pipeline.ontology import normalize_model, dump_linkml, load_linkml, to_linkml, from_linkml, expand_model
    from kb_pipeline.graph.schema_reuse import reuse_supported_model, supported_definitions
    from kb_pipeline.limits import normalize_predicates
    old = normalize_model({"types": [{"name": f"Category{i}", "description": f"Category {i}", "is_a": "entity"}
                                    for i in range(32)], "predicates": []})[0]
    registry = {t["name"]: deepcopy(t) for t in old["types"]}
    for wave in range(4):
        proposed = normalize_model({"types": [{"name": f"Topic{wave}Item{i}", "is_a": "entity"} for i in range(12)],
                                    "predicates": [{"name": f"rel_{wave}_{i}"} for i in range(12)]})[0]
        # New material gradually dominates the sample. Older documents remain.
        support = {"types": list(registry), "predicates": [p["name"] for p in old["predicates"]]}
        result, _ = reuse_supported_model(proposed, {"schema_model": old, "source_support": support})
        assert all(next(t for t in result["types"] if t["name"] == k) == v for k, v in registry.items())
        assert {t["name"] for t in proposed["types"]} <= {t["name"] for t in result["types"]}
        registry = {t["name"]: deepcopy(t) for t in result["types"]}; old = result
    assert len(old["types"]) == 80
    assert len(normalize_predicates(expand_model(old)["graph_predicates"])) == 48
    restored, _ = from_linkml(load_linkml(dump_linkml(to_linkml(old, name="synthetic"))))
    assert restored == old
    assert supported_definitions({"entities": [], "relations": []}, old, set()) == {"types": [], "predicates": []}


def test_endpoint_evolution_requires_grounded_additive_evidence():
    from kb_pipeline.ontology import normalize_model
    from kb_pipeline.graph.schema_reuse import reuse_supported_model
    old = normalize_model({"types": [{"name": "Device", "is_a": "entity"}, {"name": "Component", "is_a": "part"}],
        "predicates": [{"name": "contains", "description": "Contains a constituent", "source_parents": ["Device"],
                        "target_parents": ["Component"]}]})[0]
    proposed = deepcopy(old)
    proposed["types"].append({"name": "Assembly", "is_a": "entity", "description": "A named assembly"})
    proposed["predicates"][0]["target_parents"].append("Assembly")
    prior = {"schema_model": old, "source_support": {"types": ["Device", "Component"], "predicates": ["contains"]}}
    quote = "Device A contains Assembly B as its replaceable constituent."
    evidence = {"contains": [{"source": "Device A", "target": "Assembly B", "source_type": "Device",
                              "target_type": "Assembly", "quote": quote}]}
    for samples in [[], ["An unrelated statement."]]:
        out, guard = reuse_supported_model(proposed, prior, endpoint_evidence=evidence, samples=samples)
        assert out["predicates"][0]["target_parents"] == ["Component"]
        assert not guard["widened"]
    out, guard = reuse_supported_model(proposed, prior, endpoint_evidence=evidence, samples=[quote])
    assert out["predicates"][0]["target_parents"] == ["Component", "Assembly"]
    assert len(guard["widened"]) == 1
    proposed["predicates"][0]["description"] = "Is contained by"
    out, guard = reuse_supported_model(proposed, prior, endpoint_evidence=evidence, samples=[quote])
    assert out["predicates"][0]["target_parents"] == ["Component"]


def test_induction_can_reference_retained_types_omitted_from_new_proposal():
    from kb_pipeline.ontology import normalize_model
    from kb_pipeline.graph.schema import suggest
    # the predicate is not a composition one: those take any type at either end since R1 (widen_composition)
    old = normalize_model({"types": [{"name": "Device", "is_a": "entity"}, {"name": "Component", "is_a": "part"}],
        "predicates": [{"name": "mounts", "description": "Mounts a replaceable constituent", "source_parents": ["Device"],
                        "target_parents": ["Component"]}]})[0]
    quote = "Device A mounts Assembly B as its replaceable constituent."
    predicate = {**old["predicates"][0], "target_parents": ["Component", "Assembly"],
                 "endpoint_evidence": [{"source": "Device A", "target": "Assembly B", "source_type": "Device",
                                        "target_type": "Assembly", "quote": quote}]}
    replies = iter(["equipment", "English", "An expert in source evidence.",
        json.dumps({"entity_types": ["Assembly"]}), json.dumps({"parent_types": {"Assembly": "entity"}}),
        json.dumps({"predicates": [predicate]}), json.dumps({"definitions": {"Assembly": "A named assembly"}}),
        json.dumps({"axis": "none"}),
        # B1: the retained types came without a definition (a version made before definitions were checked) and
        # are defined like the rest
        json.dumps({"definitions": {"Device": "A device as the evidence names it", "Component": "A constituent of a device"}})])
    out = suggest(SimpleNamespace(chat=lambda *a, **kw: next(replies)), [quote], examples=False,
                  prior={"schema_model": old, "source_support": {"types": ["Device", "Component"], "predicates": ["mounts"]}})
    assert {t["name"] for t in out["model"]["types"]} == {"Device", "Component", "Assembly"}
    assert out["model"]["predicates"][0]["target_parents"] == ["Component", "Assembly"]
    assert all(t["description"] for t in out["model"]["types"])


def test_fact_format_retry_preserves_quoted_source():
    from kb_pipeline.graph.facts import FactExtractor
    from kb_pipeline.graph.llm import ChatClient, LLMSpec
    evidence = 'Set mode to "fast" and path to C:\\data.'
    good = json.dumps({'facts': [{'subject': 'Tool', 'property': 'mode', 'value': 'fast', 'evidence': evidence}]})
    calls = []
    def respond(spec, messages, **kwargs):
        calls.append(messages)
        if len(calls) == 1:
            return '{"facts": [{"subject": "Tool", "evidence": "Set mode to "fast"."}]}'
        assert 'escape embedded double quotes' in messages[-1]['content']
        return good
    client = ChatClient(LLMSpec(name='test', base_url='http://example.invalid', api_key='', model_id='test'), chat=respond)
    result = FactExtractor(client).extract(unit(evidence, path='guide.md'))
    assert len(calls) == 2
    assert result.facts[0]['evidence'] == evidence
    assert not result.stats['partial']
