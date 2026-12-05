"""Axis and time: a document's axis value (date or version), date normalisation, the time window in a question.
All rules, no model calls; both Chinese and English are recognised.

There are no domain words in the pipeline: whether a KB is ordered by date (checkup reports, test records,
meeting minutes) or by version (datasheets, specifications, code) is decided by the scenario profile's axis
field; when no value can be found it is left empty, never guessed (plan chapter 6: no axis, no timeline page).
The parsing ladder borrows from Semantica's TemporalNormalizer: ISO -> year / year-month -> Chinese
year-month-day -> English month names -> bare year; ambiguous forms (01/02/03) are not interpreted and
return None.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any, Iterable

AXIS_KINDS = ("date", "version", "none")

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_ISO_RE = re.compile(r"(?<!\d)(?P<y>(?:19|20)\d{2})[-/.](?P<m>\d{1,2})(?:[-/.](?P<d>\d{1,2}))?(?!\d|[-/.]\d)")
_COMPACT_RE = re.compile(r"(?<!\d)(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})(?!\d)")
_CJK_RE = re.compile(r"(?P<y>(?:19|20)\d{2})\s*年\s*(?:(?P<m>\d{1,2})\s*月\s*(?:(?P<d>\d{1,2})\s*[日号])?)?")
_EN_MDY_RE = re.compile(r"\b(?P<mon>[A-Za-z]{3,9})\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y>(?:19|20)\d{2})\b")
_EN_DMY_RE = re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?P<mon>[A-Za-z]{3,9})\.?,?\s+(?P<y>(?:19|20)\d{2})\b")
_EN_MY_RE = re.compile(r"\b(?P<mon>[A-Za-z]{3,9})\.?,?\s+(?P<y>(?:19|20)\d{2})\b")
_YEAR_RE = re.compile(r"(?<![\d.])(?P<y>(?:19|20)\d{2})(?![\d.])")
# A revision has a digit (1, 1.2, 2A, A01, 1A2) or is one or two letters (A, AB, b, *L): "Revision Date" used to give
# the revision "Date" (C3). A code of three or four capitals counts only after the abbreviation with its period
# (Rev. ABC): after REV or REVISION such capitals are words of a heading (REV DATE, REVISION LOG). "No" and "#" mark
# the number that follows (Rev No. 3, REVISION NO: 3, Rev #2) and are never the code themselves. A v right after a
# number on the same line is a unit, not a version -- "3.3 V 100 MHz" gave v100 -- however many spaces apart
# (find_versions checks that, up to the end of the text before the v: "$" also stopped before a line break, so a
# version at the start of the next line was taken for a unit). "版本" takes a full-width colon too (the class was
# written [::]). After an explicit label (Version, v, 版本) the number is read whole, up to four digits a part:
# "Version 2025" gave no version at all and "版本2024.10" gave v202, and both numbers then became the document's
# date (Codex's review of 2026-11-27). The full labels take a field separator (Version: 2024.10, 版本号2024.10, which
# still became dates); the single letter v only takes a number on its own line: "Section V" and a date on the next
# line made the version v2025 and the date was lost (Codex's second review). A bare year right after a label that
# goes on as a date (Version 2025-10-01) is that date, not a version (_version_matches).
_REV = (r"(?:\brev(?:ision)?(?:\.\s*|\s+|(?=[\d*#]))(?:(?:no\b\.?|#)\s*[:：]?\s*)?"
        r"(?P<rev>\*?(?:(?=[A-Za-z]*\d)[A-Za-z0-9]{1,4}|(?!no\b)[A-Za-z]{1,2})(?:\.[0-9]{1,3})*)\b)"
        r"|(?:\brev\.\s*(?P<rev2>\*?(?-i:[A-Z]{3,4})(?:\.[0-9]{1,3})*)\b)")
_VER_HEAD = r"(?:version\.?\s*(?:(?P<sep>[:：=#-])\s*)?|v\.[ \t]*|v|v[ \t]+)(?P<ver>\d{1,4}(?:\.\d{1,4}){0,3})"
_UNIT_AFTER_NUMBER_RE = re.compile(r"\d[ \t]*\Z")
_CVER = r"(?:版本(?P<cnum>号)?\s*[:：]?\s*(?P<cver>[A-Za-z]?\d{1,4}(?:\.\d{1,4}){0,3})(?!\.?\d))"
_VERSION_RE = re.compile(rf"{_REV}|(?:\b{_VER_HEAD}\b)|{_CVER}", re.IGNORECASE)
# In a file name a version may also follow an underscore (name_v2.1_final, which was missed), and is cut where no
# digit or Latin letter follows -- an underscore or a Chinese character used to cut name_v2.1_final down to v2.
# Only file names: in the text, name_v3 is an identifier (a checkpoint, a setting), not the document's version.
_NAME_VERSION_RE = re.compile(rf"{_REV}|(?:(?:\b|(?<=_)){_VER_HEAD}(?![A-Za-z\d]|\.\d))|{_CVER}", re.IGNORECASE)


def _iso(y: str, m: str | None = None, d: str | None = None) -> str | None:
    year = int(y)
    if m is None:
        return f"{year:04d}"
    month = int(m)
    if not 1 <= month <= 12:
        return None
    if d is None:
        return f"{year:04d}-{month:02d}"
    day = int(d)
    try:
        date(year, month, day)
    except ValueError:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def parse_date(text: Any) -> str | None:
    """The first date in a text, normalised to YYYY / YYYY-MM / YYYY-MM-DD; None when nothing is recognised.
    Only year-first forms and forms with a month name / Chinese date units count; ambiguous ones like 01/02/2024
    are not interpreted."""
    values = find_dates(text)
    return values[0] if values else None


# 文件名里的日期比正文更严:夹在字母数字中间的四位数是编号(ZX8C2048KV17 不是 2048 年)、晚于明年的不是文档日期
_NAME_COMPACT_RE = re.compile(r"(?<![A-Za-z\d])(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})(?![A-Za-z\d])")
_NAME_YEAR_RE = re.compile(r"(?<![A-Za-z\d.])(?P<y>(?:19|20)\d{2})(?![A-Za-z\d])")
_EXT_RE = re.compile(r"\.[A-Za-z0-9]{1,6}$")


def name_date(name: Any, *, today: date | None = None) -> str | None:
    """文件名里的日期:先去掉扩展名;ISO、紧凑写法、中文年月日、英文月份,最后才是单独的年份;
    编号里夹着的四位数、晚于明年的年份都不算。"""
    # a number written as a version (User Guide Version 2025, 手册_版本2024.10) is not the file's date
    stem = without_versions(_EXT_RE.sub("", str(name or "")), name=True)
    limit = (today or date.today()).year + 1
    occupied = []

    def ok(value: str | None) -> str | None:
        return value if value and int(value[:4]) <= limit else None

    def latin(ch: str) -> bool:
        # a date glued to Latin letters is part of a code (ABC2024-03); next to Chinese it is a date in a title
        # ("<date>会议纪要", "周报<date>"), which used to keep only its year (C3)
        return ch.isascii() and ch.isalpha()

    for rx in (_ISO_RE, _NAME_COMPACT_RE, _CJK_RE):
        for m in rx.finditer(stem):
            if rx is _ISO_RE and ((m.start() and latin(stem[m.start() - 1])) or (m.end() < len(stem) and latin(stem[m.end()]))):
                continue
            occupied.append(m.span())
            out = ok(_iso(m.group("y"), m.group("m"), m.group("d")))
            if out:
                return out
    for rx in (_EN_MDY_RE, _EN_DMY_RE, _EN_MY_RE):
        for m in rx.finditer(stem):
            if m.group("mon").lower() not in _MONTHS or any(a < m.end() and m.start() < b for a, b in occupied):
                continue
            occupied.append(m.span())
            out = ok(_iso(m.group("y"), str(_MONTHS[m.group("mon").lower()]), m.groupdict().get("d")))
            if out:
                return out
    for m in _NAME_YEAR_RE.finditer(stem):
        if any(a <= m.start() < b for a, b in occupied):
            continue
        out = ok(_iso(m.group("y")))
        if out:
            return out
    return None


def _date_spans(text: Any) -> list[tuple[int, int, str]]:
    """(start, end, value) of every normalisable date in a text, in order; bare-year matches count too."""
    s = str(text or "")
    found: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int]] = []

    def add(value: str | None, span: tuple[int, int]) -> None:
        if not any(not (span[1] <= a or span[0] >= b) for a, b in spans):
            spans.append(span)
            if value:
                found.append((span[0], span[1], value))

    for rx in (_ISO_RE, _COMPACT_RE, _CJK_RE):
        for m in rx.finditer(s):
            add(_iso(m.group("y"), m.group("m"), m.group("d")), m.span())
    for rx in (_EN_MDY_RE, _EN_DMY_RE, _EN_MY_RE):
        for m in rx.finditer(s):
            if m.group("mon").lower() in _MONTHS:
                add(_iso(m.group("y"), str(_MONTHS[m.group("mon").lower()]), m.groupdict().get("d")), m.span())
    for m in _YEAR_RE.finditer(s):
        add(_iso(m.group("y")), m.span())
    return sorted(found)


def find_dates(text: Any) -> list[str]:
    """All normalisable dates in a text (deduplicated, order kept); bare-year matches count too."""
    out: list[str] = []
    for _, _, value in _date_spans(text):     # ordered by position: the earliest date on the first page is the document date
        if value not in out:
            out.append(value)
    return out


_BARE_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_DATE_GOES_ON_RE = re.compile(r"[-/]\d")
# The line above closes with a number, and the v starts this line: "Supply 3.3" / "V 100 MHz" is a voltage cut off
# by a line break, which a version is told from by the number after the v having a unit of its own (C3)
_NUMBER_CLOSES_LINE_RE = re.compile(r"(?<![\d.])(?!(?:19|20)\d{2}[ \t]*\n)\d+(?:\.\d+)?[ \t]*\n[ \t]*\Z")
_WORD_AFTER_RE = re.compile(r"[ \t]*([^\W\d_][^\s,;:|｜()（）]*)")


# canonical units of the measurement table that are no physical quantity a voltage line goes on with: spans of time,
# counts, money, shares ("V 2.0 min", "V 2 days" are versions)
_NOT_PHYSICAL_UNITS = {"min", "h", "day", "week", "month", "year", "item", "pt", "bp", "bpm", "%", "CNY", "USD", "t",
                       "bit", "B"}


def _has_own_unit(text: str, pos: int) -> bool:
    """A physical unit of the measurement table follows at pos (after spaces), spelt exactly as the table spells it:
    MHz, mA, kΩ. Two letters at least, case kept: by its aliases "US" would be µs and "MS" ms, and "V 1.0 US English"
    or "V 1.3 MS Office" lost their versions (an independent review)."""
    m = _WORD_AFTER_RE.match(text, pos)
    if not m:
        return False
    from ..measure_units import _CANONICAL_UNITS
    word = m.group(1).rstrip(".")
    return len(word) >= 2 and word in _CANONICAL_UNITS and word not in _NOT_PHYSICAL_UNITS


def _version_matches(text: str, *, name: bool = False) -> Iterable[tuple[re.Match, str]]:
    """(match, normalised value) for every version in the text, in order. name: the text is a file name."""
    for m in (_NAME_VERSION_RE if name else _VERSION_RE).finditer(text):
        if m.group("ver") and re.match(r"v\s", m.group(0), re.I) and _UNIT_AFTER_NUMBER_RE.search(text[:m.start()]):
            continue                     # "3.3  V  100": a voltage after a number, however many spaces apart
        if (m.group("ver") and re.match(r"v\s", m.group(0), re.I) and _NUMBER_CLOSES_LINE_RE.search(text[:m.start()])
                and _has_own_unit(text, m.end())):
            continue                     # "Supply 3.3" / "V 100 MHz"; "Document 1234" / "V 2.1" stays a version
        if m.group("rev2") and not name:
            # A code of capitals cannot be told from a word by its letters, but by what follows it on its line: in the
            # head of a revision table, a cell boundary and column heads in capitals ("Rev. DATE ｜ DESCRIPTION" gave the
            # revision DATE, C3). Anything else after it keeps it a code: a note (Rev. ABC Preliminary, REV. ABCD
            # CONFIDENTIAL, Rev. ABC 草案, (Draft)), a table row with a date or a name, or nothing at all
            end = text.find("\n", m.end())
            rest = text[m.end():end if end >= 0 else len(text)]
            words = re.findall(r"[^\W\d_]+", rest)
            if (re.match(r"[ \t]*(?:[|｜\t]| {2,})", rest) and words and not re.search(r"\d", rest)
                    and all(w.isascii() and w.isupper() and len(w) >= 2 for w in words)):
                continue
        number = m.group("ver") or m.group("cver") or m.group("rev") or m.group("rev2") or ""
        if _BARE_YEAR_RE.fullmatch(number) and _DATE_GOES_ON_RE.match(text, m.end()):
            continue                     # Version 2025-10-01, 版本：2025-10-01, Rev 2025-10-01: the year starts a date
        rev = m.group("rev") or m.group("rev2")
        if rev:
            value = f"rev {rev.upper() if rev.startswith('*') else rev}"
        elif m.group("ver"):
            value = f"v{m.group('ver')}"
        else:
            cver = m.group("cver")
            # 版本：V1.2 is v1.2, not vV1.2 (which also sorted after every other version)
            value = f"v{cver[1:]}" if cver[:1] in ("v", "V") and cver[1:2].isdigit() else f"v{cver}"
        yield m, value


def find_versions(text: Any, *, name: bool = False) -> list[str]:
    """Rev *L, Rev. 1.2, Version 3, v2.1.0, the Chinese "version 2.1" -> normalised to short strings such as
    'rev *L' / 'v1.2' (deduplicated, order kept). name: the text is a file name (see _NAME_VERSION_RE)."""
    out: list[str] = []
    for _, value in _version_matches(str(text or ""), name=name):
        if value not in out:
            out.append(value)
    return out


# What may stand before a version field on its line for the field to be the document's: nothing but markup, or other
# "key: value" fields ("metadata: version: 1.4.0" in a skill's front matter, "产品型号：X-100 版本号：V2.1" on a cover)
_FIELD_PREFIX_RE = re.compile(r"[\s#>*|\-•·]*(?:[^\s:：]{1,40}[ \t]*[:：][ \t]*(?:[^\s:：]+[ \t]+)?)*")


def document_versions(text: Any) -> list[str]:
    """The versions on a first page that are the document's own: as find_versions, except that a version written as a
    field (Version: 2.1, version = 2, 版本号2.1, the forms added on 2026-11-27) counts only where it is a field of the
    document, on a line of its own or after other fields. "本软件需要 Python version: 3.12" names Python's version, and
    the manual took it for its own (Codex's third review). The forms read before (Version 2.1, v2.1, 版本：2.1, Rev B)
    count as they did. Mentions stay versions for find_versions and are still kept out of the date candidates."""
    text = str(text or "")
    out: list[str] = []
    for m, value in _version_matches(text):
        if m.group("sep") or m.group("cnum"):
            start = text.rfind("\n", 0, m.start()) + 1
            if not _FIELD_PREFIX_RE.fullmatch(text[start:m.start()]):
                continue
        if value not in out:
            out.append(value)
    return out


def without_versions(text: Any, *, name: bool = False) -> str:
    """The text with every version find_versions reads in it blanked out (line breaks kept), for the date detectors:
    a number written as a version (Version 2025, 版本2024.10, Rev 2024.10) is never the document's date. A date
    written apart from it (发布日期 2024-10-18 next to v2.1) is untouched."""
    text = str(text or "")
    chars = list(text)
    for m, _ in _version_matches(text, name=name):
        for i in range(*m.span()):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


# 出生日期, Birth Date, birth_date, Birth-Date: one space, underscore or dash at most between the two words. A run of
# spaces is a gap between cells: "Date of birth    发布日期" made the publication date a date of birth
_BIRTH_BEFORE_RE = re.compile(r"(?:出生|\bbirth)(?:[_-]| ?)$", re.I)
_BIRTH_AFTER_RE = re.compile(r"\s*of[\s_-]+birth\b", re.I)
# The two words with a wider gap, as a PDF's spacing or a padded form cell leaves them (出生　日期, 出生  日期, Birth  Date,
# Birth<tab>Date) are one label before the bare date word, but not after "of birth", which ends a label of its own
# (Place of birth  Date: ..., Date of birth    发布日期). An independent review of the one-space rule found the birth
# dates it let through as the document's date
_BIRTH_GAP_RE = re.compile(r"(?:出生|\bbirth)\s+$", re.I)          # \s: an ideographic space or a line break too
_BIRTH_TAIL_RE = re.compile(r"(?:出生|\bbirth)[ \t\u3000_-]*$", re.I)
_BARE_DATE_WORD_RE = re.compile(r"日期|date", re.I)


def _label_word(text: str, m: re.Match) -> str:
    """The label of a metadata match without the separators after it and without its value window."""
    return re.sub(r"[\s*_:：=-]+$", "", text[m.start():m.start(1)])     # \s: an ideographic space too


def _birth_label(text: str, m: re.Match) -> bool:
    """出生日期, Birth Date, Date of Birth: the metadata match is the date of birth of a person."""
    before = text[max(0, m.start() - 24):m.start()]
    if _BIRTH_BEFORE_RE.search(before) or _BIRTH_AFTER_RE.match(m.group(1)):
        return True
    gap = _BIRTH_GAP_RE.search(before)
    return bool(gap and _BARE_DATE_WORD_RE.fullmatch(_label_word(text, m))
                and not re.search(r"\bof\s+$", before[:gap.start()], re.I))


_VALUE_DATE_START_RE = re.compile(r"(?:19|20)\d{2}|[A-Za-z]{3,9}\.?\s+\d{1,2}\b|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\b|"
                                  r"[A-Za-z]{3,9}\.?,?\s+(?:19|20)\d{2}\b", re.I)


def _value_date(text: str) -> list[str]:
    """The date a label's value is: separators skipped, the value must start with a date and ends at the next
    separator. A value that is not a date (an age, an ID) gives none -- the date of the next field on the line is
    not it."""
    body = re.sub(r"^\s*of[\s_-]+birth\b", "", str(text or ""), flags=re.I)
    body = re.sub(r"^[\s|:：=*_\-]+", "", body)
    if not _VALUE_DATE_START_RE.match(body):
        return []
    return find_dates(re.split(r"\s{2,}|\||[，；;]", body, maxsplit=1)[0])[:1]


def _label_value(rx: re.Pattern, m: re.Match) -> str:
    """The value a metadata label gives: its 55-character window, up to the next label. The window used to run on
    past other labels, and a label with no value of its own took the next field's: "报告日期 未填写 | 出生日期
    1980-05-01" and "Report date: n/a  Date of birth: 1980-05-01" dated the report by the birth date (F10). A table
    cell does not end the value: the label's cell often holds more words than the label (| Date of Issue |
    2024-03-01 |, | 报告日期(Report Date) | ... |), or the cell next to it is empty because the label's cell was merged
    across two columns (an independent review of the first version, which stopped at the next cell)."""
    window = m.group(1)
    nxt = rx.search(window)
    value = window[:nxt.start()] if nxt else window
    for key in _NEXT_FIELD_RE.finditer(value):
        # another field's key (版本:, Approved:) ends the value too, once the label has a value of its own before it
        # (更新日期 n/a  版本: | 2024年3月1日 gave the update label the version's date); "of issue:" in "Date of issue:"
        # is the label's own phrase
        if re.search(r"\w", re.sub(r"\b(?:of|the)\b", "", value[:key.start()], flags=re.I)):
            value = value[:key.start()]
            break
    cells = re.split(r"[|｜]", value)
    if len(cells) > 1 and not find_dates(cells[0]):
        # in a pipe row, the first cell after the label's own that holds anything: an empty one between is the other half
        # of a merged label cell, one with other words is another field's (| 更新日期 |  | 版本 | March 1, 2024 | gave
        # the version's cell to the update label, a fourth review)
        value = cells[0] + "|" + next((c for c in cells[1:] if c.strip()), "")
    return value


_MARKUP_ONLY_RE = re.compile(r"[\s|｜*#>\-•·]*")
# a field's key within a value window: a word after a space or a cell boundary, followed by its colon (版本:, Time:,
# Approved by:); a colon after a digit is a time's
_NEXT_FIELD_RE = re.compile(r"(?:(?<=\s)|(?<=[|｜]))[^\W\d_][^\s:：|｜]{0,15}(?: [^\W\d_][^\s:：|｜]{0,15})?[:：]")
# a cell that holds a field and its value (报告编号：R-001, Revision: B, 姓名：张三): its line is a row of fields, not of
# column heads, and the line under it no row of their values. A colon after a digit is a time's (10:00)
_FIELD_CELL_RE = re.compile(r"[^\d\s][ \t]*[:：][ \t]*\S")
_FIELD_END_RE = re.compile(r"[^\d\s][ \t]*[:：][ \t]*$")
# what a value cell may hold before its date: a weekday, "on" (Monday, March 4, 2024; on 4 March 2024; 周一 2024-03-04)
_DATE_LEAD_RE = re.compile(r"^(?:on\s+|(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\.?,?\s+|[a-z]{3,6}day,?\s+|"
                           r"(?:周|星期|礼拜)[一二三四五六日天][,，]?\s*)", re.I)
# The words of a label's own cell before it, back to a cell boundary, a field's colon, a comma or a number: the
# label run "修订日期 Revision Date", "Last Revised Date", "Update Date" holds the update word the matched "Date" lacks
_RUN_STOP_RE = re.compile(r"[|｜\t\n\u3000:：,，;；。!?！？]| {2,}|\d")
# a short note with a number in brackets right after a word, or one a version left blank, is no word of the label's
# run: This dataset (v2) was updated, 本设备（V2.1）更新日期 (its number or its blank used to end the run and hide the
# subject); a note with no word before it is the subject itself (【供应商资料】更新日期, [Dataset] updated: an independent
# review)
_RUN_NOTE_RE = re.compile(r"(?<=[^\W\d_])\s*[(（\[【](?:[^()（）\[\]【】\n\d]{0,12}\d[^()（）\[\]【】\n]{0,12}|\s*)[)）\]】]")
_CELL_MARKER_RE = re.compile(r"\[[A-Z][A-Z_ ]*:[^\]\n]*\]")
_UPDATE_WORD_RE = re.compile(r"updated?|modified|revised|更新|修订", re.I)
# The words a date label is written with, language-level and not of any domain (report, issue, revised, date, of,
# last ...): an English update word (updated, revised, modified) with only these or a note's qualifier before it in its
# run is a label even with its date right after it (Last Revised Date 2024-06-01, Update Date 2021-11-20)
_DOC_WORDS = (r"updated?|revised|revision|rev|modified|modification|issued?|report|released?|publication|published|"
              r"effective|document|approval|approved")
_LABEL_WORD_EN_RE = re.compile(r"(?:last|dated?|time|of|on|the|" + _DOC_WORDS + r")", re.I)
# what stands between an update word and its date in a note (last updated on March 12, 2024; updated as of ...;
# last modified by Jane Roe on ...; 更新日期为 ...), and the qualifiers a note may open with (Page last updated, This
# policy was last updated, 最近更新时间, 本次修订日期, 文件修订日期)
_UPDATE_CONNECTOR_RE = re.compile(r"^(?:[ \t]*(?:(?:on|at|in|as\s+of|as\s+at)\b|by\s+(?:[^\s,;:]+\s+){0,4}?on\b|"
                                  r"\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|[于为是在]))+", re.I)
# Who an update label is about (Codex's reviews: "this" or 本 may point at anything, This dataset was updated and
# 本设备更新日期 are not the document's). Its subject is the words before the update word in its run, less auxiliaries,
# when (last, most recently, 最近一次, 本次) and label words. The document's own: no subject (Last updated, 更新日期); a
# subject of generic words for a page or file only (Page, Website content, The document, 文件, 网页, 报告); or "this" and
# then words ending in a word for a written document (This Privacy Policy, This Notice of Privacy Practices), 本 and at
# most four characters ending in one (本标准, 本技术规范, 本指引, 本页), a version only right after this or 本 (This
# version, 本版本, not 本设备版本 or This device's firmware version). Nothing here takes more than the old reading did:
# these, 此 and a longer name after 本 point back at what the text just named (These regulations, 此合同, 本项目施工合同),
# and a bare document word or one after "the" may be another's (the policy, the standard, 合同: an audit or a test report
# cites them; an independent review). No list of other subjects: a supplier's, a device's or a dataset's update is
# whatever does not name the document
_GENERIC_NOUN_EN_RE = re.compile(r"page|pages|webpage|content|article|site|website|documents?|file|report|publication",
                                 re.I)
_SELF_NOUN_EN_RE = re.compile(r"page|pages|webpage|content|article|site|website|documents?|documentation|docs|file|"
                              r"report|publication|text|post|standard|manual|guide|guidance|guidelines?|handbook|"
                              r"notice|policy|policies|statement|specification|spec|paper|form|terms|agreement|"
                              r"procedure|instructions?|faqs?|memo|readme|tutorial|leaflet|datasheet|sheet|brochure|"
                              r"booklet|bulletin|newsletter|whitepaper|sop|code|charter|plan|protocol|contract|"
                              r"licen[cs]e|regulations?|rules|notes|book|chapter|section|slides|presentation|minutes|"
                              r"agenda|proposal|summary|overview|addendum|appendix|annex|disclaimer|outline|"
                              r"checklist|syllabus|worksheet|handout|digest|course|lesson", re.I)
_VERSION_NOUN_EN_RE = re.compile(r"version|edition|revision", re.I)
_SELF_LEAD_EN_RE = re.compile(r"this", re.I)
_UPDATE_FILLER_EN_RE = re.compile(r"the|was|is|are|has|have|had|been|were|being|and|most|recently|recent|latest|first|"
                                  r"also|last|web|online", re.I)
_GENERIC_NOUN_ZH = r"文件|文档|页面|网页|网站|首页|主页|报告"
_SELF_NOUN_ZH = (r"报告书?|报表|标准|文件|文档|文本|文章|内容|页面|网页|网站|规范|指南|指引|手册|说明书|说明|办法|制度|政策|"
                 r"通知|通告|公告|规程|规定|规则|准则|守则|导则|细则|条例|须知|方案|章程|协议书?|合同书?|条款|声明|清单|目录|"
                 r"白皮书|论文|纪要|简报|意见书?|决定|公约|表格|申请表|登记表|一览表|文书|计划|预案|教程|名单|台账|档案|"
                 r"指导书|任务书|建议书|申请书|证书|教材|课件|讲义|大纲|提纲|流程|周报|月报|季报|年报|日报|简介")
_SELF_ZH_RE = re.compile(rf"(?:{_GENERIC_NOUN_ZH})*|本(?:[文页版表书章节篇期]|版本)?|"
                         rf"本(?=[^\W\d_]{{1,4}}$)[^\W\d_]*?(?:{_SELF_NOUN_ZH})")
# when, and which edition: 上次 (the one before) is not among them
_UPDATE_WHEN_ZH_RE = re.compile(r"本次|最近|最后|最新|第?[一二三四五六七八九十\d]*次|第[一二三四五六七八九十\d]+版")
_LABEL_WORD_ZH_RE = re.compile(r"更新|修订|发布|签发|实施|生效|日期|时间")


def _self_subject(before: str) -> bool:
    """The words before an update word in its run name the document itself, or nothing (see _GENERIC_NOUN_EN_RE)."""
    before = re.sub(r"['’]s\b", "", before)
    english = [w for w in _words(before) if w.isascii()]
    lead = bool(english) and _SELF_LEAD_EN_RE.fullmatch(english[0]) is not None
    words = [w.lower() for w in english if not (_SELF_LEAD_EN_RE.fullmatch(w) or _UPDATE_FILLER_EN_RE.fullmatch(w)
                                                or (_LABEL_WORD_EN_RE.fullmatch(w) and w.lower() != "of"
                                                    and not _SELF_NOUN_EN_RE.fullmatch(w)))]
    # the head of "X of Y" is X (These Terms of Use, This Notice of Privacy Practices)
    phrase = words[:words.index("of")] if "of" in words else words
    if [w for w in words if w != "of"]:
        if not phrase:
            return False
        if lead:
            head = phrase[-1]
            if not (_SELF_NOUN_EN_RE.fullmatch(head) or (_VERSION_NOUN_EN_RE.fullmatch(head) and len(phrase) == 1)):
                return False
        elif not all(_GENERIC_NOUN_EN_RE.fullmatch(w) for w in words if w != "of"):
            return False
    chinese = "".join(w for w in _words(before) if not w.isascii())
    chinese = re.sub(r"的$", "", _LABEL_WORD_ZH_RE.sub("", _UPDATE_WHEN_ZH_RE.sub("", chinese)))
    return _SELF_ZH_RE.fullmatch(chinese) is not None


def _label_run(text: str, m: re.Match) -> str:
    """The label's words with the words of its own cell before it, back to a cell boundary, a field's colon, a comma or
    a number (_RUN_STOP_RE), a short note in brackets after a word left out (_RUN_NOTE_RE): the label run "修订日期
    Revision Date", "Last Revised Date", "Update Date" holds the update word the matched "Date" lacks."""
    line_start = text.rfind("\n", 0, m.start()) + 1
    # a parser's cell marker ([COLS: 项目 / 内容] before a merged label cell) is no word of the label's
    before = _RUN_NOTE_RE.sub("", _CELL_MARKER_RE.sub(" ", text[line_start:m.start()]))
    cut = [x.end() for x in _RUN_STOP_RE.finditer(before)]
    return (before[cut[-1] if cut else 0:] + _label_word(text, m)).strip()


def _words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z]+|[\u4e00-\u9fff]+", s)


def _update_owner(text: str, m: re.Match) -> str | None:
    """Whose update a metadata label is (updated, revised, 更新, 修订 in the words of its run): "self" for the document's
    own (its subject the document, see _self_subject, and written as a label: a separator or a cell gap after it, or its
    date after it, past on, at, in, as of, by ... on, 于, 为), "other" for any other (a subject not confirmed as the
    document's, or an update word in a sentence), None for a label without one. "修订日期 Revision Date：", "| 修订日期
    （Revision Date） | ... |", "Last Revised Date:", "Update Date 2021-11-20" (a third review), "Updated June 2024",
    "Page last updated 12 March 2024", "This Privacy Policy was last updated on March 12, 2024", "最近更新时间
    2024-06-01" (a fourth review) are the document's. "Dataset updated: ...", "This dataset was updated: ...",
    "供应商资料更新日期", "本设备更新日期", "数据更新日期" (Codex's reviews), "Finding 1: The policy was last updated on ...",
    "the edition revised 2019-05-01", "These regulations were last revised ..." (an independent review) are another's;
    "This update replaces the bulletin of 2023-11-15" is a sentence."""
    run, word = _label_run(text, m), _label_word(text, m)
    if not _UPDATE_WORD_RE.search(run):
        return None
    before = run[:len(run) - len(word)] if run.endswith(word) else run
    if not _self_subject(before):
        return "other"
    after = text[m.start() + len(word):]
    # a separator or a cell gap after it, a short note in brackets between (Revised (v2): ...)
    if re.match(r" ?(?:[(（][^)）\n]{0,24}[)）])? ?[)）\]】]?(?: *[:：=|｜]|[\t\n\u3000]| {2,}| *$)", after):
        return "self"
    after = _UPDATE_CONNECTOR_RE.sub("", after, count=1).lstrip(" \t*_:：=-)）]】|｜")
    if _VALUE_DATE_START_RE.match(after):
        return "self"
    # a label opening its run or a Chinese label noun (修订日期 二〇二四年六月一日 2024-06-01): its date anywhere after it
    words = [w for w in _words(before) if w.isascii()]
    return "self" if (not words or re.search(r"更新|修订", run)) and find_dates(m.group(1)) else "other"


# The report's own date, the label an update not confirmed as the document's gives way to (Codex's re-checks: where
# attribution is unclear and an explicit report date competes, the report date wins). The whole field, from the words of
# the label's cell before it to its date, says nothing but the report's date: Report Date, Date of report, 报告日期 or
# 报告时间 (Report Time, Report's Date, 报告的日期, Date of this report), with This, 本, 本次 or 本期 right before it,
# and nothing else but words of a date label, of the report's own date and of its state, as a translation, a second
# name or a note has them (报告日期 Date of Issue, Date of Issue 报告日期, 报告日期（签发日期）, Report Date (final),
# Report Date/Time), a format or a time zone (YYYY-MM-DD, UTC, 北京时间), a weekday, a word leading to the date (on, as
# of, 为), and after its separator a date in Chinese numerals. A field that says more keeps its place by position:
# another event or thing (Report due date, 报告所引合同生效日期, Report Date Requested, Report Date (Due), 报告时间段, a
# date "no later than": Codex's re-check of a first version that read only the words before the report word, and an
# independent review of the next), another report (Next report date, Last report date, 上次报告日期, 最近报告日期, Test
# report date), a remark (报告日期（注：以盖章为准）), and so does a column head at the end of a row of heads, whose
# date under it may be another column's. A number before the label's words ends its run, as for an update label:
# 报告编号 R-001 报告日期 and Phase 1 Report Date are read alike. Nothing else outranks such an update: a bare Date
# field is a log's entry as often as the document's, issue, publication, approval and effective dates are an item's on
# a catalogue, a leaflet or a profile (an independent review)
_REPORT_DATE_RE = re.compile(r"\breport(?:['’]s)?[ \t_-]*(?:date|time)\b|\bdate[ \t]+of[ \t]+(?:this[ \t]+)?report\b|"
                             r"[报報]告[ \t]*的?[ \t]*(?:日期|时间|時間)", re.I)
_FIELD_SELF = {"this", "本", "本次", "本期"}
# the words of a date label and of the report's own date, which a translation or a second name may be made of (报告日期
# Date of Issue, Date of Issue 报告日期, 签发日期 Report Date, 报告日期（签发日期）), and the words of the report's state
# a note may add (Report Date (final), 报告日期（最终版）)
_FIELD_NAME_WORDS = {"date", "dated", "time", "of", "and", "this", "report", "issue", "issued", "publication",
                     "published", "release", "released", "reporting", "reported", "日期", "时间", "時間", "签发", "簽發",
                     "发布", "發布", "發佈", "出具", "编制", "編製", "及", "和", "与", "與", "即"}
_FIELD_STATE_WORDS = {"final", "draft", "revised", "updated", "amended", "official", "signed", "approved", "终版", "終版",
                      "终稿", "終稿", "定稿", "最终", "最終", "最终版", "最終版", "最终稿", "最終稿", "正式", "正式版", "修订",
                      "修訂", "修订版", "修訂版", "草稿", "更新", "签署", "簽署", "签字", "簽字", "批准", "盖章", "蓋章"}
_FIELD_WORDS = _FIELD_NAME_WORDS | _FIELD_STATE_WORDS
_FIELD_FORMAT = {"yyyy", "yy", "mm", "dd", "hh", "yyyymmdd", "ymd", "dmy", "mdy", "y", "m", "d", "iso", "gregorian",
                 "utc", "gmt", "z", "edt", "cst", "cdt", "mst", "mdt", "pst", "pdt", "bst", "cet", "cest", "eet",
                 "eest", "wet", "ist", "jst", "kst", "hkt", "sgt", "aest", "aedt", "local", "zone", "in", "h", "北京",
                 "当地", "當地", "时区", "時區", "东八区", "東八區", "标准时间", "標準時間", "中国标准时间", "中國標準時間",
                 "公历", "公曆", "阳历", "陽曆", "小时", "小時", "小时制", "小時制", "年", "月", "日", "时", "時", "分", "秒"}
_FIELD_LEAD = {"on", "at", "as", "is", "于", "为", "為", "是", "在"}         # a word leading to the date
_FIELD_WEEKDAYS = {"mon", "monday", "tue", "tues", "tuesday", "wed", "weds", "wednesday", "thu", "thur", "thurs",
                   "thursday", "fri", "friday", "sat", "saturday", "sun", "sunday"}
_FIELD_WEEKDAY_RE = re.compile(r"(?:周|星期|礼拜|禮拜)[一二三四五六日天]")
_FIELD_CN_DATE_RE = re.compile(r"[〇○零一二三四五六七八九十]{1,4}[年月日号號]")
_FIELD_EDITION_RE = re.compile(r"第[一二三四五六七八九十\d]{1,3}[版稿]")      # which edition of the report: its state
_FIELD_TOKEN_RE = re.compile(r"[A-Za-z]+|" + "|".join(sorted((w for w in _FIELD_SELF | _FIELD_WORDS | _FIELD_FORMAT |
                                                             _FIELD_LEAD if not w.isascii() and len(w) > 1),
                                                            key=lambda w: (-len(w), w)))
                             + "|" + _FIELD_WEEKDAY_RE.pattern + "|" + _FIELD_CN_DATE_RE.pattern
                             + "|" + _FIELD_EDITION_RE.pattern
                             + r"|[\u4e00-\u9fff]|[^\W\d_]")
_FIELD_SEPARATOR_RE = re.compile(r"[:：=|｜\t\n]| {2,}|(?<=\s)[—–-](?=\s)")    # a dash between spaces too
# the markup a cell or a line carries (<br> for a line break in a cell, <sup>, <span ...>): no word of the field's
_FIELD_TAG_RE = re.compile(r"</?(?:br|sup|sub|span|b|i|u|em|strong|small|big|font|p|div|td|th|tr|a)\b[^<>\n]{0,40}>",
                           re.I)
# a list's number or letter at the start of a line or a field (1., 3.2, (2), A., Ⅱ., 一、): no word of the field
_FIELD_LIST_RE = re.compile(r"^[\s*#>•·-]*[(（]?(?:\d{1,3}(?:\.\d{1,3})*|[A-Za-z]|[IVXivxⅠ-Ⅻ]{1,4}|[一二三四五六七八九十]{1,3})"
                            r"[)）.、．]\s*")


def _first_separator(s: str) -> int | None:
    """Where the first separator outside brackets ends in s (a note's own colon is not the field's)."""
    depth = 0
    for i, ch in enumerate(s):
        if ch in "([{（【〔<":
            depth += 1
        elif ch in ")]}）】〕>":
            depth = max(0, depth - 1)
        elif depth == 0:
            sep = _FIELD_SEPARATOR_RE.match(s, i)
            if sep:
                return sep.end()
    return None


def _report_field(field: str) -> bool:
    """The words of a label's field are the report's own date and nothing else (see _REPORT_DATE_RE). Known markup
    (<br> in a cell) and non-breaking spaces are spaces; full-width letters are read as letters; a list's number or
    letter before it (A., Ⅱ., 一、) is no word of the field."""
    field = unicodedata.normalize("NFKC", _FIELD_TAG_RE.sub(" ", field).replace("\u3000", "\t"))
    field = _FIELD_LIST_RE.sub("", field, count=1)
    first = _REPORT_DATE_RE.search(field)
    if first is None:
        return False
    lead = [t.lower() for t in _FIELD_TOKEN_RE.findall(field[:first.start()])]
    cjk = not first.group().isascii()
    # before it: This or 本 in its own script, or a translation in the other one (Date of Issue 报告日期)
    if lead and not ((len(lead) == 1 and lead[0] in _FIELD_SELF and lead[0].isascii() != cjk)
                     or all(t in _FIELD_NAME_WORDS and t.isascii() == cjk for t in lead)):
        return False

    def words(part: str) -> list[str]:
        pieces = [[t.lower() for t in _FIELD_TOKEN_RE.findall(p)] for p in _REPORT_DATE_RE.split(part)]
        for i in range(len(pieces) - 1):
            if pieces[i] and pieces[i][-1] in _FIELD_SELF:
                pieces[i] = pieces[i][:-1]      # 本 or This right before the next one (Date of this report 本报告日期)
        return [t for ws in pieces for t in ws]

    def plain(t: str) -> bool:
        return t in _FIELD_WORDS or t in _FIELD_FORMAT or _FIELD_EDITION_RE.fullmatch(t) is not None

    def leading(t: str) -> bool:
        return t in _FIELD_LEAD or t in _FIELD_WEEKDAYS or _FIELD_WEEKDAY_RE.fullmatch(t) is not None
    tail = field[first.end():]
    cut = _first_separator(tail)
    if cut is None:     # no separator: all of it leads to the date (报告日期为2024年8月1日, Report Date Thursday 1 August)
        return all(plain(t) or leading(t) or _FIELD_CN_DATE_RE.fullmatch(t) for t in words(tail))
    # before the separator the field itself one word leading to the date at most (报告日期为：, Report Date on:, not
    # 报告时间在于：), and a weekday (Report Date Thursday  1 August 2024); only the value holds a date in Chinese numerals
    # (报告日期一年： is no such field)
    inside, outside = _bracketed(tail[:cut])
    out = words(outside)
    return (all(plain(t) or leading(t) for t in words(inside) + out) and sum(t in _FIELD_LEAD for t in out) <= 1
            and all(plain(t) or leading(t) or _FIELD_CN_DATE_RE.fullmatch(t) for t in words(tail[cut:])))


def _bracketed(s: str) -> tuple[str, str]:
    """The parts of s inside brackets and outside them, each joined by spaces."""
    inside, outside, depth = [], [], 0
    for ch in s:
        if ch in "([{（【〔<":
            depth += 1
            ch = " "
        elif ch in ")]}）】〕>":
            depth = max(0, depth - 1)
            ch = " "
        (inside if depth else outside).append(ch)
    return "".join(inside), "".join(outside)


def _document_label(text: str, m: re.Match) -> bool:
    """The metadata label is the report's own date: its field, from the words of its cell before it to its date, is
    the report's date and says nothing else (see _REPORT_DATE_RE)."""
    line_start = text.rfind("\n", 0, m.start()) + 1
    before = _RUN_NOTE_RE.sub("", _CELL_MARKER_RE.sub(" ", text[line_start:m.start()]))
    if "\n" in text[m.start():m.start(1)] and _RUN_STOP_RE.search(_FIELD_LIST_RE.sub("", before, count=1)):
        return False            # a label ending its line after more than its own words: a column head over its date
    value = m.group(1)
    at = next((a for a, _, _ in _date_spans(value)), len(value))
    return _report_field(_label_run(text, m) + text[m.start() + len(_label_word(text, m)):m.start(1)] + value[:at])


_CELL_GAP_RE = re.compile(r"\t+| {2,}|\u3000+")
_SEPARATOR_ROW_RE = re.compile(r"[\s|｜:\-—=+]+")


def _cells(line: str) -> list[tuple[int, int]]:
    """(start, end) of the cells of one line: at | or ｜ when the line has them (empty inner cells kept, the row's
    outer borders dropped), else at tabs or runs of two spaces or more."""
    if "|" in line or "｜" in line:
        bounds = [-1] + [i for i, ch in enumerate(line) if ch in "|｜"] + [len(line)]
        cells = [(a + 1, b) for a, b in zip(bounds, bounds[1:])]
        if cells and not line[cells[0][0]:cells[0][1]].strip():
            cells = cells[1:]
        if cells and not line[cells[-1][0]:cells[-1][1]].strip():
            cells = cells[:-1]
        return cells
    inside = [(a, b) for a, b, _ in _date_spans(line)]      # a date taken from a PDF has runs of spaces in it
    out, pos = [], 0
    for m in _CELL_GAP_RE.finditer(line):
        if any(a < m.start() and m.end() < b for a, b in inside):
            continue
        if line[pos:m.start()].strip():
            out.append((pos, m.start()))
        pos = m.end()
    if line[pos:].strip():
        out.append((pos, len(line)))
    return out


def _column_value(text: str, at: int, shape: str | None = None) -> str | None:
    """The cell under position at (a date-of-birth head), when its line is a row of column heads: the line holds no
    date and the next line
    that is not a separator holds as many cells (报告日期    出生日期 / 2024-03-01    1980-05-01, a checkup report's
    姓名  性别  年龄  出生日期  体检日期 over its values). None for any other line. shape: the same text before
    versions were blanked out (without_versions), which the cells are read from; the value is read from text."""
    shape = text if shape is None else shape
    ls = text.rfind("\n", 0, at) + 1
    le = text.find("\n", at)
    le = len(text) if le < 0 else le
    head = shape[ls:le]
    if find_dates(text[ls:le]):
        return None
    starts, offset = [], le + 1
    for ln in shape[le + 1:].splitlines(keepends=True):
        if not ln.strip() and starts:
            break                    # a blank line ends the table: the head of a second table is no row of this one
        if ln.strip() and not _SEPARATOR_ROW_RE.fullmatch(ln.rstrip("\r\n")):
            starts.append((offset, ln.rstrip("\r\n")))
        offset += len(ln)
        if len(starts) == 2:
            break
    if not starts:
        return None
    row_start, following = starts[0]
    rows = [r for _, r in starts]
    heads, values = _cells(head), _cells(following)
    if len(heads) < 2 or len(heads) != len(values):
        return None
    # fields with their values on both lines (报告编号：R-001    报告日期：见封面 over 姓名：张三    出生日期：1980-05-01) are
    # no heads over values: read by column, the report date took the birth date (an independent review)
    if any(_FIELD_CELL_RE.search(line[a:b]) for line, cells in ((head, heads), (following, values)) for a, b in cells):
        return None
    # a form: one row of values under the heads. Under the heads of a table of many rows (a revision history), the first
    # row is one of many, often the oldest, not the document's. A second row is told by its cells or by a date of its
    # own: a description cell with a run of spaces or a pipe in it gives it more cells (a second review). A line of a
    # different kind (a field line under a pipe table, a pipe table under a text one) is no row of the table
    if len(rows) > 1:
        second = rows[1]
        same_kind = ("|" in head or "｜" in head) == ("|" in second or "｜" in second)
        cells = len(_cells(second))
        if same_kind and (cells == len(heads) or (find_dates(second) and cells >= 2)):
            return None
    index = next((i for i, (a, b) in enumerate(heads) if a <= at - ls < b), None)
    if index is None:
        return None
    a, b = values[index]
    return text[row_start + a:row_start + b]


def _width(s: str) -> int:
    """Display columns of s: an East Asian wide or full-width character takes two, as a table is aligned on screen."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _nearest_date(line: str, column: int) -> list[str]:
    """The date of a line that stands nearest to a display column, for a head over a line whose cells do not line up
    with the heads (Exam date / Date of birth over 2024-03-01 / 1980-05-01). Two dates as near as each other give
    none: which one the head stands over cannot be told. Counted in characters, 报告日期 出生日期 over
    2024-03-01    1980-05-01 tied and took the report date as the birth date (an independent review)."""
    # a date that is another field's value (Exam: 2024-03-01) is not the one the head stands over
    near = [(abs(_width(line[:a]) - column), value) for a, _, value in _date_spans(line)
            if not _FIELD_END_RE.search(line[:a])]
    if not near:
        return []
    best = min(d for d, _ in near)
    values = {v for d, v in near if d == best}
    return [values.pop()] if len(values) == 1 else []


def _read_until(rx: re.Pattern, text: str, start: int, end: int) -> int:
    """Where the value windows of the labels between start and end reach, counting only the labels the old search read:
    it skipped a label inside the window of one it had read (and a date-of-birth label never stopped it). Three labels
    on a line, Issued by: ...    Date: see cover    Revised by: ...    Date: over the date, left the last one free in the
    old search; a gate counting every label held it (a third review)."""
    reach = start
    for x in _labels_from(rx, text, start, end):
        full = rx.match(text, x.start())
        if x.start() >= reach and full is not None and not _birth_label(text, full):
            reach = full.end()
    return reach


def _labels_from(rx: re.Pattern, text: str, start: int, end: int) -> Iterable[re.Match]:
    """Every label of rx between start and end, one inside another's window too."""
    pos = start
    while pos < end:
        m = rx.search(text, pos, end)
        if m is None:
            return
        yield m
        pos = max(m.start(1), m.start() + 1)


def _metadata_matches(rx: re.Pattern, text: str, personal: set[str],
                      shape: str | None = None) -> Iterable[tuple[re.Match, str]]:
    """(match, value) for the metadata labels of rx in text, value as _label_value reads it, except that a
    date-of-birth label is skipped and its date goes into personal, so no later fallback picks it up as the
    document's date. The search goes on right after each label, so a label inside another's value window is seen
    too: in a form written on one line that window holds the next label (| 出生日期 | 1980-05-01 | 报告日期 |
    2024-03-02 |, 日期 | 报告日期 2024-03-02).

    Where a label's value stands: after it; when the label ends its line, on the next line, as before, unless a label
    the old search read on its line holds it in its value window (that search skipped the labels inside a window; a
    date-of-birth label never stopped it). Such a held label heads a column that does not line up with the next line:
    the first date there may be another column's, so it gives no value. A date-of-birth label takes the cell under it
    on a row of column heads (_column_value), else the date of the next line that stands nearest to it, as personal
    (_nearest_date; an independent review: a birth label ending its header line took the report date of the value
    row). A label far from the one before it on its line is not held: Issued by: <a long name>    Date: over the date
    (a second review)."""
    pos = 0
    while pos <= len(text):
        m = rx.search(text, pos)
        if m is None:
            break
        pos = max(m.start(1), m.start() + 1)
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_before = text[line_start:m.start()]
        own_line = bool(_MARKUP_ONLY_RE.fullmatch(_BIRTH_TAIL_RE.sub("", line_before)))
        held = m.start() < _read_until(rx, text, line_start, m.start())
        next_line = "\n" in text[m.start():m.start(1)]       # the label ends its line, its window starts on the next
        if _birth_label(text, m):
            at = _width(line_before)                        # the label's display column, for _nearest_date
            column = _column_value(text, m.start(), shape)
            if column is not None and not _VALUE_DATE_START_RE.match(_DATE_LEAD_RE.sub("", column.strip(" \t|｜:：=*_-"))):
                column = ""                                 # a cell under a head is a value, not a sentence with a date
            if column is not None:
                dates = find_dates(column)[:1]
            elif next_line:
                value_line = text[m.start(1):].split("\n", 1)[0]
                dates = _value_date(value_line) if own_line else _nearest_date(value_line, at)
            elif not _BIRTH_AFTER_RE.sub("", m.group(1), count=1).strip(" \t|:：=*_-"):
                # the label ends its line after its own words (Date of Birth): the same, from the next line
                following = [line for line in text[m.end():].splitlines() if line.strip()]
                dates = (_value_date(following[0]) if own_line else _nearest_date(following[0], at)) if following else []
            else:
                dates = _value_date(m.group(1))
            personal.update(dates)
            continue
        value = _label_value(rx, m) if not held or not next_line or own_line else ""
        if next_line and not own_line and value and personal:
            # A head ending a row of heads reads the line under it, its first date, as the old reading did -- but never a
            # date a date-of-birth head of the row owns, unless it is also the date under this head: a checkup report's
            # 体检日期 after 出生日期 took the date of birth. Reading each head's own column instead let one-row tables of
            # an item (报名截止, 生效日期, Mfg. Date, a revision row) date the document over its own label, and lost a
            # row's first label (second to fourth reviews)
            own = _column_value(text, m.start(), shape)
            mine = set(find_dates(own)[:1]) if own else set()
            value = " ".join(d for d in find_dates(value) if d not in personal or d in mine)
        yield m, value


def document_axis(rel_path: str, head_text: str = "", *, kind: str = "auto") -> dict[str, str]:
    """文档的轴值。返回 {"kind": date|version|none, "value": ..., "date": ..., "version": ...}。
    日期:文件名里的(2024体检报告 → 2024;料号里夹着的四位数不算,见 name_date)优先于首页里的
    (首页给出更精确的日期时用首页的补全);
    首页正文只认写到月或日的日期 —— 正文里单独一个四位数(1920 像素、2048 个 token、2023 个员工、「从 1988 年到 2023 年」)
    多半不是这份文档的日期,认了就成了全文事实的有效期,取不到宁可记空;
    版本:首页开头的 Rev / Version;kind=auto 时有日期取日期,只有版本取版本,都没有记 none。"""
    name = str(rel_path or "").rsplit("/", 1)[-1]
    head = str(head_text or "")[:1500]
    from_name = name_date(name)
    limit = date.today().year + 1
    # A date in a URL, example or table row does not date the document. Explicit
    # revision/publication metadata wins over dates mentioned in the narrative.
    clean = re.sub(r"https?://[^\s<>\"']+", "", head)
    # one line break for all: the labels and the rows of heads are read line by line, and a form feed or CRLF between
    # a row of heads and its values left them on one line for some steps and on two for others (a second review)
    clean = re.sub(r"\r\n?|[\v\f\x1c-\x1e\x85\u2028\u2029]", "\n", clean)
    clean = re.sub(r"```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)", "", clean, flags=re.S)
    from ..parsers.code_symbols import language_for
    if name.lower().endswith((".py", ".sql", ".nf", ".wdl")) or language_for(name):
        clean = "\n".join(line for line in clean.splitlines() if re.match(r"\s*(?:#|//|/\*|\*|--)", line))
    # A number written as a version on the first page (Version 2025, Rev 2024.10) is not a date candidate either; a
    # release date written apart from it stays one
    shape = clean                         # the line and cell structure, before the versions are blanked out
    clean = without_versions(clean)
    metadata = re.compile(
        r"(?:\b(?:last[ _-]+)?(?:updated?|modified|revised|published|issued|date)\b|"
        r"更新时间|更新日期|修订日期|发布日期|发布于|报告时间|报告日期|检查日期|日期)"
        r"\s*[*_:：=-]*\s*(.{0,55})", re.I)
    # A date of birth is labelled with the generic date / 日期 too, but it belongs to a person, never to the
    # document: it used to date documents that had no date of their own (F10). Every other label stays as it was
    personal: set[str] = set()          # dates of birth found under their labels: never the document's date
    # The document's own update first, read from its own label run: its window may hold the next label, and Effective
    # Date | 2023-02-01 | ... | Revised | 2024-06-01 took the revision's place (a second review). Then by position,
    # column heads and labels alike: putting the heads last gave a report date under its head away to a later sampling
    # date (a third review); the heads that would date the report by its item give no date at all (_metadata_matches).
    # An update not confirmed as the document's (another subject's, or an update word in a sentence) goes by position,
    # but where it would date the document the first label of the report's own date with a date wins instead (This
    # dataset was updated ... above Report Date, 本设备更新日期 above 报告日期: Codex's re-check). On a page without one it
    # keeps its place: putting these updates after every label gave a roster or a ledger an item's date, putting them
    # first gave them dates the label check does not know (Revision Date, 打印日期), and giving way to more labels than
    # the report's gave them a log entry's or an item's (an independent review)
    found = [(_update_owner(clean, m), m, value) for m, value in _metadata_matches(metadata, clean, personal, shape)]

    def usable(value: str) -> bool:
        return any(len(d) > 4 and int(d[:4]) <= limit for d in find_dates(value)[:1])
    ranked = sorted(found, key=lambda t: (t[0] != "self", t[1].start()))
    first = next((i for i, t in enumerate(ranked) if usable(t[2])), None)
    if first is not None and ranked[first][0] == "other":
        own = next((i for i in range(first + 1, len(ranked)) if ranked[i][0] is None and usable(ranked[i][2])
                    and _document_label(clean, ranked[i][1])), None)
        if own is not None:
            ranked.insert(first, ranked.pop(own))
    matches = [(m, value) for _, m, value in ranked]
    # (a labelled date equal to the birth date is still the document's: a record made on the day of birth)
    explicit = [d for _, value in matches for d in find_dates(value)[:1]]
    structured = name.lower().endswith((".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl", ".xml", ".xsd",
                                       ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".ipynb"))
    candidates = explicit if not structured else []
    if not candidates and not structured:
        # Publication bylines are document metadata even without a "Date:"
        # label. Restrict this fallback to short leading attribution lines.
        leading = [line.strip() for line in clean.splitlines() if line.strip()][:8]
        candidates = [d for line in leading if len(line) <= 180
                      and re.match(r"^(?:原创|作者|撰文|By\b|Author\b|Posted\b)", line, re.I)
                      for d in find_dates(line) if len(d) == 10 and d not in personal]
    if not candidates and not structured:
        # Undated prose may have a standalone date heading. A filename year may
        # be completed by a matching source date, without borrowing another year.
        candidates = [d for d in find_dates(clean) if from_name and d.startswith(from_name) and d not in personal]
        if not candidates:
            for line in clean.splitlines():
                line = line.strip().lstrip("#* ")
                if re.match(r"(?:19|20)\d{2}[-/.年]", line) and not set(find_dates(line)[:1]) & personal:
                    candidates = find_dates(line)[:1]
                    break
    head_dates = [d for d in candidates if len(d) > 4 and int(d[:4]) <= limit]
    head_date = head_dates[0] if head_dates else None
    date_value = from_name or ""
    if from_name and head_date and head_date.startswith(from_name) and len(head_date) > len(from_name):
        date_value = head_date          # 文件名只有年份,首页有整日期,且是同一年
    elif not from_name and head_date:
        date_value = head_date
    versions = find_versions(name, name=True) or document_versions(head)
    version_value = versions[0] if versions else ""
    wanted = str(kind or "auto").lower()
    if wanted == "date":
        chosen = ("date", date_value) if date_value else ("none", "")
    elif wanted == "version":
        chosen = ("version", version_value) if version_value else (("date", date_value) if date_value else ("none", ""))
    else:
        chosen = ("date", date_value) if date_value else (("version", version_value) if version_value else ("none", ""))
    return {"kind": chosen[0], "value": chosen[1], "date": date_value, "version": version_value}


def axis_value_kind(value: Any) -> str:
    """Whether an axis value is a date or a version (an empty string for an empty value). In a KB whose profile
    is version, documents without a version number get a date axis value, and validity periods the model copies
    from the text are dates as well: both kinds coexist in one KB. Dates and versions have no order between
    them, so each kind can only be sorted on its own."""
    s = str(value or "")
    if not s:
        return ""
    return "date" if _ISO_RE.match(s) or _YEAR_RE.fullmatch(s) else "version"


def axis_sort_key(value: Any) -> tuple:
    """Sort key by axis value: dates lexicographically (ISO prefixes are ordered); versions by natural numeric
    segments; empty values last.
    Dates sort before versions only to keep the sort stable, not to mean earlier; code that compares order
    separates the two by axis_value_kind first."""
    s = str(value or "")
    kind = axis_value_kind(s)
    if not kind:
        return (2, ())
    if kind == "date":
        return (0, (s,))
    parts = tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in re.findall(r"\d+|[A-Za-z*]+", s))
    return (1, parts)


# ── Time window in a question ──────────────────────────────────────────────────

_RANGE_CJK_RE = re.compile(r"(?P<a>(?:19|20)\d{2})\s*年?\s*(?:到|至|—|-|~|～)\s*(?P<b>(?:19|20)\d{2})\s*年?")
_RANGE_EN_RE = re.compile(r"\b(?:from\s+)?(?P<a>(?:19|20)\d{2})\s*(?:to|-|–|through)\s*(?P<b>(?:19|20)\d{2})\b", re.IGNORECASE)
_RECENT_RE = re.compile(r"(?:这|近|最近|过去|前)\s*(?P<n>[一二两三四五六七八九十\d]+)\s*年|(?:last|past|recent)\s+(?P<en>\d+|two|three|four|five)\s+years?", re.IGNORECASE)
_CJK_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_EN_NUM = {"two": 2, "three": 3, "four": 4, "five": 5}
_SINCE_RE = re.compile(r"(?:自|从)\s*(?P<y>(?:19|20)\d{2})\s*年?\s*(?:以来|起|开始)?|\bsince\s+(?P<ey>(?:19|20)\d{2})\b", re.IGNORECASE)


def question_time_window(question: str, *, today: date | None = None) -> dict[str, str] | None:
    """A time expression in a question -> {"from": YYYY, "to": YYYY, "text": the original wording}.
    "these two years" / "the last two years" / "the last three years" / "the past five years" = counting back
    from and including this year; this year, last year, the year before last; 2024 to 2026; since 2023; a bare
    "2024" = that year. Returns None when there is none."""
    q = str(question or "")
    now = today or date.today()
    m = _RANGE_CJK_RE.search(q) or _RANGE_EN_RE.search(q)
    if m:
        a, b = sorted((m.group("a"), m.group("b")))
        return {"from": a, "to": b, "text": m.group(0)}
    m = _RECENT_RE.search(q)
    if m:
        raw = m.group("n") or m.group("en") or ""
        n = _CJK_NUM.get(raw) or _EN_NUM.get(raw.lower()) or (int(raw) if raw.isdigit() else 0)
        if n > 0:
            return {"from": str(now.year - n + 1), "to": str(now.year), "text": m.group(0)}
    m = _SINCE_RE.search(q)
    if m:
        y = m.group("y") or m.group("ey")
        return {"from": y, "to": str(now.year), "text": m.group(0)}
    if re.search(r"今年|this\s+year", q, re.IGNORECASE):
        return {"from": str(now.year), "to": str(now.year), "text": "今年"}
    if re.search(r"去年|last\s+year", q, re.IGNORECASE):
        return {"from": str(now.year - 1), "to": str(now.year - 1), "text": "去年"}
    if re.search(r"前年", q):
        return {"from": str(now.year - 2), "to": str(now.year - 2), "text": "前年"}
    years = [y for y in find_dates(q) if len(y) >= 4]
    if years:
        ys = sorted({y[:4] for y in years})
        return {"from": ys[0], "to": ys[-1], "text": ", ".join(years)}
    return None


def in_window(value: Any, window: dict[str, str] | None) -> bool:
    """Whether an axis value (ISO date or year) falls inside the time window; with no window, or a value that is
    not a date, it counts as inside (no filtering, only weighting)."""
    if not window:
        return True
    s = str(value or "")
    if not s or not (_ISO_RE.match(s) or _YEAR_RE.fullmatch(s)):
        return True
    return str(window.get("from") or "0000") <= s[:4] <= str(window.get("to") or "9999")


def axis_for_units(units: Iterable[Any], *, kind: str = "auto", chunks: Iterable[Any] | None = None) -> dict[str, dict[str, str]]:
    """Axis value per document: the text of each document's earliest unit serves as its first page. Returns
    {doc_id: document_axis(...)}. chunks: the build's chunks; with them, a code chunk of that unit is left out of the
    first page, as the parse marked it (block_type code), unless the parse marked every chunk of the document code:
    then the file is code as a whole (a program, a script, a workflow, a configuration file) and its code is the
    document. A Compose example's "version: 3.8" became the deployment manual's version (Codex's third review), and once
    chunked, the example's fences are gone from the unit's text. Whether the document is code is the parse's verdict on
    the whole file: the first unit being all code took a manual for a script (one chunk per unit, a long opening
    example; Codex's fourth review), and the file's name misses a script without a suffix, which the parse tells by its
    first line (fifth review). A manual whose first unit is code only has no first page: its version and date come from
    its name or from nowhere. Code the chunker lifted out of the document's text (a fenced example, ChunkRef.embedded)
    never makes the file code as a whole: a Markdown file with a title and one example ends up as code chunks alone
    (the short title is folded into the example's chunk), and was taken for a script, the example's "version: 3.8"
    with it (Codex's sixth review)."""
    chunks = list(chunks or ())
    by_uid = {str(c.chunk_uid): c for c in chunks}
    prose_docs = {str(c.doc_id) for c in chunks
                  if str(getattr(c, "block_type", "") or "") != "code" or getattr(c, "embedded", False)}
    first: dict[str, Any] = {}
    for u in units:
        cur = first.get(u.doc_id)
        if cur is None or int(getattr(u, "order", 0)) < int(getattr(cur, "order", 0)):
            first[u.doc_id] = u
    out: dict[str, dict[str, str]] = {}
    for doc, u in first.items():
        text = str(getattr(u, "text", "") or "")
        parts = [by_uid[str(x)] for x in getattr(u, "chunk_uids", None) or () if str(x) in by_uid]
        prose = [c for c in parts if str(getattr(c, "block_type", "") or "") != "code"]
        if len(prose) < len(parts) and str(doc) in prose_docs:
            text = "\n\n".join(str(c.text) for c in prose if str(c.text or "").strip())
        out[doc] = document_axis(str(getattr(u, "rel_path", "") or ""), text, kind=kind)
    return out
