"""Source-scoped time hints, shared by fact and relationship extraction.

Scope comes from chunk structure. The existing extractor decides whether a hint
applies to an assertion; quoted context is never another assertion to extract.
Reporting windows describe observations, not expiring states.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import re
import unicodedata

from .temporal import _MONTHS, _date_spans, find_dates, parse_date
from .units import dedupe_overlap

VERSION = "source-time-v6"
_DOC = re.compile(r"^(?:本报告|本文件|全文|All .{0,90}in this report|Throughout this report)", re.I)
_SECTION = re.compile(r"^(?:本节|本章|本研究|本次实验|All .{0,90}in this section|In this section|For this study)", re.I)
_DECLARATION = re.compile(r"截至|(?:统计|报告|实验|测量|观测|研究|记录)(?:时间|期间|时点)|有效期|(?:自|从).{0,40}(?:生效|终止|适用)|as of|(?:reporting|experiment|measurement|observation) (?:period|window)|effective|valid from", re.I)
_VALIDITY = re.compile(r"生效|终止|有效期|effective|valid (?:from|until)", re.I)
_RELATIVE = re.compile(r"相对时间|记录时间|relative.*(?:based|anchor)", re.I)
_RELATIVE_EXPR = re.compile(r"去年|今年|明年|上月|本月|下月|次日|翌日|此前|之后|\b(?:last|next|previous|following)\s+(?:day|week|month|year)\b", re.I)
_FISCAL_DEFINITION = re.compile(r"fiscal year (?:is|ends|begins)|references to .{0,100}(?:fiscal|financial) periods|(?:财年|会计年度).{0,60}(?:起|止|结束|截止|截至)|(?:年度|季度).{0,40}均指.{0,20}财年", re.I)
_YEAR_END = re.compile(r"(?:fiscal )?years? ended|(?:财年|年度).{0,15}(?:截至|截止|结束)|(?:截至|截止).{0,45}(?:财年|年度)", re.I)
_QUARTER = re.compile(r"\b(?:quarter|Q[1-4])\b|季度", re.I)
_FISCAL_LABEL = re.compile(r"\b(?:fiscal(?:\s+year)?|FY)\s*(\d{4})\b|(\d{4})年?\s*(?:财年|会计年度)", re.I)
_FISCAL_COLUMN = re.compile(r"(?:fiscal year|FY|财年|会计年度)", re.I)


def _time_heading(text):
    """A date in a name is not a declaration of the section's time scope."""
    if _DECLARATION.search(text):
        return True
    return bool(re.fullmatch(r"\s*(?:\d{4}(?:[-/.]\d{1,2}(?:[-/.]\d{1,2})?)?|\d{4}年(?:\d{1,2}月(?:\d{1,2}日)?)?)\s*", text))


def _calendar_context(chunks):
    """Separate explicit year labels from dates that merely end an annual period.

    Fiscal years can be named for either their start or end year. Only a source
    correspondence supplies a mapping; an unlabelled date can validate an
    existing model date but cannot supply a missing date or rename a year.
    """
    declaration = None
    ends, end_dates = {}, {}

    def anchor(c, day, quote):
        return {"date": day, "quote": quote, "point_id": c.point_id, "chunk_uid": c.chunk_uid}

    def labelled(c, year, day, quote):
        entry = anchor(c, day, quote)
        ends.setdefault(year, {}).setdefault(day, entry)
        end_dates.setdefault(day, entry)

    for c in chunks:
        if c.block_type == "code":
            continue
        lines = c.text.splitlines()
        for i, line in enumerate(lines):
            if declaration is None and len(line) <= 500 and _FISCAL_DEFINITION.search(line):
                declaration = _record(c, line.strip(), "document")
                declaration.update(kind="calendar", dates=[])
            # A single, explicit label followed by an end date or a date range.
            # Stop at sentence boundaries so unrelated dates cannot form a pair.
            for sentence in re.split(r"[。;；]|(?<=[.!?])\s+", line):
                labels = list(_FISCAL_LABEL.finditer(sentence))
                if len(labels) != 1 or "|" in sentence or _QUARTER.search(sentence):
                    continue
                label = labels[0]
                tail = sentence[label.end():].strip()
                dates = find_dates(tail)
                if (re.match(r"(?:(?:runs |extends )?from\b|(?:ends?|ended)\b|[:：]|自|从|截至|截止)", tail, re.I)
                        and 1 <= len(dates) <= 2 and all(len(d) == 10 for d in dates)
                        and dates == sorted(dates)
                        and (len(dates) == 1 and re.match(r"(?:ends?|ended)\b|截至|截止", tail, re.I)
                             or len(dates) == 2 and re.search(r"\b(?:to|through)\b|至|到|[–—]", tail, re.I))):
                    labelled(c, label.group(1) or label.group(2), dates[-1], sentence.strip())
            match = _YEAR_END.search(line)
            if match and not _QUARTER.search(line):
                # Read the date governed by "year ended", not an auditor's
                # signature before it or another dated event on following lines.
                quote = line[match.start():][:600]
                dated_line = line[match.end():]
                dates = find_dates(dated_line)
                if not any(len(day) == 10 for day in dates):
                    for following in lines[i + 1:i + 4]:
                        if not following.strip(" |:-\t"):
                            continue
                        quote += "\n" + following
                        dated_line = following
                        dates = find_dates(dated_line)
                        break
                # Prose can continue with a signature/publication date. Only
                # tabular date columns support several annual ends here.
                dates = [d for d in dates if len(d) == 10]
                if "|" not in dated_line:
                    dates = dates[:1]
                for day in dates:
                    if len(day) == 10:
                        end_dates.setdefault(day, anchor(c, day, quote))
                # Adjacent table rows must explicitly pair each label and date.
                # Never zip dates by their calendar year or across missing cells.
                cells = [v.strip() for v in line.strip().strip("|").split("|")]
                previous = next((v for v in reversed(lines[max(0, i - 3):i]) if v.strip(" |:-\t")), "")
                labels = [v.strip() for v in previous.strip().strip("|").split("|")]
                if (len(cells) == len(labels) > 1 and _FISCAL_COLUMN.fullmatch(labels[0])
                        and _YEAR_END.fullmatch(cells[0])):
                    for year, date in zip(labels[1:], cells[1:]):
                        days = find_dates(date)
                        if re.fullmatch(r"\d{4}", year) and len(days) == 1 and len(days[0]) == 10:
                            labelled(c, year, days[0], previous + "\n" + line)
    if declaration:
        declaration["period_ends"] = {y: list(values.values()) for y, values in sorted(ends.items())}
        declaration["end_dates"] = list(end_dates.values())
        return [declaration]
    return []


def _norm(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or ""))).casefold()


def _kind(text, *, heading=False):
    if _RELATIVE.search(text):
        return "relative_anchor"
    if _VALIDITY.search(text):
        return "validity"
    if re.search(r"截至|时点|as of", text, re.I):
        return "snapshot"
    if heading and len(find_dates(text)) == 1 and len(find_dates(text)[0]) == 10:
        return "snapshot"
    return "reporting_period"


def period_end(value):
    """The end of an explicitly named reporting year/month, at its precision."""
    value = parse_date(value) or ""
    if len(value) == 4:
        return value + "-12-31"
    if len(value) == 7:
        y, m = map(int, value.split("-"))
        return f"{value}-{calendar.monthrange(y, m)[1]:02d}"
    return value


def chunk_contexts(chunks):
    """Return contexts by chunk ID. No file-name dates or nearby arbitrary dates."""
    records = {}
    calendar_context = _calendar_context(chunks)
    document = []
    for c in chunks:
        values = []
        if c.block_type not in {"code", "table"}:
            # A compact, complete sentence is sufficient. Never consume the body
            # of a fenced example or let a lengthy paragraph become extra input.
            for line in _statement_text(c.text).splitlines():
                stripped = line.strip()
                for quote in (stripped[a:b] for a, b in _sentence_spans(stripped)):
                    if not quote or len(quote) > 500 or not _DECLARATION.search(quote):
                        continue
                    lead = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)?(?:\*\*|__)?", "", quote)
                    scope = "document" if _DOC.match(lead) else "section" if _SECTION.match(lead) else ""
                    if not scope or not find_dates(quote):
                        continue
                    record = _record(c, quote, scope)
                    if not any(_norm(v["quote"]) == _norm(quote) for v in values):
                        values.append(record)
                    if scope == "document" and not any(_norm(v["quote"]) == _norm(quote) for v in document):
                        document.append(record)
        records[c.chunk_uid] = values
    result, active, previous, before, pending = {}, {}, (), None, set()
    # "this section" is passed on along the section it stands in, to that section's later chunks and its subsections.
    # A chunk covering several sections places its statement by the heading lines in its text (each later section
    # starts at its heading); neither the block nor a common parent does: a merged block runs on into later sections,
    # and "this section" inside one subsection is not the parent's statement, and both used to pass it to later
    # chapters. Each place a statement is written belongs to its own section: the same sentence in force for another
    # section does not stand in for it, and one in the chunk's overlap (the start that repeats the chunk before it) is
    # a copy that adds nothing, unless the chunk before it could not place it. Where a statement in such a chunk
    # stands cannot be told, a section still open at the chunk's end whose inherited date it could change (it may be
    # that section's own statement) gets none, nor do the sections under it, until a statement or dated heading of
    # their own.
    for c in chunks:
        paths = _section_list(c)
        mixed = len(paths) > 1
        # the overlap repeats the end of the chunk before it, which lies in the section that chunk ended in: without
        # that section here, a repeated start is two sections saying the same, not a copy
        copied = _overlap(before, c) if mixed and previous in paths else 0
        # with an overlap the chunk goes on in that section: sections listed ahead of it are the overlap reaching back
        # over a heading, which does not end that section or what is in force there. Without one, a section met again
        # by its path is entered anew (a later section of the same title, or the text going back to it)
        later = paths[paths.index(previous):] if copied else paths
        path = _common(later) if mixed else tuple(c.section_path)
        end = paths[-1] if mixed else path              # the section the chunk's text ends in
        kept = len(path)                                # the levels still in force from the chunk before it
        if path != previous:
            kept = 0
            for a, b in zip(path, previous):
                if a != b:
                    break
                kept += 1
            active = {level: values for level, values in active.items() if level <= kept}
        local = [r for r in records[c.chunk_uid] if r["scope"] == "section"]
        unplaced = []
        if not mixed:
            # the date in the heading of each section the chunk enters holds there, also one entered on the way to its
            # own section (a dated section whose heading is followed at once by a subsection's), unless the chunk's
            # own statement takes its section's place
            for k in range(kept + 1, len(path) + 1):
                if _dated_heading(path[k - 1]) and not (k == len(path) and local):
                    active[k] = [_record(c, path[k - 1], "section", heading=True)]
            if local:
                # Overlap copies of the same declaration do not start a new scope.
                old = active.get(len(path), []) if path == previous else []
                active[len(path)] = {(_norm(r["quote"])): r for r in local + old}.values()
                active[len(path)] = list(active[len(path)])
            selected = active[max(active)] if active else document
        else:
            starts = _section_starts(c.text, paths)
            sentences = [(at, _norm(s)) for at, s in _sentences(c.text)]
            placed: dict[int, list] = {}
            for r in local:
                key = _norm(r["quote"])
                # the places it is written as a sentence of its own past the overlap. A copy in the overlap of one the
                # chunk before it placed adds nothing; of one it could not place, it is still not placed
                places = [at for at, s in sentences if s == key and at >= copied]
                if key in pending and any(s == key and at < copied for at, s in sentences):
                    unplaced.append(r)
                if not places:
                    continue
                if starts is not None:
                    owners = [paths[max(i for i, b in enumerate(starts) if b <= at)] for at in places]
                elif copied and len(later) == 1:
                    owners = later                  # past the overlap the chunk is in one section
                else:
                    if r not in unplaced:
                        unplaced.append(r)
                    continue
                for owner in dict.fromkeys(owners):
                    if end[:len(owner)] == owner:                          # its section goes on after the chunk
                        placed.setdefault(len(owner), []).append(r)
            # the date in the heading of each section the chunk enters that goes on after it holds there (also one
            # entered on the way to a subsection), unless a statement placed at its level takes its place
            headings = {k: [_record(c, end[k - 1], "section", heading=True)] for k in range(kept + 1, len(end) + 1)
                        if k not in placed and _dated_heading(end[k - 1])}
            entered = {**active, **{k: v for k, v in headings.items() if k <= len(path)}}
            selected = local or (entered[max(entered)] if entered else document)
            after = {**active, **headings}
            for level, values in placed.items():
                # merged with what is in force at that level, which is the same section's: a copy adds nothing
                after[level] = list({_norm(r["quote"]): r for r in values + after.get(level, [])}.values())
            for p in sorted((p for p in paths if end[:len(p)] == p), key=len) if unplaced else ():
                if not p and after.get(0):
                    # a part outside any section applies to all that follows: it counts only while it has no statement
                    # of its own in force, so that one chunk that cannot be told does not take every later date
                    continue
                levels = [k for k in after if k <= len(p)]
                inherited = after[max(levels)] if levels else document
                if inherited and _differ(list(inherited) + unplaced):
                    after = {k: v for k, v in after.items() if k < len(p)}
                    after[len(p)] = []                                      # withheld from this section down
                    break
            active = after
        result[c.chunk_uid] = list(selected) + calendar_context
        previous, before, pending = end, c, {_norm(r["quote"]) for r in unplaced}
    return result


_SENTENCE_BREAK = re.compile(r"(?<=[。!?])\s*|(?<!\d)\.(?!\d)\s*")
# What a full stop does not end: a month's abbreviation before its day (as of Dec. 31, 2023), and the letters of an
# initialism (the U.S. market). "as of Dec. 31, 2023" and "the U.S. market" were cut in two there, and the statement
# lost its date. One capital with a full stop does end a sentence (Appendix A. In this section ...). The month names
# are temporal's own table
_MONTH_ABBREVIATIONS = {m for m in _MONTHS if len(m) <= 4}
_INITIALISM_INSIDE_RE = re.compile(r"(?:^|(?<=[^A-Za-z]))[A-Z]$")           # U in U.S. (followed at once by S.)
_INITIALISM_END_RE = re.compile(r"(?:^|(?<=[^A-Za-z]))[A-Z]\.[A-Z]$")        # U.S at the full stop that closes U.S.


def _sentence_spans(line):
    """(start, end) of each sentence of one line, split as _SENTENCE_BREAK splits it, except at an abbreviation."""
    spans, start = [], 0
    for m in _SENTENCE_BREAK.finditer(line):
        if m.end() > m.start() and line[m.start()] == "." and m.end() < len(line):
            before, after = line[:m.start()], line[m.end():]
            word = re.search(r"[A-Za-z]+$", before)
            if word and word.group(0).lower() in _MONTH_ABBREVIATIONS and after[:1].isdigit():
                continue
            if _INITIALISM_INSIDE_RE.search(before) and re.match(r"[A-Z]\.", line[m.start() + 1:m.start() + 3]):
                continue
            if _INITIALISM_END_RE.search(before) and (after[:1].islower() or after[:1].isdigit()):
                continue
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(line)))
    return spans


# A declaration word whose date follows it: a statement that ends its line with one goes on into the next line when
# that line starts with the date (本报告数据截至 / 2024年3月31日)
_DATE_WORD_END_RE = re.compile(r"(?:截至|截止|\bas\s+(?:of|at))\s*$", re.I)
_STATEMENT_LEAD = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)?(?:\*\*|__)?")


def _statement_text(text):
    """The text with a line break inside a statement turned into a space, so its date is read whole. A statement that
    starts a line's last sentence (本节..., In this section...) goes on into the next line only where that line
    completes its date: a date the break cut in two (本节数据截至2024年 / 3月31日, as of Dec. / 31, 2023), or the date
    of a declaration word that ends the line (本报告数据截至 / 2024年3月31日). The chunker puts sentences on lines of
    their own, so a line break is a sentence's end everywhere else: joining any unfinished-looking line took the next
    sentence's dates into the statement (an independent review). Every other character stays where it was, so
    offsets into the text hold."""
    lines = str(text or "").splitlines(keepends=True)
    out = list(lines)
    for i in range(len(lines) - 1):
        line, nxt = lines[i], lines[i + 1]
        if not line.endswith("\n") or not nxt.strip():
            continue
        # the line's last sentence, judged with the next line's first character after it: a month's abbreviation may
        # end the line and its day start the next (as of Dec. / 31, 2023)
        probe = line.strip() + " " + nxt.strip()[:1]
        tail = probe[slice(*_sentence_spans(probe)[-1])][:-2] if probe.endswith(" " + nxt.strip()[:1]) else ""
        lead = _STATEMENT_LEAD.sub("", tail)
        if not tail or not (_DOC.match(lead) or _SECTION.match(lead)):
            continue
        joined = tail + " " + nxt.strip()
        across = set(find_dates(joined)) - set(find_dates(tail)) - set(find_dates(nxt))
        # a declaration word ending the line goes on only into a line that opens with its date (light markup aside):
        # "本报告数据截至" / "尚未确定，下一次复核为2024年3月31日。" took the review's date (Codex's review)
        lead = re.sub(r"^[\s*_`>\"“'‘(（\[【]+", "", nxt)
        opens = _DATE_WORD_END_RE.search(tail) and any(a == 0 for a, _, _ in _date_spans(lead[:40]))
        if across or opens:
            out[i] = out[i][:-1] + " " if out[i].endswith("\n") and not out[i].endswith("\r\n") else out[i]
    return "".join(out)


def _sentences(text):
    """(offset, sentence) for each sentence of the text, split as chunk_contexts splits a line to find statements."""
    offset = 0
    for line in _statement_text(text).splitlines(keepends=True):
        stripped = line.strip()
        start = offset + len(line) - len(line.lstrip())
        for a, b in _sentence_spans(stripped):
            yield start + a, stripped[a:b]
        offset += len(line)


def _overlap(before, chunk) -> int:
    """How long the start of a chunk's text is that repeats the end of the chunk before it: the chunker's overlap,
    found as the unit text finds it (the chunk before it in the same block)."""
    if before is None or before.block_id != chunk.block_id or before.chunk_index + 1 != chunk.chunk_index:
        return 0
    return len(chunk.text) - len(dedupe_overlap(before.text, chunk.text))


def _differ(records) -> bool:
    """Whether records say different things: in conflict, or of another kind or other dates."""
    return conflicted(records) or len({(r["kind"], tuple(r["dates"])) for r in records}) > 1


def _dated_heading(title) -> bool:
    return _time_heading(title) and len(find_dates(title)) == 1


def _section_list(chunk) -> list[tuple[str, ...]]:
    """The chunk's section_paths without repeats, in the order the chunker recorded them (the order of the text)."""
    paths: list[tuple[str, ...]] = []
    for raw in getattr(chunk, "section_paths", None) or []:
        path = tuple(str(x) for x in (raw or []) if str(x).strip())
        if path not in paths:
            paths.append(path)
    return paths


def _common(paths) -> tuple[str, ...]:
    common = paths[0]
    for p in paths[1:]:
        k = 0
        while k < min(len(common), len(p)) and common[k] == p[k]:
            k += 1
        common = common[:k]
    return common


def _heading_key(text) -> str:
    # a heading line as Markdown writes it, or as a block title is written into merged text ("TITLE: x")
    return _norm(re.sub(r"^\s*(?:#{1,6}\s*|TITLE:\s*)", "", str(text or ""))).strip("*_")


def _section_starts(text, paths):
    """Where each section of a chunk covering several sections starts in its text: the first at the start, each later
    one at the line that is its heading, the headings in the order of the sections. None when that cannot be told: a
    section with no heading line, or a heading line found more than once or out of order."""
    starts, keys, offset = [], [], 0
    for line in text.splitlines(keepends=True):
        starts.append(offset)
        keys.append(_heading_key(line))
        offset += len(line)
    bounds, last = [0], -1
    for p in paths[1:]:
        if not p:
            return None
        hits = [i for i, key in enumerate(keys) if key == _heading_key(p[-1])]
        if len(hits) != 1 or hits[0] <= last:
            return None
        last = hits[0]
        bounds.append(starts[last])
    return bounds


def _record(chunk, quote, scope, *, heading=False):
    return {"id": "t-" + hashlib.sha256((chunk.doc_id + chunk.block_id + quote).encode()).hexdigest()[:16],
            "quote": quote, "scope": scope, "kind": _kind(quote, heading=heading), "dates": find_dates(quote),
            "doc_id": chunk.doc_id, "content_version": chunk.content_version,
            "section": list(chunk.section_path), "point_id": chunk.point_id, "chunk_uid": chunk.chunk_uid}


def context_key(contexts):
    return json.dumps(contexts, ensure_ascii=False, sort_keys=True)


def conflicted(contexts):
    # Repeated equivalent declarations agree; incompatible declarations remain
    # unresolved rather than selecting the last date in a document.
    contexts = [r for r in contexts if r["kind"] != "calendar"]
    for record in contexts:
        dates = record["dates"]
        if (len(dates) > 2 or (record["kind"] in {"snapshot", "relative_anchor"} and len(dates) != 1)
                or (len(dates) == 2 and dates[0] > dates[1])):
            return True
    return len({tuple(r["dates"]) for r in contexts}) > 1


INSTRUCTIONS = """
Time semantics:
- Publication date is provenance, not the occurrence/effective date of every assertion.
- A local date or table column overrides section context; section context overrides document context.
- Years in names, identifiers, instrument maturities or law titles do not date other assertions.
- Calendar records explain fiscal conventions, not the time of every statement. For annual aggregates
  use a uniquely supported period_ends mapping for that year. These mappings require explicit labels
  in the source. end_dates are source date anchors, not year-label mappings; do not infer a fiscal
  label from a date's calendar year. Never assume a fiscal year ends on
  December 31. Do not calculate fiscal quarter boundaries from an annual end date alone. If the end
  is unresolved, keep period_text and leave structured time empty. Ordinary events dated only to a
  year/month retain that precision. Local explicit dates still take precedence.
- Keep timeless definitions/examples undated. Do not infer time merely from a nearby date.
- A reporting/experimental period is NOT a validity period. Aggregate results and recorded experimental
  settings describe observations over that window. Put the complete window in period_text and its end
  in observed_at; leave valid_from/valid_until empty. A full-period aggregate is not completed before
  the window ends. A local single-event date still wins over the window.
- Use valid_from/valid_until only for explicit event timing or genuinely effective/expiring states
  (appointments, policies, contracts), never to make historical experiment settings expire.
The context records below are same-document source quotes, not additional assertions to extract.
Use a record only when its stated scope applies to the assertion. When used, copy its id into
time_source_id and its quote into time_source_quote. For relationships, these fields plus observed_at
and period_text go in the final JSON metadata object. For facts they go in the fact JSON object.
For relative expressions use a relative_anchor if present, otherwise the document date.
If contexts conflict, leave inherited time unresolved; local explicit time can still be used.
"""


# B3: in the extraction prompt, a unit with no source time context gets this short base and NO_RECORDS_LINE instead of
# INSTRUCTIONS, whose rules are about using inherited records, and an empty record list; the distinctions that hold for
# any text stay. The fact prompts keep the full block (prompt_context).
BASE_INSTRUCTIONS = """
Time semantics:
- Publication date is provenance, not the occurrence/effective date of every assertion. A date or table column
  written next to an assertion takes precedence over the document date.
- Years in names, identifiers, instrument maturities or law titles do not date other assertions. Keep timeless
  definitions/examples undated; do not infer time merely from a nearby date.
- A reporting/experimental period is NOT a validity period: put the window in period_text and its end in
  observed_at, and leave valid_from/valid_until empty. Use valid_from/valid_until only for explicit event timing or
  genuinely effective/expiring states (appointments, policies, contracts).
- For relationships observed_at and period_text go in the final JSON metadata object; for facts, in the fact JSON
  object.
"""


NO_RECORDS_LINE = ("TIME CONTEXT: no source time records apply. Take valid_from, valid_until, observed_at and period_text "
                   "only from times this text itself states (relative ones resolved with the document date).")


def extraction_context(unit):
    """Append time context after the extraction instructions. With no source time records,
    identify the fields to leave empty so the model can still extract undated relations."""
    if getattr(unit, "time_contexts", []):
        return prompt_context(unit)
    return BASE_INSTRUCTIONS.strip() + "\n" + NO_RECORDS_LINE


def prompt_context(unit):
    """The full time block: the rules about inherited records and the unit's records (an empty list when it has
    none). The fact prompts place it before the text; the extraction prompt uses it for units with records."""
    records = getattr(unit, "time_contexts", [])
    # Keep operational source IDs/version hashes out of the prompt; the program
    # attaches those from the validated record, not from model-generated strings.
    hints = [{k: r[k] for k in ("id", "scope", "kind", "quote", "dates")} for r in records]
    for hint, record in zip(hints, records):
        if record["kind"] == "calendar":
            hint["period_ends"] = {y: [{"date": e["date"], "quote": e["quote"]} for e in ends]
                                   for y, ends in record["period_ends"].items()}
            hint["end_dates"] = [{"date": e["date"], "quote": e["quote"]} for e in record.get("end_dates", [])]
    return INSTRUCTIONS + "\nTIME CONTEXT: " + json.dumps({"conflict": conflicted(records), "records": hints}, ensure_ascii=False)


def _time_basis(row):
    if "fact_kind" in row or "time_basis" in row or row.get("period_text") or row.get("observed_at"):
        row["time_basis"] = ("explicit" if row.get("valid_from") or row.get("valid_until")
                             else "reported" if row.get("observed_at") else "unknown")


def _unresolved(row, quote):
    for key in ("observed_at", "valid_from", "valid_until"):
        row.pop(key, None)
    row.pop("time_source", None)
    row["period_text"] = quote
    row["time_basis"] = "unknown"


def _fiscal_time(row, raw, unit, calendars):
    """Check fiscal precision using source anchors; preserve uncertainty explicitly."""
    quote = str(raw.get("period_text") or row.get("period_text") or "").strip()
    if not quote or not calendars or _RELATIVE_EXPR.search(quote) or row.get("valid_from") or row.get("valid_until"):
        return False
    sid = str(raw.get("time_source_id") or "")
    calendar = next((c for c in calendars if c["id"] == sid), None)
    if sid and calendar is None:
        return False                         # do not rescue an invalid source ID
    dates = find_dates(quote)
    requested = str(row.get("observed_at") or "")
    full_dates = [d for d in dates if len(d) == 10]
    if requested in full_dates and requested in find_dates(unit.text):
        return False                         # local complete dates are authoritative
    labelled_year = len(dates) == 1 and len(dates[0]) == 4
    if not labelled_year and not (calendar and full_dates):
        return False
    if labelled_year and _norm(quote) not in _norm(unit.text):
        _unresolved(row, quote)
        return True
    # A fiscal quarter cannot be placed by substituting the calendar quarter.
    if _QUARTER.search(quote):
        local = find_dates(str(raw.get("evidence") or ""))
        if not any(d == row.get("observed_at") and len(d) == 10 and d in find_dates(unit.text) for d in local):
            _unresolved(row, quote)
        else:
            _time_basis(row)
        return True
    # Only resolve a full-period observation. A year-only event stays year-only.
    if len(requested) <= 4 and calendar is None:
        return False
    calendar = calendar or calendars[0]
    ends = {e["date"]: e for c in calendars for e in c["period_ends"].get(dates[0], [])} if labelled_year else {}
    # A model's full date can be supported by an annual header even when its
    # quotation is not a verbatim copy of the separate fiscal convention.
    if not ends and len(requested) == 10 and (not full_dates or requested in full_dates):
        ends = {e["date"]: e for c in calendars for e in c.get("end_dates", []) if e["date"] == requested}
    if len(ends) != 1:
        _unresolved(row, quote)
    else:
        day, anchor = next(iter(ends.items()))
        row.pop("valid_from", None)
        row.pop("valid_until", None)
        row["observed_at"] = day
        row["period_text"] = quote
        row["time_source"] = {**{k: v for k, v in calendar.items() if k not in {"period_ends", "end_dates"}}, "anchor": anchor}
        _time_basis(row)
    return True


def apply_time_context(row, raw, unit):
    """Attach verified context; normalize reporting windows without guessing scope."""
    records = getattr(unit, "time_contexts", [])
    calendars = [r for r in records if r["kind"] == "calendar"]
    for key in ("observed_at", "valid_from", "valid_until"):
        if key in row:
            parsed = parse_date(str(row[key] or ""))
            if parsed:
                row[key] = parsed
            else:
                row.pop(key, None)
    sid = str(raw.get("time_source_id") or "")
    chosen = next((r for r in records if r["id"] == sid), None)
    if records or sid:
        # Available context is not proof that it applies to this assertion.
        # Keep omissions unresolved instead of falling back to a source date.
        row["time_basis"] = "unknown"
    quote = str(raw.get("period_text") or "")
    # Explicit local evidence can never be erased by a bad inherited reference.
    local_quote = (quote and _norm(quote) in _norm(unit.text)
                   and not any(_norm(quote) in _norm(r["quote"]) for r in records))
    local_dates = find_dates(quote) if local_quote else []
    local_relative = bool(local_quote and _RELATIVE_EXPR.search(quote))
    if _fiscal_time(row, raw, unit, calendars):
        return
    if sid and (not chosen or conflicted(records) or _norm(raw.get("time_source_quote")) != _norm(chosen["quote"])):
        if not local_dates and not local_relative:
            for k in ("valid_from", "valid_until", "observed_at"):
                if len(str(row.get(k) or "")) != 10 or row.get(k) not in find_dates(unit.text):
                    row.pop(k, None)
        _time_basis(row)
        return
    if chosen and ((local_dates and tuple(local_dates) != tuple(chosen["dates"]))
                   or (local_relative and chosen["kind"] != "relative_anchor")):
        _time_basis(row)
        return
    if chosen and chosen["kind"] == "calendar":
        _time_basis(row)
        return
    # An inherited period may not overwrite a date/bound explicitly supported
    # by local text, even when the model omitted period_text.
    if chosen and any(row.get(k) in find_dates(unit.text) for k in ("valid_from", "valid_until", "observed_at")
                      if row.get(k)) and not local_quote:
        dates = chosen["dates"]
        # Do not overwrite a local date. A matching, already validated context
        # can still supply provenance for that same observation or interval.
        observation = (chosen["kind"] in {"reporting_period", "snapshot"}
                       and not row.get("valid_from") and not row.get("valid_until")
                       and row.get("observed_at") == (period_end(dates[-1]) if chosen["kind"] == "reporting_period" else dates[-1]))
        interval = (chosen["kind"] == "validity" and not row.get("observed_at")
                    and row.get("valid_from") == dates[0]
                    and (row.get("valid_until") or "") == (dates[1] if len(dates) == 2 else ""))
        if observation or interval:
            row["time_source"] = dict(chosen)
        _time_basis(row)
        return
    if chosen:
        dates, kind = chosen["dates"], chosen["kind"]
        if kind == "reporting_period":
            row.pop("valid_from", None)
            row.pop("valid_until", None)
            row["observed_at"] = period_end(dates[-1])
            row["period_text"] = chosen["quote"]
            if "fact_kind" in row:
                row["fact_kind"] = "observation"
        elif kind == "snapshot":
            row.pop("valid_from", None)
            row.pop("valid_until", None)
            row["observed_at"] = dates[-1]
            row["period_text"] = chosen["quote"]
        elif kind == "validity":
            row["valid_from"] = dates[0]
            if len(dates) == 2:
                row["valid_until"] = dates[1]
        row["time_source"] = dict(chosen)
    # Explicit local statistical periods follow the same semantics even when
    # their date declaration fits inside the current unit.
    elif local_quote and _DECLARATION.search(quote) and _kind(quote) == "reporting_period" and local_dates:
        row.pop("valid_from", None)
        row.pop("valid_until", None)
        row["observed_at"] = period_end(local_dates[-1])
        if "fact_kind" in row:
            row["fact_kind"] = "observation"
    _time_basis(row)


def time_fields(row):
    return {k: row[k] for k in ("observed_at", "period_text", "time_source", "time_basis") if row.get(k)}
