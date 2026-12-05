"""Chunking: blocks -> chunks of at most max_tokens.

Overhaul after the 2026-09-05 sampling audit:
  · Tables are split by row and every chunk carries the header (TITLE/CAPTION, SHEET/ROWS/HEADER lines,
    and for markdown tables the header row + separator row); a row over the budget is split by cell, each
    cell carrying its column name (such chunks no longer carry the header lines that spell out the column
    names), and a cell that alone exceeds the budget is split further by sentence, then by token; in a
    table whose header takes up most of the budget, every row is written this way;
  · Code fences and pipe tables inside prose are atomic segments: they travel with the prose whole when
    they fit, and are split by line on their own only when they do not (a single line over the budget is
    split by token);
  · A fallback pass after chunking: fragments (below diagnose.tiny_threshold) are merged into an adjacent
    chunk of the same section (preferring the following one), never across tables / images; a
    heading-only fragment right before a figure or table becomes that block's TITLE;
  · Code is grouped by class: class header + methods become one chunk when they fit, otherwise split by
    method;
  · Adjacent prose within the same structural section is packed in source order, preserving all member
    locations. A listing's short introduction is indexed as context while its code remains literal;
  · Images keep their own source identity even when the model labels them decorative.
"""
from __future__ import annotations

import re
import hashlib
from dataclasses import replace
from typing import Any

from ..headings import clean_heading_text, is_short_lead_in
from ..models import ParsedBlock, UnifiedChunk
from ..parsers.code_source import code_locator
from ..parsers.common import SOURCE_TEXT_LABEL, matched_colspan_prefix
from ..utils import count_tokens, split_sentences
from .context import evidence_text
from .packing import (combined_owner, heading_body_flow, is_inline_icon, join_pieces, owns_code_intro, pack_prose,
                      same_column_before, same_structure, source_regions, starts_heading)
from .sections import NotesBoundary, SectionSources, same_section

VISUAL_TYPES = frozenset({"vision", "image", "chart"})
TEXT_LIKE_TYPES = frozenset({"text", "title", "list", "equation", "page", "slide"})
# How far a merged chunk may exceed the budget after chunking: used when gluing fragments into a neighbour
GLUE_SLACK = 1.25
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\n]*)$")
_BACKTICK_FENCE_RE = re.compile(r"^[ \t]*(`{3,})([^\n]*)$")
# Document types written in Markdown (a notebook's text cells are Markdown too). Only there is a row of tildes a
# code fence. Anywhere else it underlines a title or separates two passages (reStructuredText, plain text, text
# recognised from a PDF or a Word file), and taking it for a fence turned everything up to the next such row into
# "code". The backtick fence has no second meaning and is recognised in every text, as before.
MARKDOWN_DOC_TYPES = frozenset({"md", "markdown", "qmd", "rmd", "ipynb"})


def _fence_open(line: str, tilde: bool = True) -> re.Match | None:
    return (_FENCE_OPEN_RE if tilde else _BACKTICK_FENCE_RE).match(line)


def _tilde_fences(block: ParsedBlock) -> bool:
    return str(block.doc_type or "").lower() in MARKDOWN_DOC_TYPES
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}")
_CELL_BAR_RE = re.compile(r"(?<!\\)\|")          # the bars separating the cells of a pipe table; a bar inside a cell is written \|
_NATIVE_TABLE_PREFIXES = ("SHEET:", "ROWS:", "HEADER:")
_HEAD_PREFIXES = ("TITLE:", "CAPTION:") + _NATIVE_TABLE_PREFIXES


def _split_long_sentence(sentence: str, max_tokens: int) -> list[str]:
    """Split a single over-long sentence on real token counts.

    Slices only at character boundaries -- binary searching the longest prefix
    that still fits -- so no multi-byte character is ever cut, while the pieces
    honour the same token budget as the rest of the chunker.
    """
    limit = max(1, max_tokens - 1)
    parts: list[str] = []
    start = 0
    total = len(sentence)
    # No prefix of ~8 chars/token or longer is needed to fill the budget;
    # without the cap a multi-MB single-line file (minified JS/JSON)
    # re-tokenised megabyte prefixes ~20x per piece -- O(n^2), hours of CPU.
    window = max(16, limit * 8)
    while start < total:
        lo, hi = 1, min(total - start, window)
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if count_tokens(sentence[start : start + mid]) <= limit:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        piece = sentence[start : start + best].strip()
        if piece:
            parts.append(piece)
        start += best
    return parts


def _split_long_prose(text: str, max_tokens: int) -> list[str]:
    """Split a stretch of prose that is over the budget and has no sentence boundary inside (a log, a list,
    any text with one record per line): pack whole lines within the budget, and split by token only a line
    that alone exceeds it. Splitting the whole stretch by token used to cut in the middle of the lines, so
    a record ended up with its two halves in different chunks."""
    parts: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for line in text.split("\n"):
        if not line.strip():
            continue
        t = count_tokens(line) + 1              # +1: the newline when joining back
        if t > max_tokens:
            if cur:
                parts.append("\n".join(cur).strip())
                cur, cur_tokens = [], 0
            parts.extend(_split_long_sentence(line, max_tokens))
            continue
        if cur and cur_tokens + t > max_tokens:
            parts.append("\n".join(cur).strip())
            cur, cur_tokens = [], 0
        cur.append(line)
        cur_tokens += t
    if cur:
        parts.append("\n".join(cur).strip())
    return parts


def split_code(text: str, max_tokens: int) -> list[str]:
    """Partition source characters exactly, preferring complete lines within the token budget.

    Even a single oversized line is sliced without stripping spaces or inserting a newline.
    Fragments remain source excerpts, not independently executable rewrites of the program.
    """
    if not text:
        return []
    budget = max(1, max_tokens)
    parts: list[str] = []
    start = 0
    while start < len(text):
        # Bound tokenization work for minified files. Prefix tokens need not be monotonic,
        # so every selected boundary is checked directly before it is emitted.
        hi = min(len(text), start + max(16, budget * 8))
        if count_tokens(text[start:hi]) <= budget:
            best = hi
        else:
            low, best = start + 1, start + 1
            while low <= hi:
                mid = (low + hi) // 2
                if count_tokens(text[start:mid]) <= budget:
                    best, low = mid, mid + 1
                else:
                    hi = mid - 1
        if best < len(text):
            newline = text.rfind("\n", start, best)
            if newline >= start and count_tokens(text[start:newline + 1]) <= budget:
                best = newline + 1
        parts.append(text[start:best])
        start = best
    return parts


# ── Atomic segments: code fences, pipe tables ─────────────────────────────

def _closes_fence(line: str, marker: str) -> bool:
    match = _FENCE_OPEN_RE.match(line)
    return bool(match and match[1][0] == marker[0] and len(match[1]) >= len(marker) and not match[2].strip())


def _segments(text: str, tilde: bool = True) -> list[tuple[str, str]]:
    """Split text into a sequence of ('prose' | 'fence' | 'table', segment text). Fences and runs of
    consecutive pipe-table lines are kept whole. tilde: whether a row of tildes opens a fence (see
    MARKDOWN_DOC_TYPES)."""
    out: list[tuple[str, str]] = []
    prose: list[str] = []
    lines = text.split("\n")
    i = 0

    def flush_prose() -> None:
        if prose:
            out.append(("prose", "\n".join(prose)))
            prose.clear()

    while i < len(lines):
        line = lines[i]
        if _fence_open(line, tilde):
            fence = _fence_open(line, tilde).group(1)
            j = i + 1
            while j < len(lines) and not _closes_fence(lines[j], fence):
                j += 1
            flush_prose()
            out.append(("fence", "\n".join(lines[i : min(j + 1, len(lines))])))
            i = j + 1
            continue
        if _TABLE_LINE_RE.match(line):
            j = i
            while j < len(lines) and _TABLE_LINE_RE.match(lines[j]):
                j += 1
            if j - i >= 2:
                flush_prose()
                out.append(("table", "\n".join(lines[i:j])))
                i = j
                continue
        prose.append(line)
        i += 1
    flush_prose()
    return out


_ROW_IDENT_MAX_CHARS = 40


def _native_cells(line: str) -> list[str]:
    """Split a row of a native table block (or the part of a HEADER line after the colon) into cells by
    position: separated by " | ", without an outer frame. When the first cell is empty the whole line starts
    with "| " (native_table._joined_cells strips the leading whitespace); the empty cell is restored first,
    otherwise every later cell would shift one column to the left."""
    s = line.strip()
    s = (" " + s if s.startswith("|") else s) + (" " if s.endswith("|") else "")
    return [c.strip() for c in s.split(" | ")]


def _framed_cells(line: str) -> list[str]:
    """Strip the outer frame of a pipe-table row and split it into cells by position."""
    return [c.strip() for c in _CELL_BAR_RE.split(line.strip().strip("|"))]


def _table_header_cells(lines: list[str]) -> list[str]:
    """Column names of the header: the markdown header row (| a | b |) or the "HEADER: a | b" line of a native
    table block; an empty list when there is none."""
    for line in lines:
        s = line.strip()
        if s.startswith("HEADER:"):
            return _native_cells(s[len("HEADER:"):])
        if _TABLE_LINE_RE.match(s) and not _TABLE_SEP_RE.match(s):
            return _framed_cells(s)
    return []


def _split_long_line(text: str, max_tokens: int) -> list[str]:
    """Split one long line of text (a long table cell, a table note) into pieces of at most max_tokens: pack by
    sentence first, and split a sentence that alone exceeds the budget by token. No newline is added inside a
    piece, so one record stays one line."""
    parts: list[str] = []
    cur = ""
    for sentence in split_sentences(text):
        gap = "" if not cur or cur[-1] in "。！？；" else " "       # no space follows Chinese sentence-final punctuation
        joined = cur + gap + sentence
        if count_tokens(joined) <= max_tokens:
            cur = joined
            continue
        if cur:
            parts.append(cur)
        cur = sentence
        if count_tokens(cur) > max_tokens:
            *done, cur = _split_long_sentence(cur, max_tokens)
            parts.extend(done)
    return parts + [cur] if cur else parts


def pack_labelled_cells(items: list[str], budget: int) -> list[str]:
    """Pack labelled cells ("name: value") into lines "name: value | name: value" within the budget; shared by
    native tables (native_table.split_long_row) and pipe tables. From the second line on, each line starts
    with the row identifier repeated (the first cell, only when its value is short); a line holding nothing
    but the row identifier is not emitted, since the identifier opens every following line anyway. A cell
    that does not fit by itself has its value split into pieces, each carrying the row identifier and the
    column name -- a whole cell kept as one line would leave the chunk length unbounded, and once it exceeds
    the limit of the embedding service the whole file cannot be indexed."""
    ident = items[0] if items and len(items[0].partition(": ")[2]) <= _ROW_IDENT_MAX_CHARS else ""
    lines: list[str] = []
    cur: list[str] = []
    for item in items:
        if cur and count_tokens(" | ".join(cur + [item])) <= budget:
            cur.append(item)
            continue
        bare_ident = cur == [ident]
        if cur and not bare_ident:
            lines.append(" | ".join(cur))
        start = [ident] if ident and item != ident else []
        cur = start + [item]
        if count_tokens(" | ".join(cur)) <= budget:
            continue
        name, sep, text = item.partition(": ")
        lead = " | ".join(start + [name + sep])
        room = budget - count_tokens(lead)
        if sep and room >= budget // 2:
            parts = [lead + part for part in _split_long_line(text, room)]
        else:
            # The row identifier and the column name alone take more than half the budget: this cell goes
            # without the row identifier and, when it still does not fit, is split as one line of text
            if bare_ident and start:
                lines.append(ident)
            parts = _split_long_line(item, budget)
        lines.extend(parts[:-1])
        cur = parts[-1:]          # the last piece is usually not full; the following cells continue on it
    if cur and (cur != [ident] or not lines):
        lines.append(" | ".join(cur))
    return lines


def _labelled_cells(line: str, header_cells: list[str] | None, native: bool) -> list[str]:
    """Split a row by position and write each cell as "name: value": a column without a name in the header is
    called "column N", and empty cells are skipped. In a native table block without a HEADER line the rows
    were already expanded with column names by native_table (empty cells skipped, positions unrelated to
    the header): those cells are used as they are, without pairing column names a second time.

    When a pipe-table cell carries a '[COLS: h1 / h2 ...] ' horizontal-span prefix whose covered columns
    match header_cells, emit 'h1 / h2 ...: value' once instead of repeating the anchor column name."""
    raw = _native_cells(line) if native else _framed_cells(line)
    if native and not header_cells:
        return [c for c in raw if c]
    items = []
    for idx, text in enumerate(raw):
        if not text:
            continue
        if not native and header_cells and text.startswith("[COLS: "):
            prefix, width = matched_colspan_prefix(raw, header_cells, idx, range(len(raw) - idx, 1, -1))
            if prefix:
                label = prefix[len("[COLS: "):-2]
                if label == f"{idx + 1}-{idx + width}":
                    label = f"COLS {label}"
                items.append(f"{label}: {text[len(prefix):]}")
                continue
        name = header_cells[idx] if header_cells and idx < len(header_cells) and header_cells[idx].strip() else f"列{idx + 1}"
        items.append(f"{name}: {text}")
    return items


def _split_table_row(line: str, budget: int, header_cells: list[str] | None = None, *, native: bool = False) -> list[str]:
    """A row over budget: split it into several lines by cell, each cell carrying its column name ("column N"
    when there is no header), and the following lines start with the row identifier (the first non-empty
    cell) repeated. Empty cells are skipped but the column names keep the positions clear -- empty cells
    used to be squeezed out, so continuation lines no longer lined up with the header (2026-09-13 Codex
    F01, the same rule as for native tables). The split lines do not keep the outer frame of a pipe table:
    the chunk they land in carries no header row, so it is no longer a pipe table."""
    items = _labelled_cells(line, header_cells, native)
    return pack_labelled_cells(items, budget) if items else [line]


def split_table_text(text: str, max_tokens: int) -> list[str]:
    """Split a table by row, every chunk carrying the header. Header = the leading TITLE/CAPTION lines, the
    SHEET/ROWS/HEADER lines, and for markdown tables the header row + separator row. The whole table is
    one chunk when it fits.
    A row over the budget is split by cell with each cell preceded by its own column name, and such chunks
    leave out the header lines that spell out the column names (the HEADER line, the markdown header row +
    separator row): for them the whole header is mere repetition that eats into the budget for the body.
    When the header takes up more than three quarters of the budget, carrying it in every chunk leaves no
    room for data (a 40-column questionnaire table had 700-odd tokens of header per chunk next to a few
    dozen tokens of data, so the vector was decided almost entirely by the header): then every row is
    written this way."""
    if count_tokens(text) <= max_tokens:
        return [text]
    lines = text.splitlines()
    # Every non-table line before the table is header context: besides TITLE / CAPTION there is the second
    # line of a MinerU table note ("operator: xxx reviewer: xxx"). This used to collect only prefixed lines
    # and stopped at such a lead-in line, so the header rows never made it into the later chunks
    # (2026-09-07 sampling: table continuation chunks were numeric rows without column
    # names). When the lead-in is too long, keep only the prefixed lines and put the rest into the first
    # chunk as body lines.
    # The first row, the header and the column names are looked for above SOURCE_TEXT_LABEL only: what follows the
    # label is text of the page, not of the table. A table with no row above it (its body is a picture) is a table
    # without rows, whatever its source text prints: its head is the TITLE / CAPTION / SHEET / ROWS / HEADER lines
    # above the label, and the rest is body, the label and the lines after it included. Looked for in the whole text,
    # a kept line printed with bars was taken for the first row, the label went into the header context, and the
    # kept lines were cut by cell under column names nothing established; a kept line opening with such a prefix was
    # carried in every chunk above the label (a HEADER line named the columns, and was in no chunk itself).
    label_at = next((k for k, l in enumerate(lines) if l.strip() == SOURCE_TEXT_LABEL), None)
    first_table = next((k for k, l in enumerate(lines[:label_at]) if _TABLE_LINE_RE.match(l)), None)
    extra_body: list[str] = []
    if first_table is None and label_at is not None:
        above = [l for l in lines[:label_at] if l.strip()]
        lead = [l for l in above if l.lstrip().startswith(_HEAD_PREFIXES)]
        extra_body = [l for l in above if not l.lstrip().startswith(_HEAD_PREFIXES)]
        first_table = label_at
    else:
        first_table = len(lines) if first_table is None else first_table
        lead = [l for l in lines[:first_table] if l.strip()]
        if count_tokens("\n".join(lead)) > max_tokens // 3:
            extra_body = [l for l in lead if not l.lstrip().startswith(_HEAD_PREFIXES)]
            lead = [l for l in lead if l.lstrip().startswith(_HEAD_PREFIXES)]
    columns = [l for l in lead if l.lstrip().startswith("HEADER:")]         # the header lines that name the columns
    context = [l for l in lead if l not in columns]                         # the rest: title, caption, SHEET / ROWS
    body = extra_body + lines[first_table:]
    if len(body) >= len(extra_body) + 2 and _TABLE_LINE_RE.match(body[len(extra_body)]) and _TABLE_SEP_RE.match(body[len(extra_body) + 1]):
        columns = body[len(extra_body):len(extra_body) + 2]
        body = extra_body + body[len(extra_body) + 2:]
    header_cells = _table_header_cells(columns)
    native = any(l.lstrip().startswith(_NATIVE_TABLE_PREFIXES) for l in lead)
    if not native and header_cells and any("[COLS: " in line for line in body):
        # A verified positional span marks a grid without column names. Keep its first
        # printed row as data, including when every following row is split by cell.
        unnamed = [""] * len(header_cells)
        for line in body:
            if "[COLS: " not in line:
                continue
            cells = _framed_cells(line)
            if any(matched_colspan_prefix(cells, unnamed, i, range(len(cells) - i, 1, -1))[0]
                   for i, cell in enumerate(cells) if cell.startswith(f"[COLS: {i + 1}-")):
                body.insert(len(extra_body), columns[0])
                columns = []
                header_cells = unnamed
                break
    # Every line of a native table block is a data row; in other tables a line without a bar is a table note, a
    # footnote or original text that was not turned into a table: not split by cell, no column names. Nor is
    # anything after SOURCE_TEXT_LABEL, bar or not: which cell its words belong to was never established, so it
    # is split as text and keeps its bars, and no column name is put before any piece of it
    source = next((k for k, l in enumerate(body) if l.strip() == SOURCE_TEXT_LABEL), len(body))
    entries = [(l, k < source and (native or "|" in l)) for k, l in enumerate(body) if l.strip()]

    def room(head_lines: list[str]) -> int:
        return max_tokens - (count_tokens("\n".join(head_lines)) + 1 if head_lines else 0)

    floor = max_tokens // 4
    while context and room(context) < floor:
        # Title / caption take up most of the budget: the longest line is no longer carried by every chunk; it
        # appears once at the start, ahead of the table, and is split like body text
        context.remove(max(context, key=count_tokens))
    opening = [l for l in lead if l not in columns and l not in context]
    has_rows = any(is_row for _, is_row in entries)
    entries = [(l, False) for l in opening] + entries
    expand_all = bool(columns) and has_rows and room(context + columns) < floor
    if columns and not has_rows:
        # A header and no data rows (a "table" whose single cell holds a whole passage): the header is the
        # content, split it as body text
        at = len(opening) + len(extra_body)
        entries[at:at] = [(l, False) for l in columns if not _TABLE_SEP_RE.match(l)]
    if expand_all or not has_rows:
        columns = []
    budgets = {False: room(context + columns), True: room(context)}          # key: the chunk leaves out the column header lines (True) or not
    groups: list[tuple[bool, list[str]]] = []
    cur: list[str] = []
    cur_tokens = 0
    cur_named = expand_all
    # Source text after the table (SOURCE_TEXT_LABEL) has no cells established. A chunk that starts inside it gets
    # the label again, so that the chunk read alone says so.
    after_label = False
    label = count_tokens(SOURCE_TEXT_LABEL) + 1
    for k, (line, is_row) in enumerate(entries):
        # after the label a piece may open a chunk and have the label put before it: room is kept for that
        spare = label if after_label and label < min(budgets.values()) // 2 else 0
        fits = count_tokens(line) + 1 <= budgets[False] - spare
        if is_row:
            named = expand_all or not fits
            parts = _split_table_row(line, budgets[True] - 1 - spare, header_cells, native=native) if named else [line]
        else:
            named = k < len(opening) or (cur_named if cur else expand_all)   # table notes and footnotes follow the chunk before them
            parts = ([line] if count_tokens(line) + 1 <= budgets[named] - spare
                     else _split_long_line(line, budgets[named] - 1 - spare))
        for part in parts:
            t = count_tokens(part) + 1              # +1: the newline when joining back
            if cur and (named != cur_named or cur_tokens + t > budgets[named]):
                groups.append((cur_named, cur))
                cur, cur_tokens = [], 0
            if not cur and after_label:
                cur.append(SOURCE_TEXT_LABEL)
                cur_tokens += count_tokens(SOURCE_TEXT_LABEL) + 1
            cur.append(part)
            cur_tokens += t
            cur_named = named
        after_label = after_label or line.strip() == SOURCE_TEXT_LABEL
    if cur:
        groups.append((cur_named, cur))
    if not groups:
        return [text]
    return ["\n".join(context + ([] if named else columns) + rows) for named, rows in groups]


def _split_fence(text: str, max_tokens: int) -> list[str]:
    """A code fence that does not fit: split by line, each piece re-wrapped with the opening fence line and the
    closing fence. A single line over the budget (JSON squashed into one line, base64) is split by token into
    several lines."""
    lines = text.split("\n")
    if not lines:
        return []
    opener = lines[0]
    marker = _FENCE_OPEN_RE.match(opener)[1]
    closed = len(lines) > 1 and _closes_fence(lines[-1], marker)
    closer = lines[-1] if closed else marker
    body = "\n".join(lines[1:-1] if closed else lines[1:])
    overhead = count_tokens(opener) + count_tokens(closer) + 2
    budget = max(max_tokens // 4, max_tokens - overhead)
    return [opener + "\n" + part + "\n" + closer for part in split_code(body, budget)] or [text]


# ── Prose ─────────────────────────────────────────────────────────────────

def _chunk_prose(
    units: list[tuple[str, bool]],
    max_tokens: int,
    overlap_tokens: int,
    *,
    headings: frozenset[str] = frozenset(),
    overlaps: list[str] | None = None,
) -> list[str]:
    """Greedy sentence packing with whole-sentence overlap; heading lines are structural cut points.
    units = [(text, is_atomic)].

    headings are the known heading lines of this text (MinerU headings that merged blocks record in
    metadata.heading_lines); whole lines shaped like a Chinese "Chapter N" heading / 1.2.3 / Chapter N
    count too. Two rules:
      · A heading arrives while the current chunk is already past half -> cut before the heading,
        **without overlap** (the new chunk starts at the heading; the tail of the previous section must
        not bleed in); below half, keep packing so small sections stay together
      · When cutting for length and the chunk ends with a heading line, move it to the start of the next
        chunk -- the heading is the nameplate of the next passage; when there is no next chunk to attach
        it to (the text ends there, or the following unit is split on its own), it becomes a chunk of its own
    An atomic unit (fence / table) is packed like a sentence when it fits; only when it does not is it
    split by line on its own.

    overlaps, when given, receives one entry per returned chunk: the text at the start of that chunk that
    repeats the end of the chunk before it (the overlap), "" when the chunk starts with new text. Whoever
    joins two neighbouring chunks back together needs it to avoid saying those sentences twice.
    """
    chunks: list[str] = []
    leads: list[str] = []           # per chunk: the overlap it starts with
    current: list[str] = []
    current_tokens = 0
    lead = 0                        # how many sentences at the start of current are the overlap tail

    def is_heading(sentence: str) -> bool:
        return sentence in headings

    def cost(sentence: str) -> int:
        # Sentences are joined with newlines, and that newline is a token too: a prose chunk has only a few
        # sentences, so a few tokens off do not matter; but an index / table of contents page with one word
        # per line packs two hundred-odd "sentences" per chunk, and counting only the sum of the sentences
        # would overfill by a hundred-odd tokens (2026-09-11: an index page of a library book chunked to
        # 783 tokens against a budget of 600)
        return count_tokens(sentence) + 1

    def flush(*, keep_overlap: bool = True) -> list[str]:
        nonlocal current, current_tokens, lead
        cut = len(current)
        while cut and is_heading(current[cut - 1]):
            cut -= 1
        carry = current[cut:] if cut else []
        if carry:
            current = current[:cut]
        if current:
            chunks.append("\n".join(current).strip())
            leads.append("\n".join(current[:lead]))
        tail: list[str] = []
        tail_tokens = 0
        if overlap_tokens > 0 and keep_overlap:
            for sentence in reversed(current):
                t = cost(sentence)
                if tail and tail_tokens + t > overlap_tokens:
                    break
                tail.insert(0, sentence)
                tail_tokens += t
        current = tail + carry
        lead = len(tail)
        current_tokens = tail_tokens + sum(cost(s) for s in carry)
        return carry

    for sentence, atomic in units:
        t = cost(sentence)
        if t > max_tokens:
            # A heading moved off the end of the chunk cannot attach to a unit that is split on its own: it becomes
            # a chunk of its own, and the fragment fallback (_glue_pieces) merges it into a neighbouring chunk
            carry = flush()
            if carry:
                chunks.append("\n".join(carry))
                leads.append("")
            if atomic:
                kind = "fence" if _FENCE_OPEN_RE.match(sentence.split("\n", 1)[0]) else "table"
                parts = _split_fence(sentence, max_tokens) if kind == "fence" else split_table_text(sentence, max_tokens)
            else:
                parts = _split_long_prose(sentence, max_tokens)
            chunks.extend(parts)
            leads.extend("" for _ in parts)
            current = []
            current_tokens = 0
            lead = 0
            continue
        if current and current_tokens >= max_tokens // 2 and is_heading(sentence):
            flush(keep_overlap=False)
        if current and current_tokens + t > max_tokens:
            carry = flush()
            # flush() keeps an overlap tail, and that tail always retains at
            # least one sentence however large it is. Without this second check
            # a big tail plus the incoming sentence would accumulate well past
            # max_tokens. The carried heading stays.
            if current and current_tokens + t > max_tokens:
                current = list(carry)
                current_tokens = sum(cost(s) for s in carry)
                lead = 0
        current.append(sentence)
        current_tokens += t
    carry = flush()
    if carry:
        chunks.append("\n".join(carry))  # Keep a trailing heading stack together, ahead of its next source block.
        leads.append("")
    kept = [(c, head) for c, head in zip(chunks, leads) if c]
    if overlaps is not None:
        overlaps.extend(head for _, head in kept)
    return [c for c, _ in kept]


def chunk_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    *,
    headings: frozenset[str] = frozenset(),
    overlaps: list[str] | None = None,
    tilde_fences: bool = True,
) -> list[str]:
    """Chunk prose: fences and pipe tables are atomic segments (see _segments), the rest is packed by sentence
    (see _chunk_prose, also for overlaps)."""
    units: list[tuple[str, bool]] = []
    for kind, seg in _segments(text, tilde_fences):
        if kind == "prose":
            prose = []
            for line in seg.splitlines(keepends=True):
                if line.strip() in headings:
                    units.extend((s, False) for s in split_sentences("".join(prose)))
                    prose = []
                    units.append((line.strip(), False))
                else:
                    prose.append(line)
            units.extend((s, False) for s in split_sentences("".join(prose)))
        else:
            seg = seg.strip()
            if seg:
                units.append((seg, True))
    if not units:
        return []
    return _chunk_prose(units, max_tokens, overlap_tokens, headings=headings, overlaps=overlaps)


def text_for_block(block: ParsedBlock) -> str:
    if block.block_type == "code":
        # Symbol names belong to metadata / embedding context, not copied source code.
        return block.text
    parts: list[str] = []
    if block.title:
        parts.append(f"TITLE: {block.title}")
    if block.caption:
        parts.append(f"CAPTION: {block.caption}")
    if block.table_markdown:
        parts.append(block.table_markdown)
    if block.latex:
        parts.append(f"EQUATION: {block.latex}")
    if block.text and block.text not in {block.table_markdown, block.latex}:
        parts.append(block.text)
    # enrich_blocks_with_vlm already writes "VISUAL SUMMARY: ..." into the text
    # of a block that had none of its own; do not repeat it a second time.
    # Compare only the prefix: the summary in text may have been truncated to the budget by tidy_visual_text,
    # and a full-string comparison would fail and append the uncapped original a second time
    summary = str(block.visual_summary or "").strip()
    if summary and summary[:60] not in (block.text or ""):
        parts.append(f"VISUAL SUMMARY: {summary}")
    return "\n".join(p.strip() for p in parts if p and p.strip()).strip()


# ── Blocks → chunks ───────────────────────────────────────────────────────

def tiny_threshold(max_tokens: int) -> int:
    """Same criterion as diagnose.tiny_threshold: 1/8 of the budget, no less than 16."""
    return max(16, int(max_tokens) // 8)


def _symbol(block: ParsedBlock) -> dict[str, Any]:
    sym = block.metadata.get("symbol") if isinstance(block.metadata, dict) else None
    return sym if isinstance(sym, dict) else {}


def _group_code_blocks(blocks: list[ParsedBlock], max_tokens: int) -> list[tuple[ParsedBlock, str]]:
    """Group code blocks by class: the class header + its method blocks become one chunk when they fit
    (attributed to the class header block); otherwise pack greedily, and methods that do not fit become
    chunks of their own. Other code blocks are left as they are. Returns [(owner block, text)]."""
    out: list[tuple[ParsedBlock, str]] = []

    def grouped(group: list[ParsedBlock]) -> tuple[ParsedBlock, str]:
        text = ""
        spans = []
        for member in group:
            if text:
                text += "\n"
            offset = len(text)
            text += text_for_block(member)
            spans.extend({**s, "offset": s["offset"] + offset} for s in member.metadata.get("source_spans", []))
        owner = replace(group[0], metadata={**group[0].metadata, "source_spans": spans})
        return owner, text
    i = 0
    while i < len(blocks):
        block = blocks[i]
        sym = _symbol(block)
        if block.block_type != "code" or sym.get("kind") != "class":
            out.append((block, text_for_block(block)))
            i += 1
            continue
        qual = str(sym.get("qualname") or sym.get("name") or "")
        members: list[ParsedBlock] = []
        j = i + 1
        while j < len(blocks):
            nxt = blocks[j]
            nsym = _symbol(nxt)
            if nxt.block_type == "code" and nsym.get("kind") == "method" and str(nsym.get("class") or "") == qual:
                members.append(nxt)
                j += 1
                continue
            break
        group: list[ParsedBlock] = [block]
        group_tokens = count_tokens(text_for_block(block))
        for member in members:
            t = count_tokens(text_for_block(member))
            if group_tokens + t > max_tokens and len(group) > 1:
                out.append(grouped(group))
                group, group_tokens = [member], t
                continue
            group.append(member)
            group_tokens += t
        out.append(grouped(group))
        i = j
    return out


def _heading_only(text: str, block: ParsedBlock | None = None) -> bool:
    """The whole chunk is a single heading / lead-in (only one short line remains after dropping the
    TITLE: lines)."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("TITLE:")]
    if len(lines) != 1:
        return False
    line = lines[0]
    if block is not None and (block.block_type == "title" or line in (block.metadata.get("heading_lines") or [])):
        return True
    return is_short_lead_in(line)


def _same_section(a: ParsedBlock, b: ParsedBlock) -> bool:
    return same_section(a, b)


def _same_slide(a: ParsedBlock, b: ParsedBlock) -> bool:
    """Slides are discrete units, so fragments never merge across slides; PDF pages are continuous, so merging
    across pages is allowed."""
    if a.slide_idx is None or b.slide_idx is None:
        return True
    return int(a.slide_idx) == int(b.slide_idx)


def _bind_heading_bodies(pieces: list[dict[str, Any]], max_tokens: int, overlap_tokens: int,
                         sources: SectionSources) -> list[dict[str, Any]]:
    """A heading travels with its prose, even when a side image sits between them.

    Bind by section and source layout before the short-fragment fallback. Repack
    within the ordinary budget and retain every member's source regions; a body
    chunk already packed to the budget is not split again for its heading, the
    heading may take it over the budget by its own size, up to GLUE_SLACK. Side
    images remain independent, in their original relative order. A short page
    tail may likewise join the next page's opening in the same section; a later
    heading in that next chunk must not hide the valid continuation.
    """
    out = []
    i = 0
    while i < len(pieces):
        h = pieces[i]
        j = i + 1
        heading_lines = [line.strip() for line in h["text"].splitlines() if line.strip()]
        known = h["block"].metadata.get("heading_lines") or []
        heading_only = bool(heading_lines) and all(
                line in known or h["block"].block_type == "title"
                for line in heading_lines)
        if h["block"].block_type in TEXT_LIKE_TYPES and (heading_only or h["tokens"] < tiny_threshold(max_tokens)):
            while heading_only and j < len(pieces) and pieces[j]["block"].block_type in VISUAL_TYPES:
                j += 1
            b = pieces[j] if j < len(pieces) else None
            remainder = None
            if b and b["block"].block_type in {"text", "list", "page", "slide"} and not starts_heading(b):
                # Only the body's opening section belongs to this heading. A
                # size-based chunk may also contain a later section; retain it
                # separately instead of rejecting the valid opening association.
                lines = b["text"].splitlines(keepends=True)
                cut = next((n for n, line in enumerate(lines) if line.strip() in
                            (b["block"].metadata.get("heading_lines") or [])), len(lines))
                if cut < len(lines):
                    prefix, tail = "".join(lines[:cut]).strip(), "".join(lines[cut:]).strip()
                    remainder = {"text": tail, "tokens": count_tokens(tail),
                                 "block": sources.locate(b["block"], tail, advance=False)}
                    b = {"text": prefix, "tokens": count_tokens(prefix),
                         "block": sources.locate(b["block"], prefix, advance=False)}
            paths = h["block"].metadata.get("_chunk_section_paths")
            terminal = replace(h["block"], metadata={**h["block"].metadata,
                "section_path": paths[-1], "_chunk_section_paths": [paths[-1]]}) if paths else h["block"]
            if (b and b["block"].block_type in {"text", "list", "page", "slide"}
                    and b["text"] and not starts_heading(b) and same_structure(terminal, b["block"])):
                # A long body may continue on another page; ownership starts at
                # its first source region, while the merged evidence keeps all.
                first = source_regions(b["block"])[0]
                entry = replace(b["block"], page_idx=first.get("page"), bbox=first.get("bbox"),
                                metadata={"source_regions": [first], "page_end": first.get("page")})
                bound_tokens = count_tokens(h["text"] + "\n" + b["text"])
                within_budget = bound_tokens <= max_tokens
                last_page = source_regions(h["block"])[-1].get("page")
                next_page = first.get("page")
                continues_page = last_page is not None and next_page == last_page + 1
                can_bind = heading_only or (continues_page and remainder and within_budget
                                            and same_structure(h["block"], b["block"]))
                if can_bind and (j == i + 1 or heading_body_flow(h["block"], entry, [p["block"] for p in pieces[i + 1:j]])):
                    text = h["text"] + "\n" + b["text"]
                    owner = combined_owner(b["block"], [h["block"], b["block"]])
                    offset, spans = 0, []
                    for p in (h, b):
                        paths = p["block"].metadata.get("_chunk_section_paths", [
                            list(p["block"].metadata.get("section_path") or [])])
                        for path in paths:
                            spans.append({"start": offset, "end": offset + len(p["text"]),
                                          "section_path": path, "source_regions": source_regions(p["block"])})
                        offset += len(p["text"]) + 1
                    metadata = {k: v for k, v in owner.metadata.items() if k != "embedded_source"}
                    # One entry per heading line: every reader of heading_lines compares single lines, so a
                    # two-line heading stored as one string was not recognised as a heading afterwards
                    headings = list(dict.fromkeys([*(heading_lines if heading_only else known),
                                                   *(metadata.get("heading_lines") or [])]))
                    owner = replace(owner, text=text, title=None, caption=None,
                                    metadata={**metadata, "section_spans": spans, "heading_lines": headings})
                    bound_sources = SectionSources([owner])
                    # A heading-only piece joins its body under the same limit as any fragment glued into a
                    # neighbour (GLUE_SLACK), and stays one chunk when it fits. Re-chunking regardless of the
                    # size used to split a body chunk that was already packed to the budget: one heading line
                    # more pushed its last sentences into an extra piece made of overlap plus those sentences,
                    # all of which the neighbouring chunks hold as well
                    if bound_tokens <= (int(max_tokens * GLUE_SLACK) if heading_only else max_tokens):
                        parts, leads = [text], [""]
                    else:
                        leads = []
                        parts = chunk_text(text, max_tokens, overlap_tokens, headings=frozenset(headings), overlaps=leads,
                                           tilde_fences=_tilde_fences(owner))
                    if leads:
                        leads[0] = h.get("overlap") or ""       # the first part starts where the heading piece started
                    out.extend({"text": part, "block": bound_sources.locate(owner, part), "tokens": count_tokens(part),
                                **({"overlap": lead} if lead else {})} for part, lead in zip(parts, leads))
                    out.extend(pieces[i + 1:j])
                    if remainder:
                        out.append(remainder)
                    i = j + 1
                    continue
        out.append(h)
        i += 1
    return out


def _glue_pieces(pieces: list[dict[str, Any]], max_tokens: int) -> list[dict[str, Any]]:
    """Fragment fallback. piece = {"text", "block", "tokens"}."""
    threshold = tiny_threshold(max_tokens)
    limit = int(max_tokens * GLUE_SLACK)

    def text_like(p: dict[str, Any]) -> bool:
        return p["block"].block_type in TEXT_LIKE_TYPES

    def owned_heading(p, nxt) -> bool:
        a, b = p["block"], nxt["block"]
        if is_inline_icon(b):
            return False
        if a.slide_idx is not None:
            return _same_slide(a, b)
        explicit = (a.block_type == "title"
                    or p["text"] in (a.metadata.get("heading_lines") or []))
        return explicit and same_column_before(a, b)

    def owned_lead_in(p, cand, prepend) -> bool:
        a, b = p["block"], cand["block"]
        if a.slide_idx is not None:
            return _same_slide(a, b)
        if not prepend or is_inline_icon(b) or not same_column_before(a, b):
            return False
        # An explicit forward reference supplies evidence of ownership; brevity
        # alone does not. This applies equally to PDF, DOCX and other documents.
        return re.search(r"下[图表]|如下|以下[图表]|\bfollowing\s+(?:table|figure|diagram)\b|"
                         r"\b(?:table|figure|diagram)\s+below\b", p["text"], re.I) is not None

    for _ in range(2):
        changed = False
        i = 0
        while i < len(pieces):
            p = pieces[i]
            if not text_like(p) or p["tokens"] >= threshold:
                i += 1
                continue
            nxt = pieces[i + 1] if i + 1 < len(pieces) else None
            prev = pieces[i - 1] if i > 0 else None
            # A heading-only fragment right before a figure / table: becomes the TITLE of that block
            if (nxt is not None and nxt["block"].block_type in VISUAL_TYPES | {"table"}
                    and _heading_only(p["text"], p["block"])
                    and _same_slide(p["block"], nxt["block"])
                    and owned_heading(p, nxt)):
                title = " ".join(clean_heading_text(l) for l in p["text"].splitlines()
                                 if l.strip() and not l.strip().startswith("TITLE:")).strip()
                if title and not nxt["text"].startswith("TITLE:"):
                    nxt["block"] = combined_owner(nxt["block"], [p["block"], nxt["block"]])
                    nxt["text"] = f"TITLE: {title}\n{nxt['text']}"
                    nxt["tokens"] = count_tokens(nxt["text"])
                    pieces.pop(i)
                    changed = True
                    continue
            # A prose fragment only merges with a neighbour of the same section and the same slide: two short
            # slides with the same title used to be merged into one chunk, leaving only the later slide's
            # slide_idx as the source page (Codex review F09); PDF pages are continuous, so _same_slide
            # lets them through
            if (nxt is not None and text_like(nxt) and _same_section(p["block"], nxt["block"])
                    and not starts_heading(nxt)
                    and _same_slide(p["block"], nxt["block"]) and p["tokens"] + nxt["tokens"] <= limit):
                nxt["block"] = combined_owner(nxt["block"], [p["block"], nxt["block"]])
                nxt["text"] = join_pieces(p["text"], nxt)
                nxt["overlap"] = p.get("overlap") or ""     # the merged chunk now starts where the fragment started
                nxt["tokens"] = count_tokens(nxt["text"])
                pieces.pop(i)
                changed = True
                continue
            if (prev is not None and text_like(prev) and _same_section(prev["block"], p["block"])
                    and not starts_heading(p)
                    and _same_slide(prev["block"], p["block"]) and prev["tokens"] + p["tokens"] <= limit):
                prev["block"] = combined_owner(prev["block"], [prev["block"], p["block"]])
                prev["text"] = join_pieces(prev["text"], p)
                prev["tokens"] = count_tokens(prev["text"])
                pieces.pop(i)
                changed = True
                continue
            # No prose neighbour in the same section (sandwiched between tables / images): a short paragraph
            # merges into the adjacent table / image chunk -- before it, it is that block's lead-in ("the
            # enterprise defaults to the following models:"); after it, its supplementary note. The slack is
            # 25% of the budget, same as for prose fragments: a PDF exported from slides has one big image
            # plus one title line per page, and the image chunk already sits right at the budget after its
            # description; not a single token over used to be allowed, so titles had to become chunks of
            # their own, and 8 of the 11 text chunks of a 16-page deck were fragments (2026-09-11)
            glued = False
            for cand, prepend in ((nxt, True), (prev, False)):
                if (cand is not None and cand["block"].block_type in VISUAL_TYPES | {"table"}
                        and owned_lead_in(p, cand, prepend)
                        and _same_section(p["block"], cand["block"])
                        and _same_slide(p["block"], cand["block"]) and cand["tokens"] + p["tokens"] <= limit):
                    cand["block"] = combined_owner(cand["block"], [p["block"], cand["block"]] if prepend else [cand["block"], p["block"]])
                    cand["text"] = f"{p['text']}\n{cand['text']}" if prepend else f"{cand['text']}\n{p['text']}"
                    cand["tokens"] = count_tokens(cand["text"])
                    pieces.pop(i)
                    changed = glued = True
                    break
            if glued:
                continue
            i += 1
        if not changed:
            break
    return pieces


def _embedded_code_blocks(blocks: list[ParsedBlock]) -> list[ParsedBlock]:
    """Route fenced listings through the same literal-source splitter as code files.

    Source offsets refer to the parsed parent block. Fences are presentation delimiters,
    not code, and are recorded as metadata instead of being inserted into every excerpt.
    """
    out = []
    for block in blocks:
        tilde = _tilde_fences(block)
        if block.block_type not in TEXT_LIKE_TYPES or not any(_fence_open(line, tilde) for line in block.text.split("\n")):
            out.append(block)
            continue
        cursor = 0
        for i, (kind, text) in enumerate(_segments(block.text, tilde)):
            start = block.text.find(text, cursor)
            cursor = start + len(text)
            if kind != "fence":
                if text.strip():
                    out.append(replace(block, text=text, block_id=f"{block.block_id}-part-{i}",
                                       metadata={**block.metadata, "embedded_source": {
                                           "block_id": block.block_id, "start": start, "end": cursor}}))
                continue
            opener, sep, body = text.partition("\n")
            match = _FENCE_OPEN_RE.match(opener)
            tail = body.rsplit("\n", 1)[-1]
            if _closes_fence(tail, match[1]):
                body = body[:-len(tail)] if tail else body
            if not body:
                continue
            metadata = {k: v for k, v in block.metadata.items() if k not in ("source_spans", "source_locator")}
            metadata.update({"code_language": match[2].strip(),
                             "embedded_source": {"block_id": block.block_id, "start": start + len(opener) + len(sep),
                                                 "end": start + len(opener) + len(sep) + len(body)}})
            out.append(replace(block, block_type="code", text=body, title=None, caption=None,
                               block_id=f"{block.block_id}-code-{i}", metadata=metadata))
    return out


def split_visual_text(text: str, max_tokens: int) -> list[str]:
    """Pack complete visual facts; keep each fact's conditions in the same piece.

    An individual fact longer than the budget remains atomic and is reported by
    diagnostics. Source tables/fences use the existing structural splitter.
    """
    if count_tokens(text) <= max_tokens:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    # The title and caption carried by every piece are those above SOURCE_TEXT_LABEL (see below): a line of the
    # source text that opens with TITLE: or CAPTION: is text of the page, and stays where it is printed.
    lines = text.splitlines()
    at = next((k for k, l in enumerate(lines) if l.strip() == SOURCE_TEXT_LABEL), len(lines))
    context = [line for line in lines[:at] if line.startswith(("TITLE:", "CAPTION:"))]
    prefix = "\n".join(context)
    if count_tokens(prefix) <= max_tokens // 3:
        text = "\n".join([line for line in lines[:at] if line not in context] + lines[at:])
    else:
        prefix = ""  # Keep an unusually long caption as body evidence, without truncation.

    body_budget = max(1, max_tokens - count_tokens(prefix + "\n") if prefix else max_tokens)

    def render(lines):
        return "\n".join(([prefix] if prefix else []) + lines)

    # A picture that was a table whose body is the picture (table_repair.route_image_only_tables) keeps the text its
    # place prints after SOURCE_TEXT_LABEL. It is text of the page whose cells were never established: never cut as a
    # table (lines printed with bars made a table segment, and a long one was cut by cell under made-up column
    # names), and a piece of it that opens a chunk gets the label again, as in a table (split_table_text)
    lines = text.splitlines()
    at = next((k for k, l in enumerate(lines) if l.strip() == SOURCE_TEXT_LABEL), None)
    segments = (_segments(text) if at is None       # without the label, cut as it always was
                else _segments("\n".join(lines[:at])) + [("source", "\n".join(lines[at:]))])
    spare = count_tokens(SOURCE_TEXT_LABEL) + 1
    after_label = False

    def add(value: str) -> None:
        if current and count_tokens(render(current + [value])) > max_tokens:
            parts.append(render(current))
            current.clear()
            if after_label:
                current.append(SOURCE_TEXT_LABEL)
        current.append(value)

    for kind, segment in segments:
        if kind in {"table", "fence"}:
            for part in chunk_text(segment, body_budget, 0):
                add(part)
        elif kind == "source":
            for line in segment.splitlines():
                if line.strip():
                    for part in chunk_text(line, max(1, body_budget - spare), 0):
                        add(part)
                after_label = True
        else:
            for line in segment.splitlines():
                if not line.strip():
                    continue
                if line.startswith("FACTS: "):
                    add(line)
                else:
                    for part in chunk_text(line, body_budget, 0):
                        add(part)
    if current:
        parts.append(render(current))
    return parts


def blocks_to_chunks(
    *,
    kb_id: str,
    file_key: int,
    content_version: str,
    parser_profile: str,
    blocks: list[ParsedBlock],
    max_tokens: int,
    overlap_tokens: int,
) -> list[UnifiedChunk]:
    from .sections import resolve_sections
    sections = SectionSources(blocks)
    pieces: list[dict[str, Any]] = []
    for block, text in _group_code_blocks(_embedded_code_blocks(blocks), max_tokens):
        if not text:
            continue
        overlaps: list[str] = []           # filled for prose only: what each part repeats from the part before it
        if block.block_type == "code":
            context = []
            if block.title and not _symbol(block):
                context.append(f"TITLE: {block.title}")
            if block.caption:
                context.append(f"CAPTION: {block.caption}")
            attached = "\n".join(context)
            context_sources = list(block.metadata.get("code_context_sources") or [])
            if pieces and owns_code_intro(resolve_sections(pieces[-1]["block"]),
                                          resolve_sections(sections.locate(block, text, advance=False))):
                candidate = "\n".join(x for x in (pieces[-1]["text"], attached) if x)
                if count_tokens(candidate) <= max_tokens // 4:
                    intro = pieces.pop()
                    attached = candidate
                    context_sources = source_regions(intro["block"]) + context_sources
            if attached and count_tokens(attached) > max_tokens // 4:
                # A document's listing caption is evidence too. Keep it searchable without
                # inserting prose into the copied code or assigning it source-code columns.
                metadata = {k: v for k, v in block.metadata.items() if k not in ("source_spans", "source_locator", "code_fragment")}
                caption = replace(block, block_type="text", block_id=block.block_id + "-caption", metadata=metadata)
                leads: list[str] = []
                caption_parts = chunk_text(attached, max_tokens, overlap_tokens, overlaps=leads)
                for part, lead in zip(caption_parts, leads):
                    pieces.append({"text": part, "block": caption, "tokens": count_tokens(part),
                                   **({"overlap": lead} if lead else {})})
                attached = ""
            if attached:
                block = replace(block, metadata={**block.metadata, "code_context": attached,
                                                 "code_context_sources": context_sources or source_regions(block)})
            parts = split_code(text, max(1, max_tokens - count_tokens(attached + "\n") - 1) if attached else max_tokens)
        elif block.block_type == "table":
            parts = split_table_text(text, max_tokens)
        elif block.block_type in VISUAL_TYPES:
            # Decoration is a model judgement, not permission to discard a
            # source image or assign its content to the preceding paragraph.
            # Preserve complete visual facts and split at fact boundaries.
            # Merged slides use the ordinary text splitter.
            parts = split_visual_text(text, max_tokens)
        else:
            headings = frozenset(block.metadata.get("heading_lines") or ())
            if block.block_type == "title":
                headings = headings | {block.text.strip()}
            parts = chunk_text(text, max_tokens, overlap_tokens,
                               headings=headings, overlaps=overlaps, tilde_fences=_tilde_fences(block))
        offset = 0
        for part_index, part in enumerate(parts):
            owner = block
            if block.block_type in VISUAL_TYPES and len(parts) > 1:
                # Each search hit returns its own facts, including late branches.
                # The full block remains available in the parsed source artifact.
                facts = [str(f) for f in block.metadata.get("visual_facts", []) if "FACTS: " + str(f) in part]
                owner = replace(block, metadata={**block.metadata, "visual_facts": facts,
                    "visual_fragment": {"index": part_index,
                                        "total": len(parts)}})
            if block.block_type == "code":
                spans = block.metadata.get("source_spans") or []
                if not spans:
                    locator = block.metadata.get("source_locator") or {}
                    if locator.get("kind") == "lines":
                        spans = [{"start": locator.get("start", 1), "end": locator.get("end", 1), "offset": 0, "length": len(text)}]
                location = code_locator(text, spans, offset, offset + len(part))
                owner = replace(block, metadata={**block.metadata, **({"source_locator": location} if location else {}),
                                                "code_fragment": {"start": offset, "end": offset + len(part)}})
                offset += len(part)
            owner = sections.locate(owner, part)
            pieces.append({"text": part, "block": owner, "tokens": count_tokens(evidence_text(part, owner.metadata)),
                           **({"overlap": overlaps[part_index]} if overlaps and overlaps[part_index] else {})})

    pieces = pack_prose(_glue_pieces(_bind_heading_bodies(
        pieces, max_tokens, overlap_tokens, SectionSources(blocks)), max_tokens), max_tokens)

    result: list[UnifiedChunk] = []
    per_block: dict[str, int] = {}
    notes = NotesBoundary()
    for piece in pieces:
        block = resolve_sections(piece["block"])
        text, tokens = piece["text"], piece["tokens"]
        # A chunk that starts inside a block's trailing notes (a slide's speaker notes, boundary given by the
        # parser in notes_from) repeats the notes' label line: which chunk a search returns must not decide
        # whether a note reads as slide text. Applied after packing, so the cuts and the overlaps stay as they
        # were; the label can take a chunk a few tokens over the budget, like a TITLE line does.
        label = notes.label_for(block, text)
        if label:
            text = f"{label}\n{text}"
            tokens = count_tokens(evidence_text(text, block.metadata))
        idx = per_block.get(block.block_id, 0)
        per_block[block.block_id] = idx + 1
        digest = hashlib.sha256(evidence_text(text, block.metadata).encode("utf-8")).hexdigest()
        chunk_uid = f"{kb_id}:{file_key}:{content_version}:{parser_profile}:{block.block_id}:{idx}:{digest}"
        result.append(
            UnifiedChunk(
                chunk_uid=chunk_uid,
                chunk_index=len(result),
                text=text,
                block=block,
                token_count=tokens,
            )
        )
    # The complete layout is part of every reference: even unchanged text may
    # acquire different positions or neighbors after a reparse.
    from ..utils import stable_json_hash
    revision = stable_json_hash([(c.chunk_uid, {k: v for k, v in c.block.metadata.items() if k not in CHUNKING_ONLY_METADATA},
                                  c.block.page_idx) for c in result])
    for chunk in result:
        chunk.chunk_uid += ":" + revision
    return result


# Block metadata that only steers chunking and says nothing about the layout: it stays out of the chunk revision,
# so a file whose chunks keep their text and layout keeps its chunk ids (notes_from: see sections.NotesBoundary)
CHUNKING_ONLY_METADATA = frozenset({"notes_from"})


# ── Embedding prefix ──────────────────────────────────────────────────────

EMBED_CONTEXT_MAX_CHARS = 200


def _compact_code_label(caption: str) -> bool:
    """A single listing label belongs with its code, not in a separate hit."""
    return bool(caption and not re.search(r"\s", caption.strip()) and count_tokens(caption) <= 8)


def embedding_context_for(chunk: UnifiedChunk, *, doc_name: str) -> str:
    """Embedding prefix: "document name > section path". Titles and captions are already written into the text
    by text_for_block and are not repeated here. When a chunk spans sibling chapters so its strict common
    section_path is empty, fall back to the non-empty section_paths it covers so retrieval still sees the
    chapter context."""
    section_parts = [str(x).strip() for x in (chunk.block.metadata.get("section_path") or []) if str(x).strip()]
    if not section_parts:
        seen_paths: list[list[str]] = []
        for raw_path in (chunk.block.metadata.get("section_paths") or []):
            cleaned = [str(x).strip() for x in (raw_path or []) if str(x).strip()]
            if cleaned and cleaned not in seen_paths:
                seen_paths.append(cleaned)
        # Drop paths that are a strict prefix of a deeper path already in the same chunk
        # (e.g. ["Ch1"] alongside ["Ch1", "1.1"]) to avoid repeating parent names within the 200-char cap.
        maximal = [
            p for p in seen_paths
            if not any(len(q) > len(p) and q[:len(p)] == p for q in seen_paths)
        ]
        if len(maximal) == 1:
            section_parts = maximal[0]
        elif len(maximal) >= 2:
            section_parts = [" / ".join(" > ".join(p) for p in maximal)]
    parts = [str(doc_name or "").strip()] + section_parts
    if chunk.block.block_type == "code" and _compact_code_label(chunk.block.caption or ""):
        # Keep the label searchable without modifying literal code or creating a
        # tiny extra chunk. It also remains in the original caption payload.
        parts.insert(0, str(chunk.block.caption))
    context = " > ".join(p for p in parts if p)
    return context[:EMBED_CONTEXT_MAX_CHARS]


def embedding_input(chunk: UnifiedChunk) -> str:
    """The text actually sent for embedding = prefix + body; the text in the payload stays the original body."""
    context = getattr(chunk, "embedding_context", None)
    text = evidence_text(chunk.text, chunk.block.metadata)
    return f"{context}\n{text}" if context else text
