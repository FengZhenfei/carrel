"""Recover PDF content and provenance from MinerU's existing structured output."""
from __future__ import annotations

import json
import re
import string
import unicodedata
from collections import Counter, defaultdict
from html import unescape as html_unescape
from html.entities import html5 as _NAMED_REFERENCES
from pathlib import Path

from lxml import etree, html

from ..headings import is_page_footer
from .common import bbox, caption_of, footnote_of, item_text, label_of, page_idx, walk_dicts


def recover_pdf_items(items: list[dict], payload: dict) -> list[dict]:
    items = [dict(item) for item in items]
    body_texts = {"".join(item_text(i).casefold().split()) for i in items if label_of(i) in {"text", "title"}}
    headers = defaultdict(list)
    for item in items:
        if label_of(item) in {"header", "page_header"}:
            headers["".join(item_text(item).casefold().split())].append(item)
    first_page = min((page_idx(i) for i in items if page_idx(i) is not None), default=1)
    for group in headers.values():
        pages = {page_idx(i) for i in group}
        for index, item in enumerate(group):
            text = item_text(item).strip()
            if not text or is_page_footer(text):
                continue
            if "".join(text.casefold().split()) in body_texts or (len(pages) == 1 and index > 0):
                continue
            box = bbox(item)
            height = box[3] - box[1] if box and len(box) == 4 else 0
            other_heights = [b[3] - b[1] for i in group if page_idx(i) != first_page
                             and (b := bbox(i)) and len(b) == 4]
            # Repeated running headers stay noise. A unique header can be a
            # cover title or body misclassified by the layout model. A larger
            # cover occurrence of a repeated title also carries document content.
            cover = (page_idx(item) == first_page and other_heights
                     and height > 1.5 * max(other_heights))
            if len(pages) > 1 and not cover:
                continue
            item["original_source_type"] = label_of(item)
            item["type"] = "title" if cover or (page_idx(item) == first_page and height >= 25) else "text"
            if item["type"] == "title":
                item["text_level"] = 1
    # The same for footers: a line the layout model called a footer and that stands on one page only is a
    # figure caption, a note or a credit, not page furniture (trial: 37 such blocks in 15 PDFs, among them
    # captions and a 222-character note). Footers carry page numbers in many forms, so texts that differ only
    # in their digits count as one footer; a line without a single letter is not content.
    footers = defaultdict(list)
    for item in items:
        if label_of(item) in {"footer", "page_footer"}:
            footers[re.sub(r"\d+", "0", "".join(item_text(item).casefold().split()))].append(item)
    for group in footers.values():
        item, text = group[0], item_text(group[0]).strip()
        if (len({page_idx(i) for i in group}) != 1 or not text or is_page_footer(text)
                or not re.search(r"[^\W\d_]", text) or "".join(text.casefold().split()) in body_texts):
            continue
        item["original_source_type"] = label_of(item)
        item["type"] = "text"
    continuations, assigned = {}, set()
    ends = _merged_table_ends(payload, continuations=continuations, assigned=assigned)
    for item in items:
        if "table" in label_of(item):
            key = (page_idx(item), Path(str(item.get("img_path") or item.get("image_path") or "")).name)
            if key in ends:
                item["source_page_end"] = ends[key]
                merged, regions = continuations[key]
                # The content_list body must be the same complete table, not
                # just a similarly named or partially recovered entry.
                if _table_rows(item.get("table_body") or item.get("html") or "") == merged:
                    item["_merged_table_continuations"] = regions
                    item["_merged_table_first_part"] = _first_part(payload, key)
    # Tables the row comparison cannot resolve, by the recogniser's own merge marks (_marked_table_ends). Nothing
    # is written unless exactly one content_list table is this merged table: same first page, same picture and the
    # same complete body.
    marked = _marked_table_ends(payload, ends, assigned)
    entries = defaultdict(list)
    for item in items if marked else []:
        if "table" in label_of(item):
            entries[(page_idx(item), Path(str(item.get("img_path") or item.get("image_path") or "")).name)].append(item)
    for key, (end, merged, regions) in marked.items():
        owners = entries.get(key, [])
        body = (owners[0].get("table_body") or owners[0].get("html") or "") if len(owners) == 1 else None
        if not isinstance(body, str) or _table_rows(body) != merged:
            continue
        owners[0]["source_page_end"] = end
        owners[0]["_merged_table_continuations"] = regions
        owners[0]["_merged_table_first_part"] = _first_part(payload, key)
        owners[0]["_merged_table_by_marks"] = True
    # MinerU can append discarded headers and footers after the page body. Restore only the
    # recovered items to their geometric neighbours; keep the other reading order.
    for item in list(items):
        box = bbox(item)
        if not item.get("original_source_type") or not box or len(box) != 4:
            continue
        neighbours = []
        for i, other in enumerate(items):
            ob = bbox(other)
            if other is item or page_idx(other) != page_idx(item) or not ob or len(ob) != 4:
                continue
            if label_of(other) in {"header", "page_header", "footer", "page_footer", "page_number"}:
                continue
            overlap = min(box[2], ob[2]) - max(box[0], ob[0])
            if overlap > 0 and overlap >= .5 * min(box[2] - box[0], ob[2] - ob[0]):
                neighbours.append((i, other, ob))
        below = [n for n in neighbours if n[2][1] >= box[3]]
        above = [n for n in neighbours if n[2][3] <= box[1]]
        target = min(below, key=lambda n: n[2][1]) if below else max(above, key=lambda n: n[2][3]) if above else None
        if target:
            items.remove(item)
            index = next(i for i, v in enumerate(items) if v is target[1])
            items.insert(index if below else index + 1, item)
    return items


def merge_table_placeholders(items: list[dict], path=None) -> list[dict]:
    """Fold proven upstream continuation placeholders into their owning table.

    Run after note attachment so continuation footnotes and their locations
    travel with the parent. An uncertain or nonempty entry remains independent.

    A continuation known from the recogniser's merge marks is part of the table whatever its place prints, and its
    entry has no body, picture or caption, so it makes no block: left where it is, neither its place nor the text
    printed there reaches a chunk. Its region therefore always goes with the table, and what the source prints there
    is compared with the finished table after review, where text the table lacks can still be kept
    (table_repair.supplement_table_continuations). A continuation the row comparison found is decided as before.
    """
    items = [dict(item) for item in items]
    claims, unclaimed, firsts = defaultdict(list), [], {}
    for parent_index, parent in enumerate(items):
        by_marks = bool(parent.pop("_merged_table_by_marks", False))
        first = parent.pop("_merged_table_first_part", None)
        if first:
            firsts[parent_index] = first
        for region in parent.pop("_merged_table_continuations", []):
            box = region["bbox"]
            candidates = [i for i, child in enumerate(items)
                if i != parent_index and label_of(child) == "table"
                and page_idx(child) == region["page"] and not item_text(child) and not caption_of(child)
                and not (child.get("img_path") or child.get("image_path"))
                and (cb := bbox(child)) and max(abs(a-b) for a,b in zip(cb, box)) <= 2]
            if len(candidates) == 1:
                claims[candidates[0]].append((parent_index, region, by_marks))
            elif by_marks and not any(
                    i != parent_index and label_of(child) == "table" and page_idx(child) == region["page"]
                    and (cb := bbox(child)) and max(abs(a - b) for a, b in zip(cb, box)) <= 2
                    for i, child in enumerate(items)):
                unclaimed.append((parent_index, region))     # the result has no entry at the place of this part
    removed = set()
    for child_index, owners in claims.items():
        # A claim the row comparison makes is decided as it always was; a claim from the marks never stands in its way.
        owners = [owner for owner in owners if not owner[2]] or owners
        if len(owners) != 1:
            continue
        parent_index, region, by_marks = owners[0]
        parent, child = items[parent_index], items[child_index]
        # The rows of the part are in the table whether or not its entry is folded (a caption that says the table
        # goes on keeps the entry: the table lacks that word). Not when another entry stands at the same place: it
        # has content of its own (an empty one would have made two candidates), counted on its page.
        if not any(i not in (parent_index, child_index) and label_of(other) == "table"
                   and page_idx(other) == region["page"] and (ob := bbox(other))
                   and max(abs(a - b) for a, b in zip(ob, region["bbox"])) <= 2 for i, other in enumerate(items)):
            _record_part(parent, firsts.get(parent_index), region)
        if not by_marks and not _continuation_text_covered(parent, child, path):
            continue
        parent["table_footnote"] = list(dict.fromkeys(s for s in (footnote_of(parent), footnote_of(child)) if s))
        parent["_pdf_table_note_sources"] = (list(parent.get("_pdf_table_note_sources") or [])
                                            + list(child.get("_pdf_table_note_sources") or []))
        _keep_continuation(parent, region, by_marks)
        removed.add(child_index)
    for parent_index, region in unclaimed:
        _record_part(items[parent_index], firsts.get(parent_index), region)
        _keep_continuation(items[parent_index], region, True)
        for key in ("_pdf_merged_table_sources", "_pdf_marked_table_sources"):
            items[parent_index][key].sort(key=lambda source: source["page"])
    return [item for i, item in enumerate(items) if i not in removed]


def _record_part(parent: dict, first: dict | None, region: dict) -> None:
    """A later part of a table merged across pages whose place is settled (one empty entry there, or none for a part
    known from the marks), with what the recogniser read there, after the first part. Working data of the text-layer
    check (pdf_textlayer.table_parts_by_page), carried as table_part_texts (mineru_pdf). A part whose place holds an
    entry with content of its own, or that two tables claim, is not recorded: its page is checked as any page."""
    if first:
        parent["_pdf_merged_table_parts"] = (list(parent.get("_pdf_merged_table_parts") or [dict(first)])
            + [{"page": region["page"], "bbox": region["bbox"], "text": str(region.get("text") or "")}])


def _keep_continuation(parent: dict, region: dict, by_marks: bool) -> None:
    """The place of a continuation becomes a source region of its table. One known from the marks is also listed
    with the recogniser's reading of it, to be compared with the source once the table is finished."""
    place = {"page": region["page"], "bbox": region["bbox"]}
    parent["_pdf_merged_table_sources"] = list(parent.get("_pdf_merged_table_sources") or []) + [place]
    if by_marks:
        parent["_pdf_marked_table_sources"] = list(parent.get("_pdf_marked_table_sources") or []) + [dict(region)]


def _continuation_text_covered(parent: dict, child: dict, path) -> bool:
    # Retain a placeholder if its native PDF text still contributes evidence
    # missing from the merged OCR table. This is the same span check used by
    # table review; an upstream merge alone cannot prove OCR completeness.
    if path is None:
        return True
    try:
        import pymupdf
        doc = pymupdf.open(path)
    except Exception:
        return True  # No native evidence is available to the review layer either.
    from .pdf_evidence import _norm, _rect, _span_present, table_evidence_text
    with doc:
        page = page_idx(child)
        if page is None or not 1 <= page <= len(doc):
            return False
        page = doc[page - 1]
        spans = [s.get("text", "").strip() for block in page.get_text("dict", clip=_rect(page, bbox(child))).get("blocks", [])
                 for line in block.get("lines", []) for s in line.get("spans", [])]
    if any("\ufffd" in s or "\x00" in s for s in spans):
        return True
    body = table_evidence_text("\n".join([item_text(parent), caption_of(parent), footnote_of(parent), footnote_of(child)]))
    return all(_span_present(s, body) for s in spans
               if len(_norm(s)) >= 2 and not re.fullmatch(r"[\s\-‐‑‒–—]+", s))


def _middle_pages(payload: dict) -> list[dict]:
    for obj in walk_dicts(payload):
        middle = obj.get("middle_json")
        if isinstance(middle, str):
            try:
                middle = json.loads(middle)
            except (ValueError, TypeError):
                continue
        if isinstance(middle, dict) and isinstance(middle.get("pdf_info"), list):
            return middle["pdf_info"]
    return []


def _table_rows(value: str) -> list[tuple[str, ...]]:
    try:
        root = html.fromstring(value)
    except (ValueError, etree.ParserError):
        return []
    return [tuple("".join("".join(cell.itertext()).split()) for cell in row.xpath("./th|./td"))
            for row in root.xpath(".//tr") if row.xpath("./th|./td")]


def _table_htmls(blocks: list[dict]) -> list[tuple[str, str]]:
    out = []
    for block in blocks:
        if block.get("type") != "table":
            continue
        for span in walk_dicts(block):
            if span.get("type") == "table" and span.get("html"):
                out.append((Path(str(span.get("image_path") or "")).name, span["html"]))
    return out


def _tables(blocks: list[dict]) -> list[tuple[str, list[tuple[str, ...]]]]:
    return [(name, _table_rows(value)) for name, value in _table_htmls(blocks)]


# A formula the recogniser read in a cell is written <eq>…</eq> in the part as read. When it delivers the table, it
# writes the formula, unescaped, between its inline formula delimiters instead (MinerU:
# _replace_eq_tags_in_table_html): "$" by default, "\(" and "\)" where it is configured so.
_FORMULA = re.compile(r"<eq>(.*?)</eq>", re.DOTALL)
_FORMULA_DELIMITERS = (("$", "$"), ("\\(", "\\)"))


def _delivered_as_read(body: str, part: str) -> bool:
    """The delivered table (body) holds the rows of the part as it was read, white space aside: as they stand, or
    with the formulas of the part written as the recogniser delivers them. A sign that no formula of the part
    explains, the "$" of an amount included, is not explained away."""
    rows = _table_rows(body)
    if rows == _table_rows(part):
        return True
    return bool(_FORMULA.search(part)) and any(
        rows == _table_rows(_FORMULA.sub(lambda m: f" {left}{html_unescape(m.group(1))}{right} ", part))
        for left, right in _FORMULA_DELIMITERS)


def tables_beyond_their_parts(items: list[dict], payload: dict) -> set[int]:
    """The tables, by their index in items, that are not what the recogniser read in their own picture.

    A table the recogniser merged across pages, or across the tiles of a long page, stands at the place of its first
    part with the rows of all its parts, while its picture and its place show the first part only. What is checked
    against that picture cannot speak for the other parts (table_repair.review_pdf_tables). Such a table is known by
    what it holds: other rows, or other text in a cell, than the part that was read at its place. Whether its last
    page is known does not matter.

    A table that was not merged is delivered as it was read, with one change: each formula the recogniser read in a
    cell is delivered between its inline formula delimiters (_delivered_as_read). Anything else that differs, white
    space aside, is content of another part: a sign, a bracket or the "$" of an amount as well. A table whose part
    cannot be named (no picture, several parts with the same picture) is not judged, and neither is any table when
    the result has no record of the parts.
    """
    parts = defaultdict(list)
    for page in _middle_pages(payload):
        for name, value in _table_htmls(page.get("preproc_blocks") or []):
            parts[(page_idx(page), name)].append(value)
    found = set()
    for index, item in enumerate(items if parts else []):
        if "table" not in label_of(item):
            continue
        body = item.get("table_body") or item.get("html") or ""
        name = Path(str(item.get("img_path") or item.get("image_path") or "")).name
        own = parts.get((page_idx(item), name)) or []
        if name and isinstance(body, str) and body and len(own) == 1 and not _delivered_as_read(body, own[0]):
            found.add(index)
    return found


def _table_region(page: dict, image_name: str) -> dict | None:
    size = page.get("page_size") or []
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
        return None
    matches = [bbox(block) for block in page.get("preproc_blocks") or []
               if any(name == image_name for name, _ in _tables([block]))]
    if len(matches) != 1 or not matches[0]:
        return None
    box = [v / size[i % 2] * 1000 for i, v in enumerate(matches[0])]
    if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
        return None
    return {"page": page_idx(page), "bbox": box}


def _part_text(page: dict, image_name: str) -> str:
    """All the recogniser read of the table block of the page that holds image_name: its cells, and the text of its
    caption and notes (a part that says the table goes on has a caption of its own, which the merge empties). Empty
    when the page has no single such block. Weighed against what the page prints at the part's place
    (pdf_textlayer.table_parts_by_page)."""
    blocks = [block for block in page.get("preproc_blocks") or [] if any(name == image_name for name, _ in _tables([block]))]
    if len(blocks) != 1:
        return ""
    cells = [cell for _, rows in _tables(blocks) for row in rows for cell in row]
    notes = [str(span.get("content") or "") for part in blocks[0].get("blocks") or [] if isinstance(part, dict)
             and part.get("type") in ("table_caption", "table_footnote") for line in part.get("lines") or []
             if isinstance(line, dict) for span in line.get("spans") or [] if isinstance(span, dict)]
    return " ".join(text for text in cells + notes if text)


def _first_part(payload: dict, key: tuple) -> dict | None:
    """The place of the first part of a table merged across pages (key: its first page and picture) and what the
    recogniser read there, as for its later parts."""
    page = next((p for p in _middle_pages(payload) if page_idx(p) == key[0]), None)
    region = _table_region(page, key[1]) if page else None
    return {**region, "text": _part_text(page, key[1])} if region else None


def _merged_table_ends(payload: dict, *, continuations: dict | None = None,
                       assigned: set | None = None) -> dict[tuple[int, str], int]:
    # preproc_blocks retain physical-page fragments; para_blocks may already
    # contain a merged table whose content_list entry names only its first page.
    # assigned: receives (page, picture) of every fragment given to a resolved table.
    pages = _middle_pages(payload)
    pages_by_number = {page_idx(p): p for p in pages}
    originals = {page_idx(p): _tables(p.get("preproc_blocks") or []) for p in pages}
    ends = {}
    for page in pages:
        start = page_idx(page)
        if start is None:
            continue
        local = dict(originals.get(start, []))
        for image_name, merged in _tables(page.get("para_blocks") or []):
            first = local.get(image_name, [])
            if not image_name or not first or len(merged) <= len(first) or merged[:len(first)] != first:
                continue
            remaining = merged[len(first):]
            end = start
            regions, parts = [], []
            while remaining and end + 1 in originals:
                # Require an exact, unique row-sequence match on the adjacent
                # page. Shared column labels alone never establish provenance.
                candidates = []
                for name, rows in originals[end + 1]:
                    if rows and rows[0] == first[0]:
                        rows = rows[1:]
                    if rows and remaining[:len(rows)] == rows:
                        candidates.append((name, rows))
                if len(candidates) != 1:
                    break
                name, rows = candidates[0]
                remaining = remaining[len(rows):]
                end += 1
                parts.append((end, name))
                region = _table_region(pages_by_number[end], name)
                if region is not None:
                    regions.append({**region, "text": _part_text(pages_by_number[end], name)})
            if not remaining:
                ends[(start, image_name)] = end
                if continuations is not None:
                    continuations[(start, image_name)] = (merged, regions)
                if assigned is not None:
                    assigned.update(parts)
    return ends


def _merge_mark(block) -> bool | None:
    """Whether the recogniser merged this table into the table before it. Such a table stays where it was, with every
    part emptied and marked lines_deleted (MinerU: utils.table_merge.merge_table).

    True: so marked. False: no mark on it. None: marked in part, or marked and not emptied; the recogniser writes no
    such record, and nothing is read from one."""
    if not isinstance(block, dict) or block.get("type") != "table":
        return False
    parts = block.get("blocks")
    parts = parts if isinstance(parts, list) else []
    marked = [isinstance(part, dict) and bool(part.get("lines_deleted")) for part in parts]
    if not any(marked):
        return False
    return True if all(marked) and not any(part.get("lines") for part in parts) else None


# What an ampersand in a cell means depends on who reads it. MinerU rewrites the table it merges rows into with
# BeautifulSoup's html.parser; the fragments keep the HTML the recogniser wrote, and lxml reads them here. To the one
# "&lang=en" holds a character and "&region=" is text, to the other it is the other way round. To compare the text of
# a merged table with the text of its fragments, an ampersand is therefore taken out before either is read (with the
# "amp;", "lt;" or "gt;" a rewrite puts after it), so that the name after it stays as letters on both sides. What is
# left of the difference is the character the rewrite put for a name: one or two per ampersand, and one of those a
# named reference can stand for (the letters of "&fjlig;" are in its name anyway).
_AMPERSAND = re.compile(r"&(?!#)(?:(?:amp|lt|gt);)*")
_FROM_REFERENCES = frozenset("".join(_NAMED_REFERENCES.values())) - frozenset(string.ascii_letters + string.digits)


def _table_html(blocks: list[dict], image_name: str | None = None) -> list[str]:
    """The HTML of the tables _tables reads in these blocks; with a name, of the tables with that picture only."""
    return [span["html"] for block in blocks if block.get("type") == "table" for span in walk_dicts(block)
            if span.get("type") == "table" and isinstance(span.get("html"), str) and span["html"]
            and (image_name is None or Path(str(span.get("image_path") or "")).name == image_name)]


def _letters(tables: list[str]) -> Counter:
    """How often each character stands in the cells of these tables, given as HTML, with every ampersand taken out
    first (_AMPERSAND). White space is not counted (_table_rows)."""
    return Counter(char for value in tables for row in _table_rows(_AMPERSAND.sub(" ", value))
                   for cell in row for char in cell)


def _reading(tables: list[str]) -> dict[str, list[list[str]]]:
    """What the recogniser read in these tables, given as HTML: their rows, each cell in NFKC and without white space
    (_table_rows). Compared with the lines the source prints at the same place (table_repair._unread_characters)."""
    return {"rows": [[unicodedata.normalize("NFKC", cell) for cell in row] for value in tables for row in _table_rows(value)]}


def _note_boxes(page: dict, block: dict) -> list[list[float]]:
    """The places of the caption and of the notes of a table block of the page, in thousandths of the page. What is
    printed there is no row of the table, a caption that says the table goes on included."""
    size = page.get("page_size") or []
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
        return []
    return [[v / size[i % 2] * 1000 for i, v in enumerate(box)] for part in block.get("blocks") or []
            if isinstance(part, dict) and part.get("type") in ("table_caption", "table_footnote") and (box := bbox(part))]


def _text_from_elsewhere(merged: list[str], printed: list[str]) -> bool:
    """Whether the merged table holds text that the fragments it was merged from do not have. Beyond those, only
    what a rewrite can have put for the ampersands of the fragments is let through (_AMPERSAND)."""
    extra = _letters(merged) - _letters(printed)
    return bool(set(extra) - _FROM_REFERENCES
                or sum(extra.values()) > 2 * sum(len(_AMPERSAND.findall(value)) for value in printed))


def _marked_table_ends(payload: dict, resolved: dict, assigned: set | None = None) -> dict[tuple[int, str], tuple[int, list, list[dict]]]:
    """Last page, rows and continuation regions of the cross-page tables _merged_table_ends cannot resolve, read from
    the recogniser's merge marks.

    The recogniser merges the table that is the first block of a page into the table that is the last block of the
    page before. In doing so it can join a row the page break cut in two or keep a repeated header row as data, so
    the merged rows are not the rows of the fragments one after another, and comparing rows finds no end. The merge
    itself is on record: the table that was merged away stays as the first block of its page (_merge_mark).

    Only what the marks state is used; how the rows were joined is not guessed. A table is left out when
      - text follows it on a page whose successor was merged into that page (the marks do not say into which block),
      - a mark on its way is one the recogniser does not write (_merge_mark: None), on the table itself, on the
        first block of a following page or on the last block of a page it passes,
      - a merged-away block has no single fragment at its place in the page as recognised,
      - one of its fragments is a fragment the row comparison gave to a table (assigned),
      - its rows are those of its own fragment (nothing was taken in), fewer, or more than all its fragments have,
      - it holds text that its fragments do not have: a page went into it that the marks do not show.
    The caller writes a range only after it has found the one content_list table with these rows.
    """
    pages = _middle_pages(payload)
    by_number = {page_idx(p): p for p in pages}
    originals = {number: _tables(p.get("preproc_blocks") or []) for number, p in by_number.items()}
    found = {}
    for start, page in by_number.items():
        blocks = page.get("para_blocks") or []
        if start is None or not blocks or blocks[-1].get("type") != "table" or _merge_mark(blocks[-1]) is not False:
            continue
        tables = _tables([blocks[-1]])
        if len(tables) != 1 or not tables[0][0] or (start, tables[0][0]) in resolved:
            continue
        image_name, merged = tables[0]
        own = [rows for name, rows in originals.get(start, []) if name == image_name]
        end, holder, fragments, decided = start, blocks[-1], [], True
        printed = _table_html(page.get("preproc_blocks") or [], image_name)     # the HTML of every fragment
        while decided:
            following = (by_number.get(end + 1) or {}).get("para_blocks") or []
            mark = _merge_mark(following[0]) if following else False
            if not mark:
                decided = mark is False
                break
            here = by_number[end].get("para_blocks") or []
            if here[-1] is not holder:
                # Another table at the foot of this page took the next page's rows. If text is what follows our
                # table, the marks do not say which block took them; a merged-away block there took nothing.
                decided = _merge_mark(here[-1]) is False and here[-1].get("type") == "table"
                break
            end, holder = end + 1, following[0]
            same_place = [block for block in by_number[end].get("preproc_blocks") or []
                          if block.get("type") == "table" and bbox(block) and bbox(block) == bbox(holder)]
            fragment = _tables(same_place) if len(same_place) == 1 else []
            if len(fragment) != 1 or not fragment[0][0]:
                decided = False
                break
            fragments.append((end, *fragment[0], _table_html(same_place), _note_boxes(by_number[end], same_place[0])))
            printed += fragments[-1][3]
        if not decided or end == start or len(own) != 1:
            continue
        if assigned and any((number, name) in assigned for number, name, *_ in fragments):
            continue
        # A row joined across the break adds no row, so the count may stay the same; the rows may not.
        if merged == own[0] or not len(own[0]) <= len(merged) <= len(own[0]) + sum(len(rows) for _, _, rows, *_ in fragments):
            continue
        # Whatever was done to the rows, their text is the text of these fragments, less the header rows that were
        # dropped. Text from anywhere else means a page was merged in whose mark is missing: no range, not half a one.
        if _text_from_elsewhere(_table_html([blocks[-1]]), printed):
            continue
        regions = [{**region, "reading": _reading(written), "notes": notes, "text": _part_text(by_number[number], name)}
                   for number, name, _, written, notes in fragments
                   if (region := _table_region(by_number[number], name)) is not None]
        found[(start, image_name)] = (end, merged, regions)
    return found
