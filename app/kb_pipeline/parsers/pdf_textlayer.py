"""Text-layer cross-check for PDFs.

A recogniser that cannot render fonts a PDF does not embed returns such pages without their Chinese text (SimSun
with the GBK-EUC-H encoding, common in PDFs exported by WPS and in many Chinese e-books: only digits and Latin text
came back). The PDF's own text layer still holds the text, so the loss can be seen:
  1. compare, page by page, the CJK character counts of the recogniser's output and of the PyMuPDF text layer;
  2. confirm suspicious pages through the fonts: only CJK drawn with non-embedded fonts and outside figure regions
     counts, so tables of contents and pages the recogniser turned into images are not flagged.
A table the recogniser merged across pages stands on its first page with the text of all its parts: what a later
page prints at the place of a part, and the table holds, is not looked for on that page (table_parts_by_page).
A page confirmed this way stops the parse (pdf_enhanced raises a NonRetryableParseError and drops the cached
recognition result): indexing the document without the text of those pages would lose content without a trace. The cause lies in the recogniser's installation (no CJK
fonts in its container), which a retry does not change; once the fonts are there the file is parsed again.

Until 2026-11 lost pages were rendered into images and sent through the recogniser a second time, and what was
still lost was indexed with a "degraded" mark. That repair was removed: the cause was fixed where it belongs (the
recogniser's image installs CJK fonts), the repair never ran after that, and splicing the re-recognised pages back
lost or repeated the rows of tables merged across pages.
Without PyMuPDF the whole check is skipped. Page numbers follow the pipeline convention, 1-based
(common.page_idx adds one to MinerU's 0-based index); PyMuPDF's 0-based numbers are converted inside this module."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from ..models import ParsedBlock

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MIN_LAYER_CJK = 20          # a page needs this many CJK characters drawn with non-embedded fonts to count as "has Chinese to lose"
KEEP_RATIO = 0.5            # MinerU keeping fewer than half of the text layer's CJK characters counts as lost
NON_TEXT_TYPES = {"image", "chart"}   # figure text is written by the VLM stage, not taken from the text layer

DetailFn = Callable[[list[int], dict[int, list[list[float]]]], dict[int, tuple[int, int]]]


def cjk_count(text: str | None) -> int:
    return len(CJK_RE.findall(text or ""))


def text_layer_cjk_by_page(path: Path) -> dict[int, int] | None:
    """CJK characters in the text layer of each page (1-based); None when PyMuPDF is missing or the file
    cannot be read, which skips the check."""
    try:
        import pymupdf  # PyMuPDF, optional dependency
    except ImportError:
        return None
    try:
        with pymupdf.open(str(path)) as doc:
            return {i + 1: cjk_count(page.get_text()) for i, page in enumerate(doc)}
    except Exception:
        return None


def _kept_text(block: ParsedBlock) -> str:
    """What of a block is counted for its page: its text (a table's notes are in it, mineru_pdf) and, for a table,
    its caption, which the table's chunk holds as well (chunker.text_for_block)."""
    return "\n".join([block.text or "", block.caption or ""]) if block.block_type == "table" else block.text or ""


def blocks_cjk_by_page(blocks: list[ParsedBlock]) -> dict[int, int]:
    out: dict[int, int] = {}
    for block in blocks:
        if block.page_idx is None or block.block_type in NON_TEXT_TYPES:
            continue
        out[int(block.page_idx)] = out.get(int(block.page_idx), 0) + cjk_count(_kept_text(block))
    return out


def candidate_pages(layer: dict[int, int], got: dict[int, int], *, min_layer: int = MIN_LAYER_CJK,
                    keep_ratio: float = KEEP_RATIO) -> list[int]:
    """Cheap first pass: pages whose text layer has Chinese that MinerU did not keep (totals only; whether the
    page really lost text is confirmed by page_details)."""
    return [page for page, n in sorted(layer.items()) if n >= min_layer and got.get(page, 0) < n * keep_ratio]


def figure_boxes_by_page(blocks: list[ParsedBlock]) -> dict[int, list[list[float]]]:
    """Regions MinerU recognised as images / charts, per page; text-layer CJK inside them does not count as
    lost (the VLM stage adds it)."""
    out: dict[int, list[list[float]]] = {}
    for block in blocks:
        if block.page_idx is None or block.block_type not in NON_TEXT_TYPES or not block.bbox or len(block.bbox) < 4:
            continue
        # A picture without a file and without text of its own is one the recogniser named and did not deliver, kept
        # for its caption (mineru_pdf.missing_picture_file). The VLM stage has nothing to read there, so text in
        # its region is lost like any other; while such items were dropped, their region never counted either.
        if not block.visual_ref and not (block.text or "").strip():
            continue
        out.setdefault(int(block.page_idx), []).append([float(v) for v in block.bbox[:4]])
    return out


def _box_fraction(box: list[float], width: float, height: float) -> tuple[float, float, float, float]:
    """MinerU 3.x bboxes are per-mille page coordinates (0-1000); values above 1000 are taken as PDF points."""
    if all(0 <= v <= 1000 for v in box):
        return box[0] / 1000, box[1] / 1000, box[2] / 1000, box[3] / 1000
    return box[0] / width, box[1] / height, box[2] / width, box[3] / height


def _rects(page: Any, boxes: list[list[float]]) -> list[Any]:
    import pymupdf

    width, height = float(page.rect.width), float(page.rect.height)
    rects = []
    for box in boxes:
        x0, y0, x1, y1 = _box_fraction(box, width, height)
        rects.append(pymupdf.Rect(x0 * width, y0 * height, x1 * width, y1 * height))
    return rects


def _cjk_spans(page: Any, figures: list[list[float]]):
    """The spans of a page's text layer that hold CJK characters, outside figure regions (more than half of a span
    inside one), each with its rectangle and whether its font is one the file does not embed."""
    import pymupdf

    fonts = page.get_fonts(full=True)
    nonembedded = {str(f[3]).split("+", 1)[-1] for f in fonts if f[1] == "n/a"} | {str(f[4]).split("+", 1)[-1] for f in fonts if f[1] == "n/a"}
    rects = _rects(page, figures)
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if not cjk_count(span.get("text", "")):
                    continue
                rect = pymupdf.Rect(span["bbox"])
                if rect.get_area() > 0 and any((rect & fig).get_area() > 0.5 * rect.get_area() for fig in rects):
                    continue
                yield span, rect, str(span.get("font", "")).split("+", 1)[-1] in nonembedded


def page_detail(page: Any, boxes: list[list[float]]) -> tuple[int, int]:
    """CJK characters of one page's text layer outside figure regions, and how many of them are drawn with
    non-embedded fonts."""
    total = non = 0
    for span, _, nonembedded in _cjk_spans(page, boxes):
        count = cjk_count(span.get("text", ""))
        total += count
        if nonembedded:
            non += count
    return total, non


def page_details(path: Path, pages: list[int], boxes: dict[int, list[list[float]]]) -> dict[int, tuple[int, int]]:
    """Confirm candidate pages one by one (reads fonts and spans, slower than text_layer_cjk_by_page, hence
    candidates only)."""
    try:
        import pymupdf
    except ImportError:
        return {}
    out: dict[int, tuple[int, int]] = {}
    try:
        with pymupdf.open(str(path)) as doc:
            for page_no in pages:
                if 1 <= page_no <= doc.page_count:
                    out[page_no] = page_detail(doc[page_no - 1], boxes.get(page_no, []))
    except Exception:
        return out
    return out


def _merged_parts(block: ParsedBlock) -> list[tuple[int, list[float], str]] | None:
    """The parts of a table the recogniser merged across pages, as recorded with it (mineru_pdf: table_part_texts):
    (page, place, what the recogniser read there), for the pages of the table's range. None for any other block, and
    for a table whose first part or whose later parts are not known: it is counted as before."""
    first, last = block.page_idx, block.metadata.get("page_end")
    if block.block_type != "table" or not isinstance(first, int) or not isinstance(last, int) or last <= first:
        return None
    parts = []
    for part in block.metadata.get("table_part_texts") or []:
        page, box, text = (part.get("page"), part.get("bbox"), part.get("text")) if isinstance(part, dict) else (None,) * 3
        if (isinstance(page, int) and first <= page <= last and isinstance(text, str) and isinstance(box, (list, tuple))
                and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            parts.append((page, [float(v) for v in box], text))
    pages = {page for page, _, _ in parts}
    return parts if first in pages and pages - {first} else None


def _table_text(block: ParsedBlock) -> str:
    """What a table holds: its text, its caption and its note."""
    return "\n".join([block.text or "", block.caption or "", str(block.metadata.get("source_footnote") or "")])


def first_page_parts(blocks: list[ParsedBlock]) -> dict[int, int]:
    """CJK characters a table merged across pages holds of its later parts, by the table's first page.

    The recogniser keeps the whole table on its first page, where blocks_cjk_by_page counts it, its caption included.
    Counted there, the later parts can make up for text the first page lost: these characters are taken off the first
    page's count, and what the first page prints is weighed against what its own part holds. Of the table's
    characters, those its first part reads (a header row the later parts repeat, a caption) stay with the first page;
    a caption only a later part reads is that part's."""
    out: dict[int, int] = {}
    for block in blocks:
        parts = _merged_parts(block)
        if not parts:
            continue
        own = Counter(char for page, _, text in parts if page == block.page_idx for char in CJK_RE.findall(text))
        later = Counter(char for page, _, text in parts if page != block.page_idx for char in CJK_RE.findall(text))
        held = (Counter(CJK_RE.findall(_kept_text(block))) - own) & later
        out[block.page_idx] = out.get(block.page_idx, 0) + sum(held.values())
    return out


def table_parts_by_page(path: Path, blocks: list[ParsedBlock], pages: set[int],
                        figures: dict[int, list[list[float]]]) -> dict[int, tuple[int, int]]:
    """CJK characters of the text layer, on each of these pages, that stand at the place of a later part of a table
    the recogniser merged across pages, that the recogniser read in that part (_merged_parts: its cells, a header row
    it repeats, its own caption and notes) and that the table holds (_table_text: a caption that says the table goes
    on is the table's caption): (all of them, those drawn with non-embedded fonts), outside figure regions as
    page_detail counts.

    The page of such a part has no block for it: the recogniser keeps the part in the table on the table's first
    page. Each part is weighed against what was read in it, not against the whole table: a part the recogniser lost
    is not made up for by a later part that holds the same characters. A span counts for a place when more than
    half of it lies inside. Nothing is counted for text outside these places, nor on a page stored turned (/Rotate):
    its places are written in the page as shown and its text is read in the page as stored (pdf_evidence leaves such
    pages alone as well). Empty when the file cannot be read."""
    wanted = [(page, box, Counter(CJK_RE.findall(text)) & Counter(CJK_RE.findall(_table_text(block))))
              for block in blocks for page, box, text in _merged_parts(block) or []
              if page != block.page_idx and page in pages]
    out: dict[int, tuple[int, int]] = {}
    if not wanted:
        return out
    try:
        import pymupdf
        with pymupdf.open(str(path)) as doc:
            for page_no, box, read in wanted:
                if not 1 <= page_no <= doc.page_count or doc[page_no - 1].rotation:
                    continue
                page = doc[page_no - 1]
                inside = _rects(page, [box])
                chars = [(char, nonembedded) for span, rect, nonembedded in _cjk_spans(page, figures.get(page_no, []))
                         if any((rect & place).get_area() > 0.5 * rect.get_area() for place in inside)
                         for char in CJK_RE.findall(span.get("text", ""))]
                held = Counter(char for char, _ in chars) & read
                # of a character held fewer times than printed, the copies drawn with embedded fonts count first
                embedded = Counter(char for char, nonembedded in chars if not nonembedded)
                total, non = out.get(page_no, (0, 0))
                out[page_no] = (total + sum(held.values()),
                                non + sum(max(0, count - embedded[char]) for char, count in held.items()))
    except Exception:
        return out
    return out


def lost_text_pages(blocks: list[ParsedBlock], path: Path, *, layer: dict[int, int] | None = None,
                    detail: DetailFn | None = None) -> list[int]:
    """Pages (1-based) whose text layer holds Chinese text, drawn with non-embedded fonts, that the recogniser's
    blocks do not have. Empty when nothing is lost or when the check cannot run (no PyMuPDF, unreadable file).
    layer and detail replace the two reads of the file in tests.

    A table merged across pages is counted on each of its pages for the part that page prints: on its first page for
    what its first part holds (first_page_parts), and on a later page what that page prints at the place of its part
    and the recogniser read in that part is not looked for (table_parts_by_page). The rest of every page is checked
    as any page is."""
    layer = text_layer_cjk_by_page(path) if layer is None else layer
    if not layer:
        return []
    got = blocks_cjk_by_page(blocks)
    for page, held in first_page_parts(blocks).items():
        got[page] = max(0, got.get(page, 0) - held)
    candidates = candidate_pages(layer, got)
    if not candidates:
        return []
    figures = figure_boxes_by_page(blocks)
    detail_fn = detail or (lambda pages, boxes: page_details(path, pages, boxes))
    details = detail_fn(candidates, figures)
    parts = table_parts_by_page(path, blocks, set(details), figures)
    lost = []
    for page, (outside, non) in details.items():
        part, part_non = parts.get(page, (0, 0))
        if non - part_non >= MIN_LAYER_CJK and got.get(page, 0) < (outside - part) * KEEP_RATIO:
            lost.append(page)
    return sorted(lost)
