from __future__ import annotations

import re

from pathlib import Path

from ..chunking.chunker import text_for_block
from ..chunking.packing import heading_body_flow, is_inline_icon, same_column_before, source_regions
from ..chunking.sections import same_section
from ..headings import is_note_label, is_page_footer, is_short_lead_in, starts_with_note
from ..models import ParsedBlock
from ..utils import count_tokens
from .common import SOURCE_TEXT_LABEL, _parse_html_table, grid_to_markdown, rerender_continuation_rows
from .errors import NonRetryableParseError
from .mineru_pdf import MinerUServiceError, mineru_pdf_blocks
from .pdf_textlayer import lost_text_pages
from .pdf_longpage import prepare_long_pages, restore_page_coordinates
from ..vision.vlm import compose_prompt
from .table_repair import review_pdf_tables, route_image_only_tables, supplement_table_continuations
from .pdf_evidence import add_pdf_region_evidence, supplement_visible_forms
from .pdf_code import recover_native_code
from .pdf_table_layout import restore_ruled_continuation_columns
from .pdf_images import restore_pdf_images
from .visual_blocks import enrich_blocks_with_vlm, ensure_visual_blocks_have_text, tidy_visual_blocks


NOISE_SOURCE_TYPES = {"header", "footer", "page_header", "page_footer", "page_number"}

# Block types that can be merged into the body buffer. equation is here on purpose: MinerU breaks
# every connecting sentence between formulas into a separate text block, and if formulas were not
# mergeable the buffer would be flushed at every formula -- "where / $$formula$$ / therefore" would
# become three chunks, two of them a single token. Measured on the library corpus, 1,424 of 44,043
# chunks were <=5 tokens and 51% were under 100 tokens (limit 800). The other end is worse: 14,338
# formula chunks (median 83 tokens) were cut off from the prose explaining them, and nobody searches
# in LaTeX -- what makes a formula findable is precisely the two sentences around it.
#
# table / image / chart remain non-mergeable: they are large on their own, have their own
# 2048-dimensional visual vector, and retrieving them individually is meaningful.
MERGEABLE_TYPES = {"text", "title", "page", "equation"}


def parse_pdf_enhanced(
    *,
    mineru_url: str,
    vlm_base_url: str,
    vlm_api_key: str,
    vlm_model_id: str,
    vlm_concurrency: int,
    path: Path,
    cache_dir: Path,
    merge_target_tokens: int = 800,
    timeout: int = 43200,
    vlm_options: dict | None = None,
    caption_cache_root: Path | None = None,
    vlm_prompt: str | None = None,
    progress_cb=None,
) -> list[ParsedBlock]:
    print(f"[parser] pdf mineru start file={path.name}", flush=True)
    try:
        parse_path, segments = prepare_long_pages(path, cache_dir)
        parse_cache = parse_path.parent if segments else cache_dir
        unread: list[ParsedBlock] = []       # pictures the recogniser named without delivering their file
        blocks = mineru_pdf_blocks(mineru_url=mineru_url, path=parse_path, cache_dir=parse_cache, timeout=timeout,
                                   unread_pictures=unread)
        if segments:
            blocks = restore_page_coordinates(blocks, segments)
            print(f"[parser] pdf long-page tiles={len(segments)} original_pages={len({s['page'] for s in segments})}", flush=True)
        print(f"[parser] pdf mineru done blocks={len(blocks)} file={path.name}", flush=True)
    except MinerUServiceError as exc:
        print(f"[parser] pdf mineru failed file={path.name} error={exc!r}", flush=True)
        raise

    # Text-layer cross-check (pdf_textlayer): a page whose Chinese text is in the PDF's text layer but not in the
    # recognition result. The document is not indexed without that text, and the result is not kept: a later parse
    # asks the recogniser again instead of meeting the same result in the cache.
    lost = lost_text_pages(blocks, path)
    for block in blocks:
        block.metadata.pop("table_part_texts", None)      # what the recogniser read in each part has served
    if lost:
        print(f"[parser] pdf text-layer cjk lost pages={lost} file={path.name}", flush=True)
        for name in ("result.json", "result.md"):
            (parse_cache / "mineru" / name).unlink(missing_ok=True)
        raise NonRetryableParseError(
            "text layer lost: the recognition result lacks the Chinese text of pages "
            + ", ".join(map(str, lost[:20])) + (" and more" if len(lost) > 20 else "")
            + " (present in the text layer of the PDF); check the CJK fonts of the recognition service and parse the file again")

    recover_native_code(blocks, path)
    blocks = supplement_visible_forms(blocks, path)
    restore_pdf_images(blocks, path, cache_dir, (vlm_options or {}).get("max_pixels"))
    restore_ruled_continuation_columns(blocks, path)
    add_pdf_region_evidence(blocks, path, cache_dir)
    # Review original per-page tables before cross-page merging changes ownership.
    review_pdf_tables(blocks, base_url=vlm_base_url, api_key=vlm_api_key, model_id=vlm_model_id,
                      cache_dir=cache_dir, vlm_options=vlm_options)
    # After review, which may rewrite the table: what a continuation page prints and the finished table lacks.
    supplement_table_continuations(blocks, path)
    route_image_only_tables(blocks)
    blocks = merge_mineru_text_blocks(blocks, target_tokens=merge_target_tokens)
    blocks = merge_split_tables(blocks)

    image_blocks = [block for block in blocks if block.block_type in {"image", "chart"} and block.visual_ref]
    print(f"[parser] pdf vlm candidates={len(image_blocks)} file={path.name}", flush=True)
    enrich_blocks_with_vlm(
        image_blocks,
        base_url=vlm_base_url,
        api_key=vlm_api_key,
        model_id=vlm_model_id,
        cache_dir=cache_dir,
        concurrency=vlm_concurrency,
        prompt=compose_prompt("figure", vlm_prompt),
        filter_decorative=True,
        vlm_options=vlm_options,
        caption_cache_root=caption_cache_root,
        progress_cb=progress_cb,
    )
    tidy_visual_blocks(image_blocks, max_tokens=max(100, merge_target_tokens // 2))
    ensure_visual_blocks_have_text(image_blocks, doc_name=path.name)
    if blocks:
        # For the chunk check to count, after the last step: no step has met them (mineru_pdf.unread_picture). A
        # result without any block stays one.
        blocks.extend(unread)
    if segments:
        # Keep re-parsed blocks distinct from the old whole-page OCR, even when
        # source bytes did not change. No global route-profile bump: historical
        # documents are upgraded by an explicit per-file reparse.
        from .pdf_longpage import VERSION
        for block in blocks:
            block.block_id = f"{VERSION}-{block.block_id}"
    return blocks


# ── Merging tables split across pages ─────────────────────────────────────────
# MinerU emits tables per page: a continuation page may repeat or omit the header.
# The fragment becomes a block of its own, and rows without their header lose context
# (2026-09-07 evaluation: 5 header-less table fragments in one document). Two adjacent table blocks with the same column
# count, on the same or consecutive pages, where the second has no title of its own and its first row
# either equals the first table's header or looks like a data row, are merged back into the first.

def _table_lines(md: str) -> tuple[list[str], list[str], list[str]]:
    """Table text -> (lines before, table rows, lines after). Before is TITLE / CAPTION, after is FOOTNOTE and the
    source text kept after the table. The rows are looked for above SOURCE_TEXT_LABEL only: what follows the label
    is text of the page whose cells were never established, and a bar it prints is no cell border. Taken as rows,
    such a line joined the grid and the lines above it, the label too, were dropped."""
    lines = (md or "").splitlines()
    source = next((i for i, l in enumerate(lines) if l.strip() == SOURCE_TEXT_LABEL), len(lines))
    grid = lines[:source]
    first = next((i for i, l in enumerate(grid) if l.lstrip().startswith("|")), None)
    if first is None:
        return lines, [], []
    last = max(i for i, l in enumerate(grid) if l.lstrip().startswith("|"))
    return grid[:first], [l.strip() for l in grid[first:last + 1] if l.strip().startswith("|")], lines[last + 1:]


def _cells(row: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]


def _is_separator(row: str) -> bool:
    cells = _cells(row)
    return bool(cells) and all(c and set(c) <= set("-: ") for c in cells)


def _looks_like_data(cells: list[str]) -> bool:
    return any(re.search(r"\d", c) for c in cells)


def merge_split_tables(blocks: list[ParsedBlock]) -> list[ParsedBlock]:
    out: list[ParsedBlock] = []
    standing: set[int] = set()     # continuation parts without rows, kept for their text alone (see below)
    for block in blocks:
        # Such a part is no table to fold the next one into: the next is compared with the table before it, as when
        # the part was dropped. Compared with the part, the rows the recogniser read under the header on the same
        # page were held apart by the same-page rule, and their first row was taken for their header.
        prev = next((b for b in reversed(out) if id(b) not in standing), None)
        if (prev is None or block.block_type != "table" or prev.block_type != "table"
                or not prev.table_markdown or not block.table_markdown
                or block.caption or block.title):
            out.append(block)
            continue
        prev_end = prev.metadata.get("page_end", prev.page_idx)      # a table that already absorbed continuations is compared from its last page
        if block.page_idx is not None and prev_end is not None and block.page_idx not in (prev_end, prev_end + 1):
            out.append(block)
            continue
        # Matching column counts alone do not establish table identity. On one
        # page separate tables remain separate unless they are tiles of the same
        # long page. Every block of a PDF that has a long page carries source_tile,
        # ordinary pages included, so its presence alone says nothing.
        tile_a, tile_b = prev.metadata.get("source_tile") or {}, block.metadata.get("source_tile") or {}
        tiled = bool(tile_a.get("tiled") and tile_b.get("tiled") and tile_a.get("page") == tile_b.get("page"))
        if block.page_idx == prev_end and not tiled:
            out.append(block)
            continue
        if prev.metadata.get("section_path") != block.metadata.get("section_path"):
            out.append(block)
            continue
        if prev.bbox and block.bbox and not tiled:
            last_box = prev.metadata.get("table_end_bbox") or prev.bbox
            aligned = max(abs(last_box[0] - block.bbox[0]), abs(last_box[2] - block.bbox[2])) <= 40
            if not aligned or last_box[3] < 700 or block.bbox[1] > 300:
                out.append(block)
                continue
        pre_a, rows_a, post_a = _table_lines(prev.table_markdown)
        pre_b, rows_b, post_b = _table_lines(block.table_markdown)
        if len(rows_a) < 2 or not rows_b or not _is_separator(rows_a[1]):
            out.append(block)
            continue
        header = _cells(rows_a[0])
        first_b = _cells(rows_b[0])
        if len(first_b) != len(header):
            out.append(block)
            continue
        # Note: html_table_to_markdown always treats the first row as the header and follows it with a
        # separator line, continuation tables included -- so "first row looks like data" is the real
        # sign of a continuation, and separator lines are always stripped
        if first_b == header:
            body_b = [r for r in rows_b[1:] if not _is_separator(r)]        # repeated header: drop it
        elif (not _is_separator(rows_b[0]) and (_looks_like_data(first_b)
              or (len(rows_a) == 2 and block.metadata.get("native_continuation_columns")))
              and prev.bbox and block.bbox):
            raw_body_lines = [r for r in rows_b if not _is_separator(r)]           # header-less continuation
            raw_html_b = (
                ""
                if block.metadata.get("restored_empty_columns") or block.metadata.get("inherited_table_header")
                else str((block.metadata.get("source_item") or {}).get("table_body") or "")
            )
            clean_body, shifted_spans = rerender_continuation_rows(
                header, [_cells(r) for r in raw_body_lines], raw_html_b
            )
            parent_html = (prev.metadata.get("source_item") or {}).get("table_body")
            parent = _parse_html_table(parent_html) if parent_html and shifted_spans else None
            rendered = grid_to_markdown([header] + clean_body, spans=shifted_spans,
                                        column_headers=bool(parent and parent.column_headers)) or ""
            body_b = rendered.splitlines()[2:] if rendered else raw_body_lines
        else:
            out.append(block)
            continue
        # A continuation has no title or caption of its own (checked above), so whatever stands before its grid is
        # a note: the table review writes the notes of a table there. They used to be dropped by the merge.
        extra_post = [l for l in pre_b + post_b if l.strip() and l not in pre_a + post_a]  # a page footer taken as a table note is identical in both parts; do not repeat it
        if not body_b:
            # No row beyond the repeated header. With nothing else either it is dropped. With text the table before
            # lacks (source text after SOURCE_TEXT_LABEL, a note, a footnote) it stays a block of its own, at its
            # place, with its review and its sources: dropped with its header, that text and its page were lost.
            # The label alone is no such text, nor a line the table before has but for spaces around it.
            before = {l.strip() for l in pre_a + post_a}
            if any(l.strip() not in before and l.strip() != SOURCE_TEXT_LABEL for l in extra_post):
                out.append(block)
                standing.add(id(block))
            continue
        merged = "\n".join(pre_a + rows_a + body_b + post_a + extra_post)
        prev.table_markdown = merged
        prev.text = merged
        prev.metadata.setdefault("merged_tables", []).append(block.block_id)
        prev.metadata["table_end_bbox"] = block.bbox
        if block.metadata.get("table_continuation_text"):
            # the lines its later pages print and it lacks came along with its text (extra_post): so does their record
            prev.metadata["table_continuation_text"] = (list(prev.metadata.get("table_continuation_text") or [])
                                                        + list(block.metadata["table_continuation_text"]))
        from ..chunking.packing import source_regions
        regions = source_regions(prev) + [r for r in source_regions(block) if r not in source_regions(prev)]
        prev.metadata["table_source_regions"] = regions
        if prev.metadata.get("source_regions"):
            prev.metadata["source_regions"] = regions
        if tiled and prev.page_idx == block.page_idx and prev.bbox and block.bbox:
            # Two tiles can be portions of one physical page. The merged table
            # must point to both regions, not only the first tile's rectangle.
            prev.bbox = [min(prev.bbox[0], block.bbox[0]), min(prev.bbox[1], block.bbox[1]),
                         max(prev.bbox[2], block.bbox[2]), max(prev.bbox[3], block.bbox[3])]
            prev.metadata.setdefault("merged_source_tiles", []).append(dict(block.metadata["source_tile"]))
        if block.page_idx is not None:
            prev.metadata["page_end"] = max(prev_end or block.page_idx,
                                            block.metadata.get("page_end") or block.page_idx)
    return out


def min_merge_tokens(target_tokens: int) -> int:
    """A buffer below this count does not become a block of its own; it folds back into the previous
    merged block.

    Folding back is only possible when the buffer sits **directly** after the previous merged block --
    not when a table or image lies in between, because that would scramble the order, and the
    render-ready document is assembled exactly in block order. So this rule catches the remainder
    after an overflow (750+100 exceeds 800 -> flush 750, the remaining 100 would become a block on its
    own), not short prose sandwiched between tables; the latter can only be helped by MERGEABLE_TYPES
    flushing less often at the source.
    """
    return max(1, target_tokens // 8)


def merge_mineru_text_blocks(
    blocks: list[ParsedBlock],
    *,
    target_tokens: int,
    id_prefix: str = "mineru-merged-text",
) -> list[ParsedBlock]:
    """Merge MinerU body blocks up to target_tokens; tables / images are not mergeable and act as the
    boundaries of the merge stream.

    Rules at a boundary (refined after the 2026-09-05 sampling):
      - Title blocks and one short lead-in line at the tail of the buffer go to the following
        figure/table as its TITLE. A title block goes to it whether or not the figure/table has its own
        caption (the title names the section, the figure/table is the section's first content); a short
        lead-in goes to it only when the figure/table has no caption. Paragraphs earlier in the buffer
        do **not** follow into the TITLE -- they are emitted as body blocks as usual (short ones fold
        back into the previous merged block).
      - A short buffer starting with "Note: ..." attaches to the **previous** figure/table as its
        FOOTNOTE (a note belongs to the figure / table above it, not to the start of the next section);
        if only the "Note:" label remains because the parser dropped the body, the whole thing is
        discarded.
      - Other short buffers fold back into the previous merged block (overflowed prose tails), in line
        with the min_merge_tokens description.
      - Short lines before a title (table-of-contents entries such as "Technical support....18",
        parameter lines) do not follow the title into the TITLE. Inline icons retain their own
        position and do not adopt the preceding heading.
      - When the buffer is cut because it is full, the titles at its tail are left to the next buffer, so a
        title stays in the same block as the body below it.
    """
    if not target_tokens or target_tokens <= 0:
        return blocks

    floor_tokens = min_merge_tokens(target_tokens)
    merged: list[ParsedBlock] = []
    buf: list[ParsedBlock] = []
    buf_tokens = 0
    merged_idx = 0
    dropped_noise = 0
    folded = 0
    adopted = 0
    footnoted = 0
    dropped_labels = 0
    preserved_icons = 0

    def rendered(block: ParsedBlock) -> str:
        """What goes into the buffer is the **rendered** text, not block.text.

        A formula's body lives in latex; block.text is either empty or the same latex -- joining
        block.text directly would lose the "EQUATION: " marker meant for the extraction model.
        text_for_block's output for an ordinary body block is exactly block.text.strip(), so this
        change is equivalent to the old behaviour and merely wires the formulas in.
        """
        return text_for_block(block).strip()

    def is_lead_in(block: ParsedBlock) -> bool:
        # Short conclusions, key/value fields and advice are body evidence.
        # A colon or a short length does not establish ownership of the next image.
        return block.block_type == "title"

    def emit(run: list[ParsedBlock]) -> None:
        """Emit a buffer run as one merged block; if it is too short and directly follows the previous
        merged block, fold it back into that one."""
        nonlocal merged_idx, folded
        if not run:
            return
        text = "\n\n".join(part for part in (rendered(block) for block in run) if part)
        if not text:
            return
        tokens = count_tokens(text)
        pages = [block.page_idx for block in run if block.page_idx is not None]
        source_types = [source_type(block) for block in run if source_type(block)]
        # Record the merged-in heading lines verbatim: after merging they are just lines in the body,
        # and the chunker relies on this list to know where to break (headings of chunker.chunk_text)
        heading_lines = [rendered(block) for block in run if block.block_type == "title" and rendered(block)]
        inferred_headings = sum(1 for block in run if block.metadata.get("heading_inferred"))
        section_spans = []
        offset = 0
        for block in run:
            part = rendered(block)
            if not part:
                continue
            section_spans.append({"start": offset, "end": offset + len(part),
                                  "section_path": list(block.metadata.get("section_path") or []),
                                  "source_regions": source_regions(block)})
            offset += len(part) + 2

        previous = merged[-1] if merged else None
        if (
            tokens < floor_tokens
            and previous is not None
            and previous.metadata.get("merged")
            and bool(previous.metadata.get("is_toc")) == bool(run[0].metadata.get("is_toc"))
            and list(previous.metadata.get("section_path") or []) == list(run[0].metadata.get("section_path") or [])
        ):
            # Fold back into the previous merged block. One block fewer, and the block_id stays the
            # previous one -- downstream chunk_uid is keyed by block_id, so no new id may be invented here.
            folded += 1
            offset = len(previous.text) + (2 if previous.text else 0)
            previous.metadata.setdefault("section_spans", []).extend(
                {**s, "start": s["start"] + offset, "end": s["end"] + offset} for s in section_spans)
            previous.text = f"{previous.text}\n\n{text}" if previous.text else text
            previous.metadata["merged_block_count"] += len(run)
            previous.metadata["source_block_ids"].extend(block.block_id for block in run)
            previous.metadata["source_types"].extend(source_types)
            previous.metadata.setdefault("heading_lines", []).extend(heading_lines)
            previous.metadata.setdefault("source_regions", []).extend({"page": b.page_idx, "bbox": b.bbox} for b in run)
            previous.metadata.setdefault("source_fields", []).extend(
                {"field": b.metadata["source_field"], "page": b.page_idx, "bbox": b.bbox}
                for b in run if b.metadata.get("source_field"))
            previous.metadata["inferred_headings"] = previous.metadata.get("inferred_headings", 0) + inferred_headings
            if pages:
                starts = [p for p in (previous.metadata.get("page_start"), min(pages)) if p is not None]
                ends = [p for p in (previous.metadata.get("page_end"), max(pages)) if p is not None]
                previous.metadata["page_start"] = min(starts) if starts else None
                previous.metadata["page_end"] = max(ends) if ends else None
            return

        merged_idx += 1
        template = run[0]
        merged.append(
            ParsedBlock(
                parser=template.parser,
                parser_profile=f"{template.parser_profile}+text-merge-v4",
                doc_type=template.doc_type,
                block_type="text",
                text=text,
                block_id=f"{id_prefix}-{merged_idx:05d}",
                page_idx=min(pages) if pages else template.page_idx,
                title=template.title,
                metadata={
                    **({"is_toc": True} if template.metadata.get("is_toc") else {}),
                    "section_path": list(template.metadata.get("section_path") or []),
                    "section_spans": section_spans,
                    "merged": True,
                    "merged_block_count": len(run),
                    "source_block_ids": [block.block_id for block in run],
                    "source_types": source_types,
                    "heading_lines": heading_lines,
                    "inferred_headings": inferred_headings,
                    "page_start": min(pages) if pages else None,
                    "page_end": max(pages) if pages else None,
                    "source_regions": [{"page": b.page_idx, "bbox": b.bbox} for b in run],
                    "source_fields": [{"field": b.metadata["source_field"], "page": b.page_idx, "bbox": b.bbox}
                                      for b in run if b.metadata.get("source_field")],
                },
            )
        )

    def flush(*, carry_titles: bool = False) -> None:
        nonlocal buf, buf_tokens
        keep: list[ParsedBlock] = []
        if carry_titles:
            # Cut for length: the titles at the tail of the buffer are left for the start of the next buffer.
            # Emitted with this block, a title would end the previous section's block while the body below it
            # sits in another block, and the chunks would not match their section either. At most 3 are kept
            # (the same limit as for titles handed to a figure / table as TITLE): material whose whole page is
            # marked as titles must not leave the buffer growing without ever emptying
            while buf and len(keep) < 3 and buf[-1].block_type == "title":
                keep.insert(0, buf.pop())
        emit(buf)
        buf = keep
        buf_tokens = sum(count_tokens(rendered(block)) for block in keep)

    def attach_footnote(target: ParsedBlock, run: list[ParsedBlock], text: str) -> None:
        nonlocal footnoted
        target.text = f"{target.text}\nFOOTNOTE: {text}".strip() if (target.text or "").strip() else f"FOOTNOTE: {text}"
        if target.block_type == "table" and target.table_markdown is not None:
            # A table block's text must match table_markdown, otherwise text_for_block emits the whole
            # table a second time
            target.table_markdown = target.text
        target.metadata.setdefault("footnote_block_ids", []).extend(block.block_id for block in run)
        if target.block_type in {"image", "chart"}:
            # Source text, kept apart from whatever a model read in the picture (see visual_blocks)
            target.metadata.setdefault("attached_footnotes", []).append(text)
        footnoted += 1

    def hand_over(target: ParsedBlock, *, body_follows: bool = False) -> None:
        """A non-mergeable block arrives: the title / lead-in at the tail of the buffer becomes its
        TITLE, a note becomes the FOOTNOTE of the previous figure/table, and the rest is emitted as
        usual (short runs fold back into the previous merged block)."""
        nonlocal buf, buf_tokens, adopted, dropped_labels
        if not buf:
            return
        previous = merged[-1] if merged else None
        # 1) Title + short lead-in at the tail (at most 3 blocks)
        tail: list[ParsedBlock] = []
        while buf and len(tail) < 3 and is_lead_in(buf[-1]):
            tail.insert(0, buf.pop())
        if tail:
            has_title = any(block.block_type == "title" for block in tail)
            if has_title:
                # Short lines before the title (table-of-contents entries, parameter lines) are not
                # lead-ins; they stay in the body
                while tail and tail[0].block_type != "title":
                    buf.append(tail.pop(0))
            titles_only = all(block.block_type == "title" for block in tail)
            # A prose tail directly after a just-emitted merged block is not a lead-in: fold it back into
            # the previous run (consistent with min_merge_tokens)
            prose_tail = not has_title and not buf and previous is not None and previous.metadata.get("merged")
            can_adopt = (
                not prose_tail
                and not body_follows
                and not (target.title or "").strip()
                and (has_title or not (target.caption or "").strip())
                and all(same_column_before(b, target) for b in tail)
            )
            if can_adopt:
                text = "\n\n".join(part for part in (rendered(block) for block in tail) if part)
                if text:
                    target.title = text
                    target.metadata["adopted_lead_in"] = True
                    target.metadata["adopted_block_ids"] = [block.block_id for block in tail]
                    target.metadata["adopted_titles_only"] = titles_only
                    adopted += 1
                    tail = []
            if tail:
                buf.extend(tail)
        if not buf:
            buf_tokens = 0
            return
        # 2) Notes: a short buffer starting with "Note: ..." belongs to the previous figure/table
        text_all = "\n\n".join(part for part in (rendered(block) for block in buf) if part)
        tokens_all = count_tokens(text_all) if text_all else 0
        if text_all and tokens_all < floor_tokens and starts_with_note(text_all):
            if is_note_label(text_all):
                dropped_labels += 1
                buf = []
                buf_tokens = 0
                return
            if previous is not None and previous.block_type in {"table", "image", "chart"}:
                attach_footnote(previous, buf, text_all)
                buf = []
                buf_tokens = 0
                return
        # 3) Everything else as usual
        flush()

    for index, block in enumerate(blocks):
        if is_noise_block(block):
            dropped_noise += 1
            continue
        if buf and buf[0].metadata.get("is_toc") and not block.metadata.get("is_toc"):
            flush()
        if block.metadata.get("is_toc"):
            # Contents stay searchable, without becoming the next section's title.
            tokens = count_tokens(rendered(block))
            if buf and (not buf[0].metadata.get("is_toc") or buf[0].page_idx != block.page_idx
                        or buf_tokens + tokens > target_tokens):
                flush()
            buf.append(block)
            buf_tokens += tokens
            continue
        if is_inline_icon(block):
            # Small figures can be labels, symbols or status indicators. Keep
            # their pixels and position, without adopting a preceding heading.
            flush()
            merged.append(block)
            preserved_icons += 1
            continue
        if not is_mergeable_text_block(block):
            following = index
            while following < len(blocks) and blocks[following].block_type in {"image", "vision", "chart"}:
                following += 1
            body = blocks[following] if following < len(blocks) else None
            body_follows = bool(following > index and buf and buf[-1].block_type == "title"
                                and body and body.block_type != "title" and is_mergeable_text_block(body)
                                and same_section(buf[-1], body)
                                and heading_body_flow(buf[-1], body, blocks[index:following]))
            hand_over(block, body_follows=body_follows)
            merged.append(block)
            continue
        text = rendered(block)
        tokens = count_tokens(text)
        # A "Note: ..." directly after a figure/table attaches to it as FOOTNOTE right away instead of
        # waiting for the next boundary -- otherwise a note in the page footer would be merged with the
        # next page's heading. A lone "Note:" label block waits for its body; if a heading arrives
        # instead, the label is dropped.
        previous = merged[-1] if merged else None
        labels_only = bool(buf) and all(is_note_label(rendered(b)) for b in buf)
        if previous is not None and previous.block_type in {"table", "image", "chart"} and (not buf or labels_only):
            if labels_only and block.block_type == "title":
                dropped_labels += 1
                buf = []
                buf_tokens = 0
            else:
                joined = " ".join(part for part in (rendered(b) for b in buf + [block]) if part)
                if starts_with_note(joined) and count_tokens(joined) < floor_tokens:
                    if is_note_label(joined):
                        buf.append(block)
                        buf_tokens += tokens
                        continue
                    attach_footnote(previous, buf + [block], joined)
                    buf = []
                    buf_tokens = 0
                    continue
        if buf and buf_tokens + tokens > target_tokens:
            flush(carry_titles=True)
        buf.append(block)
        buf_tokens += tokens
        if buf_tokens >= target_tokens:
            flush(carry_titles=True)
    # End of document: drop a note that is only a label, emit the rest
    if buf:
        text_all = "\n\n".join(part for part in (rendered(block) for block in buf) if part)
        if text_all and is_note_label(text_all):
            dropped_labels += 1
            buf = []
    flush()
    print(
        f"[parser] pdf merge-text output={len(merged)} dropped_noise={dropped_noise} "
        f"folded_short={folded} adopted_lead_in={adopted} footnotes_attached={footnoted} "
        f"label_only_dropped={dropped_labels} icons_preserved={preserved_icons} target_tokens={target_tokens} floor_tokens={floor_tokens}",
        flush=True,
    )
    return merged

def source_type(block: ParsedBlock) -> str:
    value = block.metadata.get("source_type") or block.metadata.get("label") or ""
    return str(value).strip().lower()


def is_noise_block(block: ParsedBlock) -> bool:
    if source_type(block) in NOISE_SOURCE_TYPES:
        return True
    # MinerU occasionally takes a page footer for body text: a short block whose whole line is
    # "Page 3 of 12 / a CJK page number / - 12 -"
    return block.block_type == "text" and is_page_footer(block.text or "")


def is_mergeable_text_block(block: ParsedBlock) -> bool:
    if block.block_type not in MERGEABLE_TYPES:
        return False
    value = source_type(block)
    if value in NOISE_SOURCE_TYPES or "code" in value:
        return False
    return bool(text_for_block(block).strip())
