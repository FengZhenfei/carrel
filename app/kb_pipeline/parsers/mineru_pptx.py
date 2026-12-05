from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from ..models import ParsedBlock
from .common import bbox, caption_of, clean_text, footnote_of, item_text, label_of, markdown_to_blocks, maybe_int
from .mineru_pdf import MinerUServiceError, missing_picture_file, resolve_image_path, save_mineru_images, unread_picture
from .service_clients import call_mineru_sync, extract_content_list, extract_images, extract_markdown, mineru_parser_profile

# The line written between a slide's own text and its speaker notes
SPEAKER_NOTES_MARKER = "SPEAKER NOTES:"


def mineru_pptx_blocks(
    *,
    mineru_url: str,
    path: Path,
    cache_dir: Path,
    timeout: int = 43200,
    unread_pictures: list[ParsedBlock] | None = None,
) -> list[ParsedBlock]:
    """unread_pictures, when given, receives one block for every picture the recogniser named without delivering
    its file (mineru_pdf.unread_picture). They are not part of the returned sequence."""
    out_json = cache_dir / "mineru" / "pptx-result.json"
    out_md = cache_dir / "mineru" / "pptx-result.md"
    try:
        payload = call_mineru_sync(
            mineru_url,
            path,
            out_json,
            out_md,
            table_enable=True,
            return_middle_json=True,
            timeout=timeout,
        )
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise MinerUServiceError(str(exc), status_code=status) from exc

    content = extract_content_list(payload)
    if not content:
        md = extract_markdown(payload)
        if not md and out_md.exists():
            md = out_md.read_text(encoding="utf-8", errors="ignore")
        return markdown_to_blocks(
            md,
            parser="mineru",
            parser_profile=mineru_parser_profile(payload, "mineru-3.4.4-pptx-v1"),
            doc_type="pptx",
        )

    image_map = save_mineru_images(extract_images(payload), cache_dir / "mineru" / "images")
    slide_by_index = normalize_pptx_slide_indexes(content)
    blocks: list[ParsedBlock] = []
    count = notes = 0
    for idx, item in enumerate(content):
        raw_type = label_of(item)
        if raw_type in {"footer", "header"}:
            continue
        # For a presentation the recogniser reports the speaker notes of a slide as page_footnote items, after
        # the slide's own items. They used to be skipped together with the slide footers.
        speaker_note = raw_type == "page_footnote"
        image_path = resolve_image_path(item, image_map, allowed_root=cache_dir / "mineru")
        text = item_text(item)
        footnote = footnote_of(item)
        if footnote:
            text = f"{text}\nFOOTNOTE: {footnote}".strip()
        # A picture whose file did not come with the result: reported once, on the side; its caption is kept in a
        # picture block without a file, and with neither caption nor text the item is dropped as before
        # (mineru_pdf.missing_picture_file)
        unread = missing_picture_file(item, raw_type, image_path)
        if unread and unread_pictures is not None:
            unread_pictures.append(unread_picture(item, raw_type, unread, doc_type="pptx", number=len(unread_pictures) + 1,
                                                  parser_profile=mineru_parser_profile(payload, "mineru-3.4.4-pptx-v1")))
        if not text and not image_path and not (unread and caption_of(item)):
            continue

        if "table" in raw_type:
            block_type = "table"
        elif any(token in raw_type for token in ("image", "figure", "chart", "picture")) or image_path:
            block_type = "chart" if "chart" in raw_type else "image"
        else:
            block_type = "text"

        # No de-duplication by content: short labels repeated on one slide (four cards all saying "Supported")
        # are part of the layout, see mineru_docx
        slide_idx = slide_by_index.get(idx)
        if speaker_note:
            notes += 1
            block_id = f"mineru-pptx-note-{notes:05d}"       # numbered apart: block ids are part of chunk ids
        else:
            count += 1
            block_id = f"mineru-pptx-{block_type}-{count:05d}"
        blocks.append(
            ParsedBlock(
                parser="mineru",
                parser_profile=mineru_parser_profile(payload, "mineru-3.4.4-pptx-v1"),
                doc_type="pptx",
                block_type=block_type,
                text=text,
                table_markdown=text if block_type == "table" else None,
                block_id=block_id,
                page_idx=slide_idx,
                slide_idx=slide_idx,
                bbox=bbox(item),
                caption=caption_of(item) or None,
                visual_ref=image_path,
                metadata={
                    "source_type": raw_type,
                    "raw_page": raw_page(item),
                    "source_item": {k: v for k, v in item.items() if k not in {"text", "content", "html"}},
                    **({"speaker_note": True} if speaker_note else {}),
                },
            )
        )
    return blocks


def aggregate_mineru_slide_blocks(blocks: list[ParsedBlock], path: Path) -> list[ParsedBlock]:
    text_by_slide: dict[int, list[ParsedBlock]] = defaultdict(list)
    passthrough: list[ParsedBlock] = []
    orphan_text: list[ParsedBlock] = []

    for block in blocks:
        if block.block_type == "table":
            passthrough.append(block)
            continue
        if block.block_type == "text" and (block.text or "").strip():
            if block.slide_idx is not None:
                text_by_slide[int(block.slide_idx)].append(block)
            else:
                orphan_text.append(block)
            continue
        # image/chart blocks used to fall through every branch and vanish, which
        # is why a whole-slide render existed to make up for them. They now pass
        # through and get VLM-enriched exactly like PDF and DOCX figures.
        passthrough.append(block)

    from ..headings import clean_heading_text

    merged: list[ParsedBlock] = []
    slide_titles: dict[int, str] = {}
    for slide in sorted(text_by_slide):
        slide_blocks = text_by_slide[slide]
        notes = clean_text("\n".join(block.text or "" for block in slide_blocks if block.metadata.get("speaker_note")))
        text = clean_text("\n\n".join(block.text or "" for block in slide_blocks if not block.metadata.get("speaker_note")))
        # The slide's first line (usually the slide title) serves as the section: both the retrieval
        # prefix and the section path used in graph recall depend on it. A line of the notes never does.
        first_line = next((l.strip() for l in text.splitlines() if l.strip()), "")
        heading = clean_heading_text(first_line) if len(first_line) <= 80 else ""
        if heading:
            slide_titles[slide] = heading
        notes_from = None
        if notes:
            body = text + "\n\n" if text else ""
            notes_from = len(body)          # where the marker line starts in the merged text
            text = body + SPEAKER_NOTES_MARKER + "\n" + notes
        if not text:
            continue
        merged.append(
            ParsedBlock(
                parser="mineru",
                parser_profile=slide_blocks[0].parser_profile + "+slide-merge-v1",
                doc_type="pptx",
                block_type="slide",
                text=text,
                page_idx=slide,
                slide_idx=slide,
                title=f"{path.name} slide {slide}",
                block_id=f"pptx-mineru-slide-text-{slide:04d}",
                metadata={
                    "merged": True,
                    "merged_block_count": len(slide_blocks),
                    "source_block_ids": [block.block_id for block in slide_blocks],
                    "section_path": [heading] if heading else [],
                    # Offset of the SPEAKER NOTES line in text: everything from it on is speaker notes. The
                    # chunker repeats that line at the start of a later chunk that begins inside the notes, so a
                    # note never reads as slide text (sections.NotesBoundary); used for chunking only
                    **({"notes_from": notes_from} if notes_from is not None else {}),
                },
            )
        )
    # Image / table blocks on the same slide hang under the same section
    for block in passthrough:
        if block.slide_idx is not None and int(block.slide_idx) in slide_titles and not block.metadata.get("section_path"):
            block.metadata["section_path"] = [slide_titles[int(block.slide_idx)]]

    if not merged:
        passthrough.extend(orphan_text)
    print(
        f"[parser] pptx mineru slide-merge slides={len(merged)} passthrough={len(passthrough)} output={len(merged) + len(passthrough)}",
        flush=True,
    )
    # Interleave by slide: each slide's images / tables directly follow that slide's text block
    # (previously it was all text blocks + all images, and the chunking fallback merged the last
    # slide's title into the first slide's image)
    order = {id(block): i for i, block in enumerate(blocks)}

    def key(block: ParsedBlock) -> tuple[int, int, int]:
        slide = int(block.slide_idx) if block.slide_idx is not None else 10**9
        return (slide, 0 if block.block_type == "slide" else 1, order.get(id(block), 0))

    return sorted(merged + passthrough, key=key)


def normalize_pptx_slide_indexes(content: list[dict[str, Any]]) -> dict[int, int | None]:
    """The slide, counted from 1, of every item of a presentation's content list.

    The recogniser numbers the items with page_idx: the slide's position counted from 0, and a slide that yields
    no item still takes its number. An item that carries page_idx is therefore on slide page_idx + 1, whatever the
    other items say. The start of the count used to be guessed from the smallest number seen: a deck whose first
    slide is empty begins at 1, was read as counted from 1, and every citation of it pointed one slide early.

    Only an item without page_idx is read the earlier way. An older key (page, page_id, page_no) does not say
    where it starts counting, so that is still guessed, from the items that carry such a key and from nothing
    else. An item without any number stays on the slide of the item before it; before the first numbered item it
    is on slide 1 when one of those items has content, and its slide is unknown otherwise.
    """
    positions = [slide_position(item) for item in content]
    older = [None if positions[idx] is not None else older_page(item) for idx, item in enumerate(content)]
    numbered = [idx for idx in range(len(content)) if positions[idx] is not None or older[idx] is not None]
    if not numbered:
        return {idx: None for idx, _ in enumerate(content)}

    has_leading_none = any(meaningful_item(item) for item in content[:numbered[0]])
    older_pages = [page for page in older if page is not None]
    older_offset = 0
    if older_pages:
        min_page = min(older_pages)
        if min_page == 0 or (min_page == 1 and has_leading_none):
            older_offset = 1

    result: dict[int, int | None] = {}
    current_slide = 1 if has_leading_none else None
    for idx in range(len(content)):
        if positions[idx] is not None:
            current_slide = positions[idx] + 1
        elif older[idx] is not None:
            current_slide = older[idx] + older_offset
        result[idx] = current_slide
    return result


def slide_position(item: dict[str, Any]) -> int | None:
    """page_idx when it can be a position: a whole number from 0 on."""
    value = maybe_int(item.get("page_idx"))
    return value if value is not None and value >= 0 else None


def older_page(item: dict[str, Any]) -> int | None:
    for key in ("page", "page_id", "page_no"):
        value = maybe_int(item.get(key))
        if value is not None:
            return value
    return None


def raw_page(item: dict[str, Any]) -> int | None:
    for key in ("page_idx", "page", "page_id", "page_no"):
        value = maybe_int(item.get(key))
        if value is not None:
            return value
    return None


def meaningful_item(item: dict[str, Any]) -> bool:
    return bool(item_text(item) or item.get("img_path") or item.get("image_path") or item.get("path"))
