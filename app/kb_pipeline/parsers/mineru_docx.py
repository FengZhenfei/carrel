from __future__ import annotations

from pathlib import Path

from ..headings import recoverable_chapter_lines
from ..models import ParsedBlock
from .common import HeadingResolver, SectionTracker, bbox, caption_of, clean_heading_text, footnote_of, heading_level, item_text, label_of, markdown_to_blocks, page_idx
from .mineru_pdf import MinerUServiceError, missing_picture_file, resolve_image_path, save_mineru_images, unread_picture
from .service_clients import call_mineru_sync, extract_content_list, extract_images, extract_markdown, mineru_parser_profile

def mineru_docx_blocks(
    *,
    mineru_url: str,
    path: Path,
    cache_dir: Path,
    timeout: int = 43200,
    unread_pictures: list[ParsedBlock] | None = None,
) -> list[ParsedBlock]:
    """unread_pictures, when given, receives one block for every picture the recogniser named without delivering
    its file (mineru_pdf.unread_picture). They are not part of the returned sequence."""
    out_json = cache_dir / "mineru" / "docx-result.json"
    out_md = cache_dir / "mineru" / "docx-result.md"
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
            parser_profile=mineru_parser_profile(payload, "mineru-3.4.4-docx-v1"),
            doc_type="docx",
        )

    image_map = save_mineru_images(extract_images(payload), cache_dir / "mineru" / "images")
    blocks: list[ParsedBlock] = []
    sections = SectionTracker()
    # Document-level heading correction (list items are not headings); the levels come from Word styles, so
    # unnumbered headings are not pushed one level down and recurring titles keep theirs, see
    # headings.HeadingResolver
    resolver = HeadingResolver((item_text(i) for i in content if heading_level(i) and label_of(i) in ("text", "title")),
                               trust_parser_levels=True)
    # Chapters typed without a heading style ("第一章 总则" as an ordinary paragraph) carry no mark: they are found
    # by looking at the whole document, see headings.recoverable_chapter_lines
    recovered = recoverable_chapter_lines(
        (i, item_text(item) if label_of(item) in ("text", "title") else None,
         label_of(item) in ("text", "title") and bool(heading_level(item)))
        for i, item in enumerate(content) if label_of(item) not in {"page_footnote", "footer", "header"})
    count = 0
    for item_index, item in enumerate(content):
        raw_type = label_of(item)
        if raw_type in {"page_footnote", "footer", "header"}:
            continue
        image_path = resolve_image_path(item, image_map, allowed_root=cache_dir / "mineru")
        text = item_text(item)
        if item_index in recovered:
            level, inferred = resolver.recover(recovered[item_index])
        else:
            level, inferred = resolver.resolve(heading_level(item), text) if raw_type in ("text", "title") else (None, False)
        sections.observe(level, text)
        footnote = footnote_of(item)
        if footnote:
            text = f"{text}\nFOOTNOTE: {footnote}".strip()
        # A picture whose file did not come with the result: reported once, on the side; its caption is kept in a
        # picture block without a file, and with neither caption nor text the item is dropped as before
        # (mineru_pdf.missing_picture_file)
        unread = missing_picture_file(item, raw_type, image_path)
        if unread and unread_pictures is not None:
            unread_pictures.append(unread_picture(item, raw_type, unread, doc_type="docx", number=len(unread_pictures) + 1,
                                                  parser_profile=mineru_parser_profile(payload, "mineru-3.4.4-docx-v1")))
        if not text and not image_path and not (unread and caption_of(item)):
            continue

        latex = None
        if "table" in raw_type:
            block_type = "table"
        elif any(token in raw_type for token in ("equation", "formula", "interline_equation")):
            block_type = "equation"
            latex = str(item.get("latex") or text)
        elif any(token in raw_type for token in ("image", "figure", "chart", "picture")) or image_path:
            block_type = "chart" if "chart" in raw_type else "image"
        elif "title" in raw_type or level is not None:
            block_type = "title"
            text = clean_heading_text(text) or text      # "**2.1 Installation**" -> "2.1 Installation"
        else:
            block_type = "text"

        # No de-duplication by content: content_list is one flat list in document order, and a paragraph, table
        # or picture that the original repeats (a "Solution" line under each of several questions, the same
        # parameter table in two sections) is content. Keyed on "type + first 160 characters", only the first
        # occurrence in the whole document used to be kept, and the copy in a later section was silently dropped
        # Native OOXML parsing often assigns page_idx=0 to every item without
        # laying out pages. Only a positioned block establishes a page citation.
        region = bbox(item)
        page = page_idx(item) if region else None
        count += 1
        blocks.append(
            ParsedBlock(
                parser="mineru",
                parser_profile=mineru_parser_profile(payload, "mineru-3.4.4-docx-v1"),
                doc_type="docx",
                block_type=block_type,
                text=text,
                table_markdown=text if block_type == "table" else None,
                latex=latex,
                block_id=f"mineru-docx-{block_type}-{count:05d}",
                page_idx=page,
                bbox=region,
                caption=caption_of(item) or None,
                visual_ref=image_path,
                metadata={
                    "section_path": list(sections.path),
                    "source_type": raw_type,
                    "source_item": {k: v for k, v in item.items() if k not in {"text", "content", "html", "latex"}},
                    **({"heading_level": level, "heading_inferred": inferred} if block_type == "title" else {}),
                },
            )
        )
    return blocks
