"""Chunking diagnostics: statistics + acceptance check of the chunking result after every parse.

Advisory only, never blocking -- parsing and indexing proceed as usual, the verdict is stored in
files.chunk_diag_json for the console to display, and the "chunk preview" uses the same statistics. The
rules borrow from WeKnora's ValidateChunks, with thresholds rewritten for our "split within a block,
never across blocks" model: an image is one chunk per block, so its length is not bounded by max_tokens;
tables are split by row, and the last row or two left over are naturally short, so they take no part in
the fragment verdict.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from ..headings import infer_heading_level
from ..models import ParsedBlock, UnifiedChunk
from .packing import source_regions

# Block types whose length is not bounded by max_tokens: images (one per chunk). Tables are not among them:
# a row over the budget is split by cell and a cell over the budget by token, so an over-long table chunk
# means chunking went wrong, and an over-long chunk is rejected by the embedding service
EXEMPT_BLOCK_TYPES = frozenset({"vision", "image", "chart"})
# Types additionally exempt from the fragment verdict: tables are split by row and the last row or two left
# over are short anyway; code is chunked by symbol and small methods are short anyway; slides are chunked by
# page, and a title-only page is still a page
TINY_EXEMPT_BLOCK_TYPES = EXEMPT_BLOCK_TYPES | frozenset({"table", "code", "slide"})
# Over-budget tolerance: sentence packing is off by a few percent, only beyond this factor is it a problem
OVER_TOLERANCE = 1.25
# An image chunk whose text (VLM / MinerU recognition) exceeds the budget by this factor means the
# recognition ran away (repetition, fabrication)
LONG_VISUAL_FACTOR = 2.5
_NOTE_RE = re.compile(r"^\s*(?:注释|注|备注|Notes?|NOTE)\s*[:：]?\s*$", re.IGNORECASE)


def tiny_threshold(max_tokens: int) -> int:
    """Below this token count a chunk is a "fragment": 1/8 of the budget, but no less than 16."""
    return max(16, int(max_tokens) // 8)


def chunk_diagnostics(
    chunks: list[UnifiedChunk],
    *,
    max_tokens: int,
    blocks: list[ParsedBlock] | None = None,
) -> dict[str, Any]:
    tokens = [int(c.token_count) for c in chunks]
    total = sum(tokens)
    n = len(tokens)
    mean = total / n if n else 0.0
    stddev = math.sqrt(sum((t - mean) ** 2 for t in tokens) / n) if n else 0.0
    threshold = tiny_threshold(max_tokens)

    # A printed listing label may remain a separate retrieval chunk. Exempt it
    # only when an actual code block owns every source region AND all its text.
    # Mixed prose, unbound headings and merely code-looking words remain body.
    evidence_blocks = blocks if blocks is not None else [c.block for c in chunks]
    labels = {}
    for block in evidence_blocks:
        if block.block_type == "code":
            for region in block.metadata.get("code_context_sources", []):
                if region.get("kind") in {"language", "split"} and region.get("bbox"):
                    labels[(region.get("page"), tuple(region["bbox"]))] = str(region.get("text") or "")
    compact = lambda text: re.sub(r"\s+", "", text)

    def owned_label(chunk):
        regions = source_regions(chunk.block)
        keys = [(r.get("page"), tuple(r.get("bbox") or ())) for r in regions]
        return (chunk.block.block_type in {"text", "title"} and keys and all(k in labels for k in keys)
                and compact(chunk.text) == compact("".join(labels[k] for k in keys)))

    label_chunks = {c.chunk_uid for c in chunks if owned_label(c)}
    text_tokens = [int(c.token_count) for c in chunks
                   if c.block.block_type not in TINY_EXEMPT_BLOCK_TYPES and c.chunk_uid not in label_chunks]
    tiny = sum(1 for t in text_tokens if t < threshold)
    over = sum(1 for c in chunks if c.block.block_type not in EXEMPT_BLOCK_TYPES and int(c.token_count) > max_tokens * OVER_TOLERANCE)
    # Heading-only fragments: the whole chunk is one short heading line (should be gone after the chunking
    # overhaul; kept as a regression signal)
    orphan_headings = sum(1 for c in chunks if c.block.block_type not in TINY_EXEMPT_BLOCK_TYPES
                          and int(c.token_count) < threshold and _heading_only(c.text, c.block))
    # Runaway image chunks: text exceeds the budget by LONG_VISUAL_FACTOR
    long_visual = sum(1 for c in chunks if c.block.block_type in {"vision", "image", "chart"}
                      and int(c.token_count) > max_tokens * LONG_VISUAL_FACTOR)
    # Table continuation chunks missing the header: pipe rows without a header row (markdown separator row or
    # HEADER: line)
    table_chunks = [c for c in chunks if c.block.block_type == "table"]
    headerless_tables = sum(1 for c in table_chunks if _table_without_header(c.text))

    by_type: dict[str, dict[str, int]] = {}
    for c in chunks:
        slot = by_type.setdefault(c.block.block_type, {"chunks": 0, "tokens": 0})
        slot["chunks"] += 1
        slot["tokens"] += int(c.token_count)

    stats: dict[str, Any] = {
        "chunks": n,
        "tokens_total": total,
        "tokens_min": min(tokens) if tokens else 0,
        "tokens_max": max(tokens) if tokens else 0,
        "tokens_mean": round(mean, 1),
        "tokens_stddev": round(stddev, 1),
        "tiny_threshold": threshold,
        "tiny_count": tiny,
        "tiny_ratio": round(tiny / len(text_tokens), 3) if text_tokens else 0.0,
        "code_label_chunks": len(label_chunks),
        "over_count": over,
        "over_tolerance": OVER_TOLERANCE,
        "orphan_headings": orphan_headings,
        "long_visual": long_visual,
        "headerless_tables": headerless_tables,
        "by_block_type": by_type,
    }
    if blocks is not None:
        # Whether heading detection worked: a document of dozens of pages with every section_path empty
        # means the parser recognized no heading at all and chunking could only cut by length. The depth
        # histogram says more than a plain yes / no.
        depths = Counter(len(b.metadata.get("section_path") or []) for b in blocks)
        stats["blocks"] = len(blocks)
        # In PDF/DOCX, headings get merged into prose blocks (merge_mineru_text_blocks), so count both the
        # standalone heading blocks and the heading lines recorded by merged blocks
        stats["headings"] = (sum(1 for b in blocks if b.block_type == "title")
                             + sum(len(b.metadata.get("heading_lines") or ()) for b in blocks))
        stats["inferred_headings"] = (sum(1 for b in blocks if b.metadata.get("heading_inferred"))
                                      + sum(int(b.metadata.get("inferred_headings") or 0) for b in blocks))
        stats["section_depths"] = {str(k): v for k, v in sorted(depths.items())}

    reasons: list[dict[str, Any]] = []

    def flag(key: str, message: str, *params: int | float) -> None:
        # Stable codes and numeric arguments serve both console languages.
        reasons.append({"key": key, "message": message, "params": list(params)})

    if n == 0:
        flag("no_chunks", "No chunks were produced")
    elif n == 1 and total > 2 * max_tokens:
        flag("single_oversized", f"The whole document is a single chunk of {total} tokens, over twice the budget", total)
    if tiny > 2 and tiny * 4 > len(text_tokens):
        flag("fragmented", f"{tiny}/{len(text_tokens)} text chunks are under {threshold} tokens: too fragmented", tiny, len(text_tokens), threshold)
    if n > 1 and total > max_tokens and stats["tokens_max"] < max_tokens // 4:
        flag("all_tiny", f"The longest chunk has only {stats['tokens_max']} tokens, far below the budget of {max_tokens}", stats['tokens_max'], max_tokens)
    if over:
        flag("oversized", f"{over} text chunks exceed {OVER_TOLERANCE:g}× the budget of {max_tokens} tokens", over, OVER_TOLERANCE, max_tokens)
    if orphan_headings >= 3:
        flag("orphan_headings", f"{orphan_headings} heading-only fragments", orphan_headings)
    if long_visual:
        flag("long_visual", f"{long_visual} images whose recognized text exceeds {LONG_VISUAL_FACTOR:g}× the budget; VLM / MinerU output may have run away", long_visual, LONG_VISUAL_FACTOR)
    if headerless_tables and headerless_tables * 4 > len(table_chunks):
        flag("headerless_tables", f"{headerless_tables}/{len(table_chunks)} table chunks have no header", headerless_tables, len(table_chunks))
    evidence_blocks = blocks if blocks is not None else list({c.block.block_id: c.block for c in chunks}.values())
    review_reasons = Counter()
    review_labels = {
        "missing_table_body": ("table_review_missing_body", "tables could not be reviewed: no extracted table rows"),
        "ambiguous_row_keys": ("table_review_ambiguous_rows", "tables could not be reviewed: row identifiers are ambiguous"),
        "missing_model_credentials": ("table_review_missing_model", "tables could not be reviewed: model credentials are missing"),
        "missing_image": ("table_review_missing_image", "tables could not be reviewed: source images are missing"),
        "request_failed": ("table_review_request_failed", "table review requests failed; source text retained"),
        "no_model_answer": ("table_review_no_answer", "table reviews got no usable answer from the model; source text retained"),
        "partial": ("table_review_partial", "tables were partly verified; unverified source text retained"),
        "verification_incomplete": ("table_review_unconfirmed", "table review results could not be verified; source text retained"),
    }
    alignment = ("table_source_alignment", "tables retain source text whose cell alignment needs review")
    for block in evidence_blocks:
        review = block.metadata.get("table_review") or {}
        if review.get("status") in {"unverified", "partial"}:
            review_reasons["partial" if review["status"] == "partial" else review.get("reason", "unknown")] += 1
    stats["table_reviews_unverified"] = sum(review_reasons.values())
    notes: dict[tuple[str, str], int] = {}
    for reason, count in sorted(review_reasons.items()):
        label = review_labels.get(reason, alignment)
        notes[label] = notes.get(label, 0) + count
    # Text a continuation page prints and its table lacks is kept after the table with no cell established for it
    # (table_repair.supplement_table_continuations), whatever the review of the table's own page said. A table that
    # is counted above already is not counted twice.
    continued = sum(1 for block in evidence_blocks if block.metadata.get("table_continuation_text")
                    and (block.metadata.get("table_review") or {}).get("status") not in {"unverified", "partial"})
    if continued:
        notes[alignment] = notes.get(alignment, 0) + continued
    for (key, message), count in notes.items():
        flag(key, f"{count} {message}", count)
    truncated = sum(bool(b.metadata.get("vlm_truncated")) for b in evidence_blocks)
    stats["visual_outputs_truncated"] = truncated
    if truncated:
        flag("visual_output_truncated", f"{truncated} visual responses reached the output limit; only complete facts were retained", truncated)
    degraded = sum(bool(b.metadata.get("vlm_degraded_retry")) for b in evidence_blocks)
    runaway = sum(bool(b.metadata.get("vlm_runaway")) for b in evidence_blocks)
    stats["visual_outputs_degraded"] = degraded
    stats["visual_outputs_repetitive"] = runaway
    # Report the final result separately from a successful, reduced retry.
    # A retry can finish normally while intentionally omitting transcription.
    recovered = sum(bool(b.metadata.get("vlm_degraded_retry"))
                    and b.metadata.get("vlm_status") == "success"
                    and not b.metadata.get("vlm_truncated") and not b.metadata.get("vlm_runaway")
                    for b in evidence_blocks)
    if recovered:
        flag("visual_output_degraded", f"{recovered} visual responses used reduced retries; descriptions retained, transcription may be incomplete", recovered)
    # The model answered in full and had nothing to say, without calling the picture a decoration. It is not
    # a failure (an answer that was cut off or unreadable is one, and never gets this far), but the picture is
    # in the index with no description, and nothing else tells the user so.
    undescribed = sum(bool(b.visual_ref) and b.metadata.get("vlm_status") == "empty" and not b.metadata.get("decorative")
                      for b in evidence_blocks)
    stats["visual_outputs_empty"] = undescribed
    if undescribed:
        flag("visual_output_empty", f"{undescribed} images were left without a description: the model returned no content for them", undescribed)
    if runaway:
        flag("visual_output_repetitive", f"{runaway} visual responses still repeated after retry; available results retained", runaway)
    # Saved notebook outputs the parser could not read (a form it does not know, a damaged picture). The rest of
    # the notebook is in the index; these are not, and only this line says so.
    omitted = sum(bool(b.metadata.get("output_omitted")) for b in evidence_blocks)
    stats["outputs_omitted"] = omitted
    if omitted:
        flag("outputs_omitted", f"{omitted} saved outputs were left out: unsupported type or unreadable image", omitted)
    # Pictures inside the document that could not be read: the recogniser named a file that did not come with its
    # result (mineru_pdf.unread_picture: a block of its own after the document's blocks), or the file cannot be
    # decoded (a vector drawing, damaged bytes). One per place a picture stands in the document. A caption or text
    # of such a picture is in the index; the picture is not, and these blocks yield no chunk, so nothing else says
    # that it was there.
    unreadable = sum(b.metadata.get("vlm_skip_reason") in {"missing_image", "unreadable_image"} for b in evidence_blocks)
    stats["images_unreadable"] = unreadable
    if unreadable:
        flag("images_unreadable", f"{unreadable} embedded images could not be read", unreadable)
    return {"ok": not reasons, "reasons": reasons, "stats": stats}


def _heading_only(text: str, block: ParsedBlock | None = None) -> bool:
    all_lines = [l.strip() for l in str(text or "").splitlines() if l.strip()]
    titles = [l.removeprefix("TITLE:").strip() for l in all_lines if l.startswith("TITLE:")]
    lines = [l for l in all_lines if not l.startswith("TITLE:")]
    if len(lines) != 1:
        return False
    line = lines[0]
    explicit = _NOTE_RE.match(line) is not None or (
        infer_heading_level(line) is not None if block is None else (
            block.block_type == "title" or line in (block.metadata.get("heading_lines") or [])
        )
    )
    if explicit:
        return True
    # A short description under its own TITLE is still body text. Do not let
    # the figure lead-in heuristic classify complete API descriptions as titles.
    if titles and line not in titles:
        return False
    if line.endswith((".", "。", "!", "！", "?", "？")) or line.startswith(('"', "'", "“", "‘")):
        return False
    # Short labels, screenshot controls and table lead-ins are body evidence.
    # Their length alone does not establish a heading; use parser structure.
    if line in titles:
        return True
    if block is None:
        return False
    return (block.block_type == "title" or line in (block.metadata.get("heading_lines") or [])
            or line == block.title or line in (block.metadata.get("section_path") or [])[-1:])


def _table_without_header(text: str) -> bool:
    lines = [l.strip() for l in str(text or "").splitlines() if l.strip()]
    pipe_rows = [l for l in lines if l.startswith("|")]
    if len(pipe_rows) < 2:
        return False
    has_sep = any(re.match(r"^\|?\s*:?-{3,}", l) for l in lines)
    has_native = any(l.startswith("HEADER:") for l in lines)
    return not (has_sep or has_native)


def summarize_line(diag: dict[str, Any]) -> str:
    """One log line: the part that follows [parse] chunk-check."""
    s = diag.get("stats") or {}
    verdict = "ok" if diag.get("ok") else ",".join(r["key"] for r in diag.get("reasons") or [])
    return (
        f"verdict={verdict} chunks={s.get('chunks', 0)} tokens={s.get('tokens_total', 0)} "
        f"mean={s.get('tokens_mean', 0)} min={s.get('tokens_min', 0)} max={s.get('tokens_max', 0)} "
        f"tiny={s.get('tiny_count', 0)} over={s.get('over_count', 0)}"
    )
