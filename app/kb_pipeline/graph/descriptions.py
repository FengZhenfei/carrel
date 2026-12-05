"""Descriptions with the sources that gave them.

A row's descriptions hold each text once. description_sources[i] is the first source that gave text i (as it always
was); description_also[i], present only on rows that need it, lists any further source of the same text. Kept apart
by text alone, the second source of a sentence two documents both gave was lost, and archiving the first document
took the sentence away from the second as well (2026-12-02 joint review of batches 09 and 10, item 5).
current_view.filter_descriptions keeps a text while any of its sources is current, names it after that source and
drops description_also, so a graph whose documents are all current reads exactly as before. The texts themselves
stay unique: summaries and the resolution judge see what they saw.
"""
from __future__ import annotations

from typing import Any


def add_description(slot: dict[str, Any], text: str, source: Any, *, at: dict[str, int] | None = None) -> None:
    """One description and the source that gave it, into slot (an entity or relation row or merge slot). at: an index
    text -> position the caller keeps beside the list (the merge's own slots, which can collect thousands of
    descriptions); without it the list is searched."""
    descriptions = slot.setdefault("descriptions", [])
    sources = slot.setdefault("description_sources", [])
    sources.extend({} for _ in range(len(descriptions) - len(sources)))
    source = dict(source) if isinstance(source, dict) else {}
    i = at.get(text) if at is not None else (descriptions.index(text) if text in descriptions else None)
    if i is None:
        if at is not None:
            at[text] = len(descriptions)
        descriptions.append(text)
        sources.append(source)
        if slot.get("description_also") is not None:
            slot["description_also"].extend([] for _ in range(len(descriptions) - len(slot["description_also"])))
        return
    if not source or source == sources[i]:
        return                  # an unlabelled repeat (attribute rows, inferred edges) adds no source to keep
    also = slot.get("description_also")
    if also is None:
        also = slot["description_also"] = []
    also.extend([] for _ in range(len(descriptions) - len(also)))
    if source not in also[i]:
        also[i].append(source)


def absorb_descriptions(slot: dict[str, Any], row: dict[str, Any]) -> None:
    """row's descriptions, with every source of each, into slot. The index of slot's texts is built once per call
    (nothing else changes the list meanwhile): searched text by text, resolution's merges of large groups slowed down
    tenfold and more."""
    texts = row.get("descriptions") or ([row["description"]] if row.get("description") else [])
    sources = list(row.get("description_sources") or [])
    also = list(row.get("description_also") or [])
    at = {text: i for i, text in reversed(list(enumerate(slot.get("descriptions") or [])))}
    for i, text in enumerate(texts):
        text = str(text).strip()
        if not text:
            continue
        add_description(slot, text, sources[i] if i < len(sources) else {}, at=at)
        for extra in also[i] if i < len(also) and isinstance(also[i], list) else []:
            add_description(slot, text, extra, at=at)


def copy_descriptions(row: dict[str, Any], src: dict[str, Any]) -> None:
    """src's descriptions as row's own lists (row was made with dict(src): nothing is shared afterwards)."""
    row["descriptions"] = list(src.get("descriptions") or [])
    row["description_sources"] = [dict(s) if isinstance(s, dict) else {} for s in (src.get("description_sources") or [])]
    if src.get("description_also"):
        row["description_also"] = [[dict(s) for s in group if isinstance(s, dict)] if isinstance(group, list) else []
                                   for group in src["description_also"]]
    else:
        row.pop("description_also", None)


def with_also(slot: dict[str, Any]) -> dict[str, Any]:
    """The description_also field for a row built from slot: only when some text has a further source."""
    also = slot.get("description_also") or []
    return {"description_also": [list(g) for g in also]} if any(also) else {}
