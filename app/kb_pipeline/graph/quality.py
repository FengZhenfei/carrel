"""Shared interpretation of graph assertions; source availability is a separate concern."""
from __future__ import annotations

import json
import os
import re
from typing import Any

RELATION_FIELDS = ("polarity", "target_polarity", "modality", "conditions")

# Induced endpoint classes can be too narrow. Keep type-unverified edges traversable with a lower weight.
VIOLATION_WEIGHT_DEFAULT = 0.5          # trial value, see violation_weight


def violation_weight() -> float:
    """Weight factor of a type-violating edge (KB_GRAPH_VIOLATION_WEIGHT, 0..1, default 0.5). It applies wherever
    edges are ranked before a per-node cut (the expansion and neighbourhood queries of both stores), to the score an
    endpoint gets through such an edge, and to PageRank. 0 is the "do not walk" control of the comparison: such
    edges are then excluded from walks, PageRank and topic-page parts, the old behaviour; they are not multiplied by
    0, which would still let them fill the per-node quota."""
    raw = os.getenv("KB_GRAPH_VIOLATION_WEIGHT")
    try:
        value = float(raw) if raw not in (None, "") else VIOLATION_WEIGHT_DEFAULT
    except ValueError:
        value = VIOLATION_WEIGHT_DEFAULT
    return min(1.0, max(0.0, value))


def edge_factor(row: dict[str, Any]) -> float:
    """1 for an ordinary edge, violation_weight() for a type-violating one."""
    return violation_weight() if row.get("type_violation") else 1.0


def relation_semantics(row: dict[str, Any]) -> dict[str, Any]:
    def choice(name: str, values: set[str], default: str) -> str:
        value = str(row.get(name) or default).strip().lower()
        return value if value in values else "uncertain"

    conditions = row.get("conditions") or row.get("conditions_json") or {}
    if isinstance(conditions, str):
        try:
            conditions = json.loads(conditions)
        except (ValueError, TypeError):
            conditions = {"context": conditions} if conditions.strip() else {}
    if not isinstance(conditions, dict):
        conditions = {}
    return {
        "polarity": choice("polarity", {"affirmed", "negated", "uncertain"}, "affirmed"),
        "target_polarity": choice("target_polarity", {"affirmed", "negated", "uncertain"}, "affirmed"),
        "modality": choice("modality", {"actual", "recommended", "planned", "hypothetical", "uncertain"}, "actual"),
        "conditions": {str(k).strip(): str(v).strip() for k, v in conditions.items() if str(k).strip() and str(v).strip()},
    }


def relation_qualifier(row: dict[str, Any]) -> str:
    """Contradictory or differently qualified assertions must never share an edge ID."""
    value = relation_semantics(row)
    # Observations in different reporting windows are separate assertions.
    if row.get("observed_at"):
        value["observed_at"] = str(row["observed_at"])
    elif row.get("time_basis") == "unknown" and row.get("period_text"):
        value["unresolved_period"] = str(row["period_text"])
    # Ordinary unconditional edges retain the compact key used by deterministic extractors.
    if value == {"polarity": "affirmed", "target_polarity": "affirmed", "modality": "actual", "conditions": {}}:
        return ""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def relation_quality(row: dict[str, Any]) -> str:
    """needs_review: derived edges, conflicting evidence, a review mark, an uncertain polarity or modality. A type
    violation alone is not one any more (R1): the edge is labelled, down-weighted and walked."""
    sem = relation_semantics(row)
    if (row.get("derived") or row.get("evidence_kind") == "derived"
            or row.get("evidence_conflict")
            or row.get("quality") == "needs_review" or row.get("quality_state") == "needs_review"):
        return "needs_review"
    if "uncertain" in (sem["polarity"], sem["target_polarity"], sem["modality"]):
        return "needs_review"
    return "extracted"


def traversable_relation(row: dict[str, Any]) -> bool:
    """Walked by recall, PageRank and topic pages: an affirmed, actual, unconditional edge that needs no review. A
    type-violating edge is walked at violation_weight() (R1), except in the "do not walk" control (weight 0)."""
    sem = relation_semantics(row)
    if row.get("type_violation") and violation_weight() <= 0:
        return False
    if row.get("value_edge"):
        return False          # a type-violating edge to a value node kept unfolded (merge.admit_entities)
    return (relation_quality(row) != "needs_review" and sem["polarity"] == "affirmed"
            and sem["target_polarity"] == "affirmed" and sem["modality"] == "actual" and not sem["conditions"])


def relation_label(row: dict[str, Any]) -> str:
    sem = relation_semantics(row)
    tags = [f"{k}={sem[k]}" for k, default in (("polarity", "affirmed"), ("target_polarity", "affirmed"), ("modality", "actual"))
            if sem[k] != default]
    tags.extend(f"{k}={v}" for k, v in sem["conditions"].items())
    if relation_quality(row) == "needs_review":
        tags.append("needs_review")
    if row.get("type_violation"):
        tags.append("type_unverified")          # 类型待核: the endpoint types do not fit the predicate (R1)
    return str(row.get("predicate") or row.get("type") or "related_to") + (" [" + "; ".join(tags) + "]" if tags else "")


def fact_quality(fact: dict[str, Any]) -> str:
    if (fact.get("evidence_conflict") or fact.get("quality") in {"ambiguous_source", "needs_review"}
            or fact.get("subject_origin") == "unresolved"):
        return "needs_review"
    return "extracted"


_NORMAL = re.compile(r"^(?:正常|未见异常|未见明显异常|符合范围|normal|within\s+(?:normal\s+)?range|in\s+range)$", re.I)
_ABNORMAL = re.compile(r"^(?:[↑↓]|[HL]|异常|超标|超出范围|偏高|偏低|增高|降低|abnormal|high|low|out\s+of\s+range|above\s+(?:the\s+)?limit|below\s+(?:the\s+)?limit)$", re.I)


def flag_status(fact: dict[str, Any]) -> str:
    """Interpret an explicit marker or a scalar's stated bounds, never a marker's mere presence."""
    if fact_quality(fact) == "needs_review":
        return "uncertain"
    raw = str(fact.get("flag") or "").strip()
    marked = "normal" if _NORMAL.fullmatch(raw) else "abnormal" if _ABNORMAL.fullmatch(raw) else "unknown"
    from .facts import comparable_number, parse_number

    number = comparable_number(fact)
    lo, hi = parse_number(fact.get("ref_min")), parse_number(fact.get("ref_max"))
    bounded = "unknown"
    if number is not None and (lo is not None or hi is not None) and not (lo is not None and hi is not None and lo > hi):
        bounded = "abnormal" if (lo is not None and number < lo) or (hi is not None and number > hi) else "normal"
    if marked != "unknown" and bounded != "unknown" and marked != bounded:
        return "uncertain"
    return marked if marked != "unknown" else bounded
