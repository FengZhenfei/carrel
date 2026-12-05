"""Scoped correction records. Carrel validates and applies records; callers own business decisions.

Where a record takes effect (C8(a)): the preview checks a record against the published graph, so the build applies it
to a graph of the same shape. entity.type / aliases / merge / reject act on the entities after resolution, the merged
entities the preview showed; relation.reject on the relations after them; fact.reject on the facts. entity.separate
names parts of a merged entity by their own names, as the merge log lists them, and keeps those parts apart through
resolution, so the build applies it before resolution.

An outcome is "applied" only when the finished rows show the record's effect (verify); a record that was applied but
whose effect does not hold is "not_effective", with the reason in its effect. Matching never picks the first of
several hits.
"""
from __future__ import annotations

import copy
import json
import time

from .comparison import digest
from .extract import entity_key

ACTIONS = {"entity.type", "entity.aliases", "entity.merge", "entity.separate", "entity.reject",
           "relation.reject", "fact.reject",
           # governance foundation, items 5 and 6
           "relation.reverse", "relation.confirm", "fact.confirm", "fact.not_conflict", "document.status"}
FIELDS = {"key", "name", "type", "scope", "doc_id", "unit_id", "external_id", "id", "subject_key",
          "subject", "property", "value", "conditions", "valid_from", "valid_until", "observed_at",
          "source_key", "target_key", "predicate", "polarity", "modality",
          "source", "target", "path", "source_external_id", "target_external_id"}
MULTI = {"entity.merge", "entity.separate", "fact.not_conflict"}          # actions that take two targets or more
DOC_STATUSES = ("current", "superseded", "archived")
# What a part of a merged entity is known by in the published graph: its own name and key (merge log), and the type
# and scope it shares with the entity it went into. New entity.separate records name parts by these only.
PART_FIELDS = {"name", "type", "scope"}
# Keys follow the corpus (the plain key of a name goes to whichever kind has most mentions, a merged entity takes its
# most frequent part's key): a new record names things by name, alias, type, scope, documents, ends or fact id instead
KEY_FIELDS = {"key", "source_key", "target_key", "subject_key"}
_SAVED = ("_outcomes", "_effects", "_rejected_entities", "_skipped_rules")


def validate_record(record):
    if not isinstance(record, dict) or record.get("action") not in ACTIONS:
        raise ValueError("unknown correction action")
    if (not isinstance(record.get("id"), str) or not record["id"].strip()
            or len(record["id"]) > 128 or any(c in record["id"] for c in "/\\\r\n")):
        raise ValueError("correction id is required")
    targets = record.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("correction targets are required")
    for target in targets:
        if not isinstance(target, dict) or not target or set(target) - FIELDS:
            raise ValueError("invalid target selector")
        if not any(target.get(k) for k in ("key", "id", "name", "subject_key", "subject", "source_key", "external_id",
                                            "source", "path", "source_external_id")):
            raise ValueError("target needs an identity")
        for key, value in target.items():
            if key in {"external_id", "source_external_id", "target_external_id"}:
                if not isinstance(value, dict) or set(value) != {"scheme", "value"} or not all(isinstance(x, str) and x for x in value.values()):
                    raise ValueError("external_id needs scheme and value")
            elif key == "conditions":
                if not isinstance(value, dict) or any(not isinstance(v, (str, int, float, bool)) for v in value.values()):
                    raise ValueError("conditions must contain scalar values")
            elif not isinstance(value, (str, int, float, bool)):
                raise ValueError("target fields must be scalar")
    if record["action"] in MULTI:
        if len(targets) < 2:
            raise ValueError("merge/separate needs at least two targets")
    elif len(targets) != 1:
        raise ValueError("this action requires one target")
    if record["action"] == "document.status":
        validate_document_value(record.get("value"))
        if set(targets[0]) != {"path"} or not isinstance(targets[0]["path"], str):
            raise ValueError("document.status names one document by its path")
    if record["action"] == "entity.type" and not isinstance(record.get("value"), str):
        raise ValueError("entity.type needs a type name")
    if record["action"] == "entity.aliases" and (not isinstance(record.get("value"), list) or
            any(not isinstance(a, str) or not a.strip() for a in record["value"])):
        raise ValueError("entity.aliases needs a list of names")
    if record.get("state", "active") not in {"active", "revoked"}:
        raise ValueError("invalid correction state")
    named = record.get("named", [])
    if (not isinstance(named, list) or any(not isinstance(n, dict) for n in named)
            or any(v is not None and not isinstance(v, (str, int, float, bool)) for n in named for v in n.values())):
        raise ValueError("invalid named targets")
    if "basis" in record:
        basis = record["basis"]
        if (not isinstance(basis, dict) or not isinstance(basis.get("source_units"), dict)
                or any(not isinstance(k, str) or not isinstance(v, str) for k, v in basis["source_units"].items())
                or any(not isinstance(basis.get(k), str) for k in ("kb_identity", "graph_version", "schema_sha"))):
            raise ValueError("invalid correction basis")
        uses = basis.get("schema_uses", {})
        if (not isinstance(basis.get("schema_parts", ""), str) or not isinstance(uses, dict) or set(uses) - {"types", "predicates"}
                or any(not isinstance(v, list) or any(not isinstance(x, str) for x in v) for v in uses.values())):
            raise ValueError("invalid correction basis")


def validate_document_value(value):
    """A document's status as a record sets it: status, and optionally the document that replaced it, the dates it
    is valid from and until (YYYY, YYYY-MM or YYYY-MM-DD) and a note."""
    from datetime import date
    if not isinstance(value, dict) or set(value) - {"status", "superseded_by", "valid_from", "valid_until", "note"}:
        raise ValueError("document.status needs a value with status, superseded_by, valid_from, valid_until or note")
    if value.get("status", "current") not in DOC_STATUSES:
        raise ValueError("document status is current, superseded or archived")
    for field in ("superseded_by", "note", "valid_from", "valid_until"):
        if not isinstance(value.get(field, ""), str):
            raise ValueError(f"document.status {field} must be text")
    for field in ("valid_from", "valid_until"):
        text = value.get(field, "")
        try:
            if text:
                date.fromisoformat(text + {4: "-01-01", 7: "-01", 10: ""}[len(text)])
        except (KeyError, ValueError):
            raise ValueError(f"document.status {field} must be an ISO date") from None
    start, until = value.get("valid_from", ""), value.get("valid_until", "")
    if start and until and start[:len(until)] > until:
        raise ValueError("document.status valid_from is after valid_until")


def matches(row, target, *, own_name=False, ends=None):
    """own_name: a name selector compares with the row's own title only (a part of a merged entity, see parts_of),
    not with its aliases. source / target name a relation's ends: by the titles and aliases of the entities at its
    ends when `ends` gives them ({id(row): (source names, target names, source ids, target ids)}), else by the
    titles the row carries; source_external_id / target_external_id by the external ids of the entities there (two
    employees of one name told apart by their numbers). path names a document. A type is the entity's type now or
    the type it was extracted with (a correction may have set another one)."""
    for key, value in target.items():
        if key in {"source", "target"}:
            names = (ends or {}).get(id(row))
            known = names[0 if key == "source" else 1] if names else {entity_key(str(row.get(key) or ""))}
            if entity_key(str(value)) not in known:
                return False
        elif key in {"source_external_id", "target_external_id"}:
            names = (ends or {}).get(id(row))
            if not names or value not in names[2 if key.startswith("source") else 3]:
                return False
        elif key == "type":
            if str(value) not in {str(row.get("type")), str(row.get("extracted_type") or row.get("type"))}:
                return False
        elif key == "path":
            if str(value).strip().lstrip("/") != str(row.get("rel_path") or ""):
                return False
        elif key == "name":
            names = [row.get("title", "")] + ([] if own_name else list(row.get("aliases") or []))
            if entity_key(str(value)) not in {entity_key(str(n)) for n in names}:
                return False
        elif key == "external_id":
            if value not in (row.get("external_ids") or []):
                return False
        elif key in {"doc_id", "unit_id"}:
            if str(value) not in {str(v) for v in (row.get(key + "s") or []) + [row.get(key)] if v is not None}:
                return False
        elif key == "conditions":
            if any(str((row.get(key) or {}).get(k)) != str(v) for k, v in value.items()):
                return False
        elif key not in row or str(row[key]) != str(value):
            return False
    return True


def end_names(relations, entities):
    """For relation selectors: each relation's ends as the names (titles and aliases) and the external ids of the
    entities there."""
    names = {e.get("key"): {entity_key(str(n)) for n in [e.get("title", "")] + list(e.get("aliases") or []) if n}
             for e in entities}
    ids = {e.get("key"): [x for x in e.get("external_ids") or [] if isinstance(x, dict)] for e in entities}
    return {id(r): (names.get(r.get("source_key")) or {entity_key(str(r.get("source") or ""))},
                    names.get(r.get("target_key")) or {entity_key(str(r.get("target") or ""))},
                    ids.get(r.get("source_key")) or [], ids.get(r.get("target_key")) or []) for r in relations}


def resolve(record, rows, *, own_name=False, ends=None):
    """The one row each target names. Two targets naming the same row give duplicate_target, with the rows picked."""
    selected = []
    for target in record["targets"]:
        hits = [r for r in rows if matches(r, target, own_name=own_name, ends=ends)]
        if len(hits) != 1:
            return [], "ambiguous" if len(hits) > 1 else "unmatched"
        selected.append(hits[0])
    if len({id(r) for r in selected}) != len(selected):
        return selected, "duplicate_target"
    return selected, "ready"


def applicable(record, corr):
    basis = record.get("basis") or {}
    context = corr.get("_context") or {}
    if not basis or not context:
        return "missing_basis"
    if basis.get("kb_identity") != corr.get("identity"):
        return "stale_library"
    if basis.get("schema_parts"):
        # only the ontology parts the record relies on count (a record made before this kept the whole schema)
        schema = context.get("schema")
        if schema is None or basis["schema_parts"] != schema_parts(schema, basis.get("schema_uses") or {}):
            return "stale_schema"
    elif basis.get("schema_sha") != context.get("schema_sha"):
        return "stale_schema"
    evidence = basis.get("source_units") or {}
    if not evidence or any(context.get("source_units", {}).get(k) != v for k, v in evidence.items()):
        return "stale_source"
    return "ready"


def members(row):
    """The parts a row stands for: its own key and the keys of the entities merged into it."""
    return {str(k) for k in [row.get("key"), *(row.get("member_keys") or [])] if k}


def _holders(entities, keys):
    return [e for e in entities if members(e) & keys]


def relation_id(row):
    from .quality import relation_qualifier
    return [str(row.get("source_key") or ""), str(row.get("target_key") or ""), str(row.get("predicate") or ""),
            relation_qualifier(row)]


def fact_id(row):
    if row.get("id"):
        return str(row["id"])
    return json.dumps([str(row.get(k) or "") for k in ("subject_key", "subject", "property", "value", "unit_id")]
                      + [row.get("conditions") or {}], sort_keys=True, ensure_ascii=False)


def describe(row, phase="entity"):
    """What a record names, as the preview and the build's read-back report it."""
    if phase == "relation":
        return {k: row.get(k) for k in ("source", "predicate", "target")}
    if phase == "fact":
        return {k: row.get(k) for k in ("subject", "property", "value", "doc_id")}
    if phase == "document":
        return {"path": row.get("rel_path"), "status": row.get("status") or "current"}
    return {"title": row.get("title"), "type": row.get("type"), "scope": row.get("scope") or "",
            **({"extracted_type": row["extracted_type"]} if row.get("extracted_type") not in (None, row.get("type")) else {}),
            "parts": len(members(row)), "documents": len(row.get("doc_ids") or [])}


def _active(corr, actions):
    return [r for r in corr.get("records") or [] if r.get("state", "active") == "active" and r["action"] in actions]


def _outcome(corr, record, status, **effect):
    corr.setdefault("_outcomes", {})[record["id"]] = status
    if effect:
        corr.setdefault("_effects", {})[record["id"]] = effect


def extracted_type(row):
    """The type an entity had before any correction set another: what a record names, so that a correction made
    before it (a type record, a type rule) does not make it look like another thing."""
    return row.get("extracted_type") or row.get("type")


def set_type(row, value, *, upper_of=None, path_of=None):
    """A correction sets an entity's type; the type it was extracted with is kept beside it."""
    row.setdefault("extracted_type", row.get("type"))
    row["type"] = value
    if upper_of:
        row["upper"] = upper_of(value)
    if path_of:
        row["type_path"] = path_of(value)
    row["type_corrected"] = True


def same_targets(record, picked):
    """Whether the rows a build picks are the things the record's preview named (kept in the record as "named"): the
    same type and scope for an entity or a part, the same predicate and ends for a relation, the same subject,
    property and value for a fact, the same path for a document."""
    named = record.get("named") or []
    if len(named) != len(picked):
        return False
    phase = record["action"].split(".")[0]
    for want, row in zip(named, picked):
        if phase == "entity":
            # a type record is there because the extracted type is unreliable: extraction that later agrees with
            # its value is the same thing, not another one
            types = {want.get("type")} | ({record.get("value")} if record["action"] == "entity.type" else set())
            if extracted_type(row) not in types or (want.get("scope") or "") != (row.get("scope") or ""):
                return False
        elif phase == "relation":
            if want.get("predicate") != row.get("predicate"):
                return False
        elif phase == "fact":
            if any(str(want.get(k)) != str(row.get(k)) for k in ("subject", "property", "value")):
                return False
        elif phase == "document":
            if want.get("path") != row.get("rel_path"):
                return False
    return True


def separation_pairs(entities, corr):
    """Before resolution: the parts each active entity.separate record names, as forbidden key pairs for resolution.
    A part is an entity as extraction and the corrections file left it, named by its own title (not an alias) as the
    merge log lists it. The outcome waits for the finished graph (verify)."""
    forbidden = set()
    for record in _active(corr, {"entity.separate"}):
        status = applicable(record, corr)
        picked = []
        if status == "ready":
            picked, status = resolve(record, entities, own_name=True)
        if status == "ready" and record.get("named") and not same_targets(record, picked):
            status = "target_changed"
        if status == "ready":
            keys = [str(p["key"]) for p in picked]
            forbidden |= {frozenset((a, b)) for i, a in enumerate(keys) for b in keys[i + 1:]}
            _outcome(corr, record, "pending", parts=[sorted(members(p)) for p in picked],
                     names=[str(p.get("title") or "") for p in picked])
        else:
            _outcome(corr, record, status, names=[str(p.get("title") or "") for p in picked] if picked else [])
    return forbidden


def apply_records(entities, relations, facts, corr, *, phase, known_types=(), upper_of=None, path_of=None,
                  allowed_ends=None, read_back=True):
    """Explicitly report unmatched, stale and ambiguous rules; never choose the first match. phase "entity" runs on
    the merged entities (after resolution), then reads back every entity record, entity.separate included.
    allowed_ends: the predicates' endpoint parents, to check a reversed relation's ends again. read_back=False
    leaves the outcomes pending for the caller to read back from the finished rows (verify)."""
    from .resolution import merge_entities
    actions = {a for a in ACTIONS if a.startswith(phase + ".")} - {"entity.separate", "fact.not_conflict"}
    ends = None
    for record in _active(corr, actions):
        status = applicable(record, corr)
        rows = entities if phase == "entity" else relations if phase == "relation" else facts
        action = record["action"]
        picked = []
        if status == "ready":
            if phase == "relation" and ends is None:
                ends = end_names(relations, entities)
            picked, status = resolve(record, rows, ends=ends)
        if status in {"ready", "duplicate_target"} and record.get("named") and not same_targets(record, picked):
            status = "target_changed"         # the name now leads to another thing than the preview showed
        if status == "duplicate_target" and action == "entity.merge" and all(p is picked[0] for p in picked):
            status = "ready"                 # already one entity: nothing to merge, and the effect holds
        if status == "ready" and action == "relation.reverse" and picked[0].get("directed") is False:
            status = "undirected"            # a relation without direction has none to turn
        if status == "ready" and action == "relation.reverse" and str(picked[0].get("target_polarity") or "affirmed") != "affirmed":
            status = "unsupported"           # the negation belongs to the old target: turned, it would say something else
        effect = {}
        checked = set(((record.get("basis") or {}).get("source_units") or {}))
        unchecked = [u for u in (source_unit_ids(picked[0]) if picked else []) if u not in checked]
        if status == "ready" and action == "relation.reverse" and checked and unchecked:
            # the edge now also stands on evidence nobody checked: turned, that evidence would be turned too
            status, effect = "new_evidence", {"unchecked_units": len(unchecked)}
        if status == "ready":
            if action == "entity.type" and record["value"] not in known_types:
                status = "unknown_type"
            elif action == "entity.type":
                set_type(picked[0], record["value"], upper_of=upper_of, path_of=path_of)
            elif action == "entity.aliases":
                picked[0]["aliases"] = sorted(set(picked[0].get("aliases") or []) | set(record["value"]))
            elif action == "entity.merge":
                distinct = list({id(p): p for p in picked}.values())
                if len(distinct) > 1:
                    indices = [next(i for i, row in enumerate(entities) if row is p) for p in distinct]
                    entities, relations, _ = merge_entities(entities, relations, [(indices[0], i) for i in indices[1:]])
            elif action == "entity.reject":
                key = picked[0]["key"]
                corr.setdefault("_rejected_entities", []).append(copy.deepcopy(picked[0]))
                entities = [r for r in entities if r["key"] != key]
                relations = [r for r in relations if key not in (r.get("source_key"), r.get("target_key"))]
            elif action == "relation.reject":
                relations = [r for r in relations if r is not picked[0]]
                ends = None
            elif action == "fact.reject":
                facts = [r for r in facts if r is not picked[0]]
            elif action in {"relation.confirm", "fact.confirm"}:
                # a person checked it against the source: recorded beside the row; the source's own negation,
                # hedging and conditions stay as extracted. The mark names the units checked: evidence added later
                # (next week's report saying it again) keeps the mark and is counted as not checked
                picked[0]["human_verified"] = {"record": record["id"], "by": record.get("submitted_by") or "",
                                               "at": record.get("created_at") or 0, "units": sorted(checked),
                                               **({"unchecked_units": len(unchecked)} if unchecked else {})}
        if status == "ready":
            if phase == "entity":
                effect = {"parts": [sorted(members(p)) for p in picked]}
            elif phase == "relation":
                effect = {"relation": relation_id(picked[0])}
            else:
                effect = {"fact": fact_id(picked[0])}
            effect["named"] = [describe(p, phase) for p in picked]
            if action in {"relation.confirm", "fact.confirm"} and unchecked:
                effect["unchecked_units"] = len(unchecked)
            if action == "relation.reverse":
                ends = None
                relations, effect["reversed"], effect["joined"] = reverse_relation(
                    relations, picked[0], record, entities, allowed_ends)
            status = "pending"
        _outcome(corr, record, status, **effect)
    if read_back:
        verify(corr, phase, entities=entities, relations=relations, facts=facts)
    return entities, relations, facts, set()


def source_unit_ids(row) -> list[str]:
    """Every unit a row stands on, in order: an entity's or a relation's unit_ids; a fact's own unit and its evidence
    units (a table fact coalesced from overlapping units keeps them all in evidence_unit_ids). A record names the
    units checked from these, and the replay counts the ones added since as not checked: reading unit_ids or
    unit_id alone, a confirmed fact that gained a second source still showed nothing unchecked (2026-12-02 joint
    review, item 3). A fact from before evidence_unit_ids reads as its own unit, as it did."""
    ids = [*(row.get("unit_ids") or []), *([row["unit_id"]] if row.get("unit_id") else []),
           *(row.get("evidence_unit_ids") or [])]
    return list(dict.fromkeys(str(u) for u in ids if u))


def reverse_relation(relations, row, record, entities, allowed_ends):
    """relation.reverse: the edge with its ends swapped. Time, evidence, conditions, polarity and hedging belong to
    the assertion and stay; the endpoint check is read again for the new direction; an edge that already says the
    same thing the other way round takes the evidence in, so the graph holds the assertion once. Returns
    (relations, the reversed edge's id, whether it joined an existing edge)."""
    from .merge import endpoint_violation
    from .resolution import absorb_edge

    turned = {**row, "source_key": row.get("target_key"), "target_key": row.get("source_key"),
              "source": row.get("target"), "target": row.get("source"), "reversed_by": record["id"]}
    turned.pop("rule_edge", None)       # the turned edge is a person's reading, not a reference the rules read (F19)
    by_key = {e["key"]: e for e in entities}
    src, tgt = by_key.get(turned["source_key"]), by_key.get(turned["target_key"])
    if allowed_ends is not None and src is not None and tgt is not None:
        turned["type_violation"] = endpoint_violation(str(turned.get("predicate") or ""), src.get("type_path") or [],
                                                      tgt.get("type_path") or [], allowed_ends)
    relations = [r for r in relations if r is not row]
    same = next((r for r in relations if relation_id(r) == relation_id(turned)), None)
    if same is not None:
        absorb_edge(same, turned)
        same.setdefault("reversed_by", record["id"])
        return relations, relation_id(turned), True
    return relations + [turned], relation_id(turned), False


def apply_conflict_records(facts, conflicts, corr):
    """fact.not_conflict, after reconciliation. A person checked a group of facts that were marked as a conflict and
    found they are not one: a conflict whose facts are all among them is no longer marked (its facts lose the
    conflict mark, the entry moves to the resolved ones with the record); a conflict that also holds a fact they did
    not see stays, so new evidence is reviewed again. Returns (conflicts, resolved)."""
    conflicts = list(conflicts)
    resolved = []
    by_id = {fact_id(f): f for f in facts}
    for record in _active(corr, {"fact.not_conflict"}):
        status = applicable(record, corr)
        picked = []
        if status == "ready":
            picked, status = resolve(record, facts)
        if status == "ready" and record.get("named") and not same_targets(record, picked):
            status = "target_changed"
        if status != "ready":
            _outcome(corr, record, status)
            continue
        verified = {fact_id(p) for p in picked}
        for c in [c for c in conflicts if {str(v.get("fact_id")) for v in c.get("values") or []} <= verified]:
            conflicts.remove(c)
            resolved.append({**c, "resolved_by": record["id"]})
            for v in c.get("values") or []:
                (by_id.get(str(v.get("fact_id"))) or {}).pop("conflict_group", None)
        _outcome(corr, record, "pending", facts=sorted(verified), named=[describe(p, "fact") for p in picked])
    verify(corr, "fact", facts=facts, conflicts=conflicts)
    return conflicts, resolved


def record_documents(records, identity):
    """Active document.status records of this library as documents entries, the newest first: they come before
    the corrections file's own documents rules, and each names one document by its exact path."""
    items = []
    for record in reversed(list(records or [])):
        if (record.get("state", "active") != "active" or record.get("action") != "document.status"
                or (record.get("basis") or {}).get("kb_identity") != identity or not identity):
            continue
        value = record.get("value") or {}
        items.append({"path": str(record["targets"][0]["path"]).strip().lstrip("/"),
                      "status": value.get("status") or "current",
                      "superseded_by": str(value.get("superseded_by") or "").strip().lstrip("/"),
                      "valid_from": value.get("valid_from") or "", "valid_until": value.get("valid_until") or "",
                      "note": str(value.get("note") or "")[:300], "record": record["id"], "exact": True})
    return items


def verify_documents(corr, documents):
    """The outcome of each document.status record, read from the documents of the finished build: applied when the
    document is in the corpus and has the status the record sets (a later record for the same document wins)."""
    paths = {str(item.get("rel_path") or "") for item in (documents or {}).values()}
    first = {}
    for item in corr.get("documents") or []:
        if item.get("record"):
            first.setdefault(item["path"], item["record"])
    for record in _active(corr, {"document.status"}):
        path = str(record["targets"][0]["path"]).strip().lstrip("/")
        if (record.get("basis") or {}).get("kb_identity") != corr.get("identity") or not corr.get("identity"):
            status, reason = "stale_library", ""
        elif path not in paths:
            status, reason = "unmatched", ""
        else:
            status = "applied" if first.get(path) == record["id"] else "not_effective"
            reason = "" if status == "applied" else "later_record"
        _outcome(corr, record, status, document=path, **({"reason": reason} if reason else {}))


def verify(corr, phase, *, entities=(), relations=(), facts=(), conflicts=(), excluded=()):
    """Read each pending record's effect back from the finished rows: "applied" only when it holds there. excluded:
    relations a hard endpoint constraint left out of the graph (a reason of its own)."""
    outcomes, effects = corr.get("_outcomes") or {}, corr.get("_effects") or {}
    for record in corr.get("records") or []:
        rid, action = record.get("id"), record.get("action", "")
        if not action.startswith(phase + ".") or outcomes.get(rid) != "pending":
            continue
        effect = effects.setdefault(rid, {})
        reason = ""
        if action in {"entity.type", "entity.aliases", "entity.reject"}:
            holders = _holders(entities, set(effect["parts"][0]))
            if action == "entity.reject":
                reason = "still_present" if holders else ""
            elif len(holders) != 1:
                reason = "removed" if not holders else "split"
            elif action == "entity.type" and holders[0].get("type") != record["value"]:
                reason = "type_changed"
            elif action == "entity.aliases":
                names = {entity_key(str(n)) for n in [holders[0].get("title", "")] + list(holders[0].get("aliases") or [])}
                reason = "" if all(entity_key(a) in names for a in record["value"]) else "aliases_missing"
            if holders:
                effect["now"] = [describe(h) for h in holders]
        elif action in {"entity.merge", "entity.separate"}:
            found = [_holders(entities, set(p)) for p in effect["parts"]]
            if action == "entity.merge":
                together = all(len(h) == 1 for h in found) and len({id(h[0]) for h in found}) == 1
                reason = "" if together else "not_one_entity"
            else:
                seen = [id(e) for h in found for e in h]
                reason = "" if len(seen) == len(set(seen)) else "merged"
            effect["now"] = [describe(h[0]) if len(h) == 1 else None for h in found]
        elif action == "relation.reject":
            reason = "still_present" if any(relation_id(r) == effect["relation"] for r in relations) else ""
        elif action == "relation.reverse":
            ids = [relation_id(r) for r in relations]
            gone = "excluded" if any(relation_id(r) == effect["reversed"] for r in excluded) else "removed"
            reason = ("still_present" if effect["relation"] in ids else "" if effect["reversed"] in ids else gone)
        elif action == "relation.confirm":
            rows = [r for r in relations if relation_id(r) == effect["relation"]]
            gone = "excluded" if any(relation_id(r) == effect["relation"] for r in excluded) else "removed"
            reason = "" if rows and all((r.get("human_verified") or {}).get("record") == rid for r in rows) else gone
        elif action == "fact.reject":
            reason = "still_present" if any(fact_id(f) == effect["fact"] for f in facts) else ""
        elif action == "fact.confirm":
            rows = [f for f in facts if fact_id(f) == effect["fact"]]
            reason = "" if rows and all((f.get("human_verified") or {}).get("record") == rid for f in rows) else "removed"
        elif action == "fact.not_conflict":
            # read from the facts' own conflict marks, so a conflict the record could not reach is not passed over
            verified = set(effect["facts"])
            marked = {str(f.get("conflict_group")) for f in facts if fact_id(f) in verified and f.get("conflict_group")}
            touching = [c for c in conflicts if str(c.get("key")) in marked]
            reason = ("" if not marked else "new_evidence" if any(
                {str(v.get("fact_id")) for v in c.get("values") or []} - verified for c in touching) else "still_marked")
            if touching:
                effect["conflicts_now"] = [len(c.get("values") or []) for c in touching]
        if reason:
            effect["reason"] = reason
        outcomes[rid] = "not_effective" if reason else "applied"


def canonical_schema(schema):
    """The schema as a correction's basis reads it, list order aside: the build record keeps the schema with sorted
    keys, so a preview reads its types and predicates in another order than the library config gives the build, and
    every record was stale at the next build (C8(a)). Examples do not count."""
    from dataclasses import asdict, is_dataclass
    model = asdict(schema) if is_dataclass(schema) else dict(schema)
    model.pop("examples", None)
    model["entity_types"] = sorted(str(t) for t in model.get("entity_types") or ())
    model["subject_types"] = sorted(str(t) for t in model.get("subject_types") or ())
    model["predicates"] = sorted(
        ({**p, **{end: sorted(str(x) for x in p.get(end) or ()) for end in ("source_parents", "target_parents")}}
         for p in model.get("predicates") or ()), key=lambda p: (str(p.get("name") or ""), digest(p)))
    return model


def context(schema, units):
    return {"schema_sha": digest(canonical_schema(schema)), "schema": schema,
            "source_units": {u.unit_id: digest(u.text) for u in units}}


def schema_uses(record, picked):
    """The ontology parts a record relies on: the types its targets and its value name and the type of each entity it
    names; the predicates its targets name and the predicate of each relation it names. A fact record relies on
    none."""
    phase = record["action"].split(".")[0]
    types, predicates = set(), set()
    for target in record["targets"]:
        if target.get("type"):
            types.add(str(target["type"]))
        if target.get("predicate"):
            predicates.add(str(target["predicate"]))
    if record["action"] == "entity.type":
        types.add(str(record["value"]))
    for row in picked:
        if phase == "entity" and row.get("type"):
            types.add(str(row["type"]))
        elif phase == "relation" and row.get("predicate"):
            predicates.add(str(row["predicate"]))
    return {"types": sorted(types), "predicates": sorted(predicates)}


def schema_parts(schema, uses):
    """A fingerprint of the ontology parts a record relies on, so that a change elsewhere in the ontology leaves the
    record in force: each type's chain of ancestors, scope and definition; each predicate's definition, the parents
    each end allows (which also fixes its direction), cardinality and the core flag. Making a constraint hard does
    not change what a record about it means. A part the ontology no longer has counts as absent."""
    from .extract import normalize_predicate
    known = {str(t).casefold(): str(t) for t in schema.entity_types}
    types = {}
    for name in uses.get("types") or ():
        real = known.get(str(name).casefold())
        types[str(name).casefold()] = None if real is None else {
            "path": list(schema.type_path(real)), "scope": str((schema.type_scopes or {}).get(real) or ""),
            "definition": str((schema.type_definitions or {}).get(real) or "")}
    by_name = {normalize_predicate(str(p.get("name") or "")): p for p in schema.predicates}
    predicates = {}
    for name in uses.get("predicates") or ():
        p = by_name.get(normalize_predicate(str(name)))
        predicates[normalize_predicate(str(name))] = None if p is None else {
            "definition": str(p.get("description") or ""),
            "source": sorted(str(x).casefold() for x in p.get("source_parents") or ()),
            "target": sorted(str(x).casefold() for x in p.get("target_parents") or ()),
            "multivalued": p.get("multivalued") is not False, "core": bool(p.get("core"))}
    return digest({"types": types, "predicates": predicates})


def reset_state(corr):
    """A merge phase starts from the corrections as read: a retried attempt must not count the last one's results."""
    for key in _SAVED:
        corr.pop(key, None)


def save_state(graph, corr):
    graph["correction_state"] = {k: copy.deepcopy(corr[k]) for k in _SAVED if k in corr}


def restore_state(graph, corr):
    for key, value in (graph.get("correction_state") or {}).items():
        if key in _SAVED:
            corr[key] = copy.deepcopy(value)


def parts_of(graph):
    """The parts the published graph's entities were merged from, as entity.separate targets name them. A merged
    entity gives one part per member key, titled as the merge log names it (the part's own title before resolution;
    the entity's own key falls back to the entity's title), with the type and scope of the whole entity, which
    resolution only joins within one type and scope. An entity that was not merged is its own part. A part the log
    does not name cannot be named by a target and is left out."""
    titles = {}
    for row in graph.get("resolution_log") or []:
        titles.setdefault(str(row.get("kept") or ""), str(row.get("kept_title") or ""))
        titles.setdefault(str(row.get("merged") or ""), str(row.get("merged_title") or ""))
    parts = []
    for e in graph.get("entities") or []:
        keys = [str(k) for k in (e.get("member_keys") or [])]
        if len(keys) <= 1:
            parts.append(e)
            continue
        for key in keys:
            title = titles.get(key) or (str(e.get("title") or "") if key == str(e.get("key")) else "")
            if title:
                parts.append({"key": key, "title": title, "type": extracted_type(e), "scope": e.get("scope") or "",
                              "unit_ids": list(e.get("unit_ids") or []), "doc_ids": list(e.get("doc_ids") or []),
                              "member_keys": [key], "part_of": e.get("title")})
    return parts


def preview_rows(record, graph):
    """The rows a record's targets are matched against in the published graph, and whether a name means the row's
    own title only."""
    if record["action"] == "entity.separate":
        return parts_of(graph), True
    if record["action"] == "document.status":
        return [{**item, "doc_id": doc} for doc, item in (graph.get("documents") or {}).items()], False
    phase = record["action"].split(".")[0]
    if phase == "relation":
        # an edge a hard endpoint constraint left out is still the build's: a record may turn or confirm it
        return list(graph.get("relations") or []) + list(graph.get("excluded_relations") or []), False
    return graph.get({"entity": "entities", "fact": "specs"}[phase]) or [], False


def prepare_record(payload, graph, corr, *, graph_version, schema, units):
    """Preview is also the validator used at commit, with a fresh current-version check."""
    record = copy.deepcopy(payload)
    validate_record(record)
    if record.get("base_graph_version") != graph_version:
        raise ValueError("graph version changed; preview again")
    if (not isinstance(record.get("submitted_by"), str) or not record["submitted_by"].strip()
            or not isinstance(record.get("evidence"), list) or not record["evidence"]
            or any(not isinstance(e, str) or not e.strip() for e in record["evidence"])):
        raise ValueError("submitted_by and evidence references are required")
    if any(set(t) & KEY_FIELDS for t in record["targets"]):
        raise ValueError("name the target by name, alias, type, scope, documents, the relation's ends or the fact's id: "
                         "keys change with the corpus")
    if record["action"] == "entity.separate" and any(set(t) - PART_FIELDS for t in record["targets"]):
        raise ValueError("entity.separate names each part by its own name, type or scope")
    rows, own_name = preview_rows(record, graph)
    ends = end_names(rows, graph.get("entities") or []) if record["action"].startswith("relation.") else None
    picked, status = resolve(record, rows, own_name=own_name, ends=ends)
    if status != "ready":
        hint = " (a part is named by its own title, as the merge log lists it)" if own_name else ""
        raise ValueError(f"correction target is {status}{hint}")
    if record["action"] == "entity.type" and record["value"] not in schema.entity_types:
        raise ValueError("unknown target type")
    if record["action"] == "relation.reverse" and picked[0].get("directed") is False:
        raise ValueError("an undirected relation has no direction to reverse")
    if record["action"] == "relation.reverse" and str(picked[0].get("target_polarity") or "affirmed") != "affirmed":
        raise ValueError("the negation belongs to the target: turned, the relation would say something else")
    if record["action"] == "fact.not_conflict":
        if any(not p.get("id") for p in picked):
            raise ValueError("a fact without an id cannot be named in a conflict record")
        groups = {str(p.get("conflict_group") or "") for p in picked}
        if len(groups) != 1 or "" in groups:
            raise ValueError("the facts are not one conflict")
        whole = {fact_id(f) for f in graph.get("specs") or [] if str(f.get("conflict_group") or "") in groups}
        if whole != {fact_id(p) for p in picked}:
            raise ValueError("a conflict is checked as a whole: name all of its facts")
    if record["action"] == "document.status":
        documents = {str(row.get("rel_path") or "") for row in rows}
        replaced_by = str(record["value"].get("superseded_by") or "").strip().lstrip("/")
        if replaced_by and replaced_by not in documents:
            raise ValueError("superseded_by is not a document of this library")
        picked = [{**picked[0], "unit_ids": [u.unit_id for u in units if u.rel_path == picked[0].get("rel_path")]}]
    ctx = context(schema, units)
    ids = {uid for r in picked for uid in source_unit_ids(r)}
    if not ids or not ids <= ctx["source_units"].keys():
        raise ValueError("target source evidence is unavailable")
    if not corr.get("identity"):
        raise ValueError("correction library identity is unavailable")
    uses = schema_uses(record, picked)
    record["basis"] = {"kb_identity": corr["identity"], "graph_version": graph_version,
                       "schema_sha": ctx["schema_sha"], "schema_uses": uses, "schema_parts": schema_parts(schema, uses),
                       "source_units": {i: ctx["source_units"][i] for i in sorted(ids)}}
    record["created_at"] = int(time.time())
    record["state"] = "active"
    # what the targets named at preview: the build refuses a hit that is something else (fail closed)
    record["named"] = [identity(p, record["action"].split(".")[0]) for p in picked]
    return record


def identity(row, phase):
    """What a record's target is, as it keeps it: type and scope (and title) of an entity or a part, the ends and
    predicate of a relation, subject, property and value of a fact, the path of a document."""
    if phase == "relation":
        return {k: row.get(k) for k in ("source", "predicate", "target")}
    if phase == "fact":
        return {k: row.get(k) for k in ("subject", "property", "value")}
    if phase == "document":
        return {"path": row.get("rel_path")}
    return {"title": row.get("title"), "type": extracted_type(row), "scope": row.get("scope") or ""}


def named_by(record, graph):
    """What a record's targets name in the published graph (for the preview response)."""
    rows, own_name = preview_rows(record, graph)
    ends = end_names(rows, graph.get("entities") or []) if record["action"].startswith("relation.") else None
    picked, _ = resolve(record, rows, own_name=own_name, ends=ends)
    phase = record["action"].split(".")[0]
    if phase == "document":
        return [{"path": p.get("rel_path"), "status": p.get("status") or "current"} for p in picked]
    # a part is told by its own name, type and scope, and the entity it is now in
    return [{**{k: v for k, v in describe(p, phase).items() if k in ("title", "type", "scope")}, "part_of": p["part_of"]}
            if p.get("part_of") else describe(p, phase) for p in picked]
