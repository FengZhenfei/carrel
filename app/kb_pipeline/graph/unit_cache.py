"""Cache identity follows each unit's extraction route, not unrelated table profiles."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from .. import db


def fingerprints(base, units, deterministic_ids, tables):
    from .deterministic import VERSION
    from .tables import ROWS_VERSION, VERSION as TABLE_VERSION

    result = {}
    ambiguous = tables.ambiguous_names()
    for unit in units:
        if unit.unit_id in deterministic_ids:
            material = [base, "deterministic", VERSION]
        elif tables.wants(unit):
            profiles = {key: tables.profiles.get(key) for key, _ in tables.unit_tables.get(unit.unit_id, [])}
            names = {tables._name(profile, values)[0].casefold() for profile, values in tables._rows(unit)[0]}
            material = [base, "table-identity-v1", TABLE_VERSION, ROWS_VERSION, profiles, sorted(names & ambiguous)]
        else:
            material = [base]
        if getattr(unit, "time_contexts", None):
            from .time_context import VERSION as TIME_VERSION
            material += [TIME_VERSION, unit.time_contexts]
        elif material == [base]:
            result[unit.unit_id] = base
            continue
        result[unit.unit_id] = hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]
    return result


def load(con, kb_id, keys, *, facts=False):
    groups = defaultdict(list)
    for uid, fingerprint in keys.items():
        groups[fingerprint].append(uid)
    result = {}
    reader = db.load_graph_facts if facts else db.load_graph_extractions
    for fingerprint, uids in groups.items():
        result.update(reader(con, kb_id, fingerprint, uids))
    return result


def valid_ids(rows, *, facts=False):
    """The units whose stored row counts as done. A row known to be incomplete does not (zero tolerance,
    2026-11-26): an extraction still cut off after the doubled budget (stats truncated) or facts still cut off
    after the split into halves (stats partial). The model client never caches a cut-off reply, so the next
    attempt really asks the model again instead of reusing the incomplete result."""
    def stat(row, key):
        try:
            return int((row.get("stats") or {}).get(key) or 0)
        except (TypeError, ValueError):
            return 1                      # an unreadable mark is not proof of completeness
    if facts:
        return {uid for uid, row in rows.items() if not stat(row, "partial")}
    return {uid for uid, row in rows.items() if not stat(row, "truncated")
            and (row.get("entities") or row.get("relations") or not stat(row, "malformed"))}


def migrate_legacy(con, source, config_fingerprint, keys, *, facts=False):
    """Reuse only proven same-config LLM caches. Deterministic/table rows are cheap to regenerate.

    No arbitrary old fingerprint is accepted. The last published build's manifest identifies
    the cache and the graph configuration must still match; new routing never borrows it.
    """
    previous = db.latest_successful_graph_build(con, source.kb_id)
    if previous is None or str(previous["cache_fingerprint"] or "") != config_fingerprint:
        return 0
    try:
        manifest = json.loads(previous["manifest_json"] or "{}")
    except ValueError:
        return 0
    phase = manifest.get("facts" if facts else "extract") or {}
    old = str(phase.get("fingerprint") or "")
    if not old or phase.get("unit_fingerprints"):
        return 0
    table = "graph_facts" if facts else "graph_extractions"
    columns = [str(r["name"]) for r in con.execute(f"PRAGMA table_info({table})")]
    select = ["?" if c == "fingerprint" else c for c in columns]
    moved = 0
    for uid, new in keys.items():
        if new == old:
            continue
        moved += con.execute(
            f"INSERT OR IGNORE INTO {table} ({','.join(columns)}) SELECT {','.join(select)} FROM {table} "
            "WHERE kb_id=? AND unit_id=? AND fingerprint=? AND model NOT IN ('table','deterministic')",
            (new, source.kb_id, uid, old)).rowcount
    return moved
