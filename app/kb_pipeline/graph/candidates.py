"""Candidate graph versions (governance foundation, item 7): build a version that is not published, read it, and
publish the version people checked.

A candidate is a whole-corpus build that does not switch the live version. Its graph projection is imported without
being activated, so search can read it by version, and its comparison report against the live version is kept. A
candidate may carry correction records of its own: they apply to this build only and stay out of the library's
corrections file until the candidate is published, so a scheduled build cannot publish them first.

Publishing checks that what the candidate was built against is still what is live: the published version, the
documents, the labels and the corrections file. Then it adds the candidate's records to the corrections file, switches
both stores to the candidate (and back, should the second switch fail) and records the candidate as the published
version. Unlike a rollback it marks no other version and deletes none.

A publish keeps a small record of itself on disk while it runs (publishing_file): the candidate, the version before,
the records it added and the corrections file as it was. A process that stops in the middle (killed, a power loss)
cannot undo anything, and its corrections file held the candidate's records while the old version stayed live and the
candidate unpublished. The next graph operation on the library (publish, rollback, build, retirement, deletion, the
console starting) finds the record under the build lock and completes or undoes that publish (recover_publish).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from .. import db


def candidate_file(settings: Any, source: Any, graph_version: str) -> Path:
    from .build import graph_paths
    short = graph_paths(settings, source, graph_version).source_short
    if Path(graph_version).name != graph_version or graph_version in {".", ".."}:
        raise ValueError("invalid graph version")
    return Path(settings.graph_work_dir) / "candidates" / short / f"{graph_version}.json"


def unpublished_candidate(row: Any) -> bool:
    """Whether a build record is a candidate that was never published. Such a version goes live only through
    publish_candidate, which checks what it was built against and adds its records to the corrections file: switched
    to by a rollback or an import, its graph applied records the corrections file did not hold (2026-12-02 joint
    review, item 1). A candidate published once is an ordinary earlier version."""
    if row is None:
        return False
    try:
        intent = (json.loads(row["manifest_json"] or "{}") or {}).get("intent") or {}
    except (TypeError, ValueError):
        return False
    return bool(intent.get("candidate")) and intent.get("publish") is False


def withdraw_request(settings: Any, source: Any, graph_version: str | None) -> bool:
    """A candidate build that stopped before it wrote its build record (the build lock was taken, the corrections
    file was invalid, Neo4j was down...) leaves no candidate anyone can see or resume: its request goes, so its records
    and their evidence do not stay behind holding their ids (2026-12-02 joint review, item 6). A build that has a
    record keeps its request for a resume."""
    if not graph_version:
        return False
    path = candidate_file(settings, source, graph_version)
    if not path.exists():
        return False
    with db.connect(settings.state_db) as con:
        if db.graph_build_by_version(con, source.collection, graph_version) is not None:
            return False
    path.unlink(missing_ok=True)
    print(f"[graph] candidate request withdrawn: {source.kb_id} {graph_version} never got a build record", flush=True)
    return True


def write_request(settings: Any, source: Any, graph_version: str, records: list[dict[str, Any]]) -> Path:
    """The correction records a candidate carries, written before its build starts (the build reads them)."""
    path = candidate_file(settings, source, graph_version)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"kb_id": source.kb_id, "graph_version": graph_version, "records": records,
                                "requested_at": int(time.time())}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)
    return path


def candidate_ids(settings: Any, source: Any) -> set[str]:
    """The record ids the library's candidate requests carry (a published candidate's are in the corrections file
    too): an id is not given again while a candidate holds it."""
    from .build import graph_paths
    if not getattr(settings, "graph_work_dir", None):
        return set()
    folder = Path(settings.graph_work_dir) / "candidates" / graph_paths(settings, source).source_short
    ids: set[str] = set()
    for path in folder.glob("*.json") if folder.is_dir() else ():
        try:
            ids.update(str(r.get("id")) for r in json.loads(path.read_text(encoding="utf-8")).get("records") or [])
        except (OSError, ValueError):
            continue
    return ids


def overlay_records(settings: Any, source: Any, graph_version: str) -> list[dict[str, Any]]:
    """The candidate's own correction records (none when it was started without any)."""
    from .governance import validate_record
    path = candidate_file(settings, source, graph_version)
    if not path.is_file():
        return []
    request = json.loads(path.read_text(encoding="utf-8"))
    if request.get("kb_id") != source.kb_id:
        raise ValueError("the candidate request belongs to another library")
    records = list(request.get("records") or [])
    for record in records:
        validate_record(record)
    return records


def with_overlay(corr: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """The library's corrections with the candidate's records after them, as the file will read once they are added
    (document.status records included)."""
    from .governance import record_documents
    if not records:
        return corr
    known = {r["id"] for r in corr.get("records") or []}
    clash = [r["id"] for r in records if r["id"] in known]
    if clash:
        raise ValueError(f"the candidate's records reuse ids already in the corrections file: {clash[:5]}")
    out = dict(corr)
    out["records"] = list(corr.get("records") or []) + [dict(r) for r in records]
    file_documents = [d for d in corr.get("documents") or [] if not d.get("record")]
    out["documents"] = record_documents(out["records"], out.get("identity", "")) + file_documents
    return out


def schema_digest(schema: Any) -> str:
    from .comparison import digest
    from .governance import canonical_schema
    return digest(canonical_schema(schema))


def baseline(settings: Any, source: Any, *, source_key: str, schema: Any, schema_entry: Any,
             official_sha: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """What a candidate is built against, kept in its build record and checked again when it is published."""
    with db.connect(settings.state_db) as con:
        live = db.latest_successful_graph_build(con, source_key)
    return {"baseline": str(live["graph_version"]) if live is not None else None,
            "official_corrections_sha": official_sha, "records": [r["id"] for r in records],
            "schema_sha": schema_digest(schema),
            "schema_version_id": str(schema_entry.get("id")) if schema_entry else None}


def publishing_file(settings: Any, source: Any) -> Path:
    """Where a running publish of the library keeps its record (one at a time: publishes hold the build lock)."""
    return publishing_file_of(settings, source.collection)


def publishing_file_of(settings: Any, collection: str) -> Path:
    from ..vector.qdrant import graph_collection_short_name
    return Path(settings.graph_work_dir) / "publishing" / f"{graph_collection_short_name(collection)}.json"


def publish_pending(settings: Any, collection: str) -> bool:
    """Whether the record of an interrupted publish of the library is waiting (no graph workspace: none)."""
    if not getattr(settings, "graph_work_dir", None):
        return False
    return publishing_file_of(settings, collection).exists()


def remove_publish_record(settings: Any, collection: str) -> None:
    """The record of an interrupted publish removed without settling it: only when the library itself goes, and its
    corrections file with it (the records the undo would take out go with that file)."""
    _clear_journal(publishing_file_of(settings, collection))


def _write_journal(path: Path, journal: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as fh:
        json.dump(journal, fh, ensure_ascii=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp, path)
    _sync_dir(path.parent)


def _clear_journal(path: Path) -> None:
    path.unlink(missing_ok=True)
    _sync_dir(path.parent)


def _sync_dir(folder: Path) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _live_versions(store: Any, collection: str) -> set[str]:
    from ..vector.qdrant import parse_graph_collection_name
    out = set()
    for target in (store.graph.alias_targets(collection) or {}).values():
        parsed = parse_graph_collection_name(str(target)) if target else None
        if parsed:
            out.add(str(parsed["graph_version"]))
    return out


def _register_published(settings: Any, row: Any, manifest: dict[str, Any]) -> None:
    """The candidate's record says it is the published version (the last step of a publish)."""
    now = int(time.time())
    meta = manifest.get("candidate") or {}
    manifest["intent"] = {**(manifest.get("intent") or {}), "publish": True}
    manifest["published"] = {"at": now, "from": meta.get("baseline")}
    with db.connect(settings.state_db) as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("UPDATE graph_builds SET finished_at = ?, manifest_json = ? WHERE graph_build_id = ?",
                    (now, json.dumps(manifest, ensure_ascii=False), str(row["graph_build_id"])))
        con.commit()


def recover_publish(settings: Any, source: Any, store: Any = None, *, pointers: bool = True) -> dict[str, Any] | None:
    """A publish of this library that stopped in the middle, completed or undone; None when there is none. The caller
    holds the build lock. Its record says what it was doing; the stores and the build record say how far it got:
    - the candidate is recorded published: it finished, only the record is left to clear;
    - a first publish (no version before it) whose aliases already name the candidate, with its records in the
      corrections file: the graph is switched too and the candidate recorded published -- there is nothing to go
      back to;
    - otherwise it is undone: the aliases back where they were if they name the candidate, the graph projection, when
      the publish switched it, back on the version it named before (taken down when it named none) -- both as the
      record says, not as the setting or the state database say now -- and the candidate's records out of the
      corrections file (the file as it was if nothing else wrote it since, else only those records removed: a record
      accepted meanwhile stays). The candidate stays an unpublished candidate, marked publish_interrupted; it can be
      published again.
    pointers=False (the graph is being deleted) undoes the corrections file only, and an unreadable record is
    removed (reported) rather than blocking the deletion. A step that fails leaves the record for the next try."""
    journal_path = publishing_file(settings, source)
    try:
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        if not pointers:
            _clear_journal(journal_path)
            return {"outcome": "unreadable_record_removed", "error": repr(exc),
                    "note": "the corrections file may still hold the records of an unpublished candidate"}
        raise RuntimeError(f"the record of an interrupted candidate publish of {source.kb_id} cannot be read "
                           f"({journal_path}: {exc!r}); check the live version and the corrections file, then remove it") from exc
    try:
        return _recover(settings, source, store, journal, journal_path, pointers=pointers)
    except Exception as exc:
        raise RuntimeError(f"recovering an interrupted candidate publish of {source.kb_id} "
                           f"({journal.get('graph_version')} after {journal.get('previous')}) failed: {exc!r}; its record "
                           f"stays at {journal_path} and the next graph operation tries again") from exc


def _recover(settings: Any, source: Any, store: Any, journal: dict[str, Any], journal_path: Path, *,
             pointers: bool) -> dict[str, Any]:
    import yaml
    from .corrections import corrections_path

    version, previous = str(journal.get("graph_version") or ""), journal.get("previous")
    with db.connect(settings.state_db) as con:
        row = db.graph_build_by_version(con, source.collection, version)
    manifest = json.loads(row["manifest_json"] or "{}") if row is not None else {}
    outcome: dict[str, Any] = {"graph_version": version, "previous": previous}
    if (manifest.get("intent") or {}).get("publish") is True:
        _clear_journal(journal_path)
        return {**outcome, "outcome": "had_completed"}
    ids = [str(i) for i in journal.get("records") or []]
    path = corrections_path(settings, source.kb_id)
    # what the publish switched and what the projection named before it, as the record says: not the setting now, nor
    # the state database's baseline (the live version may have been published without a projection). A record written
    # before it said so reads as the publish then did
    projection = journal.get("projection")
    if not isinstance(projection, dict):
        projection = {"switched": bool(getattr(settings, "graph_neo4j_import_after_build", False)), "before": previous}
    if pointers:
        if store is None:
            from ..storage import get_storage
            store = get_storage(settings)
        live = _live_versions(store, source.collection)
        held = {str(r.get("id")) for r in (yaml.safe_load(path.read_bytes()) or {}).get("records") or []
                if isinstance(r, dict)} if path.exists() else set()
        if previous is None and row is not None and version in live and set(ids) <= held:
            if projection.get("switched"):
                store.graph.activate(source=source, graph_version=version)
            _register_published(settings, row, manifest)
            _clear_journal(journal_path)
            print(f"[graph] an interrupted publish of {source.kb_id} completed: {version}", flush=True)
            return {**outcome, "outcome": "completed"}
        if version in live:
            store.graph.restore_vectors(journal.get("aliases_before") or {})
            outcome["aliases_restored"] = True
        if projection.get("switched"):  # without a graph projection the aliases are all a publish switches
            before = projection.get("before")
            if before:
                store.graph.activate(source=source, graph_version=before)
                outcome["graph_restored"] = before
            else:
                store.graph.deactivate(source)         # the projection named nothing before the publish
                outcome["graph_deactivated"] = True
    if ids:
        with db.connect(settings.state_db) as con:
            con.execute("BEGIN IMMEDIATE")
            outcome["records_taken_back"] = _take_back_ids(path, ids, journal)
            con.commit()
    if row is not None:
        manifest["publish_interrupted"] = {"at": int(time.time()), **{k: v for k, v in outcome.items() if k != "graph_version"}}
        with db.connect(settings.state_db) as con:
            con.execute("BEGIN IMMEDIATE")
            con.execute("UPDATE graph_builds SET manifest_json = ? WHERE graph_build_id = ?",
                        (json.dumps(manifest, ensure_ascii=False), str(row["graph_build_id"])))
            con.commit()
    _clear_journal(journal_path)
    print(f"[graph] an interrupted publish of {source.kb_id} was undone: {version} -> {previous}; {outcome}", flush=True)
    return {**outcome, "outcome": "undone"}


def _take_back_ids(path: Path, ids: list[str], journal: dict[str, Any]) -> str:
    """The candidate's records out of the corrections file after a stop (under the writer lock)."""
    import yaml
    if not path.exists():
        return "no_file"
    data = path.read_bytes()
    held = {str(r.get("id")) for r in (yaml.safe_load(data) or {}).get("records") or [] if isinstance(r, dict)}
    if not held & set(ids):
        return "not_written"                  # stopped before the records were added
    before = journal.get("corrections_before")
    if before is not None and journal.get("corrections_written_sha") == _sha(data):
        temp = path.with_suffix(".yaml.publish")
        temp.write_bytes(before.encode("utf-8"))
        os.replace(temp, path)
        return "file_restored"
    _remove_records(path, ids)
    return "records_removed"


def recover_publishes(settings: Any) -> list[dict[str, Any]]:
    """At start-up: every library with the record of an interrupted publish, recovered when the build lock is free
    (a build holding it recovers its library when it starts). Best effort: a failure is reported, not raised."""
    from ..graph.lock import GraphBuildLock
    folder = Path(settings.graph_work_dir) / "publishing"
    if not folder.is_dir() or not any(folder.glob("*.json")):
        return []
    from .build import graph_paths
    out = []
    guard = GraphBuildLock(settings)
    try:
        guard.acquire()
    except RuntimeError:
        return []
    try:
        for source in (getattr(settings, "sources", None) or {}).values():
            if publishing_file(settings, source).exists():
                try:
                    out.append({"kb_id": source.kb_id, **(recover_publish(settings, source) or {})})
                except Exception as exc:
                    print(f"[graph] recovering an interrupted publish of {source.kb_id} failed: {exc!r}", flush=True)
                    out.append({"kb_id": source.kb_id, "error": repr(exc)})
    finally:
        guard.release()
    return out


def publish_candidate(settings: Any, *, source_key: str, source: Any, graph_version: str, q: Any = None,
                      storage: Any = None) -> dict[str, Any]:
    """Publish a candidate after checking that the live version, the documents, the labels and the corrections file
    are still those it was built against. Refused with the reason otherwise: build a new candidate then.
    The last checks, the records added to the corrections file, the switch of both stores and the record of the
    publication happen under the state database's writer lock, which the corrections API takes too: no record can be
    accepted in between and lost when a failed switch puts the file back."""
    from ..storage import get_storage
    from ..vector.qdrant import GRAPH_OPTIONAL_TYPES, GRAPH_VECTOR_TYPES, graph_collection_name
    from .build import (_rollback_target_check, active_source_chunks, extraction_schema_for, graph_paths,
                        source_snapshot_hash)
    from .corrections import corrections_path, effective_sha, load_corrections, status_fingerprint
    from .lock import GraphBuildLock
    from .schema_flow import active_schema_entry_for

    graph_version = str(graph_version or "").strip()
    guard = GraphBuildLock(settings)          # never publish under a running build
    guard.acquire()
    try:
        store = storage if storage is not None else get_storage(settings, vector_client=q)
        recovered = recover_publish(settings, source, store)       # a publish that stopped in the middle, first
        if recovered and recovered.get("graph_version") == graph_version and recovered["outcome"] in ("completed", "had_completed"):
            return {"kb_id": source.kb_id, "graph_version": graph_version, "from_graph_version": recovered.get("previous"),
                    "steps": ["recovered"], "recovered": recovered}
        with db.connect(settings.state_db) as con:
            row = db.graph_build_by_version(con, source.collection, graph_version)
            live = db.latest_successful_graph_build(con, source_key)
        if row is None or str(row["status"]) != "done":
            raise ValueError(f"{graph_version} is not a finished build of {source.kb_id}")
        manifest = json.loads(row["manifest_json"] or "{}")
        intent = manifest.get("intent") or {}
        meta = manifest.get("candidate") or {}
        if not intent.get("candidate") or intent.get("publish") is not False:
            raise ValueError(f"{graph_version} is not a candidate")
        reasons = []
        if (str(live["graph_version"]) if live is not None else None) != meta.get("baseline"):
            reasons.append("published_version_changed")
        chunks = active_source_chunks(settings, source)
        if source_snapshot_hash(chunks) != str(row["source_content_hash"] or ""):
            reasons.append("documents_changed")
        entry = active_schema_entry_for(settings, source.kb_id)
        if (schema_digest(extraction_schema_for(source)) != meta.get("schema_sha")
                or (str(entry.get("id")) if entry else None) != meta.get("schema_version_id")):
            reasons.append("labels_changed")
        path = corrections_path(settings, source.kb_id)
        official = load_corrections(path)
        if official.get("errors") or effective_sha(official) != meta.get("official_corrections_sha"):
            reasons.append("corrections_changed")
        records = overlay_records(settings, source, graph_version)
        with db.connect(settings.state_db) as con:
            build_paths = [c.get("rel_path", "") for c in db.graph_build_chunk_refs(con, str(row["graph_build_id"]))]

        def status_now(corr: dict[str, Any]) -> str:
            """What the documents' dated rules (the library's, with the candidate's records after them) say today for
            the candidate's documents. A rule that turned (valid_until passed) since the build makes its graph
            stale, as a build already checks before it publishes (2026-12-02 joint review, item 4)."""
            return status_fingerprint(with_overlay(corr, records), build_paths, today=time.strftime("%Y-%m-%d"))

        if not official.get("errors") and status_now(official) != manifest.get("document_status_sha"):
            reasons.append("document_status_changed")
        if reasons:
            raise ValueError(f"cannot publish {graph_version}: {', '.join(reasons)}; build a new candidate")
        if [r["id"] for r in records] != list(meta.get("records") or []):
            raise ValueError(f"cannot publish {graph_version}: its correction records changed after the build")
        # as for a rollback: the version is complete, its collections hold what was recorded, its workspace is there
        required = [t for t in GRAPH_VECTOR_TYPES if t not in GRAPH_OPTIONAL_TYPES]
        missing = [graph_collection_name(source.collection, t, graph_version) for t in required
                   if not store.graph.vector_exists(graph_collection_name(source.collection, t, graph_version))]
        if missing or not graph_paths(settings, source, graph_version).graph_file.exists():
            raise ValueError(f"cannot publish {graph_version}: its collections or workspace are gone ({missing})")
        target = _rollback_target_check(settings, source, store, graph_version=graph_version, force=False)
        result: dict[str, Any] = {"kb_id": source.kb_id, "graph_version": graph_version,
                                  "from_graph_version": meta.get("baseline"), "steps": [], "target": target["summary"],
                                  **({"recovered": recovered} if recovered else {})}
        use_projection = bool(getattr(settings, "graph_neo4j_import_after_build", False))
        if use_projection and not store.graph.projection_matches(source.kb_id, graph_version, target["neo4j_expected"]):
            # before the lock: a re-import can take minutes
            result["reimport"] = store.graph.import_version(source_key=source_key, source=source, graph_version=graph_version,
                                                            replace=True, activate=False, require_qdrant_aliases=False)
            result["steps"].append("reimport")
        # What this publish switches, and the version the graph projection named before it (None: none, as when the
        # live version was published without a projection): an undo puts back exactly that, whatever the setting or
        # the state database say later (2026-12-02 review of the joint-review fixes, item 2). Read before anything is
        # written: a projection that cannot be read stops the publish here
        projection = {"switched": use_projection,
                      "before": store.graph.active_version(source) if use_projection else None}
        def unchanged(con):
            """Under the writer lock: what the candidate was built against is still what is live."""
            again = db.latest_successful_graph_build(con, source_key)
            current = load_corrections(path)
            entry_now = active_schema_entry_for(settings, source.kb_id)
            return ((str(again["graph_version"]) if again is not None else None) == meta.get("baseline")
                    and not current.get("errors") and effective_sha(current) == meta.get("official_corrections_sha")
                    and status_now(current) == manifest.get("document_status_sha")
                    and source_snapshot_hash(active_source_chunks(settings, source)) == str(row["source_content_hash"] or "")
                    and schema_digest(extraction_schema_for(source)) == meta.get("schema_sha")
                    and (str(entry_now.get("id")) if entry_now else None) == meta.get("schema_version_id"))

        # The state database's writer lock, which the corrections API takes too, is held only for short steps: the
        # last checks and the records added, then (after the switch) the record of the publication. On failure only
        # the candidate's own records are taken out again: a record the API accepted meanwhile stays.
        with db.connect(settings.state_db) as con:
            con.execute("BEGIN IMMEDIATE")
            if not unchanged(con):
                raise ValueError(f"cannot publish {graph_version}: what it was built against changed meanwhile; "
                                 "build a new candidate")
            before = path.read_bytes() if records else b""
            journal_path = publishing_file(settings, source)
            journal = {"kb_id": source.kb_id, "graph_version": graph_version, "previous": meta.get("baseline"),
                       "records": [r["id"] for r in records], "started_at": int(time.time()),
                       "aliases_before": store.graph.alias_targets(source.collection), "projection": projection,
                       "corrections_before": before.decode("utf-8") if records else None}
            _write_journal(journal_path, journal)
            if records:
                _add_records(path, records)
                if effective_sha(load_corrections(path)) != manifest.get("corrections_sha"):
                    _take_back(path, records, before, path.read_bytes())
                    _clear_journal(journal_path)
                    raise ValueError(f"cannot publish {graph_version}: the corrections file would not read as the build did")
                result["steps"].append("corrections")
            written = path.read_bytes() if records else b""
            if records:
                _write_journal(journal_path, {**journal, "corrections_written_sha": _sha(written)})
            con.commit()
        alias_result, attempted = None, False
        try:
            alias_result = store.graph.activate_vectors(source_collection=source.collection, graph_version=graph_version)
            result["steps"].append("activate_vectors")
            if use_projection:
                attempted = True
                result["activation"] = store.graph.activate(source=source, graph_version=graph_version)
                result["steps"].append("activate_graph")
            _register_published(settings, row, manifest)
        except BaseException as exc:
            recorded = _publish_recorded(settings, row)
            if recorded:
                # the failure came after the publication was recorded (a signal, closing the connection): the stores
                # and the corrections file hold what was published, only the record of the publish is left. Undoing
                # here put the stores back under a build record that says published (2026-12-02 joint review, round 2)
                _clear_journal(journal_path)
                if not isinstance(exc, Exception):
                    raise
                result["steps"].append("record")
                result["error_after_record"] = repr(exc)
                print(f"[graph] candidate published kb={source.kb_id} {meta.get('baseline')} -> {graph_version} "
                      f"(an error after its record: {exc!r})", flush=True)
                return result
            if recorded is None:
                exc.add_note(f"whether the publication was recorded cannot be read, so nothing was undone here; its "
                             f"record stays at {journal_path} and the next graph operation completes or undoes it")
                raise
            _switch_back(store, source, alias_result, projection["before"], attempted, exc)
            if records:
                _take_back_locked(settings, path, records, before, written, exc)
            # what was put back is checked against the record and the real pointers, which also catches a switch that
            # took effect though its call failed, and the record cleared; when that fails, the next operation does it
            recovered_now = None
            try:
                recovered_now = recover_publish(settings, source, store)
            except Exception as undo:
                exc.add_note(f"the failed publish stays recorded; the next graph operation undoes it ({undo!r})")
            if (recovered_now or {}).get("outcome") == "completed" and isinstance(exc, Exception):
                # neither undo took and the stores and the corrections file hold the candidate: a first publish has
                # nothing to go back to, so the recovery completed it and it is published
                result["steps"].append("recovered")
                result.update(recovered_after_failure=recovered_now, error_before_recovery=repr(exc))
                return result
            raise
        _clear_journal(journal_path)
        result["steps"].append("record")
        print(f"[graph] candidate published kb={source.kb_id} {meta.get('baseline')} -> {graph_version}", flush=True)
        return result
    finally:
        guard.release()


def _publish_recorded(settings: Any, row: Any) -> bool | None:
    """Whether the build record now says the candidate is published; None when it cannot be read."""
    try:
        with db.connect(settings.state_db) as con:
            now = con.execute("SELECT manifest_json FROM graph_builds WHERE graph_build_id = ?",
                              (str(row["graph_build_id"]),)).fetchone()
        manifest = json.loads((now["manifest_json"] if now is not None else None) or "{}")
    except Exception:
        return None
    return (manifest.get("intent") or {}).get("publish") is True


def _switch_back(store: Any, source: Any, alias_result: Any, projection_before: str | None, attempted: bool,
                 exc: BaseException) -> bool:
    """After a failed publish: the aliases back to what they were, and the graph projection back on the version it
    named before whenever its activation was attempted (an activation that fails may already have moved the pointer;
    activating that version again is harmless), or named none again when it named none. A step that cannot be undone
    is named, so the disagreement is known."""
    undo_errors = {}
    if alias_result is not None:
        try:
            store.graph.restore_vectors(alias_result["previous"])
        except Exception as undo:          # the aliases point at the candidate, the graph at the old version
            undo_errors["vectors"] = repr(undo)
    if attempted:
        try:
            if projection_before:
                store.graph.activate(source=source, graph_version=projection_before)
            else:
                store.graph.deactivate(source)
        except Exception as undo:
            undo_errors["graph"] = repr(undo)
    if undo_errors:
        print(f"[graph] publish of a candidate failed ({exc!r}) and could not be fully undone: {undo_errors}; "
              "the stores may disagree about the live version", flush=True)
        exc.add_note(f"inconsistent after a failed publish: {undo_errors}")
    return not undo_errors


def _add_records(path: Path, records: list[dict[str, Any]]) -> None:
    import yaml
    doc = yaml.safe_load(path.read_bytes()) or {}
    doc.setdefault("records", [])
    if doc["records"] is None:
        doc["records"] = []
    doc["records"].extend(records)
    temp = path.with_suffix(".yaml.publish")         # not the corrections API's temporary file
    temp.write_bytes(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False).encode())
    os.replace(temp, path)


def _take_back_locked(settings: Any, path: Path, records: list[dict[str, Any]], before: bytes, written: bytes,
                      exc: BaseException) -> bool:
    """_take_back under the writer lock, tried a few times (the failure may itself have been a busy database). If it
    cannot be done, the records left in the corrections file are named: the next build would apply them."""
    last = None
    for attempt in range(3):
        try:
            with db.connect(settings.state_db) as con:
                con.execute("BEGIN IMMEDIATE")
                _take_back(path, records, before, written)
                con.commit()
            return True
        except Exception as undo:
            last = undo
            time.sleep(1 + attempt)
    ids = [r["id"] for r in records]
    print(f"[graph] a failed publish could not take its records out of the corrections file: {ids} ({last!r}); "
          "revoke them or remove them before the next build", flush=True)
    exc.add_note(f"candidate records left in the corrections file: {ids} ({last!r})")
    return False


def _take_back(path: Path, records: list[dict[str, Any]], before: bytes, written: bytes) -> None:
    """The candidate's records out of the corrections file again (under the writer lock): the file as it was when
    nothing else changed it meanwhile, else only those records removed, so a record the API accepted stays."""
    if path.read_bytes() == written:
        temp = path.with_suffix(".yaml.publish")
        temp.write_bytes(before)
        os.replace(temp, path)
    else:
        _remove_records(path, [r["id"] for r in records])


def _remove_records(path: Path, ids: list[str]) -> None:
    """Take the candidate's own records out of the corrections file again; whatever else the file holds stays."""
    import yaml
    doc = yaml.safe_load(path.read_bytes()) or {}
    doc["records"] = [r for r in doc.get("records") or [] if not (isinstance(r, dict) and r.get("id") in set(ids))]
    temp = path.with_suffix(".yaml.publish")
    temp.write_bytes(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False).encode())
    os.replace(temp, path)
