"""Versioned schema lifecycle: retain endpoint observations, induce labels for blank
graphs and refresh labels before threshold rebuilds. Usage is diagnostic input,
not automatic permission to widen predicate endpoints.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

from .. import db, discovery
from ..config import bool_value
from ..limits import apply_schema_version, normalize_examples, push_schema_version
from ..models import KBSource
from ..ontology import SchemaError, entry_model, from_linkml, linkml_name, load_linkml, to_linkml

ORIGIN_MANUAL = "manual"
ORIGIN_BLANK = "auto_blank"
ORIGIN_REBUILD = "auto_rebuild"
ORIGIN_UPLOAD = "upload"
SUGGEST_TIMEOUT_SECONDS = 600
# The "label extraction in progress" mark (state database app_config, key schema_suggest:<kb_id>): both the
# console's manual extraction and the automatic one before a build set it, and whichever side sees it waits for
# the other to finish / refuses to extract again, so the two sides do not each produce a version (2026-09-09
# 02:09 kb_001: the timer and the user's click were 20 seconds apart and yielded two identical versions).
# A killed process leaves the mark in the database: older than SUGGEST_MARK_FRESH_SECONDS counts as expired.
SUGGEST_MARK_PREFIX = "schema_suggest:"
SUGGEST_TASK_PREFIX = "schema_task:"  # Latest console task only; no queue/history service.
SUGGEST_MARK_FRESH_SECONDS = SUGGEST_TIMEOUT_SECONDS + 120
SUGGEST_WAIT_POLL_SECONDS = 3.0
SUGGEST_RENEW_SECONDS = 60.0          # renew this often while extracting; slow models / retries can outlast the claim window (Codex re-review N08)
SUGGEST_BUSY_MESSAGE = "A label extraction is already running (the automatic one before the build, or another window); wait for it to finish, then check the label versions"
SUGGEST_SUPERSEDED_MESSAGE = "This label extraction ran past its claim window and another extraction took over; its result was not published. Check the latest label version"


class SuggestBusy(ValueError):
    """Claiming the mark failed: another place is extracting."""


class LabelsIncomplete(ValueError):
    """A full build needs a complete label version. Keep serving the published graph until labels are re-extracted."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("The label version in effect is incomplete (" + "; ".join(self.problems) + "): extract the "
                         "labels again in the console; the graph in use stays as it is")


class RegistryUnreadable(RuntimeError):
    """The registry (kb_sources in the state database) could not be read: a lock timeout, a missing table, an
    unreadable file. Such a read proves nothing about the knowledge base's switches or its active schema, so what
    depended on it does not go ahead -- a build holds its version back instead of publishing it (C6). Only a registry
    that answers "no such KB" (discovery.get_config raises KeyError(kb_id): extra sources, test stubs) still counts as
    not registered. Deliberately not a GraphBuildCalledOff: nobody turned anything off or paused anything."""

    def __init__(self, kb_id: str, cause: BaseException, *, outcome: str = "") -> None:
        self.kb_id = kb_id
        self.cause = cause
        text = f"Could not read the registry entry of knowledge base {kb_id} ({cause!r})"
        super().__init__(f"{text}; {outcome}" if outcome else text)


def load_config(settings: Any, kb_id: str, *, strict: bool = False) -> dict[str, Any]:
    with db.connect(settings.state_db) as con:
        return discovery.get_config(con, kb_id, strict=strict)


def registered_config(settings: Any, kb_id: str) -> dict[str, Any] | None:
    """The KB's configuration from the registry; None only when the registry has no row for it. Any other failure
    raises RegistryUnreadable, a row whose configuration cannot be decoded included (read leniently it passed for an
    empty configuration, and the build reported the graph as turned off)."""
    try:
        return load_config(settings, kb_id, strict=True)
    except KeyError as exc:
        if exc.args == (kb_id,):
            return None
        raise RegistryUnreadable(kb_id, exc) from exc
    except Exception as exc:
        raise RegistryUnreadable(kb_id, exc) from exc


def active_schema_entry(config: dict[str, Any]) -> dict[str, Any] | None:
    """The entry of the active schema version (the one graph_schema_active in config points to); None if there is
    none."""
    active = str(config.get("graph_schema_active") or "")
    if not active:
        return None
    for v in config.get("graph_schema_versions") or []:
        if str(v.get("id")) == active:
            return dict(v)
    return None


def active_schema_entry_for(settings: Any, kb_id: str) -> dict[str, Any] | None:
    """Same as above but read from the state database; unregistered KBs (extra sources, test stubs) count as having
    no version. A registry that cannot be read raises RegistryUnreadable instead of passing for "no version": the
    build record would carry no schema version and the endpoint ledger would be skipped without a word (C6)."""
    config = registered_config(settings, kb_id)
    return active_schema_entry(config) if config is not None else None


def schema_missing(config: dict[str, Any]) -> bool:
    """没有生效的模式版本:建图会退到兜底类型表 —— 这就是「空白图」。"""
    return not config.get("graph_schema_active")


def model_problems(model: dict[str, Any] | None) -> list[str]:
    """What keeps an induced label model from being complete; empty = complete (B1). Every type that is published
    has a definition, and the scenario profile has a valid axis. Optional parts may be empty: corpus examples,
    profile heading lists, type words."""
    from .schema import PROFILE_AXES

    if not model or not model.get("types"):
        return ["no entity types"]
    types = [t for t in model.get("types") or [] if not t.get("abstract")]
    problems = []
    undefined = [t["name"] for t in types if not str(t.get("description") or "").strip()]
    if undefined:
        problems.append(f"{len(undefined)}/{len(types)} entity types have no definition")
    if str((model.get("profile") or {}).get("axis") or "") not in PROFILE_AXES:
        problems.append("the scenario profile has no valid axis")
    return problems


def version_problems(entry: dict[str, Any] | None) -> list[str]:
    """model_problems of a stored label version. An uploaded LinkML is checked by its own rules when it is uploaded
    (from_linkml) and is never held to the induced versions' completeness (definitions and profile are its
    author's choice): it has none here. A version that cannot be read is not complete."""
    if not entry:
        return ["no label version"]
    if entry.get("origin") == ORIGIN_UPLOAD:
        return []
    model = entry_model(entry)
    if model is None:
        return ["the version cannot be read"]
    return model_problems(model)


def adoptable_version(config: dict[str, Any]) -> dict[str, Any] | None:
    """The version a build without an active version adopts instead of extracting a new one: the newest in the
    ring (extracted in the console and never saved), and only when it is complete (B1, user decision 2026-11-26:
    only a complete version is reused). None when there is none: the build extracts a new one."""
    versions = [dict(v) for v in (config.get("graph_schema_versions") or [])]
    if versions and not version_problems(versions[0]):
        return versions[0]
    return None


def active_version_problems(config: dict[str, Any]) -> list[str]:
    """Problems of the version in effect that a build would reuse; empty when it is complete, uploaded, or when
    there is none (the build then extracts or adopts one first)."""
    entry = active_schema_entry(config)
    if entry is None:
        return []
    problems = version_problems(entry)
    return [f"label version {entry.get('id')}: {p}" for p in problems]


def needs_label_extraction(config: dict[str, Any]) -> bool:
    """A full build of this knowledge base extracts labels first (ensure_schema_before_build), so it needs the
    label model: no active version and none in the ring to adopt."""
    return schema_missing(config) and adoptable_version(config) is None


def suggest_in_progress(settings: Any, kb_id: str) -> dict[str, Any] | None:
    """Return the mark when another place is extracting labels for this KB (the console, or the automatic extraction
    before a build); None when there is none or it has expired."""
    with db.connect(settings.state_db) as con:
        mark = db.get_app_config(con, SUGGEST_MARK_PREFIX + kb_id)
    if not isinstance(mark, dict):
        return None
    started = float(mark.get("started_at") or 0)
    if time.time() - started > SUGGEST_MARK_FRESH_SECONDS:
        return None
    return mark


def claim_suggest(settings: Any, kb_id: str, origin: str) -> str | None:
    """Claim the "extracting" mark: one conditional upsert that only succeeds when there is no mark or the mark has
    expired (a single SQLite statement, atomic), so of two simultaneous claimants only one wins. Returns the owner
    token; None when the claim fails. (Codex review F06: read-then-write is not a claim, and whichever side
    finished first would also clear the later claimant's mark.)"""
    token = uuid.uuid4().hex
    now = int(time.time())
    mark = json.dumps({"origin": origin, "started_at": now, "created_at": now, "token": token,
                       "phase": "sampling"}, ensure_ascii=False)
    with db.connect(settings.state_db) as con:
        cur = con.execute(
            "INSERT INTO app_config(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at "
            "WHERE app_config.updated_at < ?",
            (SUGGEST_MARK_PREFIX + kb_id, mark, now, now - SUGGEST_MARK_FRESH_SECONDS),
        )
        claimed = cur.rowcount == 1
        con.commit()
    return token if claimed else None


def release_suggest(settings: Any, kb_id: str, token: str | None) -> bool:
    """Release only the mark we claimed ourselves (deleted only when the token matches); anyone else's mark is left
    alone."""
    if not token:
        return False
    with db.connect(settings.state_db) as con:
        try:
            cur = con.execute("DELETE FROM app_config WHERE key = ? AND json_extract(value, '$.token') = ?",
                              (SUGGEST_MARK_PREFIX + kb_id, token))
            removed = cur.rowcount == 1
        except Exception:
            mark = db.get_app_config(con, SUGGEST_MARK_PREFIX + kb_id)
            removed = isinstance(mark, dict) and mark.get("token") == token
            if removed:
                con.execute("DELETE FROM app_config WHERE key = ?", (SUGGEST_MARK_PREFIX + kb_id,))
        con.commit()
    return removed


def renew_suggest(settings: Any, kb_id: str, token: str | None) -> bool:
    """Renew the mark we claimed (refreshes started_at together with updated_at); does nothing when the token does
    not match."""
    if not token:
        return False
    now = int(time.time())
    key = SUGGEST_MARK_PREFIX + kb_id
    with db.connect(settings.state_db) as con:
        try:
            cur = con.execute("UPDATE app_config SET value = json_set(value, '$.started_at', ?), updated_at = ? "
                              "WHERE key = ? AND json_extract(value, '$.token') = ?", (now, now, key, token))
            renewed = cur.rowcount == 1
        except Exception:
            mark = db.get_app_config(con, key)
            renewed = isinstance(mark, dict) and mark.get("token") == token
            if renewed:
                mark["started_at"] = now
                con.execute("UPDATE app_config SET value = ?, updated_at = ? WHERE key = ?",
                            (json.dumps(mark, ensure_ascii=False), now, key))
        con.commit()
    return renewed


def suggest_owner(settings: Any, kb_id: str) -> str | None:
    """Who owns the current (unexpired) mark: its token; None when there is no mark."""
    mark = suggest_in_progress(settings, kb_id)
    return str(mark.get("token")) if isinstance(mark, dict) and mark.get("token") else None


def wait_for_suggest(settings: Any, kb_id: str, *, timeout: float | None = None,
                     stop: threading.Event | None = None) -> float:
    """If another place is extracting, wait until it finishes (the mark disappears or expires); returns the seconds
    waited."""
    started = time.time()
    # A renewed lease is live work, not a reason to time out after 12 minutes.
    while suggest_in_progress(settings, kb_id) is not None:
        if timeout is not None and time.time() - started >= timeout:
            break
        if stop is not None and stop.wait(SUGGEST_WAIT_POLL_SECONDS):
            from .llm import LLMInterrupted
            raise LLMInterrupted("stop requested")
        if stop is None:
            time.sleep(SUGGEST_WAIT_POLL_SECONDS)
    return round(time.time() - started, 1)


def update_suggest_progress(settings: Any, kb_id: str, token: str, *, phase: str,
                            sampled: int | None = None, model_id: str | None = None) -> bool:
    now = int(time.time())
    with db.connect(settings.state_db) as con:
        cur = con.execute("UPDATE app_config SET value=json_set(value,'$.phase',?,'$.sampled',"
                          "coalesce(?,json_extract(value,'$.sampled')),'$.started_at',?,'$.progress_at',?,"
                          "'$.model_id',coalesce(?,json_extract(value,'$.model_id'))),updated_at=? "
                          "WHERE key=? AND json_extract(value,'$.token')=?",
                          (phase, sampled, now, now, model_id, now, SUGGEST_MARK_PREFIX + kb_id, token))
        return cur.rowcount == 1


def discard_suggest(con: Any, kb_id: str) -> None:
    """Invalidate publication before graph deletion; late workers cannot recreate the task."""
    con.execute("DELETE FROM app_config WHERE key IN (?,?)",
                (SUGGEST_MARK_PREFIX + kb_id, SUGGEST_TASK_PREFIX + kb_id))


def adopt_latest_schema_version(settings: Any, source: KBSource) -> dict[str, Any] | None:
    """If the ring holds an extracted but never adopted version (extracted in the console, never saved), adopt the
    latest one instead of extracting another; returns None when there is none."""
    with db.connect(settings.state_db) as con:
        stored = discovery.get_config(con, source.kb_id)
        versions = [dict(v) for v in (stored.get("graph_schema_versions") or [])]
        entry = adoptable_version(stored)        # newest first in the ring
        if entry is None or stored.get("graph_schema_active"):
            return None
        updates: dict[str, Any] = {"graph_schema_versions": versions, "graph_schema_active": str(entry["id"])}
        apply_schema_version({"graph_schema_versions": versions}, updates)
        discovery.set_config(con, source.kb_id, updates)
        con.commit()
    counts = entry_counts(entry)
    print(f"[schema] {source.kb_id}({source.source_root}) adopt existing: version {entry['id']} ({entry.get('origin')})"
          f" types={counts['types']} predicates={counts['predicates']}", flush=True)
    return {"version_id": str(entry["id"]), "origin": entry.get("origin"), "adopted": True, "adopted_existing": True,
            "entity_types": counts["type_names"], "predicates": counts["predicate_names"]}


def entry_counts(entry: dict[str, Any] | None) -> dict[str, Any]:
    """版本条目里模式的规模(日志、控制台提示用)。"""
    model = entry_model(entry) or {}
    types = [t["name"] for t in model.get("types") or [] if not t.get("abstract")]
    preds = [p["name"] for p in model.get("predicates") or []]
    return {"types": len(types), "predicates": len(preds), "type_names": types, "predicate_names": preds}


def prior_from_entry(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    """现行版本 → 归纳提示词用的 prior(类型表、父类、谓词、定义、画像、端点账)。"""
    model = entry_model(entry)
    if not entry or model is None:
        return None
    types = [t for t in model.get("types") or [] if not t.get("abstract")]
    return {
        "id": entry.get("id"), "domain": entry.get("domain"), "language": model.get("language"),
        "entity_types": [t["name"] for t in types],
        "parent_types": {t["name"]: t["is_a"] for t in types},
        "predicates": [dict(p) for p in model.get("predicates") or [] if not p.get("core")],
        "type_definitions": {t["name"]: t["description"] for t in types if t.get("description")},
        "profile": dict(model.get("profile") or {}),
        "observed": entry.get("observed"),
        "schema_model": model,
    }


def attach_source_support(settings: Any, source: KBSource, prior: dict[str, Any] | None) -> None:
    """Read the last source-backed graph; removed/reparsed chunks cannot pin a schema."""
    if not prior or not getattr(settings, "graph_work_dir", None):
        return
    from .build import graph_paths
    from .schema_reuse import supported_definitions

    version = str((prior.get("observed") or {}).get("graph_version") or "")
    if not version:
        return
    paths = graph_paths(settings, source, version)
    if not paths.graph_file.exists() or not paths.units_file.exists():
        return
    with db.connect(settings.state_db) as con:
        build = db.graph_build_by_version(con, source.collection, version)
        if not build or build["status"] != "done" or build["kb_id"] != source.kb_id:
            return
        active = {str(r["point_id"]) for r in db.active_chunk_refs(con, source.collection)}
    units = [json.loads(line) for line in paths.units_file.read_text().splitlines() if line.strip()]
    live = {str(u["unit_id"]) for u in units if u.get("point_ids") and set(map(str, u["point_ids"])) <= active}
    graph = json.loads(paths.graph_file.read_text())
    if graph.get("kb_id") != source.kb_id:
        return
    prior["source_support"] = supported_definitions(graph, prior["schema_model"], live)


def reload_source(settings: Any, source: KBSource, config: dict[str, Any] | None = None) -> KBSource:
    """Reassemble the KBSource from the configuration now in the state database (after a new version was adopted
    automatically, the build must see the new labels / predicates); config: one the caller has already read."""
    config = load_config(settings, source.kb_id) if config is None else config
    return discovery.build_source(settings.mirror_root, source.source_root, config,
                                  kb_id=source.kb_id, collection=source.collection)


def protected_schema_ids(con, kb_id):
    protected = set()
    for row in con.execute("SELECT manifest_json FROM graph_builds WHERE kb_id=? AND status IN ('done','running','failed','cancelled')", (kb_id,)):
        try:
            manifest = json.loads(row[0] or "{}")
        except ValueError:
            continue
        schema_id = manifest.get("schema_version_id") or (manifest.get("schema") or {}).get("version_id")
        if schema_id:
            protected.add(str(schema_id))
    return protected


def record_schema_observation(con, kb_id: str, *, version_id: str, observed: dict[str, Any],
                              graph_version: str) -> bool:
    """At the end of a build: write the endpoint ledger into the entry of version version_id (observed). Nothing is
    written when the version is no longer in the ring (evicted, legacy labels)."""
    config = discovery.get_config(con, kb_id)
    versions = [dict(v) for v in (config.get("graph_schema_versions") or [])]
    for v in versions:
        if str(v.get("id")) == str(version_id):
            v["observed"] = {**dict(observed or {}), "graph_version": graph_version, "at": int(time.time())}
            discovery.set_config(con, kb_id, {"graph_schema_versions": versions})
            con.commit()
            return True
    return False


def sample_docs(settings: Any, source: KBSource, *, q: Any = None, spec: Any = None) -> dict[str, Any]:
    """The sample for label extraction: active chunk ledger -> payloads -> stratified + farthest-point sampling
    (schema.sample_chunks). Returns the sample and how it was drawn."""
    from ..storage import get_storage
    from . import schema as graph_schema
    from .build import tune_llm_spec
    from .sampling_budget import sampling_budget

    budget = sampling_budget(spec or tune_llm_spec(settings, source))

    with db.connect(settings.state_db) as con:
        ledger = db.active_chunk_refs(con, source.collection)
    if not ledger:
        raise ValueError("This knowledge base has no active chunks yet; finish parsing before extracting labels")
    store = get_storage(settings, vector_client=q)
    payloads = store.graph.corpus_payloads(source.collection, ledger)
    chunks = [{"doc_id": c.doc_id, "chunk_index": c.chunk_index, "chunk_uid": c.chunk_uid, "point_id": c.point_id,
               "text": c.text, "section": " > ".join(c.section_path)} for c in payloads]

    def fetch_vectors(pool: list[dict[str, Any]]) -> dict[str, list[float]]:
        ids = [str(c["point_id"]) for c in pool if c.get("point_id")]
        return store.chunks.vectors(source.collection, ids)

    sample = graph_schema.sample_chunks(chunks, 0, budget=budget["sample_token_budget"], fetch_vectors=fetch_vectors)
    return {
        "texts": sample["texts"], "truncated": sample["truncated"],
        "chunks_total": len(chunks), "documents": len({c.doc_id for c in payloads}),
        "sample": {**budget, **{k: sample.get(k) for k in ("pool", "documents_covered", "documents_total",
                   "excluded_boilerplate", "method", "algorithm", "estimated_tokens", "stop_reason")},
                   "sampled": len(sample["texts"]),
                   "chunk_ids": [c.get("chunk_uid") for c in sample["picked"]]},
    }


def suggest_schema_version(settings: Any, source: KBSource, *, origin: str, adopt: bool, use_prior: bool = True,
                           client: Any = None, docs: list[str] | None = None, sample: dict[str, Any] | None = None,
                           spec: Any = None, stop: threading.Event | None = None,
                           claimed_token: str | None = None) -> dict[str, Any]:
    """抽一版标签入环;adopt=True 时直接生效(标签 / 语言 / 谓词 / 父类 / 定义 / 示例 / 画像一起展开成生效值)。
    use_prior=True 且有现行版本时,模型在现行版本 + 端点账的基础上修订。
    client / docs 是给测试和调用方注入用的;不给就按本库配置取 tune 模型、采样。
    stop:建图的停止事件,置位后模型调用不再重试、不再发起。"""
    from . import schema as graph_schema

    config = load_config(settings, source.kb_id)
    entry_prior = active_schema_entry(config) if use_prior else None
    prior = prior_from_entry(entry_prior)
    token = claimed_token or claim_suggest(settings, source.kb_id, origin)
    if token is None:
        raise SuggestBusy(SUGGEST_BUSY_MESSAGE)
    from .llm import LLMInterrupted
    stop = stop or threading.Event()
    close = None
    label_cache = None
    started = time.time()
    stop_renewing = threading.Event()

    def keep_claim() -> None:
        while not stop_renewing.wait(SUGGEST_RENEW_SECONDS):
            try:
                if not renew_suggest(settings, source.kb_id, token):
                    stop.set()
                    return
            except Exception:
                pass  # Publication still checks ownership under the SQLite write lock.

    def progress(phase: str, sampled: int | None = None) -> None:
        if stop.is_set():
            raise LLMInterrupted("stop requested")
        if not update_suggest_progress(settings, source.kb_id, token, phase=phase, sampled=sampled,
                                       model_id=getattr(spec, "model_id", None)):
            raise LLMInterrupted("label extraction was cancelled or superseded")
        print(f"[progress] schema={token} kb={source.kb_id} phase={phase}", flush=True)

    renewer = threading.Thread(target=keep_claim, name=f"schema-claim-{source.kb_id}", daemon=True)
    renewer.start()  # Covers payload loading and sample selection too.
    try:
        progress("sampling")
        attach_source_support(settings, source, prior)
        if client is None:
            from .build import tune_llm_spec
            spec = spec or tune_llm_spec(settings, source)
        if docs is None:
            sample = sample_docs(settings, source, spec=spec)
            docs = list(sample["texts"])
            if not docs:
                raise ValueError("The active chunks have no text to sample from")
        sample = dict(sample or {})
        progress("domain", len(docs))
        if client is None:
            from .build import tune_llm_spec
            from .label_cache import LabelCache, label_cache_path
            from .llm import ChatClient, env_int
            from .sampling_budget import sampling_budget

            spec = spec or tune_llm_spec(settings, source)
            # B2: label replies have their own cache, owned by the version they make; the build's clean-up never
            # opens it (it used to delete them all, see label_cache)
            cache = label_cache = LabelCache(label_cache_path(settings, source.collection))
            close = cache.close
            client = ChatClient(spec, cache=cache, timeout=max(1, env_int("KB_SCHEMA_LLM_TIMEOUT", 900)),
                                connect_timeout=10, attempts=3,
                                workers=1, circuit_fails=0, stop=stop,
                                input_token_limit=sampling_budget(spec)["input_token_limit"])
        result = graph_schema.suggest(client, docs, prior=prior, progress=progress)
        progress("saving")
        model = result.get("model") or {}
        if not model.get("types"):
            raise ValueError("The model induced no entity types; this version was not added")
        problems = model_problems(model)
        if problems:
            # the steps check their own answers; this is the last word on what is published (B1)
            raise graph_schema.LabelInductionIncomplete(step="check", detail="; ".join(problems))
        persona = str(result.pop("persona", "") or "").strip()
        model_name = getattr(spec, "name", None) or str((config.get("graph_llm") or {}).get("tune") or "") or None
        version_id = new_version_id(config)
        domain = str(result.get("domain") or "").strip() or None
        entry = {
            "id": version_id,
            "created_at": int(time.time()),
            "model": model_name,
            "sample_size": len(docs),
            "sampling": sample.get("sample") or {},
            "sampled": len(docs),
            "chunks_total": sample.get("chunks_total"),
            "documents": sample.get("documents"),
            "domain": domain,
            "persona": persona or None,
            "linkml": to_linkml(model, name=source.kb_id, version=version_id, description=domain or ""),
            "examples": normalize_examples(result.get("examples")),
            "example_stats": result.get("example_stats") or {},
            "origin": origin,
            "prior_id": str(entry_prior.get("id")) if entry_prior else None,
            "guard": result.get("guard") or {},
            # whether the parent mapping was answered, how many types got a recognised parent or fell back to the
            # entity default, and how many end under entity through the type tree
            "parent_mapping": result.get("parent_mapping") or {},
        }
        if entry_prior and entry_prior.get("observed"):
            # Keep the prior observations for comparison; the next build replaces this ledger.
            entry["observed"] = {**dict(entry_prior["observed"]), "inherited_from": str(entry_prior.get("id"))}
        if suggest_owner(settings, source.kb_id) != token:
            # the mark was not renewed (hung process, clock jump) and someone else has claimed it: the result is only
            # logged, not published -- the token protects publishing, not just the release (Codex re-review N08)
            print(f"[schema] {source.kb_id}({source.source_root}) {origin}: claim lost before publishing, result discarded "
                  f"types={len(model['types'])} predicates={len(model['predicates'])}", flush=True)
            raise SuggestBusy(SUGGEST_SUPERSEDED_MESSAGE)
        counts = entry_counts(entry)
        result.update({"kb_id": source.kb_id, "sampled": len(docs), "documents": sample.get("documents"),
                       "chunks_total": sample.get("chunks_total"), "truncated": bool(sample.get("truncated")),
                       "sample": sample.get("sample") or {}, "version_id": entry["id"], "adopted": bool(adopt),
                       "origin": origin, "prior_id": entry["prior_id"], "seconds": round(time.time() - started, 1),
                       "entity_types": counts["type_names"], "predicates": counts["predicate_names"],
                       "llm_stats": dict(getattr(client, "stats", {}) or {})})
        result.pop("model", None)
        with db.connect(settings.state_db) as con:
            con.execute("BEGIN IMMEDIATE")
            mark = db.get_app_config(con, SUGGEST_MARK_PREFIX + source.kb_id)
            if not isinstance(mark, dict) or mark.get("token") != token:
                raise SuggestBusy(SUGGEST_SUPERSEDED_MESSAGE)
            stored = discovery.get_config(con, source.kb_id)
            versions = push_schema_version(stored.get("graph_schema_versions") or [], entry,
                                           active_id=stored.get("graph_schema_active"), protected_ids=protected_schema_ids(con, source.kb_id))
            updates: dict[str, Any] = {"graph_schema_versions": versions}
            if adopt:
                updates["graph_schema_active"] = entry["id"]
                apply_schema_version({"graph_schema_versions": versions}, updates)
            discovery.set_config(con, source.kb_id, updates)
            task = db.get_app_config(con, SUGGEST_TASK_PREFIX + source.kb_id)
            if isinstance(task, dict) and task.get("task_id") == token and task.get("status") == "running":
                task.update(status="completed", finished_at=int(time.time()), result={**result,
                            "sample": {k: v for k, v in result["sample"].items() if k != "chunk_ids"}})
                db.set_app_config(con, SUGGEST_TASK_PREFIX + source.kb_id, task)
            con.commit()
        if label_cache is not None:
            # the new version owns the replies it was made from; what no version in the ring owns goes (B2)
            try:
                result["label_replies"] = {"owned": label_cache.own(entry["id"]),
                                           "reclaimed": label_cache.reclaim(str(v.get("id")) for v in versions)}
            except Exception as exc:          # bookkeeping only: the version is published either way
                print(f"[schema] could not record the label replies of {entry['id']}: {exc!r}", flush=True)
        print(f"[schema] {source.kb_id}({source.source_root}) {origin}: version {entry['id']}"
              f"{' adopted' if adopt else ''} types={counts['types']} predicates={counts['predicates']}"
              f" prior={entry['prior_id']} guard={entry['guard']} seconds={result['seconds']}", flush=True)
        return result

    finally:
        stop_renewing.set()
        renewer.join(timeout=5)
        if close is not None:
            close()
        release_suggest(settings, source.kb_id, token)      # 版本已落库(或失败)才释放,不留「看着空闲其实还没发表」的窗口

def new_version_id(config: dict[str, Any]) -> str:
    taken = {str(v.get("id")) for v in (config.get("graph_schema_versions") or [])}
    version_id = f"v{int(time.time())}"
    while version_id in taken:          # 同一秒内入环两版(测试、脚本)不能撞 id:撞了会把上一条顶掉
        version_id += "x"
    return version_id


_EXAMPLE_SPLIT = "\n\n######################\n"


def _example_blocks(examples: str | None) -> list[str]:
    """The examples one by one, split where the next one begins (a sample text may end in a blank line)."""
    from ..limits import _EXAMPLE_BOUNDARY_RE
    return [b for b in _EXAMPLE_BOUNDARY_RE.split(str(examples or "")) if b.strip()]


def _example_problems(block: str, schema: Any) -> list[str]:
    """What in one corpus example the labels of `schema` do not have: an entity type, a predicate, or a relation whose
    endpoint types the predicate no longer allows."""
    from . import prompts
    from .extract import normalize_predicate

    types = {t.casefold() for t in schema.entity_types}
    allowed = schema.allowed_ends()
    output = block.rsplit("\nOutput:\n", 1)[1] if "\nOutput:\n" in block else ""
    typed: dict[str, str] = {}
    problems: list[str] = []
    for record in output.replace(prompts.COMPLETION_DELIMITER, "").split("\n##\n"):
        fields = [f.strip() for f in record.strip().strip("()").split("<|>")]
        kind = fields[0].strip('"“”').casefold()
        if kind == "entity" and len(fields) >= 3:
            typed[fields[1].casefold()] = fields[2]
            if fields[2].casefold() not in types:
                problems.append(f"entity type {fields[2]!r}")
        elif kind == "relationship" and len(fields) >= 4:
            name = normalize_predicate(fields[3])
            if name != prompts.DEFAULT_PREDICATE and name not in allowed:
                problems.append(f"predicate {fields[3]!r}")
            elif name in allowed:
                src, tgt = allowed[name]
                ends = (typed.get(fields[1].casefold(), ""), typed.get(fields[2].casefold(), ""))
                # an end the example lists no entity for has no type to check (examples list at most 12 entities
                # but may list relations between others)
                if not all(not end or schema.endpoint_ok(end, allow) for end, allow in zip(ends, (src, tgt))):
                    problems.append(f"relation {fields[3]!r} between {ends[0] or '?'} and {ends[1] or '?'}")
    return problems


def fit_examples(examples: str, model: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Corpus examples kept where they fit a revised label model (governance foundation, item 3): an example whose
    entity types and predicates the model still has, and whose relations its endpoint constraints still allow,
    teaches the same labelling and is kept, with the menus written into it listing the model's names; one that uses a
    removed or renamed label teaches what is gone and is dropped. Returns (examples, {"kept", "dropped", "problems"})."""
    from . import prompts
    from .extract import ExtractionSchema

    schema = ExtractionSchema.from_model(model)
    type_names = ", ".join(str(t) for t in schema.entity_types)
    predicate_names = ", ".join(str(p.get("name")) for p in schema.predicates) or prompts.DEFAULT_PREDICATE
    kept: list[str] = []
    report: dict[str, Any] = {"kept": 0, "dropped": 0, "problems": []}
    for block in _example_blocks(examples):
        problems = _example_problems(block, schema)
        if problems:
            report["dropped"] += 1
            report["problems"].extend(problems[:5])
            continue
        lines = block.split("\n")

        def names(line):
            return {n.strip().casefold() for n in line.split(": ", 1)[1].split(",") if n.strip()}

        # an example the labels leave as it was stays byte for byte (its text is part of the extraction cache's
        # fingerprint); a menu line changes only when the names in it do
        for i, line in enumerate(lines[:4]):
            if line.startswith("Example ") and line != f"Example {len(kept) + 1}:":
                lines[i] = f"Example {len(kept) + 1}:"
            elif line.startswith("Entity_types: ") and names(line) != {t.casefold() for t in schema.entity_types}:
                lines[i] = "Entity_types: " + type_names
            elif line.startswith("Predicates: ") and names(line) != names("x: " + predicate_names):
                lines[i] = "Predicates: " + predicate_names
        kept.append("\n".join(lines))
        report["kept"] += 1
    return _EXAMPLE_SPLIT.join(kept), report


def register_uploaded_schema(settings: Any, source: KBSource, text: str | bytes, *, adopt: bool = False,
                             examples: str | None = None) -> dict[str, Any]:
    """人工上传的 LinkML(插件审定的本体、手写的模式)入环。校验不过抛 SchemaError(带全部错误);
    读取时丢掉的部分(属性型 slot、enums 之类)作为警告返回。端点账沿用现行版本的:同名谓词上一版确认过的端点组合照样放行。
    语料示例不在 LinkML 里(治理底座第 3 项):examples 不给,就沿用它修订的那一版(文件里写的 version,是本库环里的
    一版;否则现行版本)里与新标签相容的示例;给了就用给的(用到新标签里没有的类型、谓词就拒收),给空串就不要示例,
    抽取用通用示例。"""
    doc = load_linkml(text)
    model, warnings = from_linkml(doc)
    if not model.get("types"):
        raise SchemaError(["模式里没有可抽取的类型"])
    with db.connect(settings.state_db) as con:
        stored = discovery.get_config(con, source.kb_id)
        prior = active_schema_entry(stored)
        version_id = new_version_id(stored)
        if examples is None:
            # a file exported from this library names its version; one that does not revises the version in effect
            named = str(doc.get("version") or "") if doc.get("name") == linkml_name(source.kb_id) else ""
            base = next((v for v in stored.get("graph_schema_versions") or [] if named and str(v.get("id")) == named), prior)
            carried, report = fit_examples(normalize_examples((base or {}).get("examples")), model)
            report["from"] = str(base.get("id")) if base else None
        else:
            from .extract import ExtractionSchema

            carried = normalize_examples(examples)
            schema = ExtractionSchema.from_model(model)
            problems = [p for block in _example_blocks(carried) for p in _example_problems(block, schema)]
            if problems:
                raise SchemaError(["示例里用到新标签没有的: " + "; ".join(dict.fromkeys(problems))])
            report = {"given": bool(carried)}
        entry = {
            "id": version_id,
            "created_at": int(time.time()),
            "model": None,
            "domain": str(doc.get("description") or "").strip()[:200] or (prior or {}).get("domain"),
            "persona": (prior or {}).get("persona"),
            "linkml": to_linkml(model, name=source.kb_id, version=version_id,
                                title=str(doc.get("title") or ""), description=str(doc.get("description") or "")),
            "examples": carried,
            "origin": ORIGIN_UPLOAD,
            "prior_id": str(prior.get("id")) if prior else None,
            "upload": {"name": str(doc.get("name") or ""), "id": str(doc.get("id") or ""),
                       "version": str(doc.get("version") or ""), "warnings": warnings[:50]},
        }
        if prior and prior.get("observed"):
            entry["observed"] = {**dict(prior["observed"]), "inherited_from": str(prior.get("id"))}
        versions = push_schema_version(stored.get("graph_schema_versions") or [], entry,
                                       active_id=stored.get("graph_schema_active"), protected_ids=protected_schema_ids(con, source.kb_id))
        updates: dict[str, Any] = {"graph_schema_versions": versions}
        if adopt:
            updates["graph_schema_active"] = version_id
            apply_schema_version({"graph_schema_versions": versions}, updates)
        discovery.set_config(con, source.kb_id, updates)
        con.commit()
    counts = entry_counts(entry)
    print(f"[schema] {source.kb_id}({source.source_root}) upload: version {version_id}{' adopted' if adopt else ''}"
          f" types={counts['types']} predicates={counts['predicates']} warnings={len(warnings)}", flush=True)
    return {"kb_id": source.kb_id, "version_id": version_id, "adopted": bool(adopt), "origin": ORIGIN_UPLOAD,
            "warnings": warnings, "entity_types": counts["type_names"], "predicates": counts["predicate_names"],
            "examples": report}



def ensure_schema_before_build(settings: Any, source: KBSource, *,
                               stop: threading.Event | None = None) -> tuple[KBSource, dict[str, Any] | None]:
    """Before a full graph build: with no schema version at all, extract one with the default parameters, adopt it
    and return the source reassembled from the new configuration. With a version, return it unchanged."""
    try:
        config = load_config(settings, source.kb_id)
    except KeyError:
        return source, None
    if not schema_missing(config):
        return source, None
    # the console is extracting (the user just clicked "extract labels"): wait for it and adopt that version
    # rather than extracting another
    mark = suggest_in_progress(settings, source.kb_id)
    if mark is not None:
        print(f"[graph] {source.kb_id}({source.source_root}): 另一处正在抽标签({mark.get('origin')}),等它抽完", flush=True)
        waited = wait_for_suggest(settings, source.kb_id, stop=stop)
        print(f"[graph] {source.kb_id}({source.source_root}): 等了 {waited}s", flush=True)
    # 环里有抽过但没保存的版本(控制台抽了没点保存,或上面刚等到的那版):采用最新那版
    info = adopt_latest_schema_version(settings, source)
    if info is not None:
        return reload_source(settings, source), info
    print(f"[graph] {source.kb_id}({source.source_root}): 没有模式版本,先用默认参数抽一版标签"
          "(按模型输入预算自动采样)", flush=True)
    try:
        info = suggest_schema_version(settings, source, origin=ORIGIN_BLANK, adopt=True, use_prior=False, stop=stop)
    except SuggestBusy:
        # 等待和认领之间有人抢先开抽(控制台):再等它抽完,采用它那版
        waited = wait_for_suggest(settings, source.kb_id, stop=stop)
        info = adopt_latest_schema_version(settings, source)
        if info is None:
            raise
        print(f"[graph] {source.kb_id}({source.source_root}): lost the claim; adopted the other run's version after {waited}s", flush=True)
    return reload_source(settings, source), info


RESUGGEST_MARK_PREFIX = "graph_resuggest_baseline:"


def resuggest_for_rebuild(settings: Any, source: KBSource, *, baseline_version: str | None = None) -> tuple[KBSource, dict[str, Any]]:
    """Before a threshold-triggered full rebuild: re-extract a version on the basis of the active version and its
    ledger, and adopt it. Skipped when graph_rebuild_resuggest is off; a KB without any version is left to the
    build itself (ensure_schema_before_build).
    ``baseline_version``: the full build this rebuild is going to replace. One baseline is re-suggested only
    once: after a failed full build the baseline is unchanged and the rebuild is due again in the next round
    (2 hours later); re-suggesting every round changes the fingerprint every round, invalidates the whole
    extraction cache so the entire corpus goes to the model again, and soon pushes the versions saved by hand
    out of the version ring (2026-09-29 audit)."""
    try:
        config = load_config(settings, source.kb_id)
    except KeyError:
        return source, {"skipped": "unknown_kb"}
    if not bool_value(config.get("graph_rebuild_resuggest"), True):
        return source, {"skipped": "disabled"}
    if schema_missing(config):
        return source, {"skipped": "no_schema"}
    mark_key = RESUGGEST_MARK_PREFIX + source.kb_id
    if baseline_version:
        try:
            with db.connect(settings.state_db) as con:
                mark = db.get_app_config(con, mark_key) or {}
        except Exception:
            mark = {}
        if str(mark.get("baseline") or "") == str(baseline_version):
            return source, {"skipped": "already_resuggested_for_baseline", "baseline": str(baseline_version),
                            "version_id": mark.get("version_id")}
    info = suggest_schema_version(settings, source, origin=ORIGIN_REBUILD, adopt=True, use_prior=True)
    if baseline_version:
        try:
            with db.connect(settings.state_db) as con:
                db.set_app_config(con, mark_key, {"baseline": str(baseline_version), "version_id": info.get("version_id"),
                                                  "at": int(time.time())})
        except Exception as exc:
            print(f"[schema] could not record the re-suggestion mark for {source.kb_id}: {exc!r}", flush=True)
    return reload_source(settings, source), {k: info.get(k) for k in ("version_id", "prior_id", "origin", "guard", "seconds",
                                                                       "entity_types", "predicates")}
