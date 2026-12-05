"""Evidence retrieval with automatic library routing and bounded parallel scoring.

Vector and keyword probes select libraries; graph and visual recall enrich their
candidates. Text and image rankers apply independent relevance gates before rank
fusion. Missing image scores use the text path. Subject/document quotas, diversity
selection and context assembly follow, with no answer generation in the service.
Automatic routing can widen when the selected libraries lack relevant evidence.
All stages share a bounded thread pool and the request deadline; unavailable or
unfinished stages are reported as degraded evidence.
"""
from __future__ import annotations

from dataclasses import replace

from kb_pipeline.chunking.context import payload_text

import os
import re
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

from kb_pipeline.storage import get_storage

from kb_pipeline.config import Settings, load_settings

from . import catalog as catalog_mod
from . import channels, docstatus
from .config import SearchSettings, env_file_values, load_search_settings
from .evidence import assemble_sources, doc_aggs, numbered, page_rows, select_hits, spec_rows
from .fusion import admit_candidates, interleave, relevance_weight, rrf_merge
from .rerank import Reranker, rerank, rerank_images

_state: dict[str, Any] = {"settings": None, "search": None, "store": None, "at": 0.0, "pool": None, "pool_size": 0,
                          "explicit": None}       # explicit: KB_SEARCH_* keys set explicitly in the process environment (recognised on the first settings read)
_state_lock = threading.Lock()
SETTINGS_TTL = 60.0

ENTITY_FIELDS = ("id", "title", "type", "upper", "kind", "scope", "score", "hop", "via", "docs", "description", "source_valid", "sources_active")
# 关系与事实带时间与状态(status:current / superseded / ended / not_started / doc_superseded / doc_archived,见 currency)
RELATION_FIELDS = ("id", "source", "type", "target", "status", "valid_from", "valid_until", "observed_first", "observed_last",
                   "observed_at", "period_text", "time_source", "time_basis",
                   "superseded_by", "score", "hop", "via", "description", "source_valid", "sources_active",
                   "polarity", "target_polarity", "modality", "conditions", "quality_state", "traversable", "type_violation")
SPEC_FIELDS = ("id", "hint", "sources", "sources_active", "source_valid", "series_text", "conflict", "conflict_note",
               "subject", "property", "symbol", "concept", "value", "min", "typ", "max", "unit", "unit_canonical", "flag", "ref_min", "ref_max",
               "when", "valid_from", "valid_until", "status", "observed", "superseded_by", "superseded_on", "doc_status", "source_kind",
               "series_key", "series_index", "conflict_group", "conditions", "conditions_text", "kinds", "quality",
               "confidence", "comparable", "fact_kind", "time_basis", "observed_at", "subject_origin", "quality_state", "flag_status", "extraction_evidence", "text", "note", "score", "rel_path", "section", "point_ids", "evidence",
               "source_locator", "evidence_precision", "evidence_unit_ids", "subject_origin", "value_json", "period_text", "time_source",
               "human_verified", "human_verified_unchecked")
PAGE_FIELDS = ("id", "kind", "title", "score", "summary", "text", "text_truncated", "compiled", "compiled_day", "time_mode", "source_paths", "source_valid", "sources_active", "docs", "series", "point_ids")
NEIGHBORHOOD_FIELDS = ("id", "title", "type", "named", "relations", "facts", "predicates", "neighbors")
NEIGHBORHOOD_TIMEOUT = 5.0          # subject neighbourhoods are leads that come along: wait at most this long for a slow graph database, never hold the request up
# Generic words pointing across documents (Q08): when the question asks "both / each / respectively /
# all / compare" and the candidates come from only a few documents, quotas are split by document
CROSS_DOC_RE = re.compile(r"(两份|两个文档|各自|各有|各是|分别|都有|都是|对比|比较|区别|差异|异同|共同|哪几份|每份|每个文档)")


def _search_env(env_file: Any) -> dict[str, str] | None:
    """Current values of KB_SEARCH_*; None when the env file cannot be read. load_env_file uses setdefault:
    the process environment keeps the values read the first time and later edits of the file cannot
    override them, so changing a parameter or rotating the token needed a restart, and the old token stayed
    valid until then. Here the values are taken from the file's current content every time, and a key
    deleted from the file returns to its default. Keys set explicitly in the process environment (command
    line, systemd Environment=) still take precedence, following load_env_file's rule: on the first read
    the file has just been loaded into the process environment, so the keys that disagree with the file
    are the explicitly set ones."""
    current = env_file_values(env_file)
    if current is None:
        return None
    current = {k: v for k, v in current.items() if k.startswith("KB_SEARCH_")}
    if _state["explicit"] is None:
        _state["explicit"] = frozenset(k for k, v in os.environ.items() if k.startswith("KB_SEARCH_") and current.get(k) != v)
    return {**current, **{k: os.environ[k] for k in _state["explicit"] if k in os.environ}}


def runtime() -> tuple[Settings, SearchSettings, Any]:
    """Settings and the storage adapter, re-read once a minute: knowledge base toggles come from the state
    database and KB_SEARCH_* follows the env file's current content, so changing either needs no restart.
    Console endpoint overrides are also refreshed here. The listen address / port and environment-only
    pipeline settings still need a restart. When the env file cannot be read for a
    moment (it is being rewritten) the previous settings are kept: that must not reset the token and the
    parameters to their defaults."""
    with _state_lock:
        if _state["settings"] is None or time.time() - float(_state["at"]) > SETTINGS_TTL:
            settings = load_settings()
            _state["settings"] = settings
            env = _search_env(settings.env_file)
            if env is not None or _state["search"] is None:
                _state["search"] = load_search_settings(env)
            # One client for the whole service (the graph channel uses it too), not rebuilt while the connection
            # details are unchanged; no version compatibility check: that would start another thread and build
            # another HTTP client. The timeout follows the search scale rather than the 120 s used when building
            timeout = max(1, int(_state["search"].channel_timeout))
            _state["store"] = get_storage(settings, query_timeout=timeout, previous=_state["store"])
            _state["at"] = time.time()
        return _state["settings"], _state["search"], _state["store"]


def _pool(ss: SearchSettings) -> ThreadPoolExecutor:
    """Thread pool shared by the whole service: the thread count is capped and does not grow with
    requests (Codex S06)."""
    with _state_lock:
        size = max(4, int(ss.pool_workers))
        if _state["pool"] is None or _state["pool_size"] != size:
            _state["pool"] = ThreadPoolExecutor(max_workers=size, thread_name_prefix="kb-search")
            _state["pool_size"] = size
        return _state["pool"]


def _collect(jobs: dict[Any, Future], deadline: float) -> dict[Any, tuple[bool, Any]]:
    """Collect results against a shared deadline: whatever has not returned by then is recorded as a
    TimeoutError and abandoned (the call in the thread finishes as usual, it is just no longer waited
    for)."""
    out: dict[Any, tuple[bool, Any]] = {}
    started = time.time()
    for key, fut in jobs.items():
        try:
            out[key] = (True, fut.result(timeout=max(0.01, deadline - time.time())))
        except FutureTimeout:
            fut.cancel()
            out[key] = (False, TimeoutError(f"deadline exceeded after {time.time() - started:.1f}s"))
        except Exception as exc:
            out[key] = (False, exc)
    return out


def _left(cap: float, until: float) -> float:
    """How long this step may still take (seconds): the smaller of its own cap and what is left of the
    whole request's budget; 0 once the budget is spent."""
    return max(0.0, min(float(cap), until - time.time()))


BUDGET_SPENT = "request budget exhausted"


class RetrievalUnavailable(RuntimeError):
    """Not a single candidate came back because the back ends were out of reach, not because the knowledge
    base has nothing: the vector and keyword channels failed on every knowledge base, or not one
    candidate's text could be fetched. Answering "no relevant content" then would be a false report; the
    API answers 503."""


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:120]}"


def rerank_active(settings: Any, ss: Any) -> bool:
    """Reranking counts as enabled only when the switch is on and an address is configured: an empty
    RERANKER_BASE_URL means "this machine has no rerank service", and then no request should be sent to
    an empty address only to record MissingSchema as a degradation."""
    return bool(ss.rerank_enabled and str(getattr(settings, "reranker_base_url", "") or "").strip())


def visual_rerank_active(settings: Any, ss: Any) -> bool:
    """Image ranking participates automatically when reranking and its endpoint are available."""
    return bool(getattr(ss, "rerank_enabled", False)
                and str(getattr(settings, "visual_reranker_base_url", "") or "").strip())


def health() -> dict[str, Any]:
    settings, ss, store = runtime()
    checks: dict[str, Any] = {}
    backend = getattr(settings, "storage_backend", "standard")
    store_name = "lancedb" if backend == "light" else "qdrant"
    try:
        store.chunks.check(); checks[store_name] = "ok"
    except Exception as exc:
        checks[store_name] = f"error: {type(exc).__name__}"
    import importlib.util

    checks["pdf_images"] = "ok" if importlib.util.find_spec("pymupdf") else "unavailable: install carrel[pdf-images] (PyMuPDF) for original-resolution PDF pictures"
    return {"ok": True, "service": "kb_search", "storage_backend": backend, "kbs": sorted(settings.sources), "auth": "bearer" if ss.token else "loopback-only",
            "rerank": rerank_active(settings, ss), "visual": ss.visual_enabled, "visual_rerank": visual_rerank_active(settings, ss), "checks": checks}


def catalog(force: bool = False) -> dict[str, Any]:
    settings, ss, store = runtime()
    entries = store.catalog(ttl=ss.catalog_ttl, force=force)
    return {"kbs": catalog_mod.public_view(entries)}


def _probe(settings: Settings, ss: SearchSettings, store: Any, kb_ids: list[str], question: str, vector: list[float] | None,
           identifiers: list[str], *, with_profile: bool, until: float, image_bytes: bytes | None = None,
           hint: dict[str, Any] | None = None, excluded: dict[str, list[str]] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """便宜的两路(向量、关键词)在给定的库上并行取候选,自动路由时顺带数一份库级词法证据,视觉路的问题向量也在这一步算;
    带图的请求视觉路也在全库探测(它要参与选库)。哪路失败只记降级,不影响别的库、别的路。
    excluded:各库按时间口径不给的文档路径,两路都在查询条件里排除。"""
    out: dict[str, dict[str, Any]] = {kb: {"text": [], "bm25": [], "channels": {}, "degraded": []} for kb in kb_ids}
    profile: dict[str, Any] = {"lexical": None, "visual_vector": None, "visual": "disabled"}
    pool = _pool(ss)
    timeout = _left(ss.channel_timeout, until) or 1.0          # probing is a step that must happen: however tight the budget, it gets 1 second
    deadline = time.time() + timeout
    jobs: dict[tuple[str, str], Future] = {}
    for kb in kb_ids:
        src = settings.sources[kb]
        if vector is not None:
            jobs[(kb, "text")] = pool.submit(store.chunks.vector_candidates, src.collection, vector, limit=ss.vector_k, timeout=timeout,
                                             hints=hint, excluded=(excluded or {}).get(kb))
        else:
            out[kb]["channels"]["text"] = {"skipped": "embedding unavailable"}
        jobs[(kb, "bm25")] = pool.submit(store.keywords.candidates, question, src.collection,
                                         limit=ss.bm25_k, identifiers=identifiers, timeout=timeout, hints=hint, excluded=(excluded or {}).get(kb))
    if with_profile:
        jobs[("*", "profile")] = pool.submit(store.keywords.profile, question,
                                             [settings.sources[kb].collection for kb in kb_ids], timeout=timeout)
    if ss.visual_enabled and getattr(settings, "visual_embedding_enabled", True):
        jobs[("*", "visual_vector")] = pool.submit(channels.embed_visual_query, settings, text=None if image_bytes else question,
                                                   image_bytes=image_bytes, timeout=_left(ss.visual_timeout, until) or 1.0)
    results = _collect(jobs, deadline)
    for (kb, name), (ok, val) in results.items():
        if kb == "*":
            continue
        if not ok:
            out[kb]["channels"][name] = {"skipped": _err(val)}
            out[kb]["degraded"].append(f"{kb}:{name}")
            continue
        out[kb][name] = val
        out[kb]["channels"][name] = {"candidates": len(val)}
    if with_profile:
        ok, val = results[("*", "profile")]
        if ok:
            profile["lexical"] = catalog_mod.lexical_evidence(val, {kb: settings.sources[kb].collection for kb in kb_ids})
            profile["terms"] = list((val.get("terms") or {}).keys())
        else:
            profile["skipped"] = _err(val)
    if ("*", "visual_vector") in results:
        ok, val = results[("*", "visual_vector")]
        if ok:
            profile["visual_vector"], profile["visual"] = val, "ok"
        else:
            profile["visual"] = f"skipped: {_err(val)[:80]}"
            profile["visual_error"] = type(val).__name__
    if image_bytes and profile["visual_vector"] is not None:
        # Request carrying an image: the visual channel probes every knowledge base and its evidence
        # takes part in the selection (Codex S02)
        timeout = _left(ss.channel_timeout, until) or 1.0
        vjobs = {kb: pool.submit(store.chunks.vector_candidates, settings.sources[kb].collection, profile["visual_vector"],
                                 limit=ss.visual_k, timeout=timeout, visual=True, hints=hint, excluded=(excluded or {}).get(kb))
                 for kb in kb_ids}
        for kb, (ok, val) in _collect(vjobs, time.time() + timeout).items():
            if ok:
                out[kb]["visual"] = val
                out[kb]["channels"]["visual"] = {"candidates": len(val)}
            else:
                out[kb]["visual"] = {"skipped": _err(val)}
                out[kb]["channels"]["visual"] = {"skipped": _err(val)}
                out[kb]["degraded"].append(f"{kb}:visual")
    return out, profile


def _graph_probe(settings: Settings, ss: SearchSettings, store: Any, kb_ids: list[str], entries: dict[str, dict[str, Any]],
                 question: str, vector: list[float] | None, until: float, scope: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """图路只在有图的库上跑(没开图谱的库自然没有这一路,不需要开关);失败或超时只跳过图路。
    问题向量传给它省一次嵌入;嵌入服务挂了就只走词法种子(Q19)。"""
    out: dict[str, dict[str, Any]] = {}
    # Knowledge bases where it is unknown whether there is a graph (the main store was out of reach when the
    # catalog was built) are tried anyway: without a graph the graph channel reports the skip itself
    graph_kbs = [kb for kb in kb_ids if entries.get(kb, {}).get("has_graph") is not False]
    if not graph_kbs:
        return out
    timeout = _left(ss.channel_timeout, until)
    if timeout <= 0:
        return {kb: {"chunks": [], "skipped": BUDGET_SPENT} for kb in graph_kbs}
    pool = _pool(ss)
    scope = scope or {"mode": "current"}
    pinned = scope.get("pinned_versions") or {}
    jobs = {kb: pool.submit(store.graph.query, settings.sources[kb], question, limit=ss.graph_k, hops=ss.graph_hops,
                            vector=vector, lexical_only=vector is None, timeout=timeout,
                            history=scope["mode"] == "history", as_of=scope["day"] if scope.get("as_of") else None,
                            include_chunks=ss.graph_mode == "fused",
                            **({"graph_version": pinned[kb]} if kb in pinned else {}))
            for kb in graph_kbs}
    for kb, (ok, val) in _collect(jobs, time.time() + timeout).items():
        out[kb] = val if ok else {"chunks": [], "skipped": _err(val)}
    return out


def _visual_probe(settings: Settings, ss: SearchSettings, store: Any, kb_ids: list[str], vector: list[float] | None,
                  probe: dict[str, dict[str, Any]], hint: dict[str, Any] | None = None, *, until: float,
                  excluded: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """The visual channel (Q17) queries only the chosen knowledge bases; those already queried in the
probe stage (requests carrying an image) are reused directly; without a visual vector the whole
channel is skipped."""
    out: dict[str, Any] = {}
    if vector is None:
        return out
    pool = _pool(ss)
    timeout = _left(ss.channel_timeout, until)
    jobs = {}
    for kb in kb_ids:
        if "visual" in probe.get(kb, {}):
            out[kb] = probe[kb]["visual"]
        elif timeout <= 0:
            out[kb] = {"skipped": BUDGET_SPENT}
        else:
            jobs[kb] = pool.submit(store.chunks.vector_candidates, settings.sources[kb].collection, vector, limit=ss.visual_k, timeout=timeout,
                                   visual=True, hints=hint, excluded=(excluded or {}).get(kb))
    for kb, (ok, val) in _collect(jobs, time.time() + timeout).items():
        out[kb] = val if ok else {"skipped": _err(val)}
    return out


def _fuse(kb: str, probe: dict[str, Any], graph: dict[str, Any] | None, visual: Any, *, k: int,
          excluded: list[str] | None = None) -> dict[str, Any]:
    """一个库内各路 RRF 融合,连同各路统计与降级项。图路的候选没走召回过滤,按时间口径不给的文档(excluded)在这里再筛。"""
    results: dict[str, list[dict[str, Any]]] = {"text": probe["text"], "bm25": probe["bm25"]}
    if excluded and graph is not None and not graph.get("skipped"):
        drop = set(excluded)
        graph = {**graph, "chunks": [c for c in graph.get("chunks") or [] if str(c.get("rel_path") or "") not in drop]}
    stats = dict(probe["channels"])
    degraded = list(probe["degraded"])
    if graph is not None:
        if graph.get("skipped"):
            stats["graph"] = {"skipped": graph["skipped"]}
            degraded.append(f"{kb}:graph")
        else:
            results["graph"] = graph["chunks"]
            stats["graph"] = {"candidates": len(graph["chunks"]), "graph_version": graph.get("graph_version"), "seeds": graph.get("seeds")}
    if isinstance(visual, dict) and visual.get("skipped"):
        stats["visual"] = {"skipped": visual["skipped"]}
        if f"{kb}:visual" not in degraded:
            degraded.append(f"{kb}:visual")
    elif isinstance(visual, list):
        results["visual"] = visual
        stats["visual"] = {"candidates": len(visual)}
    fused = rrf_merge(results, k=k)
    for c in fused:
        c["kb_id"] = kb
    stats["merged"] = len(fused)
    return {"fused": fused, "channels": stats, "degraded": degraded, "graph": None if (graph or {}).get("skipped") else graph}


def _backfill(store: Any, settings: Settings, ss: SearchSettings, cands: list[dict[str, Any]], *, until: float,
              degraded: list[str]) -> list[dict[str, Any]]:
    """Fill in payloads before the rerank (BM25 / graph channels carry ids only); deactivated points are
    dropped here. A knowledge base whose payloads cannot be fetched (timeout, main store unreachable) is
    recorded as degraded: candidates carrying only an id have no text and can only be dropped, those that
    already carry a payload go on as usual."""
    by_kb: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_kb.setdefault(str(c["kb_id"]), []).append(c)
    kept: list[dict[str, Any]] = []
    for kb_id, rows in by_kb.items():
        need = [c["point_id"] for c in rows if not (c.get("payload") or {}).get("text")]
        found: dict[str, dict[str, Any]] = {}
        if need:
            try:
                found = store.chunks.payloads(settings.sources[kb_id].collection, need, timeout=_left(ss.channel_timeout, until) or 1.0)
            except Exception as exc:
                degraded.append(f"{kb_id}:backfill: {type(exc).__name__}")
        for c in rows:
            if not (c.get("payload") or {}).get("text"):
                pl = found.get(c["point_id"])
                if pl is None:
                    continue
                c["payload"] = pl
            kept.append(c)
    order = {id(c): i for i, c in enumerate(cands)}
    return sorted(kept, key=lambda c: order[id(c)])


def _cand_text(c: dict[str, Any]) -> str:
    pl = c.get("payload") or {}
    return " ".join(str(pl.get(k) or "") for k in ("filename", "title", "text")).casefold()


def _bucket_of(c: dict[str, Any], mode: str, keys: list[str]) -> str | None:
    if mode == "doc":
        rp = str((c.get("payload") or {}).get("rel_path") or c.get("rel_path") or "")
        return rp if rp in keys else None
    ents = {str(e).casefold() for e in (c.get("entities") or [])}
    text = None
    for key in sorted(keys, key=len, reverse=True):
        kf = key.casefold()
        if kf in ents:
            return key
        if text is None:
            text = _cand_text(c)
        if kf in text:
            return key
    return None


def _detect_buckets(question: str, chosen: list[str], per_kb: dict[str, dict[str, Any]], *, max_buckets: int) -> dict[str, Any] | None:
    """Multi-subject / multi-document quotas (Q08): when the question names >= 2 subjects from the
    graph (seed titles occurring in the question, entities hit by token, or fact subjects), buckets are
    by subject; otherwise, when the question points across documents and some knowledge base's
    candidates come from only a few documents, buckets are by that knowledge base's documents. Every
    candidate is tagged with its bucket."""
    q_fold = str(question or "").casefold()
    subjects: list[str] = []
    for kb in chosen:
        g = per_kb[kb].get("graph") or {}
        for e in g.get("entities") or []:
            title = str(e.get("title") or "").strip()
            if len(title) < 2 or (e.get("hop") or 0) != 0:
                continue
            if (title.casefold() in q_fold or e.get("via") == "lexical") and title not in subjects:
                subjects.append(title)
        for sp in g.get("specs") or []:
            subj = str(sp.get("subject") or "").strip()
            if len(subj) >= 2 and subj.casefold() in q_fold and subj not in subjects:
                subjects.append(subj)
    # "WorkWidget" and "WorkWidget Enterprise" are the same thing in a question: a subject that is a
    # substring of another does not get a bucket of its own
    subjects = [a for a in subjects if not any(a != b and a.casefold() in b.casefold() for b in subjects)]
    mode, keys = None, []
    if 2 <= len(subjects) <= max_buckets:
        mode, keys = "subject", subjects
    elif CROSS_DOC_RE.search(question):
        # Per knowledge base: where the candidates come from only a few documents, each of those
        # documents becomes a bucket; a knowledge base whose candidates are spread over many documents
        # is not split
        docs: list[str] = []
        for kb in chosen:
            kb_docs: list[str] = []
            for c in per_kb[kb]["fused"]:
                rp = str((c.get("payload") or {}).get("rel_path") or c.get("rel_path") or "")
                if rp and rp not in kb_docs:
                    kb_docs.append(rp)
            if 2 <= len(kb_docs) <= max_buckets:
                docs.extend(d for d in kb_docs if d not in docs)
        if len(docs) >= 2:
            mode, keys = "doc", docs
    if not mode:
        return None
    for kb in chosen:
        for c in per_kb[kb]["fused"]:
            c["bucket"] = _bucket_of(c, mode, keys)
    return {"mode": mode, "keys": keys}


def _groups(chosen: list[str], per_kb: dict[str, dict[str, Any]], buckets: dict[str, Any] | None, limit: int, *,
            visual_limit: int = 0) -> list[list[dict[str, Any]]]:
    """Groups for interleaved candidate selection: with buckets, one group per knowledge base per bucket
    (candidates outside any bucket form a group of their own); without, one group per knowledge base."""
    groups: list[list[dict[str, Any]]] = []
    for kb in chosen:
        recalled = per_kb[kb]["fused"]
        fused = recalled[:limit * (2 if buckets else 1)]
        if visual_limit > 0:
            # Keep a bounded image reserve before grouping truncates recall.
            # _rank still enforces the shared candidate and image budgets.
            images = [c for c in recalled if (c.get("payload") or {}).get("visual_ref")
                      or "visual" in (c.get("recall_sources") or [])][:visual_limit]
            present = {str(c["point_id"]) for c in fused}
            fused = fused + [c for c in images if str(c["point_id"]) not in present]
        if buckets:
            for key in buckets["keys"]:
                rows = [c for c in fused if c.get("bucket") == key]
                if rows:
                    groups.append(rows)
            rest = [c for c in fused if c.get("bucket") is None]
            if rest:
                groups.append(rest)
        else:
            groups.append(fused)
    return groups


def _rank(settings: Settings, ss: SearchSettings, store: Any, question: str, groups: list[list[dict[str, Any]]],
          buckets: dict[str, Any] | None = None, *, until: float, image_query: bool = False,
          hint: dict[str, Any] | None = None, scope: dict[str, Any] | None = None,
          image_bytes: bytes | None = None) -> dict[str, Any]:
    """Admit a bounded pool with group/image reserves and recall-quality allocation.
    Backfill source payloads, enforce scope and apply the available rankers within
    the request deadline. Rejected evidence remains distinct from unavailable scoring.
    """
    cands = admit_candidates(groups, limit=ss.rerank_n,
                             visual_limit=ss.visual_rerank_n if visual_rerank_active(settings, ss) else 0)
    admitted = len(cands)
    degraded: list[str] = []
    cands = _backfill(store, settings, ss, cands, until=until, degraded=degraded)
    if scope is not None:
        checked = []
        for cand in cands:
            source = settings.sources.get(str(cand.get("kb_id") or ""))
            rel = (cand.get("payload") or {}).get("rel_path") or cand.get("rel_path")
            if source is not None and docstatus.allowed(settings, source, rel, scope):
                checked.append(cand)
            elif source is not None and docstatus.corrections_of(settings, source).get("errors"):
                message = f"{source.kb_id}:invalid_corrections: current results withheld"
                if message not in degraded:
                    degraded.append(message)
        cands = checked
    if hint:
        cands = [c for c in cands if channels.hint_allows(hint, c.get("payload") or {})]   # Apply the same scope to candidates from channels without upstream filtering.
    if buckets:
        for c in cands:
            if c.get("bucket") is None:
                c["bucket"] = _bucket_of(c, buckets["mode"], buckets["keys"])
    if visual_rerank_active(settings, ss) and any((c.get("payload") or {}).get("visual_ref") for c in cands):
        out = _rank_dual(settings, ss, question, cands, until=until, image_query=image_query,
                         image_bytes=image_bytes, block_types=(hint or {}).get("block_types"))
    else:
        out = _rank_text(settings, ss, question, cands, until=until, image_query=image_query)
        out["ranking"] = {"method": "text", "text": {"status": out["status"]},
                          "visual": {"status": "no_candidates" if visual_rerank_active(settings, ss) else "disabled"}}
    out["degraded"] = degraded + out.get("degraded", [])
    out.setdefault("ranking", {})["candidates"] = {
        "available": len({str(c["point_id"]) for g in groups for c in g}),
        "admitted": admitted, "scoped": len(cands), "limit": ss.rerank_n,
        "groups": sum(bool(g) for g in groups), "allocation": "quota_recall",
    }
    return out


def _text_relevance(cands: list[dict[str, Any]], ss: SearchSettings, *,
                    image_query: bool = False) -> tuple[list[dict[str, Any]], str, float | None]:
    """Apply text thresholds to an already-scored branch without another model call."""
    ordered = sorted(cands, key=lambda c: -float(c.get("score_rerank") or 0.0))
    status, floor = "ok", None
    if ss.rerank_threshold > 0:
        floor = ss.rerank_threshold
        is_visual = lambda c: image_query and (c.get("scores") or {}).get("score_visual") is not None
        kept = [c for c in ordered if float(c.get("score_rerank") or 0.0) >= floor or is_visual(c)]
        if not kept:
            floor *= 0.7
            kept = [c for c in ordered if float(c.get("score_rerank") or 0.0) >= floor]
            status = "floor_lowered" if kept else "below_threshold"
        if kept:
            ordered = kept
    return ordered, status, floor


def _rank_text(settings: Settings, ss: SearchSettings, question: str, cands: list[dict[str, Any]], *,
               until: float, image_query: bool = False) -> dict[str, Any]:
    """The original text-ranking path, also used unchanged when image ranking fails."""
    status, error, ordered, floor_used = "disabled", None, cands, None
    if rerank_active(settings, ss) and cands:
        try:
            # Reuse first-round scores when widening; score only new candidates.
            fresh = [c for c in cands if c.get("score_rerank") is None]
            if fresh:
                timeout = _left(ss.rerank_timeout, until)
                if timeout <= 0:
                    raise TimeoutError(BUDGET_SPENT)
                scores = rerank(Reranker(settings.reranker_base_url, model_id=getattr(settings, "reranker_model_id", ""),
                                        api_key=getattr(settings, "reranker_api_key", ""), timeout=timeout), question, fresh,
                                window_tokens=ss.rerank_window_tokens, overlap_tokens=ss.rerank_overlap_tokens)
                for c, s in zip(fresh, scores):
                    c["score_rerank"] = float(s)
            ordered, status, floor_used = _text_relevance(cands, ss, image_query=image_query)
        except Exception as exc:
            status, error, ordered = "skipped", f"rerank: {type(exc).__name__}", cands
    return {"cands": cands, "ordered": ordered, "status": status, "error": error, "floor": floor_used, "degraded": []}


def _rank_dual(settings: Settings, ss: SearchSettings, question: str, cands: list[dict[str, Any]], *,
               until: float, image_query: bool, image_bytes: bytes | None,
               block_types: list[str] | None) -> dict[str, Any]:
    """Parallel scoring with independent evidence gates and one rank per candidate.

    A positive image judgment uses the image lane. Otherwise a matching caption
    can use the text lane; requests carrying pixels can also retain visual recall.
    A low image score stays visible, but does not veto these independent signals.
    """
    copies = [{**c, "scores": dict(c.get("scores") or {})} for c in cands]
    for c in copies:
        c.pop("ranking", None)
    images = [c for c in cands if (c.get("payload") or {}).get("visual_ref")][:ss.visual_rerank_n]
    started = time.time()
    text_until = min(until, started + ss.rerank_timeout)
    visual_until = min(until, started + ss.visual_rerank_timeout)
    pool = _pool(ss)
    text_job = pool.submit(_rank_text, settings, ss, question, copies, until=text_until, image_query=image_query)
    visual_job = pool.submit(rerank_images, settings, question, images, image_bytes=image_bytes, until=visual_until)
    text_ok, text_out = _collect({"text": text_job}, text_until)["text"]
    visual_ok, visual_out = _collect({"visual": visual_job}, visual_until)["visual"]
    if not text_ok:
        # Do not touch copies owned by a worker that may still be finishing.
        copies = [{**c, "scores": dict(c.get("scores") or {})} for c in cands]
        text_out = {"cands": copies, "ordered": copies, "status": "skipped", "floor": None,
                    "error": f"rerank: {type(text_out).__name__}", "degraded": []}
    if not visual_ok:
        visual_out = {"scores": {}, "errors": [type(visual_out).__name__], "requested": len(images)}
    image_scores = visual_out["scores"]
    issues = [f"visual_rerank:{x}" for x in visual_out["errors"]]
    visual_status = ("partial" if issues else "ok") if image_scores else "skipped"
    audit = {"method": "rrf" if image_scores else "text", "text": {"status": text_out["status"],
             "scored": sum(c.get("score_rerank") is not None for c in text_out["cands"])},
             "visual": {"status": visual_status, "requested": len(images), "scored": len(image_scores),
                        "threshold": ss.visual_rerank_threshold}}
    if not image_scores:
        # An unavailable branch contributes no rank or relevance evidence.
        text_out["degraded"].extend(issues or ["visual_rerank:unavailable"])
        text_out["ranking"] = audit
        return text_out
    cands = text_out["cands"]
    text_ranked = text_out["status"] in ("ok", "floor_lowered", "below_threshold")
    floor = text_out["floor"]
    if text_ranked:
        # Image captions must not raise the floor for ordinary text. When the
        # pool contains only scored images, retain their own text threshold.
        text_candidates = [c for c in cands if str(c["point_id"]) not in image_scores]
        if text_candidates:
            _, audit["text"]["status"], floor = _text_relevance(text_candidates, ss)
    text_rows, image_rows, recall_rows = [], [], []
    for c in cands:
        pid = str(c["point_id"])
        text_accept = text_ranked and float(c.get("score_rerank") or 0) >= (floor or 0)
        image_accept = pid in image_scores and image_scores[pid] >= ss.visual_rerank_threshold
        # Same visual-similarity gate as the image-query path without a visual
        # reranker. It never rescues an image for a text-only request.
        visual_score = (c.get("scores") or {}).get("score_visual")
        recall_accept = image_query and visual_score is not None and float(visual_score) >= 0.5
        accepted_by = [name for name, ok in (("text", text_accept), ("visual", image_accept),
                                           ("visual_recall", recall_accept)) if ok]
        if pid in image_scores:
            c["score_rerank_visual"] = image_scores[pid]
        if image_accept or (pid in image_scores and not text_accept and not recall_accept):
            c["accepted"] = image_accept
            c["ranking"] = {"branch": "visual"}
            image_rows.append(c)
        elif recall_accept and not text_accept:
            c["accepted"] = True
            c["ranking"] = {"branch": "visual_recall"}
            recall_rows.append(c)
        else:
            c["accepted"] = text_accept if text_ranked else None
            c["ranking"] = {"branch": "text" if text_ranked else "unranked"}
            text_rows.append(c)
        c["ranking"]["accepted_by"] = accepted_by
    if text_ranked:
        text_passed = any("text" in c["ranking"]["accepted_by"] for c in cands)
        audit["text"]["status"] = ("floor_lowered" if floor is not None and floor < ss.rerank_threshold else "ok") if text_passed else "below_threshold"
    # Apply existing text refinements inside that branch, before rank fusion.
    text_rankings = {str(c["point_id"]): c.pop("ranking") for c in text_rows}
    _final_scores(text_rows, ss, reranked=text_ranked, question=question, block_types=block_types)
    for c in text_rows:
        c["ranking"] = text_rankings[str(c["point_id"])]
    from .text import is_boilerplate

    for c in image_rows:
        payload = c.get("payload") or {}
        c["boilerplate"] = is_boilerplate(payload)
        factor = ss.boilerplate_factor if c["boilerplate"] else 1.0
        if str(payload.get("visual_confidence") or "").lower() == "low":
            factor *= ss.visual_low_confidence_factor
        if block_types and str(payload.get("block_type") or "").casefold() in {str(t).casefold() for t in block_types}:
            factor *= ss.hint_block_boost
        c["_image_order"] = c["score_rerank_visual"] * factor
    image_rows.sort(key=lambda c: (-c["_image_order"], str(c["point_id"])))
    recall_rows.sort(key=lambda c: (-float(c["scores"]["score_visual"]), str(c["point_id"])))
    # Rejected evidence never gets promoted merely by a high list rank. Evidence without a verdict is not
    # rejected evidence: when the text branch has no scores (reranker down, timed out or switched off) its
    # candidates are "unknown" (accepted is None) and stay in recall order next to the accepted pictures.
    # Dropping them together with the rejected ones returned nothing but pictures as soon as one picture
    # passed its threshold, while the same request without that picture returned the text in recall order.
    accepted = any(c.get("accepted") is True for c in cands)
    lists = [text_rows, image_rows, recall_rows]
    k = max(0, ss.rrf_k)
    for rows in lists:
        retained = [c for c in rows if c.get("accepted") is not False] if accepted else rows
        for rank, c in enumerate(retained, 1):
            c["ranking"]["rank"] = rank
            c["score_fusion"] = 1.0 / (k + rank)
            weight = 1.0
            if accepted and c.get("accepted") is True:
                branch = c["ranking"]["branch"]
                if branch == "visual_recall":
                    score, threshold = float(c["scores"]["score_visual"]), 0.5
                else:
                    visual = branch == "visual"
                    score = float(c.get("score_rerank_visual" if visual else "score_rerank") or 0)
                    threshold = ss.visual_rerank_threshold if visual else (floor or 0)
                weight = relevance_weight(score, threshold)
            c["ranking"]["margin_weight"] = weight
            c["score_final"] = round((k + 1) * c["score_fusion"] * weight, 6)
    ordered = [c for c in cands if not accepted or c.get("accepted") is not False]
    # Equal ranks carry no cross-model relevance comparison. Retain the original
    # recall order; only a request with pixels explicitly prefers the image lane.
    # At an equal score an accepted candidate comes before one without a verdict.
    ordered.sort(key=lambda c: (-float(c.get("score_final") or 0), c.get("accepted") is not True,
                               bool(image_query and c["ranking"]["branch"] not in ("visual", "visual_recall")),
                               c.get("_recall_order", 0), str(c["point_id"])))
    # Candidates without a verdict mean the text ranking did not happen: report that, also when a picture was
    # accepted (this used to say "ok" although no text had been scored).
    status = "skipped" if any(c.get("accepted") is None for c in cands) else ("ok" if accepted else "below_threshold")
    audit["fusion"] = {"status": "ok", "constant": k, "accepted": sum(c.get("accepted") is True for c in cands),
                       "method": "rank_margin"}
    return {"cands": cands, "ordered": ordered, "status": status, "error": text_out["error"], "floor": floor,
            "degraded": issues, "ranking": audit, "fusion_applied": True}


def _final_scores(ordered: list[dict[str, Any]], ss: SearchSettings, *, reranked: bool, image_query: bool = False,
                  block_types: list[str] | None = None, question: str = "") -> dict[str, int]:
    """Final ranking score: the rerank score (normalised RRF when there was no rerank) blended with
    question token coverage by final_lex_weight (in table-heavy knowledge bases the rerank score
    saturates at 0.99 across whole runs, and coverage tells the rows of one table apart); boilerplate
    chunks (Q18) and low-confidence images (Q17) are multiplied by a down-weighting factor, not
    removed; in a request carrying an image, visual channel candidates take the higher of visual
    similarity and rerank score (the text rerank cannot see the image, Codex S02); chunks matching
    hints.block_types are multiplied by the soft preference factor."""
    from .text import is_boilerplate, question_coverage

    if ordered and all(c.get("ranking") for c in ordered):
        # Both branches were refined before fusion. Never compare fused ranks
        # with text logits or visual-vector similarity in this final stage.
        wanted = {str(b).casefold() for b in (block_types or [])}
        return {"boilerplate": sum(bool(c.get("boilerplate")) for c in ordered),
                "visual_low": sum(bool((c.get("payload") or {}).get("visual_ref")) and
                                  str((c.get("payload") or {}).get("visual_confidence") or "").lower() == "low"
                                  for c in ordered),
                "hinted_blocks": sum(str((c.get("payload") or {}).get("block_type") or "").casefold() in wanted
                                     for c in ordered)}

    top_rrf = max((float(c.get("rrf") or 0.0) for c in ordered), default=0.0) or 1.0
    counts = {"boilerplate": 0, "visual_low": 0, "hinted_blocks": 0}
    wanted = {str(b).casefold() for b in (block_types or [])}
    w_lex = max(0.0, min(1.0, float(ss.final_lex_weight))) if question else 0.0
    for c in ordered:
        base = float(c.get("score_rerank") or 0.0) if reranked else float(c.get("rrf") or 0.0) / top_rrf
        pl = c.get("payload") or {}
        if w_lex:
            cov = question_coverage(question, payload_text(pl))
            c.setdefault("scores", {})["score_lex"] = cov
            base = (1.0 - w_lex) * base + w_lex * cov
        factor = 1.0
        if is_boilerplate(pl):
            c["boilerplate"] = True
            factor *= ss.boilerplate_factor
            counts["boilerplate"] += 1
        if pl.get("visual_ref") and str(pl.get("visual_confidence") or "").lower() == "low":
            factor *= ss.visual_low_confidence_factor
            counts["visual_low"] += 1
        if wanted and str(pl.get("block_type") or "").casefold() in wanted:
            factor *= ss.hint_block_boost
            counts["hinted_blocks"] += 1
        score = base * factor
        vis = (c.get("scores") or {}).get("score_visual")
        if image_query and vis is not None:
            score = max(score, float(vis))
        c["score_final"] = round(score, 4)
    ordered.sort(key=lambda c: -float(c.get("score_final") or 0.0))
    return counts


def _mark_accepted(ordered: list[dict[str, Any]], status: str, floor: float | None, *, image_query: bool) -> str:
    """Tag every candidate with accepted (Codex S05): only a rerank score above the floor counts as an
    accepted basis; when all are below the floor they are diagnostic candidates and the whole package
    has evidence_state = diagnostic; without a rerank (down / off) the tag is None and evidence_state
    = unranked. In a request carrying an image, visual channel candidates are judged by visual score."""
    if ordered and all(c.get("ranking") for c in ordered):
        if any(c.get("accepted") is True for c in ordered):
            return "accepted"
        return "unranked" if any(c.get("accepted") is None for c in ordered) else "diagnostic"
    if status in ("ok", "floor_lowered", "below_threshold") and floor is not None:
        for c in ordered:
            vis = (c.get("scores") or {}).get("score_visual")
            text_accepted = status != "below_threshold" and float(c.get("score_rerank") or 0.0) >= floor
            if image_query and vis is not None:
                c["accepted"] = text_accepted or float(vis) >= 0.5
            else:
                c["accepted"] = text_accepted
        return "accepted" if any(c.get("accepted") for c in ordered) else "diagnostic"
    if status == "ok":
        for c in ordered:
            c["accepted"] = True
        return "accepted"
    for c in ordered:
        c["accepted"] = None
    return "unranked"


def _recheck_source_status(settings: Settings, rows: list[dict[str, Any]], meta: dict[str, dict[str, Any]],
                           scope: dict[str, Any]) -> None:
    """Document status of the sources of derived rows (facts, entities, relations); marks the rows to drop.

    A row stays when at least one of its source points is confirmed allowed, and then cites only those; it is
    excluded when none is (a point whose metadata did not come back is not confirmed). This is the rule of the
    build's current view (graph/current_view.py) and of the two later checks in search() (document scope,
    deactivated points). The row used to be dropped as soon as one source was not allowed: an entity named in
    ten documents disappeared from the current scope once one of the ten was archived. A fact row is one
    occurrence with a document of its own, so that document has to be allowed as before."""
    for row in rows:
        source = settings.sources[row["kb_id"]]
        pids = list(row.get("point_ids") or [])
        if not pids:
            continue
        confirmed = [pid for pid in pids if docstatus.allowed(settings, source, meta.get(str(pid), {}).get("rel_path"), scope)]
        own = row.get("rel_path")
        if not confirmed or (own and not docstatus.allowed(settings, source, own, scope)):
            row["_status_excluded"] = True
        elif len(confirmed) < len(pids):
            row["point_ids"] = confirmed
            if row.get("docs"):
                row["docs"] = [d for d in row["docs"] if docstatus.allowed(settings, source, d, scope)]


def search(question: str, *, kbs: list[str] | None = None, top_k: int | None = None, hints: dict[str, Any] | None = None,
           with_context: bool = True, graph_readback: bool = True, explain: bool = False, image_bytes: bytes | None = None, history: bool = False,
           as_of: str | None = None, graph_versions: dict[str, str] | None = None) -> dict[str, Any]:
    """history / as_of:时间口径(kb_pipeline.graph.currency.query_scope)。默认只用现行的:更正文件里标了被取代 / 归档 /
    过了有效期的文档不进结果,关系与事实只给现行的;as_of 回看某一天;history 全给,非现行的标出来。"""
    from kb_pipeline.graph.currency import query_scope

    t0 = time.time()
    question = str(question or "").strip()
    if not question:
        raise ValueError("question is empty")
    scope = query_scope(history=history, as_of=as_of)
    settings, ss, store = runtime()
    until = t0 + float(ss.request_budget) if ss.request_budget > 0 else float("inf")
    image_query = bool(image_bytes)
    text_profile = ss.text_discovery and not image_query
    if text_profile:
        ss = replace(ss, graph_mode="off" if ss.graph_mode == "off" else "discovery", mmr_enabled=False, visual_enabled=False)
        settings = replace(settings, visual_reranker_base_url="")
    hint_used, hint_ignored = channels.parse_hints(hints)
    doc_hint = {k: v for k, v in hint_used.items() if k != "block_types"} or None
    if image_query and ss.graph_mode != "off":
        # Document restrictions cannot be enforced on cross-document edges.
        ss = replace(ss, graph_mode="neighborhood" if ss.neighborhoods > 0 and not doc_hint else "off")
    timings: dict[str, int] = {}
    degraded: list[str] = []
    entries = store.catalog(ttl=ss.catalog_ttl)
    by_id = {e["kb_id"]: e for e in entries}
    # graph_versions: read these stored versions (candidates) instead of the live ones; the answer says which it read
    pinned = readable_versions(settings, graph_versions)
    for kb, version in pinned.items():
        if kb in by_id:
            by_id[kb] = {**by_id[kb], "graph_version": version, "has_graph": True}
    scope = {**scope, "graph_versions": {kb: e["graph_version"] for kb, e in by_id.items() if e.get("graph_version")},
             "pinned_versions": pinned}
    stale = next((e["degraded"] for e in entries if e.get("degraded")), None)
    if stale:
        degraded.append(f"catalog: {stale}")
    identifiers = channels.question_identifiers(question)
    vector: list[float] | None = None
    t = time.time()
    try:
        vector = channels.embed_question(settings, question, timeout=_left(ss.embed_timeout, until) or 1.0,
                                         instruction=ss.query_instruction or None)
    except Exception as exc:
        degraded.append(f"embedding: {type(exc).__name__}")
    timings["embed_ms"] = int((time.time() - t) * 1000)
    # Probe scope: with knowledge bases named, only those are queried; otherwise the two cheap channels
    # run on every enrolled knowledge base
    if kbs:
        routing = catalog_mod.route_explicit(kbs, entries)
        probed = [k for k in routing["chosen"] if k in settings.sources]
        if not probed:
            raise ValueError(f"no known knowledge base among {kbs}")
    else:
        probed = [k for k in sorted(settings.sources) if k in by_id]
        if not probed:
            raise ValueError("no knowledge base enrolled")
        routing = None
    excluded: dict[str, list[str]] = {}
    for kb in probed:
        try:
            excluded[kb] = docstatus.excluded_paths(settings, settings.sources[kb], scope)
        except Exception as exc:          # 状态库锁住、更正文件读不了:这次不按文档状态筛,照实记一条降级
            degraded.append(f"{kb}:doc_status: {type(exc).__name__}")
    t = time.time()
    probe, profile = _probe(settings, ss, store, probed, question, vector, identifiers, with_profile=routing is None, until=until,
                            image_bytes=image_bytes, hint=doc_hint, excluded=excluded)
    timings["probe_ms"] = int((time.time() - t) * 1000)
    if routing is None:
        routing = catalog_mod.route(catalog_mod.library_evidence(probe, profile.get("lexical")), max_kbs=ss.route_max_kbs,
                                    gap=ss.route_gap, floor=ss.route_floor, lexical_weight=ss.route_lexical_weight,
                                    visual_weight=ss.visual_route_weight if image_query else 0.0)
        routing["terms"] = profile.get("terms") or []
        if profile.get("skipped"):
            routing["lexical"] = f"skipped: {profile['skipped']}"
            degraded.append("lexical_profile: " + str(profile["skipped"]).split(":", 1)[0])      # the selection lacked lexical evidence
    if image_query and profile.get("visual_vector") is None:
        # A request carrying an image relies on the visual channel: the image vector could not be computed (8103
        # unavailable, image unreadable, visual channel off), so this search really went by the question text alone
        degraded.append("visual_query: " + str(profile.get("visual_error") or profile.get("visual")))
    routing["probed"] = probed
    chosen = [k for k in routing["chosen"] if k in probe]
    # The graph / visual channels run only on the chosen knowledge bases, then fusion per knowledge base
    t = time.time()
    graphs = _graph_probe(settings, ss, store, chosen, by_id, question, vector, until, scope) if ss.graph_mode == "fused" else {}
    visuals = _visual_probe(settings, ss, store, chosen, profile.get("visual_vector"), probe, doc_hint, until=until, excluded=excluded)
    per_kb: dict[str, dict[str, Any]] = {kb: _fuse(kb, probe[kb], graphs.get(kb), visuals.get(kb), k=ss.rrf_k, excluded=excluded.get(kb))
                                         for kb in chosen}
    timings["recall_ms"] = int((time.time() - t) * 1000)
    buckets = _detect_buckets(question, chosen, per_kb, max_buckets=ss.quota_max_buckets)
    t = time.time()
    visual_limit = min(ss.visual_rerank_n, ss.rerank_n) if visual_rerank_active(settings, ss) else 0
    ranked = _rank(settings, ss, store, question, _groups(chosen, per_kb, buckets, ss.rerank_n, visual_limit=visual_limit),
                   buckets, until=until, image_query=image_query, hint=hint_used or None, scope=scope, image_bytes=image_bytes)
    timings["rerank_ms"] = int((time.time() - t) * 1000)
    # Widening: the knowledge bases chosen by auto routing yield no decent evidence (no candidates, or
    # every rerank score below the floor) -> add the graph channel for the remaining knowledge bases,
    # merge and rank again
    routing["widened"] = False
    rest = [k for k in probed if k not in chosen]
    if ss.route_widen and routing["mode"] == "auto" and rest and (not ranked["cands"] or ranked["status"] == "below_threshold"):
        # Widening repeats the graph channel and the rerank (over more knowledge bases): when the remaining budget
        # is less than those two stages took in the first round there is no widening, and the first round's
        # conclusion is returned as usual
        if until - time.time() < (timings["recall_ms"] + timings["rerank_ms"]) / 1000.0:
            degraded.append("budget: widen skipped")
        else:
            t = time.time()
            if ss.graph_mode == "fused":
                graphs.update(_graph_probe(settings, ss, store, rest, by_id, question, vector, until, scope))
            visuals.update(_visual_probe(settings, ss, store, rest, profile.get("visual_vector"), probe, doc_hint, until=until,
                                         excluded=excluded))
            for kb in rest:
                per_kb[kb] = _fuse(kb, probe[kb], graphs.get(kb), visuals.get(kb), k=ss.rrf_k, excluded=excluded.get(kb))
            wide_buckets = _detect_buckets(question, chosen + rest, per_kb, max_buckets=ss.quota_max_buckets)
            wide = _rank(settings, ss, store, question, _groups(chosen + rest, per_kb, wide_buckets, ss.rerank_n, visual_limit=visual_limit), wide_buckets, until=until,
                         image_query=image_query, hint=hint_used or None, scope=scope, image_bytes=image_bytes)
            if wide["error"] and ranked["status"] == "below_threshold":
                # The rerank after widening did not happen (timeout, budget spent): the first round's "everything
                # below the floor" conclusion still stands and must not be displaced by an unranked set of candidates
                degraded.append(f"widen: {wide['error']}")
                for c in ranked["cands"]:          # the widening round rewrote the bucket tags: restore them from the first round's buckets
                    c["bucket"] = _bucket_of(c, buckets["mode"], buckets["keys"]) if buckets else None
            else:
                chosen, buckets, ranked = chosen + rest, wide_buckets, wide
                routing["widened"] = True
                routing["chosen"] = chosen
            timings["widen_ms"] = int((time.time() - t) * 1000)
    for kb in chosen:
        degraded.extend(per_kb[kb]["degraded"])
    for kb in probed:
        if kb not in chosen:
            degraded.extend(x for x in probe[kb]["degraded"] if x not in degraded)    # degradation in the probe stage affects the selection, so it is reported too
    degraded.extend(ranked["degraded"])
    if ranked["error"]:
        degraded.append(ranked["error"])
    cands, ordered, rerank_status = ranked["cands"], ranked["ordered"], ranked["status"]
    reranked = rerank_status in ("ok", "floor_lowered", "below_threshold")
    downweighted = _final_scores(ordered, ss, reranked=reranked, image_query=image_query, block_types=hint_used.get("block_types"), question=question)
    evidence_state = _mark_accepted(ordered, rerank_status, ranked.get("floor"), image_query=image_query)
    merged_n = sum(len(per_kb[kb]["fused"]) for kb in chosen)
    k = int(top_k or ss.top_k)
    # Branch fusion already establishes a shared order. Keep subject/document
    # coverage, then fill by relevance rather than flattening it with token overlap.
    fused_selection = ranked.get("fusion_applied") and not image_query and evidence_state == "accepted"
    hits, selection = select_hits(ordered, k, buckets=buckets, min_hits=ss.quota_min_hits,
                                  kb_keys=chosen if fused_selection else None,
                                  mmr_lambda=ss.mmr_lambda if ss.mmr_enabled and not fused_selection else None,
                                  priority_key="score_visual" if image_query and not ranked.get("fusion_applied") else None,
                                  priority_n=ss.visual_quota if image_query and not ranked.get("fusion_applied") else 0)
    if not hits:
        recall_down = all("skipped" in (probe[kb]["channels"].get(name) or {}) for kb in probed for name in ("text", "bm25"))
        if recall_down or (not cands and any(":backfill:" in x for x in degraded)):
            raise RetrievalUnavailable("retrieval backends unavailable: " + "; ".join(degraded)[:300])
    # Evidence
    t = time.time()

    context_gaps: list[str] = []

    def context_call(fn: Any, row: dict[str, Any], empty: Any, **kw: Any) -> Any:
        """Neighbour / table-head chunks are a bonus: once the budget is spent they are not fetched, and when
        they cannot be fetched (timeout, main store hiccup) that does not bring down the whole request; either
        way one degraded entry is recorded."""
        timeout = _left(ss.channel_timeout, until)
        if timeout <= 0:
            context_gaps.append("budget: context skipped")
            return empty
        try:
            return fn(settings.sources[str(row.get("kb_id"))].collection, row, timeout=timeout, **kw)
        except Exception as exc:
            context_gaps.append(f"context: {type(exc).__name__}")
            return empty

    def neighbors(row: dict[str, Any], span: int) -> list[dict[str, Any]]:
        return context_call(store.chunks.neighbors, row, [], span=span)

    def head_of(row: dict[str, Any]) -> dict[str, Any] | None:
        return context_call(store.chunks.table_head, row, None)

    sources, src_stats = assemble_sources(
        hits, budget_tokens=ss.context_tokens, neighbors=neighbors if with_context else None,
        table_head=head_of if with_context else None, stitch=(ss.stitch_min_chars, ss.stitch_max_chars) if with_context else None,
        neighbor_span=ss.neighbor_span, question=question)
    degraded.extend(dict.fromkeys(context_gaps))
    timings["evidence_ms"] = int((time.time() - t) * 1000)
    # Date annotations belong to direct evidence, and must not depend on the optional graph mode or its budget.
    t = time.time()
    doc_marked = docstatus.annotate(settings, sources, scope)
    date_versions = scope.get("graph_versions") or {}
    if sources and _left(ss.channel_timeout, until) > 0:
        try:
            dates = store.graph.document_dates(sources, date_versions,
                                             timeout=_left(ss.channel_timeout, until))
            for row in sources:
                date = dates.get((str(row.get("kb_id") or ""), str(row.get("doc_id") or "")))
                if date:
                    row["doc_date"] = date
                if scope.get("as_of"):
                    row["doc_date_state"] = "known" if date else "unknown"
                    row["document_after_cutoff"] = bool(date and date > scope["day"])
        except Exception as exc:
            degraded.append(f"doc_dates: {type(exc).__name__}")
    timings["doc_status_ms"] = int((time.time() - t) * 1000)
    evidence_degraded = list(degraded)
    discovery_started = time.time()
    independent_graph = ss.graph_mode in ("discovery", "neighborhood")
    if independent_graph:
        until = min(until, discovery_started + ss.graph_budget)
        degraded = []
    if ss.graph_mode == "discovery":
        store = store.with_deadline(time.monotonic() + max(0.0, until - time.time()))
        graphs = _graph_probe(settings, ss, store, chosen, by_id, question, vector, until, scope)
        for kb in chosen:
            graph = graphs.get(kb) or {}
            per_kb[kb]["graph"] = None if graph.get("skipped") else graph
            if graph.get("skipped"):
                degraded.append(f"{kb}:graph: {graph['skipped']}")
        timings["discovery_recall_ms"] = int((time.time() - discovery_started) * 1000)
    source_ns = {str(r.get("point_id")): int(r["n"]) for r in sources}
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    specs: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    graph_versions: dict[str, str | None] = {}
    if ss.graph_mode == "neighborhood":
        graph_versions.update({kb: date_versions[kb] for kb in chosen
                               if by_id[kb].get("has_graph") is not False and date_versions.get(kb)})
    for kb in chosen:
        g = per_kb[kb].get("graph") or {}
        if g:
            graph_versions[kb] = g.get("graph_version")
        for row in g.get("entities") or []:
            entities.append({**row, "kb_id": kb})
        for row in g.get("relations") or []:
            relations.append({**row, "kb_id": kb})
        for row in g.get("specs") or []:
            specs.append({**row, "kb_id": kb})
        for row in g.get("pages") or []:
            pages.append({**row, "kb_id": kb})
    for rows in (entities, relations, specs):
        rows.sort(key=lambda r: -float(r.get("score") or 0.0))
    specs = specs[:24]
    # Source point verification for derived evidence (Codex S03 / R1): whether the points that facts /
    # pages / entities / relations refer to are still active and which document they belong to; a point
    # already in Sources uses its payload directly
    meta: dict[str, dict[str, Any]] = {str(r.get("point_id")): {**{key: r.get(key) for key in
        ("kb_id", "doc_id", "rel_path", "content_version", "chunk_index", "page_idx", "source_locator")}, "active": True} for r in sources}
    t = time.time()
    for kb in chosen:
        want = {str(p) for row in specs + pages + entities + relations if row.get("kb_id") == kb for p in (row.get("point_ids") or [])} - set(meta)
        if want:
            if _left(ss.channel_timeout, until) <= 0:
                degraded.append(f"{kb}:point_meta: budget exhausted")
                continue
            try:
                meta.update({pid: {**m, "kb_id": kb} for pid, m in store.chunks.metadata(
                    settings.sources[kb].collection, sorted(want), timeout=_left(ss.channel_timeout, until)).items()})
            except Exception as exc:
                degraded.append(f"{kb}:point_meta: {type(exc).__name__}")
    timings["verify_ms"] = int((time.time() - t) * 1000)
    point_active = {pid: bool(m.get("active")) for pid, m in meta.items()}
    pages = [pg for pg in pages if docstatus.page_allowed(settings, settings.sources[pg["kb_id"]], pg, scope)]
    # Source status is rechecked after hydration too, independently of prefilter limits.
    _recheck_source_status(settings, specs + entities + relations, meta, scope)
    specs = [r for r in specs if not r.get("_status_excluded")]
    entities = [r for r in entities if not r.get("_status_excluded")]
    relations = [r for r in relations if not r.get("_status_excluded")]
    hints_scope: dict[str, int] = {}
    if doc_hint:
        # Constrained query (Codex R1): derived evidence follows the same document / path / version
        # constraints -- a fact needs an active source point within scope; pages are compiled across
        # documents and are not attached as soon as any source is out of scope; entities are screened
        # by their source document list; relations carry no document information and are never
        # attached; nothing out of scope may serve as a basis for this request
        in_scope = {pid: bool(m.get("active")) and channels.hint_allows(doc_hint, m) for pid, m in meta.items()}
        allowed_paths = {str(m.get("rel_path")) for pid, m in meta.items() if in_scope.get(pid) and m.get("rel_path")}
        allowed_paths |= {str(x) for x in (doc_hint.get("rel_paths") or [])}
        kept_specs = []
        for sp in specs:
            pids = [str(x) for x in (sp.get("point_ids") or [])]
            if pids and any(in_scope.get(x) for x in pids):
                sp["point_ids"] = [x for x in pids if in_scope.get(x)]
                kept_specs.append(sp)
        hints_scope["specs_dropped"] = len(specs) - len(kept_specs)
        specs = kept_specs
        kept_pages = [pg for pg in pages if (pg.get("point_ids") or []) and all(in_scope.get(str(x)) for x in pg["point_ids"])]
        hints_scope["pages_dropped"] = len(pages) - len(kept_pages)
        pages = kept_pages
        kept_entities = [e for e in entities if not e.get("sources_truncated") and (e.get("docs") or []) and set(map(str, e["docs"])) <= allowed_paths]
        hints_scope["entities_dropped"] = len(entities) - len(kept_entities)
        entities = kept_entities
        hints_scope["relations_omitted"] = len(relations)
        relations = []
    # Entities / relations carry representative source points (one per document): when all are deactivated the
    # row comes only from content that has been deleted or replaced and the graph catches up only with its next
    # version, so it is marked and must not serve as a current basis; rows whose source points could not be
    # checked (the main store did not return them) are not marked
    for row in entities + relations:
        all_pids = list(map(str, row.get("point_ids") or []))
        pids = [pid for pid in all_pids if pid in point_active]
        active = sum(1 for p in pids if point_active[p])
        row["sources_active"] = f"{active}/{len(all_pids)}"
        row["source_state"] = ("verified" if all_pids and active == len(all_pids) and not row.get("sources_truncated")
                               else "partial" if active else "invalid" if all_pids and len(pids) == len(all_pids) else "unverified")
        row["source_valid"] = active > 0 if pids else None
        if ss.graph_mode == "discovery":
            verified = [pid for pid in pids if point_active[pid]]
            row["evidence"] = [{"point_id": pid, **{key: meta[pid].get(key) for key in
                ("doc_id", "rel_path", "content_version", "chunk_index", "page_idx", "source_locator")}}
                for pid in verified[:4]]
            row["point_ids"] = verified[:4]
            row["sources_truncated"] = bool(row.get("sources_truncated")) or len(verified) > 4
    specs = spec_rows(specs, source_ns=source_ns, limit_hints=ss.spec_hint_limit, point_active=point_active)
    from . import graphwalk

    # The chunks each fact rests on (locators, place string, which chunk holds the value): the caller cites down to
    # the place and reads the original back through them; a failed lookup is only a degraded note, the facts are
    # returned all the same
    if specs:
        t = time.time()
        timeout = _left(ss.channel_timeout, until)
        if timeout <= 0:
            degraded.append("budget: spec evidence skipped")
        else:
            try:
                degraded.extend(store.graph.locate_facts({kb: settings.sources[kb].collection for kb in chosen}, specs, sources, timeout=timeout))
            except Exception as exc:
                degraded.append(f"spec_evidence: {type(exc).__name__}")
        timings["spec_evidence_ms"] = int((time.time() - t) * 1000)
    subjects = list(buckets["keys"]) if buckets and buckets.get("mode") == "subject" else []
    pages = page_rows(pages, subjects=subjects, text_budget_tokens=ss.page_text_tokens, point_active=point_active)[:6]
    if evidence_state != "accepted" and ss.graph_mode != "discovery":
        for row in specs + pages:
            row["state"] = evidence_state
    # The one-hop neighbourhood of the subjects: for the entities the question names (filled up with graph route seeds),
    # a few of their strongest relations each; the caller reads it and decides whether to call the neighbours endpoint.
    # Scoped queries do not carry it (relations have no document information, the same reason the relation table is
    # omitted above); a failure only records a degradation
    neighborhoods: list[dict[str, Any]] = []
    graph_kbs = [kb for kb in chosen if graph_versions.get(kb)]
    if ss.neighborhoods > 0 and graph_kbs and not doc_hint:
        t = time.time()
        image_leads = ss.graph_mode == "neighborhood"
        limit = min(ss.neighborhoods, 2) if image_leads else ss.neighborhoods
        options = {}
        if image_leads:
            options = {"per_entity": 2, "hit_points": [(r["kb_id"], r["point_id"]) for r in sources
                       if r["role"] == "hit" and r.get("accepted") is True and r["kb_id"] in graph_kbs][:3]}
        timeout = _left(min(ss.channel_timeout, 2.0 if image_leads else NEIGHBORHOOD_TIMEOUT), until)
        if timeout <= 0:
            degraded.append("budget: neighborhoods skipped")
        else:
            try:
                job = _pool(ss).submit(store.graph.neighborhoods, {kb: settings.sources[kb] for kb in graph_kbs},
                                       {kb: str(graph_versions[kb]) for kb in graph_kbs}, question, entities, limit=limit,
                                       timeout=timeout, scope=scope, **options)
                ok, val = _collect({"*": job}, time.time() + timeout)["*"]
            except Exception as exc:
                ok, val = False, exc
            if ok:
                neighborhoods = val
            else:
                degraded.append(f"neighborhoods: {type(val).__name__}")
        timings["neighborhood_ms"] = int((time.time() - t) * 1000)
    graph_degraded = list(degraded) if independent_graph else []
    if independent_graph:
        for row in entities + relations + specs + pages + neighborhoods:
            row["role"] = "discovery"
        degraded = evidence_degraded
        timings["discovery_ms"] = int((time.time() - discovery_started) * 1000)
    rerank_max = max((float(c.get("score_rerank") or 0.0) for c in cands), default=0.0) if reranked else None
    summary = {
        "kbs": chosen, "routing": routing, "identifiers": identifiers, "image_query": image_query,
        "channels": {kb: per_kb[kb]["channels"] for kb in chosen}, "graph_versions": graph_versions,
        "merged": merged_n, "reranked": sum(c.get("score_rerank") is not None or c.get("score_rerank_visual") is not None
                                               for c in cands) if ranked.get("fusion_applied") else (len(cands) if reranked else 0),
        "rerank": rerank_status, "rerank_max": rerank_max, "rerank_floor": ranked.get("floor"), "visual": profile.get("visual"),
        "ranking": ranked.get("ranking"),
        "buckets": buckets, "selection": selection, "downweighted": downweighted,
        "degraded": degraded,
        "evidence_state": evidence_state,
        "graph": {"mode": ss.graph_mode, "degraded": graph_degraded,
                  "state": "disabled" if ss.graph_mode == "off" else ("partial" if graph_degraded else ("ok" if graph_versions else "unavailable")),
                  "versions": graph_versions, "entities": len(entities[:24]), "relationships": len(relations[:24]),
                  "facts": len(specs), "pages": len(pages), "neighborhoods": len(neighborhoods)},
        "low_confidence": bool(degraded) or evidence_state != "accepted",
        "no_relevant_content": (not hits) or evidence_state == "diagnostic",
        "sources": {**src_stats, "page_tokens": sum(int(r.get("_tokens") or 0) for r in pages)},
        "timings_ms": {**timings, "total_ms": int((time.time() - t0) * 1000)},
        "hints": hints or {}, "hints_applied": bool(hint_used), "hints_used": hint_used, "hints_ignored": hint_ignored, "hints_scope": hints_scope,
        # 时间口径:按文档状态排除了几份文档(各库)、来源里有几条非现行文档(回看 / history 时)
        "time": {"mode": scope["mode"], "day": scope["day"], "text_time_filter": "not_applied",
                 "excluded_documents": {kb: len(v) for kb, v in excluded.items() if v}, "non_current_sources": doc_marked},
    }
    if not explain:
        for r in sources:
            r.pop("entities", None); r.pop("relations", None)
    lead_fields = ("role", "point_ids", "sources_truncated", "evidence", "source_state") if ss.graph_mode == "discovery" else ()
    result = {
        "question": question, "kbs": chosen,
        # the knowledge bases' folder names: callers build the cited path as "folder name / rel_path" without
        # another catalog call
        "kb_names": {kb: str(settings.sources[kb].source_root) for kb in chosen if getattr(settings.sources.get(kb), "source_root", None)},
        "sources": sources, "doc_aggs": doc_aggs(sources),
        "entities": numbered(entities[:24], ENTITY_FIELDS + ("kb_id",) + lead_fields),
        "relationships": numbered(relations[:24], RELATION_FIELDS + ("kb_id", "source_id", "target_id") + lead_fields),
        "neighborhoods": numbered(neighborhoods, NEIGHBORHOOD_FIELDS + ("kb_id", "role", "ambiguous", "scope", "graph_version")),
        "specs": numbered(specs, SPEC_FIELDS + ("state", "kb_id", "role")),
        "pages": numbered(pages, PAGE_FIELDS + ("state", "kb_id", "role")),
        "retrieval_summary": summary,
    }
    if ss.graph_mode == "discovery":
        from .evidence import budget_discovery
        leads, budget = budget_discovery(result, ss.graph_context_tokens)
        result.update(leads)
        summary["graph"]["output"] = budget
    if text_profile and ss.graph_mode == "discovery":

        summary["primary_evidence_state"] = evidence_state
        graph_summary = summary["graph"]
        readback = {"status": "disabled", "added": 0, "tokens": 0, "source_numbers": [], "examined": []}
        if graph_readback and with_context and rerank_active(settings, ss):
            started = time.time()
            if started < until:
                job = _pool(ss).submit(store.graph.read_originals, ss, result, scope, doc_hint or {}, until)
                ok, value = _collect({"readback": job}, until)["readback"]
            else:
                ok, value = False, TimeoutError("graph readback deadline reached")
            if ok:
                additional, readback = value
                sources.extend(additional)
                if any(row.get("accepted") for row in additional):
                    summary["evidence_state"] = "accepted"
                    summary["no_relevant_content"] = False
                    summary["low_confidence"] = bool(degraded)
            else:
                readback["status"] = "partial"
                graph_summary["state"] = "partial"
                graph_summary["degraded"].append(f"readback: {type(value).__name__}")
            summary["timings_ms"]["readback_ms"] = int((time.time() - started) * 1000)
        graph_summary["readback"] = readback
        summary["timings_ms"]["total_ms"] = int((time.time() - t0) * 1000)
    return result


def context(kb_id: str, doc_id: str, chunk_from: int, chunk_to: int, *, content_version: str | None = None,
            chunk_revision: str | None = None,
            history: bool = False, as_of: str | None = None) -> dict[str, Any]:
    from kb_pipeline.graph.currency import query_scope

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    if chunk_to < chunk_from or chunk_to - chunk_from > 60:
        raise ValueError("chunk range must be ascending and at most 60 chunks")
    rows = store.chunks.context(settings.sources[kb_id].collection, doc_id=doc_id, chunk_from=chunk_from, chunk_to=chunk_to,
                                  content_version=content_version)
    from .evidence import source_row
    if content_version and not rows:
        from .library import require_document_version
        require_document_version(settings, settings.sources[kb_id], doc_id, content_version)
    if chunk_revision and (not rows or any(r.get("chunk_revision") != chunk_revision for r in rows)):
        from .library import StaleReference
        raise StaleReference("document_chunk_revision_changed: refresh the document reference")

    sources = [source_row(i, {"point_id": r.get("point_id"), "kb_id": kb_id}, r, role="context") for i, r in enumerate(rows, 1)]
    scope = query_scope(history=history, as_of=as_of)
    sources = [row for row in sources if docstatus.allowed(settings, settings.sources[kb_id], row.get("rel_path"), scope)]
    if scope.get("as_of"):
        entries = store.catalog(ttl=ss.catalog_ttl)
        scope["graph_versions"] = {e["kb_id"]: e.get("graph_version") for e in entries}
    sources, time_stats = store.graph.annotate_dates(sources, scope, timeout=ss.channel_timeout)
    # Current/history readback needs the same document metadata as search. Raw
    # chunks often lack doc_date; a metadata failure must not hide the originals.
    missing_dates = [row for row in sources if not row.get("doc_date")]
    if missing_dates and not scope.get("as_of"):
        try:
            versions = {e["kb_id"]: e.get("graph_version") for e in store.catalog(ttl=ss.catalog_ttl)}
            dates = store.graph.document_dates(missing_dates, versions, timeout=ss.channel_timeout)
            for row in missing_dates:
                date = dates.get((str(row.get("kb_id") or ""), str(row.get("doc_id") or "")))
                if date:
                    row["doc_date"] = date
        except Exception as exc:
            time_stats["degraded"] = f"doc_dates: {type(exc).__name__}"
    root = getattr(settings.sources[kb_id], "source_root", None)
    return {"kb_id": kb_id, "kb_name": str(root) if root else None, "doc_id": doc_id, "sources": sources,
            "time": {"mode": scope["mode"], "day": scope["day"], **time_stats},
            "tokens_total": sum(int(s["token_count"]) for s in sources)}


def image(kb_id: str, point_id: str, *, history: bool = False, as_of: str | None = None) -> dict[str, Any]:
    """Fetch the source image within the same document scope as context."""
    from kb_pipeline.graph.currency import query_scope
    from . import images

    settings, _, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    source = settings.sources[kb_id]
    scope = query_scope(history=history, as_of=as_of)
    payload = store.chunks.image_payload(source.collection, point_id)
    if not docstatus.allowed(settings, source, payload.get("rel_path"), scope):
        raise KeyError("image unavailable in the requested document scope")
    return images.original_image(settings, payload)


def crop(kb_id: str, point_id: str, bbox: list[float], *, pad: int = 16,
         history: bool = False, as_of: str | None = None) -> dict[str, Any]:
    from . import images

    full = image(kb_id, point_id, history=history, as_of=as_of)
    return images.crop_image(full, bbox, pad=pad)


def readable_versions(settings: Settings, versions: dict[str, str] | None) -> dict[str, str]:
    """Stored graph versions a request reads instead of the live ones (a candidate people check before it is
    published, kb_pipeline.graph.candidates): each must be a finished build of that library."""
    if not versions:
        return {}
    from kb_pipeline import db

    out: dict[str, str] = {}
    with db.connect(settings.state_db) as con:
        for kb, version in versions.items():
            if kb not in settings.sources:
                raise KeyError(kb)
            row = db.graph_build_by_version(con, settings.sources[kb].collection, str(version))
            if row is None or str(row["status"]) != "done":
                raise ValueError(f"{kb}: {version} is not a finished graph version")
            out[kb] = str(version)
    return out


def graph_neighbors(kb_id: str, *, entity: str | None = None, entity_id: str | None = None, limit: int = 20,
                    types: list[str] | None = None, direction: str = "both", history: bool = False,
                    as_of: str | None = None, expected_graph_version: str | None = None,
                    read_version: str | None = None) -> dict[str, Any]:
    """图谱邻域(agent 自己走图用):一个实体的一跳关系,带谓语、方向、权重、对端、时间与状态、证据切片;
    默认只给现行的关系(history / as_of 见 currency.query_scope);没开图谱的库按 404 报。"""
    from . import graphwalk

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    if not entity and not entity_id:
        raise ValueError("entity or entity_id is required")
    extra = {"read_version": readable_versions(settings, {kb_id: read_version})[kb_id]} if read_version else {}
    return store.graph.neighbors(settings.sources[kb_id], entity=entity, entity_id=entity_id, limit=limit, types=types, direction=direction,
                               history=history, as_of=as_of, expected_graph_version=expected_graph_version, timeout=ss.channel_timeout,
                               **extra)


def graph_entities(kb_id: str, *, types: list[str] | None = None, uppers: list[str] | None = None, kind: str = "all",
                   name: str | None = None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    """按类型(含子类型)/ 上层类 / 类与实例 / 名字列实体(「全部 / 所有」类问题):带总数与翻页;没开图谱的库按 404 报。"""
    from . import graphwalk

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    return store.graph.entities(settings.sources[kb_id], types=types, uppers=uppers, kind=kind, name=name, limit=limit,
                                   offset=offset, timeout=ss.channel_timeout)


def graph_schema(kb_id: str, *, version: str | None = None, fmt: str = "json") -> dict[str, Any]:
    """这个库的模式(LinkML):默认取建现行这版图用的那个模式版本(之后切换了模式版本、还没重建时,它不是控制台里选中的那个),
    没有图就取选中的;version 指定就取那一个。fmt=json 给解析好的 LinkML,yaml 给原文。另带一份概览(类型的上层类、
    作用域、父类,关系的两端与单值 / 多值)。库里还没有模式版本 → 404。"""
    from kb_pipeline import db, discovery
    from kb_pipeline.ontology import dump_linkml, entry_model, model_summary

    from . import graphwalk

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    if fmt not in ("json", "yaml"):
        raise ValueError("format must be json or yaml")
    with db.connect(settings.state_db) as con:
        cfg = discovery.get_config(con, kb_id)
    versions = [v for v in (cfg.get("graph_schema_versions") or []) if isinstance(v, dict)]
    active = str(cfg.get("graph_schema_active") or "")
    built = None
    if not version:
        try:
            _, stats = store.graph.stats(kb_id, timeout=ss.channel_timeout)
            built = str(stats.get("schema_version_id") or "") or None
        except Exception:
            built = None              # 图库够不着:退回选中的模式版本,不让这一项拖垮
    want = str(version or built or active or "")
    entry = next((v for v in versions if str(v.get("id")) == want), None)
    if entry is None:
        raise KeyError(f"{kb_id} schema version {want or '(none)'}")
    model = entry_model(entry) or {}
    out: dict[str, Any] = {
        "kb_id": kb_id, "kb_name": graphwalk.kb_name(settings.sources[kb_id]), "schema_id": entry.get("id"),
        "active_schema_id": active or None, "graph_schema_id": built,
        "origin": entry.get("origin"), "created_at": entry.get("created_at"), "domain": entry.get("domain") or "",
        "persona": entry.get("persona") or "", "summary": model_summary(model),
    }
    if fmt == "yaml":
        out["linkml_yaml"] = dump_linkml(entry.get("linkml") or {})
    else:
        out["linkml"] = entry.get("linkml") or {}
    return out


def graph_stats(kb_id: str) -> dict[str, Any]:
    """现行这版图的统计(导入时算好的):类型覆盖(实体数、文档数、周数、最早 / 最晚)、谓词与端点组合、别名最多的实体、
    兜底关系占比、类型表以外的类型、时间跨度、核心主体、事实的新旧与来源。没开图谱的库按 404 报。"""
    from . import graphwalk

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    gv, stats = store.graph.stats(kb_id, timeout=ss.channel_timeout)
    if not gv:
        raise KeyError(f"{kb_id} has no active graph")
    return {"kb_id": kb_id, "kb_name": graphwalk.kb_name(settings.sources[kb_id]), "graph_version": gv, "stats": stats}


# 来源走每行的 evidence,这里没有检索分;另带挂在哪个实体下、出自哪份文档、概念键(按文档取事实、对冲突组时要用)
FACT_FIELDS = tuple(f for f in SPEC_FIELDS if f not in ("sources", "score")) + ("subject_id", "doc_id", "concept_key")


def graph_facts(kb_id: str, *, subject: str | None = None, subject_id: str | None = None, prop: str | None = None,
                match: str = "auto", doc_id: str | None = None, rel_path: str | None = None, conflict_only: bool = False,
                expected_graph_version: str | None = None, content_version: str | None = None,
                history: bool = False, as_of: str | None = None, limit: int = 50, offset: int = 0,
                read_version: str | None = None) -> dict[str, Any]:
    """按主体 / 属性 / 文档 / 冲突查限定事实:行结构与 /search 的 specs 相同,带总数与翻页;
    主体、属性、文档、conflict_only 至少给一个(什么都不给就是整库的事实,该走翻页更明确的列法)。
    rel_path 经状态库换成 doc_id(图谱里的事实只记 doc_id)。"""
    from . import graphwalk, library

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    doc_id = str(doc_id or "").strip() or None
    # rel_path is normalised the same way as resolve_doc (surrounding whitespace and / removed) before the check: a
    # bare "/" would otherwise become empty and add no condition at all, listing the whole knowledge base
    rel_path = str(rel_path or "").strip().strip("/") or None
    if not (subject or subject_id or str(prop or "").strip() or doc_id or rel_path or conflict_only):
        raise ValueError("subject, subject_id, property, doc_id, rel_path or conflict_only is required")
    doc_id = library.resolve_doc(settings, kb_id, doc_id=doc_id, rel_path=rel_path)
    extra = {"read_version": readable_versions(settings, {kb_id: read_version})[kb_id]} if read_version else {}
    return store.graph.facts(settings.sources[kb_id], subject=subject, subject_id=subject_id, prop=prop, match=match,
                                doc_id=doc_id, conflict_only=conflict_only, history=history, as_of=as_of, limit=limit, offset=offset,
                                fields=FACT_FIELDS, expected_graph_version=expected_graph_version, content_version=content_version, timeout=ss.channel_timeout,
                                **extra)


def graph_pages(kb_id: str, *, kind: str | None = None, title: str | None = None, page_id: str | None = None, entity_id: str | None = None,
                doc_id: str | None = None, rel_path: str | None = None, with_text: bool = True, limit: int = 20,
                offset: int = 0, history: bool = False, as_of: str | None = None) -> dict[str, Any]:
    """The list and full text of compiled pages, filtered by kind / title / page id / entity / document; no page
collection (no graph) is reported as 404, an unreachable main store as 503."""
    from . import graphwalk, library

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    doc_id = library.resolve_doc(settings, kb_id, doc_id=str(doc_id or "").strip() or None, rel_path=rel_path)
    paths = library.doc_paths(settings, kb_id)
    try:
        return store.graph.pages(settings.sources[kb_id], kind=kind, title=title, page_id=page_id, entity_id=entity_id,
                                    doc_id=doc_id, with_text=with_text, limit=limit, offset=offset, paths=paths, history=history, as_of=as_of)
    except (KeyError, ValueError):
        raise
    except Exception as exc:
        raise RetrievalUnavailable(f"qdrant: {_err(exc)}") from exc


def docs(kb_id: str, *, dir: str | None = None, name: str | None = None, include_deleted: bool = False, limit: int = 500,
         offset: int = 0) -> dict[str, Any]:
    """Every document of a knowledge base (the files registered in the state database): path, type, parse state,
    chunk count and the latest unresolved failure, with a total and paging."""
    from . import library

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    return library.list_docs(settings, settings.sources[kb_id], dir=dir, name=name, include_deleted=include_deleted, limit=limit,
                             offset=offset)


def grep(kb_id: str, phrases: list[str], *, fields: list[str] | None = None, rel_paths: list[str] | None = None,
         doc_ids: list[str] | None = None, doc_versions: dict[str, str] | None = None, limit: int = 30, history: bool = False, as_of: str | None = None) -> dict[str, Any]:
    """Literal phrase counts: in how many chunks and which documents each phrase appears, with the first few hits
    and a literal check; an unreachable keyword index is reported as 503."""
    from . import library
    from kb_pipeline.graph import currency

    settings, ss, store = runtime()
    if kb_id not in settings.sources:
        raise KeyError(kb_id)
    if not [p for p in phrases if str(p).strip()]:
        raise ValueError("phrases must not be empty")
    scope = currency.query_scope(history=history, as_of=as_of)
    source = settings.sources[kb_id]
    if docstatus.corrections_of(settings, source).get("errors"):
        raise RetrievalUnavailable("document status rules are unreadable; keyword counts are unavailable")
    # Counts must use the entire exclusion set: unlike ranked search there is
    # no later candidate filter that could repair a truncated exclusion list.
    excluded = docstatus.excluded_paths(settings, source, scope, max_paths=None)
    try:
        result = store.keywords.grep(source, phrases, fields=fields, rel_paths=rel_paths, doc_ids=doc_ids, doc_versions=doc_versions, limit=limit,
                              timeout=ss.channel_timeout, excluded_paths=excluded)
    except (KeyError, ValueError, sqlite3.Error):
        raise                   # state-database errors are not the keyword index's; they go to the common error handling as they are (a lock is reported as 503)
    except Exception as exc:
        raise RetrievalUnavailable(f"opensearch: {_err(exc)}") from exc
    result["time"] = {**scope, "excluded_documents": {kb_id: len(excluded)}}
    for group in result.get("results") or []:
        for row in group.get("hits") or []:
            row["kb_id"] = kb_id
        docstatus.annotate(settings, group.get("hits") or [], scope)
    return result
