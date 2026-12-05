"""Entity graph build orchestration: prepare corpus → extract → merge → write vectors → graph database
import → switch aliases → GC.

Everything runs inside this process; no external indexing subprocess is spawned. Phase markers
(graph_build_phases), same-version resume, the build lock, signal handling, alias switching with rollback,
GC, the rebuild policy and adopt-current all keep their original mechanisms.

Incremental append (incremental=True, 2026-09-05) goes through the same pipeline and likewise produces a
complete new version; it only saves work in three places by leaning on the previous version: extraction is
cached per unit anyway, so only new units are extracted; entity resolution replays the previous version's
same-entity decisions (see the prior argument of resolution.resolve); the vector write reuses the previous
version's vectors for rows whose title/description did not change (see reuse_from in
vectors.write_graph_vectors). A full rebuild (incremental=False) redoes all three, resetting the drift that
appends accumulate; the rebuild policy only takes full versions as its baseline (evaluate_rebuild).

Workspace layout (settings.graph_work_dir, default runtime/graph):
  work/<short>/<version>/manifest.json   size and configuration of the corpus snapshot
  work/<short>/<version>/units.jsonl     extraction units (with text)
  work/<short>/<version>/graph.json      the merged graph (entities / relations / chunk attribution / stats)
  cache/<short>.sqlite                   LLM response cache (shared across versions)
The extraction results themselves live in the state database's graph_extractions table, keyed by
(kb_id, unit_id, fingerprint).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Callable

from .. import db
from ..storage import get_storage
from ..config import Settings
from ..models import KBSource
from ..utils import stable_json_hash
from ..vector.qdrant import (
    ALL_GRAPH_VECTOR_TYPES,
    GRAPH_OPTIONAL_TYPES,
    GRAPH_VECTOR_TYPES,
    LEGACY_GRAPH_VECTOR_TYPES,
    graph_collection_alias,
    graph_collection_name,
    graph_collection_short_name,
    graph_version_timestamp,
    parse_graph_collection_name,
)
from . import failures, prompts, unit_cache
from .corrections import (
    apply_entity_corrections, apply_fact_corrections, apply_relation_corrections, corrections_path,
    load_corrections, mark_document_status, effective_sha, status_fingerprint,
)
from .extract import ExtractionSchema, GraphExtractor
from .llm import ChatClient, LLMCache, LLMCircuitOpen, LLMInputRejected, LLMInterrupted, LLMSpec, cache_count


@dataclass(frozen=True)
class GraphPaths:
    source_short: str
    work_dir: Path
    manifest_file: Path
    units_file: Path
    graph_file: Path
    cache_file: Path

    @property
    def output_dir(self) -> Path:
        # Build records' output_dir has always been the artifact directory; artifacts now live in the workspace
        return self.work_dir


from .lock import GraphBuildLock, build_lock_held, build_lock_path  # noqa: E402  build lock (flock, see lock.py)


def graph_paths(settings: Settings, source: KBSource, graph_version: str | None = None) -> GraphPaths:
    short = graph_collection_short_name(source.collection)
    work = settings.graph_work_dir / "work" / short
    if graph_version:
        work = work / graph_version
    return GraphPaths(
        source_short=short,
        work_dir=work,
        manifest_file=work / "manifest.json",
        units_file=work / "units.jsonl",
        graph_file=work / "graph.json",
        cache_file=settings.graph_work_dir / "cache" / f"{short}.sqlite",
    )


def default_graph_version(source: KBSource) -> str:
    suffix = secrets.token_hex(3)
    return f"{graph_collection_short_name(source.collection)}-{time.strftime('%Y%m%d-%H%M%S')}-{suffix}"


def write_graph_file(path: Path, graph: dict[str, Any]) -> None:
    """graph.json is first written to a temporary file in the same directory and renamed once it is on disk. The
    facts and view-page phases keep writing on top of the merge phase's output; overwritten in place, a process
    killed or a power loss halfway would leave a truncated file while the earlier phases' completion marks
    remain, and every resume would fail to read it."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(graph, ensure_ascii=False))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class GraphBuildInterrupted(RuntimeError):
    """The graph build was interrupted by a signal (e.g. systemctl stop / pause). Inherits RuntimeError so that
    the except Exception in build_graph writes the record as cancelled instead of leaving an orphan row that
    stays running forever."""


class GraphBuildCalledOff(GraphBuildInterrupted):
    """This KB's own switches called the build off (KB turned off, graph turned off, paused); the process did not
    receive a stop signal. The record is written as cancelled all the same; the timer check only skips this KB
    and goes on with the ones after it."""


class GraphUnitsRejected(RuntimeError):
    """The model provider refused some units' input outright (content inspection, input length). The same input to
    the same model gets the same answer, so neither a phase retry nor the next round can help. Zero tolerance (user
    decision 2026-11-26): the phase fails at once without spending its retries, the previous graph version stays
    live, and the way out is another model for this knowledge base or a different input."""


class GraphInputIncomplete(RuntimeError):
    """The frozen chunk ledger does not match the payloads fetched from the main store (missing points, text
    fingerprint mismatch, content version mismatch): this build does not start, the next round retries
    (final review F08)."""


def kb_still_active(settings: Settings, kb_id: str) -> bool:
    """Re-check before publishing that the knowledge base is still enabled (final review F02). A missing registry
    row (test stubs, extra sources) counts as enabled and is not blocked. A read that fails (lock timeout, missing
    table, unreadable database) shows neither and raises RegistryUnreadable: it used to count as enabled, and the
    version went live (C6)."""
    from .schema_flow import RegistryUnreadable

    try:
        with db.connect(settings.state_db) as con:
            row = con.execute("SELECT status FROM kb_sources WHERE kb_id = ?", (kb_id,)).fetchone()
    except Exception as exc:
        raise RegistryUnreadable(kb_id, exc) from exc
    return row is None or str(row["status"]) == "active"


def graph_switched_off(settings: Settings, source: KBSource, *, paused_at_start: bool = False) -> str | None:
    """The current values of this KB's graph switch and pause mark (read fresh from the registry): when the graph
    is turned off or paused, returns the reason, and the build then neither starts nor publishes.
    The source held by the build process was assembled before the run: the run record is only written once the
    lock is taken, so a "Turn off knowledge graph" clicked before that finds no process and only saves the
    configuration; for KBs late in a timer check round, the configuration may have been read hours ago.
    A pause already set when the run started does not count (a manual build from the command line); a KB missing
    from the registry (test stubs, extra sources) is not blocked. A registry that cannot be read raises
    RegistryUnreadable rather than passing for "switched on" (C6)."""
    from .schema_flow import registered_config, reload_source

    config = registered_config(settings, source.kb_id)
    if config is None:
        return None
    now = reload_source(settings, source, config)
    if not now.graph_enabled:
        return "The knowledge graph has been turned off"
    if now.graph_paused and not paused_at_start:
        return "The graph build has been paused"
    return None


def input_drift(ledger: Iterable[dict[str, Any]], payloads: Iterable[Any]) -> dict[str, int]:
    """Check the ledger (active chunks in SQLite) against the payloads fetched from the main store point by point:
    count the points the store did not return, the text fingerprint mismatches and the content version
    mismatches. Old ledgers without text_sha store an empty string, treated as unknown and not compared."""
    by_point = {str(getattr(p, "point_id", "")): p for p in payloads}
    out = {"missing": 0, "text_mismatch": 0, "version_mismatch": 0}
    for c in ledger:
        pid = str(c.get("point_id") or "")
        if not pid:
            continue
        p = by_point.get(pid)
        if p is None:
            out["missing"] += 1
            continue
        want_ver, got_ver = str(c.get("content_version") or ""), str(getattr(p, "content_version", "") or "")
        if want_ver and got_ver and want_ver != got_ver:
            out["version_mismatch"] += 1
        sha = str(c.get("text_sha") or "")
        if sha and db.chunk_text_sha(str(getattr(p, "text", "") or "")) != sha:
            out["text_mismatch"] += 1
    return out


def attribution_texts(ledger: Iterable[dict[str, Any]], payloads: Iterable[Any]) -> tuple[dict[str, str], dict[str, str], int]:
    """Texts and section paths for chunk attribution in the merge phase, keeping only chunks whose text matches
    the frozen chunk ledger; returns (texts, sections, number of mismatched chunks).
    Extraction used the text frozen when the corpus was prepared, but attribution fetches it again from the main
    store in the merge phase: when a file of the same version was re-parsed in between and its text replaced in
    place, matching the new text against the old extraction results would hang entities on unrelated chunks.
    Mismatched chunks take no part in exact attribution -- an entity that matches no chunk of its unit is still
    attributed to the whole unit. Ledger rows without a fingerprint (old ledgers) are not compared."""
    frozen = {str(c.get("point_id") or ""): str(c.get("text_sha") or "") for c in ledger}
    texts: dict[str, str] = {}
    sections: dict[str, str] = {}
    stale = 0
    for c in payloads:
        sha = frozen.get(str(c.point_id), "")
        if sha and db.chunk_text_sha(str(c.text or "")) != sha:
            stale += 1
            continue
        texts[c.point_id] = c.text
        sections[c.point_id] = " > ".join(x for x in c.section_path if x)
    return texts, sections, stale


class NoGraphCorpus(RuntimeError):
    """This knowledge base has no active chunks yet, so there is no corpus for the graph build."""


# ── Model slots ──────────────────────────────────────────────────────────

GRAPH_LLM_STEPS = ("extract", "summarize")
# The model slot owned by the "extract labels now / re-extract" step. Deliberately kept out of GRAPH_LLM_STEPS:
# those two are hard prerequisites of a graph build, while tune is only needed where labels are extracted: the
# console button, a build of a knowledge base without labels, and the re-extraction before a threshold rebuild.
# No slot has a default any more (user decision 2026-11-26): an unset slot is "not selected", even when the
# registry holds a single model. The default name of 2026-09-08 and the lone-model rule of 2026-09-12 sent a
# knowledge base's documents to a model nobody had chosen for it.
GRAPH_TUNE_STEP = "tune"


def build_llm_steps(settings: Settings, source: KBSource) -> tuple[str, ...]:
    """The model slots a full build of this knowledge base needs now: extraction and summaries, plus the label
    model when the build has to extract labels first (no label version to use, see schema_flow). The
    re-extraction before a threshold rebuild is optional and handled by its caller."""
    from .schema_flow import RegistryUnreadable, needs_label_extraction, registered_config

    try:
        config = registered_config(settings, source.kb_id)
    except RegistryUnreadable:
        config = None
    if config is not None and needs_label_extraction(config):
        return GRAPH_LLM_STEPS + (GRAPH_TUNE_STEP,)
    return GRAPH_LLM_STEPS
GRAPH_STEP_LABELS = {
    "extract": "Entity extraction model",
    "summarize": "Description summary model",
    "tune": "Label extraction model",
}


def resolve_llm_specs(settings: Settings, source: KBSource, steps: tuple[str, ...]) -> dict[str, LLMSpec]:
    """Map the model chosen for each step in this KB's graph_llm config to its registry row. A missing one raises,
    and the error must be phrased in plain words (the name of that console field), because this is the preflight
    check before a run starts."""
    from .. import discovery
    from .schema_flow import RegistryUnreadable

    with db.connect(settings.state_db) as con:
        # Read strictly: with no default model any more, a registry row that cannot be decoded must surface as the
        # read failure it is (RegistryUnreadable, C6) and not as "no model selected"; an unregistered source
        # (extra sources, test stubs) has no selection
        try:
            kb_llm = dict(discovery.get_config(con, source.kb_id, strict=True).get("graph_llm") or {})
        except KeyError as exc:
            if exc.args != (source.kb_id,):
                raise RegistryUnreadable(source.kb_id, exc) from exc
            kb_llm = {}
        except Exception as exc:
            raise RegistryUnreadable(source.kb_id, exc) from exc
        specs: dict[str, LLMSpec] = {}
        for step in steps:
            label = GRAPH_STEP_LABELS.get(step, step)
            name = str(kb_llm.get(step) or "").strip()
            if not name:
                raise RuntimeError(
                    f"Knowledge base “{source.source_root}” has no “{label}” selected: "
                    "pick one in the console's Knowledge graph section and click Save"
                )
            row = db.get_llm(con, name)
            if row is None:
                raise RuntimeError(f"“{label}” references model {name!r}, which is not in the registry")
            specs[step] = LLMSpec.from_row(row)
    return specs


def tune_llm_spec(settings: Settings, source: KBSource) -> LLMSpec:
    return resolve_llm_specs(settings, source, (GRAPH_TUNE_STEP,))[GRAPH_TUNE_STEP]


def deterministic_extractor(settings: Settings, source: KBSource, units: list[Any]):
    """This KB's deterministic extractor (code / config / other source files alone, structured markdown added to the
    model's records; routed by file type); the original files are read from the mirror directory."""
    from .deterministic import DeterministicExtractor

    from ..discovery import directory_admitted
    from ..localfs.scanner import inside_boundary

    base = Path(settings.mirror_root) / source.source_root

    def file_for(rel: str) -> Path | None:
        # Checked at every read, not once at construction: the source object may have been loaded before the
        # directory was swapped for a symbolic link (third review, item 2). Only an admitted root is resolved
        # into the boundary, so a refused link's target never becomes it; a file swapped for a link is read
        # as absent.
        if not directory_admitted(Path(settings.mirror_root), str(source.source_root))[0]:
            return None
        path = base / rel
        return path if inside_boundary(path, base.resolve()) else None

    return DeterministicExtractor(units, file_for=file_for, kb_id=source.kb_id)


def extraction_fingerprint(base_fingerprint: str, *, deterministic_units: int,
                           table_profiles: dict[str, Any] | None = None) -> str:
    """抽取结果的缓存指纹:有规则抽取的单元时把规则版本掺进去(规则改了要重算);有按规则建图的表格时
    再掺进表格路线的版本与各表画像(画像变了,哪些单元走规则、行怎么读都变)。都没有的库指纹不变。"""
    from .deterministic import VERSION
    from .tables import VERSION as TABLES_VERSION

    entity_tables = {k: v for k, v in (table_profiles or {}).items() if (v or {}).get("row_type")}
    if not deterministic_units and not entity_tables:
        return base_fingerprint
    raw = f"{base_fingerprint}|{VERSION}" if deterministic_units else base_fingerprint
    if entity_tables:
        raw += f"|{TABLES_VERSION}|{stable_json_hash(entity_tables)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


TABLE_PROFILES_FILE = "tables.json"
PIPELINE_REVISION = "knowledge-foundation-v3"  # Resume guard only; does not invalidate LLM input caches.
# v2 (batch 3): merge and facts phases changed (correction records after resolution, A5, C17(c)): a build stopped
# under the earlier code is not carried on with its merge or facts output
# v3 (F19): structured markdown and web pages go to the model, XML schemas do not: an extraction phase finished
# under the earlier routes lacks the model's rows for the former, so a stopped build re-enters extraction


def table_extractor(units: list[Any], schema: ExtractionSchema, paths: "GraphPaths"):
    """这个库的表格规则抽取器;各表画像在抽取阶段问一次模型后写进工作区(tables.json),后面的阶段直接读。"""
    from .tables import TableExtractor

    tx = TableExtractor(units, schema=schema)
    path = paths.work_dir / TABLE_PROFILES_FILE
    if tx.units and path.exists():
        try:
            tx.load_profiles(json.loads(path.read_text(encoding="utf-8")).get("profiles") or {})
        except ValueError:
            pass
    return tx


def prune_unit_caches(settings: Settings, source: KBSource, units_file: Path) -> dict[str, int]:
    """Prune the two per-unit caches (extraction results, structured facts) against this version's unit table:
    rows of units missing from the table are deleted, rows of units in it are kept whatever their fingerprint."""
    from .units import read_units

    keep_ids = {u.unit_id for u in read_units(units_file)}
    with db.connect(settings.state_db) as con:
        return {
            "extraction_cache_pruned": db.prune_graph_extractions(con, source.kb_id, keep_ids),
            "facts_cache_pruned": db.prune_graph_extractions(con, source.kb_id, keep_ids, table="graph_facts"),
        }


def extraction_schema_for(source: KBSource) -> ExtractionSchema:
    """本库生效的模式 → 抽取用的 schema。没有任何模式版本(归纳失败的空白图)时用 ontology 的兜底模式。"""
    if not source.graph_entity_types:
        from ..ontology import default_model

        fallback = ExtractionSchema.from_model(default_model(), examples=str(getattr(source, "graph_examples", "") or ""))
        return ExtractionSchema(
            entity_types=fallback.entity_types, predicates=tuple(dict(p) for p in (source.graph_predicates or ())) or fallback.predicates,
            language=source.graph_language or "English", parent_types=fallback.parent_types,
            type_definitions=fallback.type_definitions, examples=fallback.examples,
            type_parents=fallback.type_parents, type_scopes=fallback.type_scopes)
    profile = dict(getattr(source, "graph_profile", None) or {})
    return ExtractionSchema(
        entity_types=tuple(source.graph_entity_types),
        predicates=tuple(dict(p) for p in (source.graph_predicates or ())),
        language=source.graph_language or "English",
        parent_types=dict(source.graph_parent_types or {}),
        type_definitions=dict(getattr(source, "graph_type_definitions", None) or {}),
        examples=str(getattr(source, "graph_examples", "") or ""),
        subject_types=tuple(str(t) for t in (profile.get("subject_types") or ())),
        type_parents=dict(getattr(source, "graph_type_parents", None) or {}),
        type_scopes=dict(getattr(source, "graph_type_scopes", None) or {}),
    )


def scenario_profile(source: KBSource) -> dict[str, Any]:
    """This KB's scenario profile (induced in the schema phase, editable in the console): subject types, axis,
    conclusion headings, extension predicates. Missing items fall back to defaults."""
    raw = dict(getattr(source, "graph_profile", None) or {})
    return {
        "subject_types": [str(t) for t in (raw.get("subject_types") or ())],
        "axis": str(raw.get("axis") or "auto"),
        "conclusion_headings": [str(h) for h in (raw.get("conclusion_headings") or ())],
        "boilerplate_headings": [str(h) for h in (raw.get("boilerplate_headings") or ())],
        "listing_headings": [str(h) for h in (raw.get("listing_headings") or ())],
        "type_words": [str(w) for w in (raw.get("type_words") or ())],
        "extension_predicates": [str(p) for p in (raw.get("extension_predicates") or ())],
    }


def prompts_hash() -> str:
    """Hash of the prompt texts themselves (every upper-case string constant in
    prompts.py), not of the file: comments and docstrings there can change
    without invalidating every knowledge base's extraction cache."""
    parts = [f"{name}={value}" for name, value in sorted(vars(prompts).items())
             if name.isupper() and isinstance(value, str)]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def ontology_hash() -> str:
    """固定上层本体里会影响建图的常量(上层类的描述进提示词,默认作用域与事件核心关系决定键与谓词表)。"""
    from .. import ontology

    return stable_json_hash({"uppers": ontology.UPPER_DESCRIPTIONS, "scopes": ontology.DEFAULT_SCOPE,
                             "events": ontology.EVENT_PREDICATES, "inverse": ontology.INVERSE_PREDICATES,
                             "defaults": ontology.DEFAULT_TYPES})[:16]


def graph_cache_fingerprint(settings: Settings, source: KBSource) -> str:
    """Compress the configuration items whose change invalidates the whole extraction cache into one fingerprint:
    the per-step models, the type table, the predicate table, parent types, language, unit size, gleaning rounds
    and the prompt texts. The console compares it with the one recorded when the build started and, on mismatch,
    turns "Resume build" back into "Build / rebuild now". The corpus dimension is tracked separately by
    graph_builds.source_content_hash."""
    from .facts import FACTS_MAX_PER_UNIT

    specs = resolve_llm_specs(settings, source, GRAPH_LLM_STEPS)
    schema = extraction_schema_for(source)
    return stable_json_hash({
        # Version tag of the fingerprint layout. Any change to the constants below invalidates every recorded
        # fingerprint: resume is judged impossible and append is judged "configuration changed", so every
        # graph-enabled knowledge base has to be rebuilt in full. Bump it only together with such a change.
        # 2026-09-29: aligned with the open-source tree (local-graph-3 / entity_graph, prompts hashed by
        # constant instead of by file); the fingerprints recorded on the live builds were relabelled in place
        # because nothing about the extraction inputs changed.
        # 2026-10-24 破坏性改版(八个上层类、LinkML 模式、逐类型作用域、新的实体身份规则):local-graph-4,
        # 旧版本的建图记录一律判为配置已变。
        "v": "local-graph-5",
        "mode": "entity_graph",
        "models": {step: spec.model_id for step, spec in sorted(specs.items())},
        "entity_types": list(schema.entity_types),
        "predicates": [str(p.get("name") or "") for p in schema.predicates],
        # 谓词定义参与指纹计算。描述、端点约束或基数变更后,需重新计算受影响的抽取或统计产物。
        "predicate_defs": [
            {"name": str(p.get("name") or ""), "description": str(p.get("description") or ""),
             "source_parents": sorted(str(x) for x in (p.get("source_parents") or ())),
             "target_parents": sorted(str(x) for x in (p.get("target_parents") or ())),
             "multivalued": p.get("multivalued") is not False,
             # a hard endpoint constraint decides which edges stay in the graph (only where it is set, so the
             # fingerprints of labels without one are as before)
             **({"hard": True} if p.get("hard") else {})}
            for p in sorted(schema.predicates, key=lambda p: str(p.get("name") or ""))
        ],
        "parent_types": dict(schema.parent_types or {}),
        # 类型树与作用域决定实体键(作用域)和端点判定(按祖先),改了实体编号就变
        "type_parents": dict(schema.type_parents or {}),
        "type_scopes": dict(schema.type_scopes or {}),
        "ontology": ontology_hash(),
        "language": source.graph_language or "",
        # 2026-09-07: type definitions, per-KB few-shot examples and the scenario profile all feed the prompt or
        # decide unit classification / axis, so changing them invalidates the cache
        "type_definitions": dict(getattr(source, "graph_type_definitions", None) or {}),
        "examples": hashlib.sha256(str(getattr(source, "graph_examples", "") or "").encode("utf-8")).hexdigest()[:16],
        "profile": scenario_profile(source),
        "unit_chunks": int(source.graph_unit_chunks),
        "max_gleanings": int(source.graph_max_gleanings),
        "facts_max_per_unit": int(FACTS_MAX_PER_UNIT),
        "prompts": prompts_hash(),
        # The embedding model used for graph vectors: switching models at the same dimension means old vectors
        # cannot be reused (the reuse in vectors.py re-checks embed_model on each point as well)
        "embedding": {"model": str(getattr(settings, "embedding_model_id", "") or ""),
                      "dim": int(getattr(settings, "embedding_dim", 0) or 0)},
    })


def _env_flag(name: str) -> bool:
    import os
    return str(os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _unit_list(units: list[Any]) -> str:
    ids = [str(getattr(u, "unit_id", u)) for u in units]
    return ", ".join(ids[:8]) + (" …" if len(ids) > 8 else "")


def rejected_units_error(phase: str, rejected: list[tuple[Any, BaseException]], total: int) -> GraphUnitsRejected:
    docs = sorted({str(getattr(u, "rel_path", "") or "") for u, _ in rejected} - {""})
    return GraphUnitsRejected(
        f"{phase}: the model provider rejected {len(rejected)}/{total} units (content inspection / input length): "
        f"{_unit_list([u for u, _ in rejected])}; the build stops and the previous graph stays live. "
        "Choose another model for this knowledge base, or change the documents concerned"
        + (f" ({len(docs)} documents)" if docs else ""))


def facts_phase_gate(failed: list[tuple[Any, BaseException]], *, incomplete: list[str] | tuple[str, ...] = ()) -> None:
    """Completion condition of the facts phase, zero tolerance (user decision 2026-11-26): the phase is complete
    only when every unit has a complete result. Three ways to fall short:
    - the provider rejected a unit's input (LLMInputRejected): GraphUnitsRejected, which the phase does not retry
      (the same input gets the same answer); these used to be waved through as "a loss inherent to the corpus";
    - a unit failed (malformed JSON, failed call): RuntimeError, so run_phase retries (successful units are cached,
      only the failed ones are called again). Malformed output used to be taken as a "successful empty result"
      (Codex review F03);
    - a unit is known to be incomplete: still cut off after the doubled budget and the split into halves
      (stats partial). Its cached row does not count as done (unit_cache.valid_ids), so a retry really asks again;
      if it stays incomplete the unit is too large for the model's output budget.
    KB_GRAPH_FACTS_PARTIAL_OK no longer accepts a partial release: a deployment that still sets it gets the same
    refusal, and the previous graph keeps serving search. A unit with no facts in it is a complete result."""
    rejected = [(u, err) for u, err in failed if isinstance(err, LLMInputRejected)]
    if rejected:
        raise rejected_units_error("Structured facts", rejected, len(failed) + len(incomplete))
    if failed:
        kinds = "/".join(sorted({type(err).__name__ for _, err in failed}))
        raise RuntimeError(
            f"Structured facts failed for {len(failed)} units ({kinds}): {_unit_list([u for u, _ in failed])}; "
            "successful units are stored and a rerun only redoes the failed ones"
        )
    if incomplete:
        raise RuntimeError(
            f"Structured facts are incomplete for {len(incomplete)} units (still cut off after the doubled budget and "
            f"the split into halves): {_unit_list(list(incomplete))}; a rerun asks them again. If they stay incomplete, "
            "make the graph units smaller"
        )


class _StoppableEmbedder:
    """A wrapper around the embedding client: one bounded group per call, with a stop check between groups. The
    client's retries swallow an interruption that lands inside an HTTP call as an ordinary error, and the
    resolution phase embeds tens of thousands of titles at once; without the checks the process would be killed
    before the embedding finished."""

    def __init__(self, client: Any, check_stop: Callable[[], None]) -> None:
        self.client = client
        self.check_stop = check_stop

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        step = max(1, int(self.client.batch_size)) * max(1, int(getattr(self.client, "concurrency", 1)))
        for start in range(0, len(texts), step):
            self.check_stop()
            vectors.extend(self.client.embed(texts[start:start + step]))
            self.check_stop()
        return vectors


def graph_embedder(settings: Settings, check_stop: Callable[[], None] | None = None):
    """The embedding client for graph builds; the pause between calls and the retry count follow the configuration
    (EMBEDDING_SLEEP_SECONDS / EMBEDDING_RETRY). Not passing them left a configured pause without effect on graph
    builds: a fixed 0.1 s after every call, and with the tens of thousands of calls needed to write graph vectors
    the pauses alone took up most of that phase. With check_stop the stop signal is checked batch by batch (see
    _StoppableEmbedder)."""
    from ..embedding.client import EmbeddingClient

    client = EmbeddingClient(
        base_url=settings.embedding_base_url, api_key=settings.embedding_api_key,
        model_id=settings.embedding_model_id, dim=settings.embedding_dim, batch_size=settings.embedding_batch,
        concurrency=getattr(settings, "embedding_concurrency", 1),
        retry=settings.embedding_retry, sleep_seconds=settings.embedding_sleep_seconds,
    )
    return client if check_stop is None else _StoppableEmbedder(client, check_stop)


def graph_cache_entries(settings: Settings, source_collection: str) -> int:
    """LLM response cache entries accumulated by this KB: a direct measure of how much a resume gets for free."""
    short = graph_collection_short_name(source_collection)
    return cache_count(settings.graph_work_dir / "cache" / f"{short}.sqlite")


# ── Corpus ledger ────────────────────────────────────────────────────────

def active_source_chunks(settings: Settings, source: KBSource) -> list[dict[str, str]]:
    with db.connect(settings.state_db) as con:
        return db.active_chunk_refs(con, source.collection)


def source_snapshot_hash(chunks: list[dict[str, str]]) -> str:
    """Corpus snapshot fingerprint: identity of the active chunks + text fingerprints, independent of order.

    This used to be cached by id(chunks): the cache did not hold the object, so once the list was collected and
    its id reused by a new list, the stale value was returned; it also excluded text_sha, so a text change under
    the same point_id / version left the fingerprint unchanged, giving two different definitions of "same
    content" next to the document delta (which already judges changes by text_sha) (Codex review F04). Sorting
    and hashing a few thousand dicts takes tens of milliseconds, not worth caching."""
    values = [
        {
            "point_id": str(chunk.get("point_id") or ""),
            "chunk_uid": str(chunk.get("chunk_uid") or ""),
            "doc_id": str(chunk.get("doc_id") or ""),
            "content_version": str(chunk.get("content_version") or ""),
            "text_sha": str(chunk.get("text_sha") or ""),
        }
        for chunk in chunks
    ]
    values.sort(key=lambda item: (item["point_id"], item["doc_id"], item["chunk_uid"], item["content_version"], item["text_sha"]))
    return stable_json_hash(values)


def filter_chunk_refs(chunks: list[dict[str, str]], doc_ids: Iterable[str] | None) -> list[dict[str, str]]:
    """Keep only the chunks of these documents (trial build: build one version from a few files to see the effect);
    doc_ids=None means everything."""
    if doc_ids is None:
        return chunks
    wanted = {str(d) for d in doc_ids}

    def doc_of(c: dict[str, str]) -> str:
        return str(c.get("doc_id") or (f"{c.get('kb_id')}:{c.get('file_key')}" if c.get("file_key") else ""))

    return [c for c in chunks if doc_of(c) in wanted]


def prepare_graph_input(settings: Settings, source: KBSource, *, paths: GraphPaths, q: Any = None, storage: Any = None,
                        write_units_file: bool = True, doc_ids: Iterable[str] | None = None) -> tuple[dict[str, Any], list[dict[str, str]], list[Any]]:
    """Graph build input = the active chunk ledger at this moment + extraction units assembled from the chunk
    payloads fetched from the main store. Returns (manifest, chunks, units). With doc_ids, only those documents
    are used (trial build)."""
    from .units import build_units, units_summary, write_units

    with db.connect(settings.state_db) as con:
        chunks = filter_chunk_refs(db.active_chunk_refs(con, source.collection), doc_ids)
    if not chunks:
        raise NoGraphCorpus(
            "This knowledge base has no active chunks (nothing parsed and stored, or everything deactivated / deleted), so there is no corpus to build from. Finish parsing first."
        )
    from .temporal import axis_for_units

    store = storage if storage is not None else get_storage(settings, vector_client=q)
    payloads = store.graph.corpus_payloads(source.collection, chunks)
    drift = input_drift(chunks, payloads)
    if drift["missing"] or drift["text_mismatch"] or drift["version_mismatch"]:
        # Missing points and misaligned text were once skipped silently, with the full ledger recorded as baseline,
        # so the next round saw no input change (final review F08): fail explicitly and let the next round retry
        raise GraphInputIncomplete(
            f"The frozen chunk ledger does not match the main store: {drift['missing']} points missing, "
            f"{drift['text_mismatch']} text fingerprints differ, {drift['version_mismatch']} content versions differ. "
            "This build does not start; the next check retries"
        )
    profile = scenario_profile(source)
    units = build_units(payloads, kb_id=source.kb_id, unit_chunks=source.graph_unit_chunks,
                        conclusion_headings=profile["conclusion_headings"],
                        boilerplate_headings=profile["boilerplate_headings"], listing_headings=profile["listing_headings"])
    if not units:
        raise NoGraphCorpus("The active chunks have no text, nothing to extract from")
    # Document axis value (date / version): taken per the profile's axis, auto prefers a date when present;
    # written into the unit (not into unit_id)
    # the first page without the code examples the parse marked (axis_for_units)
    axes = axis_for_units(units, kind=profile["axis"], chunks=payloads)
    for u in units:
        u.axis = str((axes.get(u.doc_id) or {}).get("value") or "")
        u.doc_date = str((axes.get(u.doc_id) or {}).get("date") or "")
    summary = units_summary(units)
    manifest = {
        "source": "qdrant_chunks",
        "collection": source.collection,
        "kb_id": source.kb_id,
        "source_root": source.source_root,
        "work_dir": str(paths.work_dir),
        "doc_filter": sorted({str(d) for d in doc_ids}) if doc_ids is not None else None,
        "documents": summary["documents"],
        "active_chunks": len(chunks),
        "chunks_with_text": len(payloads),
        "units": summary["units"],
        "units_by_kind": summary["units_by_kind"],
        "unit_chunks": int(source.graph_unit_chunks),
        "max_gleanings": int(source.graph_max_gleanings),
        "avg_unit_chunks": summary["avg_unit_chunks"],
        "avg_unit_tokens": summary["avg_unit_tokens"],
        "max_unit_tokens": summary["max_unit_tokens"],
        "profile": profile,
        "documents_axis": {doc: {"rel_path": next((u.rel_path for u in units if u.doc_id == doc), ""), **ax}
                           for doc, ax in sorted(axes.items())},
    }
    if write_units_file:
        write_units(paths.units_file, units)
        paths.manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest, chunks, units


# ── Phases ───────────────────────────────────────────────────────────────

GRAPH_PHASES: tuple[tuple[str, str], ...] = (
    ("prepare_input", "Preparing corpus"),
    ("extract", "Entity extraction"),
    ("merge", "Merge & resolution"),
    ("facts", "Structured facts"),
    ("compile", "Compiling view pages"),
    ("enrich", "Writing vectors"),
    ("neo4j_import", "Graph database import"),
)
GRAPH_PHASE_LABELS = dict(GRAPH_PHASES)

# Retries for network phases (Qdrant write-back, Neo4j import): exponential backoff, first delay 5s.
_PHASE_RETRY_DEFAULTS = {"retries": 3, "backoff": 5.0}
# The extraction phase tolerates no failed unit (user decision 2026-11-26: zero tolerance; it used to accept 5%).
# Successful units are in graph_extractions, a retry of the phase or the next run only redoes the failed ones.


def _phase_retry_config() -> dict[str, float]:
    cfg: dict[str, float] = dict(_PHASE_RETRY_DEFAULTS)
    for key, env, cast in (("retries", "KB_GRAPH_PHASE_RETRIES", int),
                           ("backoff", "KB_GRAPH_PHASE_BACKOFF_SECONDS", float)):
        raw = os.getenv(env)
        if raw:
            try:
                cfg[key] = cast(raw)
            except ValueError:
                pass
    return cfg


def _run_phase(settings: Settings, *, build_id: str, phase: str, label: str, fn, done: set[str], stage,
               retries: int = 1, backoff: float = 5.0, interrupted: threading.Event | None = None):
    """Run one build phase: skip it if already marked done, otherwise run with backoff retries and write a phase
    marker on completion. Returns fn's return value; None when skipped, in which case the caller rebuilds what it
    needs from the previous artifacts.
    interrupted: the mark set when a stop signal arrives. A signal that lands inside an HTTP call raises an
    interruption that the client's retries swallow or wrap in their own exception type; the mark is not lost, and
    once it is set the phase does not start, is not retried and is not marked done, but ends as interrupted."""
    if phase in done:
        stage(f"{label} (done, skipped)")
        print(f"[graph] phase={phase} skipped: done in a previous run", flush=True)
        return None
    started_at = int(time.time())
    stage(label)
    attempt = 0
    while True:
        attempt += 1
        try:
            if interrupted is not None and interrupted.is_set():
                raise GraphBuildInterrupted("Graph build interrupted by a stop signal")
            out = fn()
            if interrupted is not None and interrupted.is_set():
                # the phase returned normally, so the interruption was swallowed inside: either by a retry (the
                # output is complete) or by a "degrade on error" branch (one route of resolution candidates missing
                # when the vector service is down). There is no telling which, so the phase is not marked done and
                # a resume runs it again
                raise GraphBuildInterrupted("Graph build interrupted by a stop signal")
            break
        except (GraphBuildInterrupted, LLMInterrupted, LLMCircuitOpen, GraphUnitsRejected):
            raise
        except Exception as exc:
            if interrupted is not None and interrupted.is_set():
                raise GraphBuildInterrupted(f"Graph build interrupted by a stop signal ({exc!r})") from exc
            if attempt >= max(1, int(retries)):
                raise
            delay = float(backoff) * (2 ** (attempt - 1))
            print(f"[graph] phase={phase} attempt {attempt} failed: {exc!r}; retrying in {delay:.0f}s", flush=True)
            stage(f"{label} (attempt {attempt} failed, retrying in {delay:.0f}s)")
            time.sleep(delay)
            stage(label)
    with db.connect(settings.state_db) as con:
        db.mark_graph_phase_done(con, build_id, phase, started_at=started_at)
    done.add(phase)
    return out


def _resumable_phases(con, previous, *, settings: Settings, source: KBSource) -> set[str]:
    """When resuming the same version, whether the phases marked last time still count: only if both the config
    fingerprint and the corpus fingerprint are unchanged."""
    build_id = str(previous["graph_build_id"])
    same_config = str(previous["cache_fingerprint"] or "") == graph_cache_fingerprint(settings, source)
    stored_hash = str(previous["source_content_hash"] or "")
    same_corpus = bool(stored_hash) and stored_hash == source_snapshot_hash(db.active_chunk_refs(con, source.collection))
    if same_config and same_corpus:
        try:
            manifest = json.loads(previous["manifest_json"] or "{}")
        except (ValueError, KeyError):
            manifest = {}
        corr = load_corrections(corrections_path(settings, source.kb_id))
        paths = [c.get("rel_path", "") for c in db.active_chunk_refs(con, source.collection)]
        current_status = status_fingerprint(corr, paths, today=time.strftime("%Y-%m-%d"))
        done = set(db.graph_phases_done(con, build_id))
        if manifest.get("pipeline_revision") != PIPELINE_REVISION:
            # Old phase outputs predate the route-specific caches and validity guards.
            # Re-enter extraction: compatible LLM rows are migrated/reused there.
            done &= {"prepare_input"}
            con.execute("DELETE FROM graph_build_phases WHERE graph_build_id=? AND phase != 'prepare_input'", (build_id,))
        elif (manifest.get("corrections_sha", "") != effective_sha(corr)
                or manifest.get("document_status_sha", "") != current_status
                or (manifest.get("temporal_refresh_on") and manifest["temporal_refresh_on"] <= time.strftime("%Y-%m-%d"))):
            # Raw extraction remains reusable; derived identity/facts/pages/publication must rerun.
            done &= {"prepare_input", "extract"}
            con.execute("DELETE FROM graph_build_phases WHERE graph_build_id=? AND phase NOT IN ('prepare_input','extract')", (build_id,))
        return done
    db.clear_graph_phases(con, build_id)
    return set()


class _Progress:
    """Throttle for in-phase progress updates: write stage at most once every 1.5 seconds, the last one always."""

    def __init__(self, stage: Callable[[str], None], interval: float = 1.5) -> None:
        self.stage = stage
        self.interval = interval
        self.last = 0.0
        self.last_head = ""

    def __call__(self, label: str, *, force: bool = False) -> None:
        now = time.time()
        head = re.split(r"\d|\(", label, maxsplit=1)[0].strip()
        if force or head != self.last_head or now - self.last >= self.interval:
            self.last = now
            self.last_head = head
            self.stage(label)


# ── Main flow ────────────────────────────────────────────────────────────

def build_graph(
    settings: Settings,
    *,
    source_key: str,
    source: KBSource,
    graph_version: str | None = None,
    dry_run: bool = False,
    activate_aliases: bool = True,
    allow_existing_graph_version: bool = False,
    run_gc: bool = True,
    doc_ids: Iterable[str] | None = None,
    import_neo4j: bool | None = None,
    incremental: bool = False,
    schema_refresh: dict[str, Any] | None = None,
    candidate: bool = False,
) -> dict[str, Any]:
    """doc_ids: build the graph from these documents only (trial build). A trial build usually pairs with
    activate_aliases=False, run_gc=False, import_neo4j=True: the version goes into Neo4j but aliases are not
    switched and GC leaves it alone; inspect it with graph_query(graph_version=...) and delete it by hand afterwards.
    When import_neo4j is not given it follows activate_aliases (builds that do not switch aliases have never
    imported into Neo4j either).
    incremental: incremental append, with the current version as baseline, resolution replay and vector reuse
    (see the module docstring); refused when the config fingerprint changed.
    schema_refresh: what the label re-extraction before a threshold rebuild did (the new version, or the step it
    failed at and its error), kept in the build record next to the version this build used (B1).
    candidate: a whole-corpus version people check before it is published (graph.candidates): not published, its
    projection imported so search can read it by version, its own correction records applied, and its comparison
    report kept."""
    if candidate:
        if incremental or doc_ids is not None:
            raise ValueError("a candidate is a full build of the whole corpus")
        activate_aliases, import_neo4j, run_gc = False, True, False
    named_version = bool(graph_version)            # a fresh name is made below when none is given
    if not source.graph_enabled:
        if candidate and not dry_run:
            # a candidate that cannot be built goes before any build record, as in the failure path below: kept, its
            # request held its record ids with no candidate to see (2026-12-02 review of batch 12)
            from .candidates import withdraw_request
            withdraw_request(settings, source, graph_version)
        if getattr(settings, "state_db", None):
            # a source assembled from a registry row that cannot be decoded reads as "graph off": say what it is
            from .schema_flow import registered_config

            registered_config(settings, source.kb_id)
        raise ValueError(f"source {source_key!r} has graph_enabled=false")
    from .units import read_units

    # The build lock comes before any preparation (final review F03): it is held during the minutes of automatic
    # label extraction too, so a second "start" is refused right here and the delete-graph / delete-KB probes can
    # see that a build is in progress
    lock = GraphBuildLock(settings) if not dry_run else None
    if lock is not None:
        try:
            lock.acquire()
        except BaseException:
            if candidate:
                from .candidates import withdraw_request
                withdraw_request(settings, source, graph_version)
            raise
    schema_auto: dict[str, Any] | None = None
    paused_at_start = bool(source.graph_paused)

    graph_version = graph_version or default_graph_version(source)
    print(f"[graph] build start kb={source.kb_id}({source.source_root}) version={graph_version} "
          f"kind={'append' if incremental else 'full'} dry_run={dry_run}", flush=True)
    paths = graph_paths(settings, source, graph_version)
    build_id = "dry-run"
    # The intent at start goes into the manifest: of the builds a machine shutdown interrupts, the scheduled check
    # resumes only "whole corpus, publish" ones (sample builds and builds that do not switch aliases are not resumed,
    # see db.interrupted_full_build). On an error the result is written into the manifest as it is, so it carries the
    # intent from the very start
    intent = {"publish": bool(activate_aliases), "full_corpus": doc_ids is None, **({"candidate": True} if candidate else {})}
    result: dict[str, Any] = {"intent": intent}
    input_manifest: dict[str, Any] | None = None
    build_chunks: list[dict[str, str]] = []
    stop_event = threading.Event()
    interrupted = threading.Event()
    received_signals: list[int] = []
    restore_signals = _install_build_signal_handlers(stop_event, interrupted, received_signals)

    def check_stop() -> None:
        # the main thread is mostly blocked in HTTP calls (embedding, writing vectors), where the retries of that
        # layer swallow the interruption the signal raises: check again at each checkpoint
        if interrupted.is_set():
            raise GraphBuildInterrupted("Graph build interrupted by a stop signal")

    def stage(label: str) -> None:
        if dry_run or build_id == "dry-run":
            return
        with db.connect(settings.state_db) as stage_con:
            db.set_graph_build_stage(stage_con, build_id, label)

    try:
        store = get_storage(settings)
        recovered_publish = None
        if not dry_run:
            from .candidates import recover_publish
            recovered_publish = recover_publish(settings, source, store)   # a candidate publish that stopped midway, first
        graph_types = list(GRAPH_VECTOR_TYPES)
        if not allow_existing_graph_version:
            existing = store.graph.vector_collections()
            targets = [graph_collection_name(source.collection, t, graph_version) for t in graph_types]
            collisions = [name for name in targets if name in existing]
            if collisions:
                raise RuntimeError(f"Graph collection(s) already exist for graph_version={graph_version}: {', '.join(collisions)}")

        # Preflight checks go first (before creating the record and workspace): models all set, Neo4j reachable. The
        # label model is resolved where labels are extracted (ensure_schema_before_build); the console's gate and
        # the timer's llm_ready ask for it up front when a build has to extract labels first (F22)
        specs = resolve_llm_specs(settings, source, GRAPH_LLM_STEPS)
        if settings.graph_neo4j_import_after_build and not dry_run:
            try:
                store.graph.check()
            except Exception as exc:
                raise RuntimeError(
                    f"Neo4j is unavailable ({exc.__class__.__name__}); the build does not start so LLM calls are not wasted. "
                    "Fix Neo4j or set GRAPH_NEO4J_IMPORT_AFTER_BUILD=0"
                ) from exc

        db.init_db(settings.state_db)
        corrections_snapshot = load_corrections(corrections_path(settings, source.kb_id))
        if corrections_snapshot.get("errors"):
            raise ValueError("Invalid corrections: " + "; ".join(corrections_snapshot["errors"][:10]))
        official_corrections_sha = effective_sha(corrections_snapshot)
        candidate_records: list[dict[str, Any]] = []
        if candidate:
            # the candidate's own records: in this build only, out of the corrections file until it is published
            from .candidates import candidate_file, overlay_records, with_overlay

            if named_version and not candidate_file(settings, source, graph_version).is_file():
                # The console writes a request whenever it starts a candidate, so a named candidate without one lost
                # it: with a candidate the version GC pruned, or a build that stopped before its record. Built anyway,
                # it would silently carry none of its records (2026-12-02 joint review, round 7)
                raise ValueError(
                    f"candidate {graph_version} has no request (it goes with a candidate the version cleanup prunes, "
                    "or a build that stopped before its record): start the candidate again from the console, or build "
                    "one without records under a fresh name (graph build --candidate without --graph-version)")
            candidate_records = overlay_records(settings, source, graph_version)
            corrections_snapshot = with_overlay(corrections_snapshot, candidate_records)
        corrections_day = time.strftime("%Y-%m-%d")
        # 增量并入的基线:现行版本(最近一次建成、非试建)。配置指纹变了就不能沿用它的抽取与归并。
        base_row = None
        base_graph: dict[str, Any] | None = None
        base_docs: dict[str, set[tuple[str, str]]] = {}
        if incremental:
            with db.connect(settings.state_db) as con:
                base_row = db.latest_successful_graph_build(con, source_key)
                if base_row is None:
                    raise ValueError("This knowledge base has no completed graph yet, so nothing can be appended; run a full build first")
                if str(base_row["cache_fingerprint"] or "") != graph_cache_fingerprint(settings, source):
                    raise ValueError("Model / labels / predicates / unit settings changed; the previous extraction and merge cannot be reused, run a full rebuild")
                base_docs = db.graph_build_doc_chunks(con, str(base_row["graph_build_id"]))
        phases_done: set[str] = set()
        if not dry_run:
            # the run record is written before the slow preparations (automatic label extraction, reading the
            # previous version's graph): "Turn off knowledge graph", "Pause build" and KB deletion all find the
            # process by its running record, and during the minutes of label extraction the lock used to be held
            # without a record, so a build whose graph had been turned off still ran to the end and published
            with db.connect(settings.state_db) as con:
                previous = (db.graph_build_by_version(con, source.collection, graph_version)
                            if allow_existing_graph_version else None)
                if previous is not None:
                    try:
                        result = {**json.loads(previous["manifest_json"] or "{}"), "intent": intent}
                    except (ValueError, TypeError):
                        result = {"intent": intent}
                build_id = db.begin_graph_build(
                    con, source_key=source_key, kb_id=source.kb_id, source_collection=source.collection,
                    graph_version=graph_version, allow_existing=allow_existing_graph_version,
                    cache_fingerprint=graph_cache_fingerprint(settings, source),
                    build_kind="append" if incremental else "full",
                )
                db.update_graph_build_manifest(con, build_id, result)   # Preserve resume evidence even if stopped before preparation.
                # 与改写指纹同一个事务:记录上的指纹换成这次的之后,留下的阶段标记必须是按它核对过的
                if previous is not None:
                    phases_done = _resumable_phases(con, previous, settings=settings, source=source)
            switched_off = graph_switched_off(settings, source, paused_at_start=paused_at_start)
            if switched_off:
                raise GraphBuildCalledOff(f"{switched_off}; this build does not start")
        if base_row is not None:
            base_paths = graph_paths(settings, source, str(base_row["graph_version"]))
            if base_paths.graph_file.exists():
                try:
                    base_graph = json.loads(base_paths.graph_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    base_graph = None
            if base_graph is None:
                print(f"[graph] base workspace {base_paths.graph_file} missing: resolution decisions will be judged afresh", flush=True)
        # Blank graph: with no schema version at all, first extract and activate one label version with default
        # parameters, then build (2026-09-08, the user asked for full automation)
        if not incremental and not dry_run and doc_ids is None:
            from .schema_flow import ensure_schema_before_build, registered_config, schema_missing

            if candidate and schema_missing(registered_config(settings, source.kb_id) or {}):
                # a candidate is checked before it counts: it adopts no labels into the library on its way
                raise ValueError("a candidate needs a label version in effect")
            stage("Preparing labels")
            source, schema_auto = ensure_schema_before_build(settings, source, stop=stop_event)
            check_stop()
            # B1: a full build reuses a label version only when it is complete (an uploaded one by its own rules)
            from .schema_flow import LabelsIncomplete, active_version_problems, registered_config

            problems = active_version_problems(registered_config(settings, source.kb_id) or {})
            if problems:
                raise LabelsIncomplete(problems)
            if schema_auto is not None:
                switched_off = graph_switched_off(settings, source, paused_at_start=paused_at_start)
                if switched_off:
                    raise GraphBuildCalledOff(f"{switched_off}; this build does not start")
                # the record and the phase marks were written under the configuration from before the label
                # extraction: the fingerprint becomes the one with the new labels in effect, and phases finished
                # earlier are not reused
                with db.connect(settings.state_db) as con:
                    con.execute("UPDATE graph_builds SET cache_fingerprint = ? WHERE graph_build_id = ?",
                                (graph_cache_fingerprint(settings, source), build_id))
                    db.clear_graph_phases(con, build_id)
                phases_done = set()
        # The response cache is managed per version: entries hit / written by this build are tagged with the build
        # id, and after a full build the unused ones are deleted (see LLMCache)
        LLMCache.build_tag = build_id if not dry_run else None

        schema = extraction_schema_for(source)
        # The active schema receives a fresh endpoint observation ledger after the build.
        from .schema_flow import active_schema_entry_for

        schema_entry = active_schema_entry_for(settings, source.kb_id) if not dry_run else None
        candidate_meta = None
        if candidate and not dry_run:
            from .candidates import baseline as candidate_baseline

            candidate_meta = candidate_baseline(settings, source, source_key=source_key, schema=schema,
                                                schema_entry=schema_entry, official_sha=official_corrections_sha,
                                                records=candidate_records)
        result = {
            "dry_run": dry_run, "mode": "entity_graph", "source": source_key, "kb_id": source.kb_id,
            "pipeline_revision": PIPELINE_REVISION,
            "schema_version_id": str(schema_entry.get("id")) if schema_entry else None,
            "schema_auto": ({"version_id": schema_auto.get("version_id"), "origin": schema_auto.get("origin")}
                            if schema_auto else None),
            "schema_refresh": schema_refresh,
            # 更正文件(覆盖层)的指纹:只改了更正、语料没变时,增量并入据此判断要重新合并(evaluate_append)
            "corrections_sha": effective_sha(corrections_snapshot),
            "schema_snapshot": dict(schema_entry or {}),
            "source_collection": source.collection, "graph_version": graph_version,
            "graph_build_id": build_id, "resumed_phases": sorted(phases_done),
            "build_kind": "append" if incremental else "full", "intent": intent,
            **({"candidate": candidate_meta} if candidate_meta else {}),
            "base_version": str(base_row["graph_version"]) if base_row is not None else None,
            "paths": {"work_dir": str(paths.work_dir), "output_dir": str(paths.output_dir), "cache_file": str(paths.cache_file)},
            "models": {step: spec.name for step, spec in specs.items()},
            "model_ids": {**{step: spec.model_id for step, spec in specs.items()},
                          "embed_text": settings.embedding_model_id},
            "schema": {
                # 建这一版图用的模式版本:检索服务的 /graph/schema 按它取 LinkML(之后切换了模式版本、还没重建时两者不同)
                "version_id": str(schema_entry.get("id")) if schema_entry else None,
                "entity_types": list(schema.entity_types), "predicates": list(schema.predicate_names),
                "parent_types": dict(schema.parent_types), "language": schema.language,
                "unit_chunks": int(source.graph_unit_chunks), "max_gleanings": int(source.graph_max_gleanings),
            },
            "steps": ["preflight"],
            **({"recovered_publish": recovered_publish} if recovered_publish else {}),
        }

        if not dry_run:
            with db.connect(settings.state_db) as con:
                db.update_graph_build_manifest(con, build_id, result)
        progress = _Progress(stage)
        retry_cfg = _phase_retry_config()

        def run_phase(phase: str, fn, *, retries: int = 1):
            label = GRAPH_PHASE_LABELS[phase]
            if dry_run or build_id == "dry-run":
                return fn()
            return _run_phase(settings, build_id=build_id, phase=phase, label=label, fn=fn,
                              done=phases_done, stage=stage, retries=retries, backoff=retry_cfg["backoff"],
                              interrupted=interrupted)

        def keep_stats_of_failing_phase(key: str, stats: dict[str, Any]) -> None:
            """A phase about to raise keeps its stats in the build record first (A3): _run_phase saves nothing for a
            phase that raises, and the failure counts went with it. Recording only: the failure itself is unchanged,
            and a retry that succeeds replaces these stats."""
            result[key] = {**stats, "aborted": True}
            if dry_run or build_id == "dry-run":
                return
            try:
                with db.connect(settings.state_db) as con:
                    db.update_graph_build_manifest(con, build_id, result)
            except Exception as exc:
                print(f"[graph] could not keep the {key} stats of the failing phase: {exc!r}", flush=True)

        # ── 1. Prepare corpus ──
        def prepare():
            paths.work_dir.mkdir(parents=True, exist_ok=True)
            manifest, chunks, _units = prepare_graph_input(settings, source, paths=paths, storage=store, write_units_file=not dry_run,
                                                          doc_ids=doc_ids)
            if not dry_run:
                with db.connect(settings.state_db) as con:
                    db.replace_graph_build_chunks(con, build_id, chunks)
                    db.record_graph_build_input(con, build_id, input_rows=int(manifest.get("documents") or 0),
                                                chunks=chunks, source_content_hash=source_snapshot_hash(chunks))
            return manifest, chunks

        prepared = run_phase("prepare_input", prepare)
        if prepared is None:
            if not paths.units_file.exists() or not paths.manifest_file.exists():
                # The workspace was garbage-collected: void the markers and prepare again
                phases_done.discard("prepare_input")
                with db.connect(settings.state_db) as con:
                    db.clear_graph_phases(con, build_id)
                phases_done.clear()
                input_manifest, build_chunks = run_phase("prepare_input", prepare)
            else:
                input_manifest = json.loads(paths.manifest_file.read_text(encoding="utf-8"))
                with db.connect(settings.state_db) as con:
                    build_chunks = db.graph_build_chunk_refs(con, build_id)
        else:
            input_manifest, build_chunks = prepared
        result["input"] = input_manifest
        from .governance import context as correction_context
        corrections_snapshot["_context"] = correction_context(schema, read_units(paths.units_file)) if not dry_run else {}
        result["document_status_sha"] = status_fingerprint(corrections_snapshot, [c.get("rel_path", "") for c in build_chunks], today=corrections_day)
        if not dry_run:
            with db.connect(settings.state_db) as con:
                db.update_graph_build_manifest(con, build_id, result)
        result["steps"].append("prepare_input")
        if incremental:
            result["delta"] = document_delta(base_docs, build_chunks)
        if dry_run:
            result["steps"].append("dry_run_stop")
            return result

        # ── 2. Extraction ──
        def extract() -> dict[str, Any]:
            units = read_units(paths.units_file)
            cache = LLMCache(paths.cache_file)
            client = ChatClient(specs["extract"], cache=cache, stop=stop_event,
                                timeout=settings.graph_llm_timeout_seconds,
                                circuit_fails=settings.graph_circuit_fails)
            try:
                extractor = GraphExtractor(client, schema, max_gleanings=source.graph_max_gleanings)
                det = deterministic_extractor(settings, source, units)
                det_units = [u for u in units if det.wants(u)]
                # 表格:每张表问一次模型拿画像(是不是实体清单、编号列、名字列、引用列),写进工作区;实体清单按行规则建图
                tables = table_extractor(units, schema, paths)
                if tables.units:
                    from .tables import VERSION as TABLES_VERSION

                    stage(f"表格画像 {len({u.doc_id for u in tables.units})} 份表格文件")
                    tables.profile(client)
                    (paths.work_dir / TABLE_PROFILES_FILE).write_text(json.dumps(
                        {"version": TABLES_VERSION, "profiles": tables.profiles, "stats": tables.stats}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
                det_ids = {u.unit_id for u in det_units}
                table_units = [u for u in units if u.unit_id not in det_ids and tables.wants(u)]
                fingerprint = extractor.fingerprint
                fingerprints = unit_cache.fingerprints(fingerprint, units, det_ids, tables)
                with db.connect(settings.state_db) as con:
                    result.setdefault("cache_fingerprints", {})["extract"] = fingerprints
                    db.update_graph_build_manifest(con, build_id, result)
                    # 坏响应被记成「零实体成功」的行不算缓存,要重抽(终审 F09)
                    unit_cache.migrate_legacy(con, source, graph_cache_fingerprint(settings, source),
                                              {u.unit_id: fingerprint for u in units if fingerprints[u.unit_id] == fingerprint})
                    have = unit_cache.valid_ids(unit_cache.load(con, source.kb_id, fingerprints))
                # 规则抽取(代码 / 结构化 markdown / 配置):不花调用,先算完落库
                det_done = 0
                for unit in det_units:
                    if unit.unit_id in have:
                        continue
                    res = det.extract(unit)
                    with db.connect(settings.state_db) as con:
                        db.save_graph_extraction(
                            con, kb_id=source.kb_id, unit_id=unit.unit_id, fingerprint=fingerprints[unit.unit_id],
                            entities=res.entities, relations=res.relations, model="deterministic", calls=0, stats=res.stats,
                        )
                    det_done += 1
                for unit in table_units:
                    if unit.unit_id in have:
                        continue
                    res = tables.extract(unit)
                    with db.connect(settings.state_db) as con:
                        db.save_graph_extraction(
                            con, kb_id=source.kb_id, unit_id=unit.unit_id, fingerprint=fingerprints[unit.unit_id],
                            entities=res.entities, relations=res.relations, model="table", calls=0, stats=res.stats,
                        )
                    det_done += 1
                det_ids |= {u.unit_id for u in table_units}
                todo = [u for u in units if u.unit_id not in have and u.unit_id not in det_ids]
                cached = len(units) - len(todo) - det_done
                stage(f"Entity extraction {cached}/{len(units)} units (cached {cached})")

                traces: dict[str, dict[str, Any]] = {}

                def work(unit):
                    # A3: note where the unit is, so a failure can be told apart afterwards (recording only)
                    with failures.tracing(traces.setdefault(unit.unit_id, {})):
                        res = extractor.extract(unit)
                        failures.result(entities=len(res.entities), relations=len(res.relations))
                        failures.step("save")
                        with db.connect(settings.state_db) as con:
                            db.save_graph_extraction(
                                con, kb_id=source.kb_id, unit_id=unit.unit_id, fingerprint=fingerprints[unit.unit_id],
                                entities=res.entities, relations=res.relations, model=specs["extract"].model_id,
                                calls=res.calls, stats=res.stats,
                            )
                    return res

                def on_progress(done: int, total: int) -> None:
                    progress(f"Entity extraction {cached + done}/{len(units)} units (cached {cached})", force=done == total)

                try:
                    outcomes = client.run_parallel(todo, work, progress=on_progress)
                except LLMCircuitOpen:
                    # the circuit breaker stops the phase at once, before any stats exist: keep what is known (A3)
                    cut = failures.cut_short(todo, traces, breaker=(LLMCircuitOpen, LLMInterrupted), rejected=LLMInputRejected)
                    keep_stats_of_failing_phase("extract", {"units": len(units), "cached": cached, "abort": "circuit_open", **cut})
                    raise
                failed = [(unit, err) for unit, _, err in outcomes if err is not None]
                # Units the provider rejected for content inspection / length: only a different input would change
                # that, so it is an inherent loss of this corpus, not "extraction is broken"
                rejected = [(unit, err) for unit, err in failed if isinstance(err, LLMInputRejected)]
                broken = [(unit, err) for unit, err in failed if not isinstance(err, LLMInputRejected)]
                per_doc: dict[str, int] = {}
                for unit, _ in failed:
                    per_doc[unit.doc_id] = per_doc.get(unit.doc_id, 0) + 1
                failed_docs = sorted(per_doc)      # docs with failed units: shown on the status card (health check R3)
                for unit, err in broken[:5] + rejected[:5]:
                    print(f"[graph] unit {unit.unit_id} ({unit.rel_path}) failed: {err!r}", flush=True)
                if rejected:
                    print(f"[graph] {len(rejected)} units rejected by the provider (content inspection / length), "
                          f"documents: {sorted({u.rel_path for u, _ in rejected})[:8]}", flush=True)
                extracted = [res for _, res, err in outcomes if err is None and res is not None]
                truncated_units = sum(1 for r in extracted if int(r.stats.get("truncated", 0)) > 0)
                if truncated_units:
                    # Still incomplete at twice the budget: finished records are stored, the rest is lost; record it
                    # in stats instead of pretending completeness
                    print(f"[graph] {truncated_units} units still truncated at {extractor.max_tokens * 2} output tokens; "
                          "records after the cut are lost", flush=True)
                with db.connect(settings.state_db) as con:
                    assets = unit_cache.load(con, source.kb_id, fingerprints)
                    asset_flags = {"truncated": sum(bool(r.get("stats", {}).get("truncated")) for r in assets.values())}
                stats = {
                    "units": len(units), "cached": cached, "extracted": len(extracted),
                    "deterministic_units": len(det_units), "deterministic_routes": dict(det.route_counts),
                    "table_units": len(table_units), "tables": dict(tables.stats),
                    "failed_units": len(failed), "rejected_units": len(rejected), "truncated_units": truncated_units,
                    # where the failed units stopped (first call / a later call of the unit / saving or
                    # post-processing) and what the later failures had already produced (A3)
                    "failures": failures.summarize(failed, traces, rejected=LLMInputRejected),
                    # How many new calls this round got truncated vs how many units in the current cache asset ever
                    # were (the former is 0 when everything hits the cache)
                    "truncated_cached": asset_flags.get("truncated", 0),
                    "failed_documents": failed_docs,
                    "fingerprint": fingerprint, "unit_fingerprints": fingerprints, "llm": dict(client.stats),
                    "new_entities": sum(len(r.entities) for r in extracted),
                    "new_relations": sum(len(r.relations) for r in extracted),
                    # B7: the names the gate refused and the prompt-example leaks dropped while parsing count here too;
                    # they used to stay in each unit's own stats (the merge phase only sees what is left of them)
                    "parse": {
                        k: sum(int(r.stats.get(k, 0)) for r in extracted)
                        for k in ("records", "malformed", "malformed_metadata", "bad_names", "ungrounded", "unknown_types",
                                  "unknown_predicates", "gleanings", "truncated")
                    },
                }
                # Zero tolerance (user decision 2026-11-26): a rejected, failed or known-incomplete unit stops the
                # phase, and the previous graph version keeps serving search
                incomplete = sorted(uid for uid, r in assets.items() if int((r.get("stats") or {}).get("truncated") or 0))
                stats["incomplete_unit_ids"] = incomplete[:50]
                if rejected:
                    keep_stats_of_failing_phase("extract", stats)
                    raise rejected_units_error("Entity extraction", rejected, len(units))
                if broken:
                    keep_stats_of_failing_phase("extract", stats)
                    raise RuntimeError(
                        f"Entity extraction failed for {len(broken)}/{len(units)} units; "
                        f"successful units are stored and a rerun only redoes the failed ones. Last error: {broken[-1][1]!r}"
                    )
                if incomplete:
                    # a cut-off row is not a cached result (unit_cache.valid_ids): the rerun really asks again
                    keep_stats_of_failing_phase("extract", stats)
                    raise RuntimeError(
                        f"Entity extraction is incomplete for {len(incomplete)}/{len(units)} units (still cut off at "
                        f"{extractor.max_tokens * 2} output tokens): {_unit_list(incomplete)}; a rerun asks them again. "
                        "If they stay cut off, make the graph units smaller"
                    )
                with db.connect(settings.state_db) as con:
                    total_entities = sum(len(r.get("entities") or []) for r in unit_cache.load(con, source.kb_id, fingerprints).values())
                # the rules' records of structured markdown are added when the merge reads the rows (F19): they count,
                # as they did when they were stored rows of their own
                total_entities += sum(len(det.extract(u).entities) for u in units if det.adds(u))
                stats["entities_total"] = total_entities
                if total_entities == 0:
                    keep_stats_of_failing_phase("extract", stats)
                    raise RuntimeError("Entity extraction returned nothing: no unit produced any entity; check the model and the type table")
                return stats
            finally:
                cache.close()

        # a failed unit is not stored, so a retry of the phase only calls the failed ones again (zero tolerance has no
        # 5% margin left for a sporadic failure, so the phase gets the same retries as the facts phase)
        extract_stats = run_phase("extract", extract, retries=max(2, int(retry_cfg["retries"])))
        if extract_stats is None:
            # Resume skipped extraction: recompute the summary from the current cache asset (unit count, hits, failed,
            # truncated) instead of leaving a bare "skipped" that turns the status card's failed-extraction count
            # into null (Codex 2026-09-14 O01)
            extract_stats = {"skipped": True, "reason": "done in a previous run"}
            try:
                extract_stats.update(_cached_extract_summary(settings, source, schema, specs, paths))
            except Exception as exc:
                extract_stats["summary_error"] = repr(exc)
        result["extract"] = extract_stats
        result["steps"].append("extract")

        # ── 3. Merge / resolution / summaries / weights / attribution ──
        def merge() -> dict[str, Any]:
            from .merge import attribute_mentions, combine_unit_kind, compute_weights, merge_extractions
            from .resolution import resolve as resolve_entities
            from .summarize import summarize_rows

            from .deterministic import TYPES as DET_TYPES, UPPER as DET_UPPER

            units = read_units(paths.units_file)
            units_by_id = {u.unit_id: u for u in units}
            det = deterministic_extractor(settings, source, units)
            det_count = sum(1 for u in units if det.uses_rules(u))
            extractor = GraphExtractor(ChatClient(specs["extract"], cache=LLMCache(None)), schema,
                                       max_gleanings=source.graph_max_gleanings)
            fingerprint = extractor.fingerprint
            fingerprints = unit_cache.fingerprints(fingerprint, units, {u.unit_id for u in units if det.wants(u)},
                                                   table_extractor(units, schema, paths))
            with db.connect(settings.state_db) as con:
                rows = unit_cache.load(con, source.kb_id, fingerprints)
            # F19: the model read the body of structured markdown; the rule records (document entity, references to
            # files of the KB) are added here, so the stored rows stay the model's own output
            rule_added = {"units": 0, "entities": 0, "relations": 0}
            for u in units:
                if det.adds(u) and u.unit_id in rows:
                    rows[u.unit_id] = det.with_rule_records(u, rows[u.unit_id])
                    added = rows[u.unit_id]["stats"]["rule_records"]
                    rule_added["units"] += 1
                    rule_added["entities"] += added["entities"]
                    rule_added["relations"] += added["relations"]
            # 已缓存的抽取结果同样过名字闸门与接地过滤(2026-09-12):规则改了不必重抽,归并前就地清
            from .extract import entity_key, entity_name_ok, ground_records, prompt_example_names

            example_names = prompt_example_names(schema)
            gate_dropped = ungrounded_dropped = 0
            for u in units:
                row = rows.get(u.unit_id)
                if not row:
                    continue
                # a document-type entity's name is its title (F7): long, or a question, it still passes
                ents = [x for x in (row.get("entities") or []) if x.get("exact") or entity_name_ok(
                    str(x.get("name") or ""), document="document" in schema.type_path(str(x.get("type") or "")))]
                bad = {entity_key(str(x.get("name") or "")) for x in (row.get("entities") or [])} - {entity_key(str(x.get("name") or "")) for x in ents}
                rels = [r for r in (row.get("relations") or [])
                        if entity_key(str(r.get("source") or "")) not in bad and entity_key(str(r.get("target") or "")) not in bad]
                gate_dropped += len(bad)
                context = "\n".join([u.text or "", u.document_label or "", u.section_label or "", u.rel_path or ""])
                ents, rels, n = ground_records(ents, rels, context=context, example_names=example_names)
                ungrounded_dropped += n
                row["entities"], row["relations"] = ents, rels
            # Unit kind = structural rules combined with the model's judgement (stats.unit_kind of the extraction);
            # goes into graph.json for Neo4j and recall
            def _verdict(u):
                stats_of = (rows.get(u.unit_id) or {}).get("stats") or {}
                return combine_unit_kind(u.kind, stats_of.get("unit_kind"), weak=bool(getattr(u, "kind_weak", False)),
                                         explicit=bool(stats_of.get("unit_kind_explicit")))

            unit_kinds = {u.unit_id: _verdict(u) for u in units}
            # the rule records added to structured markdown keep the kind a rule row had (no verdict of the model)
            rule_kinds = {u.unit_id: combine_unit_kind(u.kind, "body", weak=bool(getattr(u, "kind_weak", False)))
                          for u in units if det.adds(u)}
            # 上层本体:模式版本展开出来的父类表就是八个上层类之一(ontology.expand_model),规则抽取的类型
            # 只用于规则抽取出来的实体(exact_types),不覆盖模式里的同名类型
            upper_parents = {t: str(schema.parent_types.get(t) or "entity") for t in schema.entity_types}
            merge_types = tuple(schema.entity_types) + (DET_TYPES if det_count else ())
            # the label set's ends only: a rule edge is exempt by its origin (rule_edge), so the rule route's ends, which
            # used to override the label set's, checked nothing but the model's edges, and only in libraries that had
            # code, configuration or structured markdown (2026-12-02 joint review, item 7)
            merge_ends = schema.allowed_ends()
            merged = merge_extractions(units, rows, entity_types=merge_types,
                                       upper_parents=dict(schema.parent_types or upper_parents),
                                       type_parents=dict(schema.type_parents or {}),
                                       type_scopes=dict(schema.type_scopes or {}),
                                       allowed_ends=merge_ends, unit_kinds=unit_kinds,
                                       exact_types=dict(DET_UPPER) if det_count else None,
                                       rule_unit_kinds=rule_kinds or None,
                                       rule_units=[u.unit_id for u in units if det.wants(u)])
            entities, relations = merged["entities"], merged["relations"]
            # 正文或别的表里直接写编号的提及并到带这个编号的实体上(全库只有一个实体带这个编号才并)
            from .merge import link_external_ids

            entities, relations, link_stats = link_external_ids(entities, relations)
            merged["stats"].update(link_stats)
            if rule_added["units"]:
                merged["stats"]["rule_records_added"] = rule_added
            # 更正文件(覆盖层):删实体、指定类型、补别名、强制合并;禁止合并的对交给归并守住
            corr = corrections_snapshot
            from .governance import apply_records, reset_state

            reset_state(corr)            # a retried merge counts its own outcomes, not the failed attempt's
            entities, relations, corr_stats, forbidden = apply_entity_corrections(
                entities, relations, corr, known_types=schema.entity_types,
                upper_of=lambda t: schema.type_path(t)[-1], path_of=schema.type_path)
            merged["stats"]["corrections"] = {**corr_stats, "sha": corr.get("sha", ""), "errors": list(corr.get("errors") or [])[:20],
                                              "forbidden_pairs": len(forbidden)}
            if corr.get("errors"):
                print(f"[graph] corrections file has {len(corr['errors'])} problems: {corr['errors'][:3]}", flush=True)
            merged["stats"]["bad_name_dropped"] = gate_dropped
            merged["stats"]["ungrounded_dropped"] = ungrounded_dropped
            if gate_dropped or ungrounded_dropped:
                print(f"[graph] pre-merge cleanup: {gate_dropped} malformed names, {ungrounded_dropped} prompt-example leaks dropped", flush=True)
            stats: dict[str, Any] = {"merge": merged["stats"], "fingerprint": fingerprint, "upper_parents": upper_parents}
            kind_counts: dict[str, int] = {}
            for kind in unit_kinds.values():
                kind_counts[kind] = kind_counts.get(kind, 0) + 1
            stats["units_by_kind"] = kind_counts
            if not entities:
                raise RuntimeError("No entities left after merging")
            cache = LLMCache(paths.cache_file)
            client = ChatClient(specs["summarize"], cache=cache, stop=stop_event,
                                timeout=settings.graph_llm_timeout_seconds,
                                circuit_fails=settings.graph_circuit_fails)
            embedder = graph_embedder(settings, check_stop)
            try:
                stage("Entity resolution")
                # Incremental append: replay the last version's decisions, judge only pairs involving new entities
                prior = None
                if incremental and base_graph is not None:
                    prior = {"map": base_graph.get("resolution_map") or {}, "judged": base_graph.get("resolution_judged") or [],
                             "rejected": base_graph.get("resolution_rejected") or [],
                             "held_apart": base_graph.get("resolution_held_apart") or []}
                entities, relations, res_stats = resolve_entities(
                    client, entities, relations,
                    progress=lambda d, t: progress(f"Entity resolution {d}/{t} batches", force=d == t),
                    embed=embedder.embed, prior=prior,
                    type_words=((input_manifest or {}).get("profile") or scenario_profile(source)).get("type_words") or (),
                    forbidden=forbidden)
                # The corrections file's reject / types / aliases rules and the correction records act on the
                # merged entities (C8(a)(b)); a corrected type is what the relations' endpoint check reads from then on
                from .corrections import apply_entity_rules

                entities, relations, rule_stats = apply_entity_rules(
                    entities, relations, corr, known_types=schema.entity_types,
                    upper_of=lambda t: schema.type_path(t)[-1], path_of=schema.type_path)
                corr_counts = stats["merge"]["corrections"]
                for k in ("rejected_entities", "retyped", "aliases_added"):
                    corr_counts[k] = int(corr_counts.get(k) or 0) + rule_stats[k]
                for k in ("unknown_names", "unknown_types", "ambiguous_names"):
                    corr_counts[k] = sorted(set(corr_counts.get(k) or []) | set(rule_stats[k]))[:50]
                entities, relations, _, _ = apply_records(
                    entities, relations, [], corr, phase="entity", known_types=schema.entity_types,
                    upper_of=lambda t: schema.type_path(t)[-1], path_of=schema.type_path)
                from .merge import recheck_endpoint_types

                stats["merge"]["corrections"]["endpoint_rechecked"] = recheck_endpoint_types(relations, entities, merge_ends)
                relations, rejected_relations = apply_relation_corrections(relations, entities, corr,
                                                                           allowed_ends=merge_ends, read_back=False)
                stats["merge"]["corrections"]["rejected_relations"] = rejected_relations
                from .merge import exclude_hard_violations

                hard = schema.hard_predicates()
                # checked against the label file's own ends: a code library's rule-route ends for a predicate of the
                # same name must not stand in for them
                relations, excluded_relations = exclude_hard_violations(relations, entities, schema.allowed_ends(), hard)
                if hard:
                    stats["merge"]["hard_excluded"] = len(excluded_relations)
                from .governance import verify
                verify(corr, "relation", relations=relations, excluded=excluded_relations)   # outcomes from the graph as kept
                stats["merge"]["corrections"]["records"] = dict(corr.get("_outcomes") or {})
                skipped = [r for r in corr.get("_skipped_rules") or [] if r["section"] == "relations.reject"]
                if skipped:
                    stats["merge"]["corrections"]["skipped_rules"] = skipped[:50]
                resolution_map = res_stats.pop("_map", {})
                resolution_judged = res_stats.pop("_judged", [])
                resolution_log = res_stats.pop("_log", [])[:5000]
                resolution_rejected = res_stats.pop("_rejected", [])[:1000]
                resolution_held_apart = res_stats.pop("_held_apart", [])
                stats["resolution"] = res_stats
                stage("Description summaries")
                from .current_view import filter_descriptions
                filter_descriptions(entities + relations, corr, today=corrections_day)
                for kept_aside in [*excluded_relations, *(corr.get("_rejected_entities") or [])]:
                    kept_aside.pop("description_also", None)      # only the filter reads it
                stats["summaries"] = {
                    "entities": summarize_rows(
                        client, entities, language=schema.language, name_of=lambda e: str(e.get("title") or ""),
                        progress=lambda d, t: progress(f"Description summaries · entities {d}/{t}", force=d == t)),
                    "relations": summarize_rows(
                        client, relations, language=schema.language,
                        name_of=lambda r: f"{r.get('source')} -> {r.get('target')}",
                        progress=lambda d, t: progress(f"Description summaries · relations {d}/{t}", force=d == t)),
                }
                stats["llm"] = dict(client.stats)
            finally:
                cache.close()
            stage("Computing weights and chunk attribution")
            stats["weights"] = compute_weights(entities, relations, n_units=len(units))
            # 记录来源日期与明确的状态区间,统计单值关系中的多个候选值。
            from .currency import relation_currency

            stats["currency"] = relation_currency(relations, units_by_id, predicates=schema.predicates, entities=entities)
            # 来源文档全都不是现行的关系(被取代 / 归档 / 过了有效期):记 doc_status,检索默认不走它们
            stats["currency"]["non_current_relations"] = mark_document_status(
                relations, corr, rel_of_doc={u.doc_id: u.rel_path for u in units}, today=time.strftime("%Y-%m-%d"))
            payloads = store.graph.corpus_payloads(source.collection, build_chunks)
            chunk_texts, chunk_sections, stale_chunks = attribution_texts(build_chunks, payloads)
            if stale_chunks:
                print(f"[graph] {stale_chunks} chunks changed text since the corpus was frozen; "
                      "their entities are attributed at unit level", flush=True)
            stats["attribution_stale_chunks"] = stale_chunks
            mentions = attribute_mentions(entities, units_by_id, chunk_texts, chunk_sections=chunk_sections)
            documents_axis = dict((input_manifest or {}).get("documents_axis") or {})
            from .corrections import document_status
            for doc, item in documents_axis.items():
                item.update(document_status(str(item.get("rel_path") or ""), corr) or {})
            from .governance import verify_documents
            verify_documents(corr, documents_axis)          # the outcome of each document.status record
            graph = {
                "kb_id": source.kb_id, "graph_version": graph_version, "built_at": int(time.time()),
                "schema": result["schema"], "models": result["models"],
                "profile": dict((input_manifest or {}).get("profile") or scenario_profile(source)),
                "documents": documents_axis,
                "unit_kinds": unit_kinds,
                "entities": entities, "relations": relations, "mentions": mentions,
                # Resolution results, replayed by the next incremental append (merged key → representative key;
                # judged key pairs, including the negative ones)
                "resolution_map": resolution_map, "resolution_judged": resolution_judged,
                "resolution_log": resolution_log,     # each merged pair: origin (auto / lexical / embedding / replay) and basis, for audit
                "resolution_rejected": resolution_rejected,     # model said yes but the polarity rule / recheck blocked it (reason: polarity / recheck)
                # pairs judged the same that a separation holds apart: replayed by the next append (only when any)
                **({"resolution_held_apart": resolution_held_apart} if resolution_held_apart else {}),
                # edges outside a hard endpoint constraint: not in the graph, kept for review with the reason
                **({"excluded_relations": excluded_relations} if excluded_relations else {}),
                "stats": {**stats, "units": len(units), "entities": len(entities), "relations": len(relations),
                          "mentions": len(mentions)},
            }
            from .governance import save_state
            save_state(graph, corrections_snapshot)
            write_graph_file(paths.graph_file, graph)
            return dict(graph["stats"])

        merge_stats = run_phase("merge", merge)
        if merge_stats is None:
            merge_stats = json.loads(paths.graph_file.read_text(encoding="utf-8")).get("stats") or {}
        result["graph"] = merge_stats
        from .governance import restore_state
        if not dry_run:
            restore_state(json.loads(paths.graph_file.read_text(encoding="utf-8")), corrections_snapshot)
        result["steps"].append("merge")

        # ── 3b. Structured facts (table / list units) ──
        def facts() -> dict[str, Any]:
            from .facts import FactExtractor, link_facts, normalize_measurements, unit_subjects, wants_facts, wants_narrative_facts
            from .llm import LLMMalformedResponse

            graph = json.loads(paths.graph_file.read_text(encoding="utf-8"))
            units = read_units(paths.units_file)
            units_by_id = {u.unit_id: u for u in units}
            kinds = {str(k): str(v) for k, v in (graph.get("unit_kinds") or {}).items()}
            det = deterministic_extractor(settings, source, units)
            det_fact_units = [u for u in units if det.route(u) in ("config", "structured_md")]
            det_ids = {u.unit_id for u in det_fact_units}
            # 按规则建图的表格单元:事实也按规则出(每行的属性列),不送模型
            tables = table_extractor(units, schema, paths)
            table_fact_units = [u for u in units if u.unit_id not in det_ids and not det.uses_rules(u) and tables.wants(u)]
            # 走规则抽取的单元(代码、配置、结构化 markdown)一律不送模型抽事实:代码里的正则交替、`str | None`、
            # 测试夹具和提示词示例里的表格会把竖线行占比推过阈值,夹具数据和示例被当成事实发布(2026-09-29 审查)。
            # 结构化 markdown 的正文虽然送模型抽实体(F19),事实照旧只出规则那一份(frontmatter 字段):正文里多是
            # 代码示例和参数样例
            table_ids = {u.unit_id for u in table_fact_units}
            todo_units = [u for u in units if not det.uses_rules(u) and u.unit_id not in table_ids and wants_facts(u, kinds.get(u.unit_id))]
            # 叙述事实按单元内容判定。重新抽取标签会改变整个库的时间轴，不能用它排除叙述段。
            narrative = [u for u in units if not det.uses_rules(u) and u.unit_id not in table_ids
                         and wants_narrative_facts(u, kinds.get(u.unit_id))]
            narrative_ids = {u.unit_id for u in narrative}
            todo_units = todo_units + narrative
            doc_paths = {u.doc_id: u.rel_path for u in units}       # 文档路径可为主体身份提供上下文。
            # 候选主体按单元给:这一段里出现的人员与组织、实体排在整份文档的主要主体前面(长文档一份讲好几样东西)
            subjects = unit_subjects(todo_units, graph.get("entities") or [],
                                     subject_types=(graph.get("profile") or {}).get("subject_types") or (), documents=doc_paths)
            cache = LLMCache(paths.cache_file)
            client = ChatClient(specs["extract"], cache=cache, stop=stop_event,
                                timeout=settings.graph_llm_timeout_seconds,
                                circuit_fails=settings.graph_circuit_fails)
            try:
                extractor = FactExtractor(client)
                fingerprint = extractor.fingerprint
                fingerprints = unit_cache.fingerprints(fingerprint, det_fact_units + table_fact_units + todo_units, det_ids, tables)
                with db.connect(settings.state_db) as con:
                    result.setdefault("cache_fingerprints", {})["facts"] = fingerprints
                    db.update_graph_build_manifest(con, build_id, result)
                    unit_cache.migrate_legacy(con, source, graph_cache_fingerprint(settings, source),
                                              {u.unit_id: fingerprint for u in todo_units}, facts=True)
                    have = unit_cache.valid_ids(unit_cache.load(con, source.kb_id, fingerprints, facts=True), facts=True)
                det_facts_written = 0
                for unit in det_fact_units:
                    if unit.unit_id in have:
                        continue
                    rows_det = det.facts(unit)
                    with db.connect(settings.state_db) as con:
                        db.save_graph_facts(con, kb_id=source.kb_id, unit_id=unit.unit_id, fingerprint=fingerprints[unit.unit_id],
                                            facts=rows_det, model="deterministic", calls=0,
                                            stats={"facts": len(rows_det), "builder": det.route(unit)})
                    det_facts_written += 1
                for unit in table_fact_units:
                    if unit.unit_id in have:
                        continue
                    rows_tab = tables.facts(unit)
                    with db.connect(settings.state_db) as con:
                        db.save_graph_facts(con, kb_id=source.kb_id, unit_id=unit.unit_id, fingerprint=fingerprints[unit.unit_id],
                                            facts=rows_tab, model="table", calls=0, stats={"facts": len(rows_tab), "builder": "table"})
                todo = [u for u in todo_units if u.unit_id not in have]
                cached = len(todo_units) - len(todo)
                stage(f"Structured facts {cached}/{len(todo_units)} table units (cached {cached})")

                traces: dict[str, dict[str, Any]] = {}

                def work(unit):
                    with failures.tracing(traces.setdefault(unit.unit_id, {})):      # A3, as in the entity phase
                        res = extractor.extract(unit, document=unit.rel_path, subjects=subjects.get(unit.unit_id, []),
                                                axis=unit.axis, narrative=unit.unit_id in narrative_ids)
                        failures.result(facts=len(res.facts))
                        failures.step("save")
                        with db.connect(settings.state_db) as con:
                            db.save_graph_facts(con, kb_id=source.kb_id, unit_id=unit.unit_id, fingerprint=fingerprints[unit.unit_id],
                                                facts=res.facts, model=specs["extract"].model_id, calls=res.calls, stats=res.stats)
                    return res

                try:
                    outcomes = client.run_parallel(
                        todo, work,
                        progress=lambda d, t: progress(f"Structured facts {cached + d}/{len(todo_units)} table units (cached {cached})", force=d == t))
                except LLMCircuitOpen:
                    cut = failures.cut_short(todo, traces, breaker=(LLMCircuitOpen, LLMInterrupted), rejected=LLMInputRejected)
                    keep_stats_of_failing_phase("facts", {"units": len(todo_units), "cached": cached, "abort": "circuit_open", **cut})
                    raise
                failed = [(u, err) for u, _, err in outcomes if err is not None]
                for unit, err in failed[:5]:
                    print(f"[graph] facts unit {unit.unit_id} ({unit.rel_path}) failed: {err!r}", flush=True)
                rejected_units = [u.unit_id for u, err in failed if isinstance(err, LLMInputRejected)]
                if rejected_units:
                    print(f"[graph] facts: {len(rejected_units)} units rejected by the provider (content inspection / length); "
                          "the phase fails without retrying them", flush=True)
                malformed_units = [u.unit_id for u, err in failed if isinstance(err, LLMMalformedResponse)]
                fact_units = det_fact_units + table_fact_units + todo_units
                with db.connect(settings.state_db) as con:
                    rows = unit_cache.load(con, source.kb_id, fingerprints, facts=True)
                all_facts: list[dict[str, Any]] = []
                from .facts import apply_unit_quality, fact_id, refresh_numbers, retain_source_time, recover_observation_date
                llm_fact_ids = {u.unit_id for u in todo_units}
                requalified = {"ambiguous": 0, "evidence_conflicts": 0}
                for u in fact_units:
                    unit_facts = list((rows.get(u.unit_id) or {}).get("facts") or [])
                    for f in unit_facts:
                        f["unit_id"] = u.unit_id
                        refresh_numbers(f)            # numbers from the strings, as the current code reads them
                        retain_source_time(f, u)
                        recover_observation_date(f, u.text)
                        if u.unit_id in llm_fact_ids:
                            f["id"] = fact_id(u.unit_id, f)
                    # Cached facts get their quality flags recomputed from the unit's current evidence metadata (Codex
                    # re-review N04): the unit id does not cover that metadata
                    for k, v in apply_unit_quality(unit_facts, u).items():
                        requalified[k] += v
                    all_facts.extend(unit_facts)
                # Resolve identity before removing rejected subjects, so another
                # same-named entity cannot inherit their facts.
                fact_subjects = list(graph.get("entities") or []) + list(corrections_snapshot.get("_rejected_entities") or [])
                link_stats = link_facts(all_facts, fact_subjects, units_by_id=units_by_id)
                rejected_keys = {e["key"] for e in corrections_snapshot.get("_rejected_entities") or []}
                rejected_subject_facts = sum(f.get("subject_key") in rejected_keys for f in all_facts)
                all_facts = [f for f in all_facts if f.get("subject_key") not in rejected_keys]
                from .tables import deduplicate_cells
                all_facts, link_stats["overlapping_cells_merged"] = deduplicate_cells(all_facts)
                # one fact per id (A5), after the cells of overlapping table units are coalesced with their evidence and
                # every fact has its own sources: merged earlier, the second unit's evidence was lost
                from .facts import merge_same_id
                all_facts, link_stats["same_id_merged"] = merge_same_id(all_facts)
                # Measurement facts re-homed (report corpora: measurements under lab sheets / indicators / diagnoses
                # go to the examinee, marker words are split off into flag, period conditions go into the axis)
                measure_stats = normalize_measurements(all_facts, graph.get("entities") or [], units_by_id=units_by_id,
                                                       profile=graph.get("profile") or {}, documents=doc_paths)
                # 更正文件里驳回的事实不进序列、不进对账
                corr = corrections_snapshot
                all_facts, rejected_facts = apply_fact_corrections(all_facts, corr)
                rejected_facts += rejected_subject_facts
                skipped_fact_rules = {json.dumps(r, sort_keys=True, ensure_ascii=False): r
                                      for r in corr.get("_skipped_rules") or [] if r["section"] == "facts.reject"}
                # 事实骨架(方案 5.A):属性概念键(规范化 + 向量近邻 + 判同)与跨文档对账(序列 / 冲突,只标注)
                from .concepts import build_concepts
                from .reconcile import reconcile_facts

                embedder = graph_embedder(settings, check_stop)
                judge = ChatClient(specs["summarize"], cache=cache, stop=stop_event,
                                   timeout=settings.graph_llm_timeout_seconds, workers=1, circuit_fails=settings.graph_circuit_fails)
                stage("Normalizing property concepts")
                concepts, concept_stats = build_concepts(all_facts, embed=embedder.embed, client=judge)
                reconciled = reconcile_facts(all_facts)
                # conflicts a person checked and found not to be one (fact.not_conflict records)
                from .governance import apply_conflict_records
                reconciled["conflicts"], resolved_conflicts = apply_conflict_records(all_facts, reconciled["conflicts"], corr)
                non_current = mark_document_status(all_facts, corr, rel_of_doc=doc_paths, today=time.strftime("%Y-%m-%d"))
                # 写明的一段状态才会过期(主体是事件的、起止相同的不算),检索时止期只对它们算
                from .currency import mark_fact_lapses

                lapsing = mark_fact_lapses(all_facts, graph.get("entities") or [])
                graph["specs"] = all_facts
                graph["concepts"] = concepts
                graph["conflicts"] = reconciled["conflicts"]
                if resolved_conflicts:
                    graph["resolved_conflicts"] = resolved_conflicts
                    reconciled["stats"]["resolved_by_corrections"] = len(resolved_conflicts)
                else:
                    graph.pop("resolved_conflicts", None)
                stats = {
                    "concepts": concept_stats, "reconcile": reconciled["stats"], "measurements": measure_stats,
                    "units": len(todo_units), "deterministic_units": len(det_fact_units), "narrative_units": len(narrative_ids),
                    "table_units": len(table_fact_units), "rejected_by_corrections": rejected_facts, "non_current_facts": non_current,
                    **({"skipped_correction_rules": list(skipped_fact_rules.values())[:50]} if skipped_fact_rules else {}),
                    "lapsing_facts": lapsing,
                    "cached": cached, "extracted": len(todo) - len(failed), "failed_units": len(failed),
                    "failures": failures.summarize(failed, traces, rejected=LLMInputRejected),
                    "facts": len(all_facts), "fingerprint": fingerprint, "unit_fingerprints": fingerprints, "llm": dict(client.stats), **link_stats,
                    # 畸形响应不再落库,所以这里数的是这一轮没抽成的单元(下一轮续跑会重调)
                    "malformed_json": len(malformed_units), "malformed_units": malformed_units[:50],
                    "failed_unit_ids": [u.unit_id for u, _ in failed][:50],
                    "rejected_units": len(rejected_units), "rejected_unit_ids": rejected_units[:50],
                    "truncated_units": [u.unit_id for u in fact_units
                                        if int((rows.get(u.unit_id) or {}).get("stats", {}).get("truncated") or 0)][:50],
                    # Units still incomplete after the split-in-half retry: the build completes as usual but is
                    # published as "facts partially complete", visible on the status card (Codex review F10)
                    "partial_units": [u.unit_id for u in fact_units
                                      if int((rows.get(u.unit_id) or {}).get("stats", {}).get("partial") or 0)][:50],
                    # The sample list keeps 50; totals are recorded separately and used by the status card / API
                    # (Codex 2026-09-13 F05: one evaluation corpus had 160 but reported 50)
                    "partial_units_total": sum(1 for u in fact_units if int((rows.get(u.unit_id) or {}).get("stats", {}).get("partial") or 0)),
                    "truncated_units_total": sum(1 for u in fact_units if int((rows.get(u.unit_id) or {}).get("stats", {}).get("truncated") or 0)),
                    "split_units": sum(1 for u in fact_units if int((rows.get(u.unit_id) or {}).get("stats", {}).get("split") or 0)),
                    "evidence_conflict_facts": sum(1 for f in all_facts if f.get("evidence_conflict")),
                    "requalified": requalified,
                }
                graph.setdefault("stats", {})["facts"] = stats
                from .governance import save_state
                save_state(graph, corrections_snapshot)
                write_graph_file(paths.graph_file, graph)
                if _env_flag("KB_GRAPH_FACTS_PARTIAL_OK"):
                    # the old switch for a partial release: still set in some deployments, it no longer accepts one
                    stats["partial_ok_ignored"] = True
                    print("[graph] KB_GRAPH_FACTS_PARTIAL_OK is set but no longer accepts a partial release "
                          "(zero tolerance): failed or incomplete units still stop the build", flush=True)
                incomplete = [u.unit_id for u in fact_units if int((rows.get(u.unit_id) or {}).get("stats", {}).get("partial") or 0)]
                try:
                    facts_phase_gate(failed, incomplete=incomplete)
                except RuntimeError:
                    keep_stats_of_failing_phase("facts", stats)
                    raise
                return stats
            finally:
                cache.close()

        # Failed units are not stored, so a phase retry only calls them again (on the real box malformed JSON is
        # sporadic, another round usually passes)
        facts_stats = run_phase("facts", facts, retries=max(2, int(retry_cfg["retries"])))
        if facts_stats is None:
            facts_stats = (json.loads(paths.graph_file.read_text(encoding="utf-8")).get("stats") or {}).get("facts") or {"skipped": True}
        result["facts"] = facts_stats
        if not dry_run:
            restore_state(json.loads(paths.graph_file.read_text(encoding="utf-8")), corrections_snapshot)
        result["correction_records"] = dict(corrections_snapshot.get("_outcomes") or {})
        # what each record named and what the finished graph shows for it (read back by the corrections API)
        result["correction_effects"] = dict(corrections_snapshot.get("_effects") or {})
        result["steps"].append("facts")

        # ── 3c. View pages: subject / timeline / source / index (plan 5.C); deterministic projection + subject narration ──
        def compile_views() -> dict[str, Any]:
            from .compile import compile_pages

            graph = json.loads(paths.graph_file.read_text(encoding="utf-8"))
            units = read_units(paths.units_file)
            cache = LLMCache(paths.cache_file)
            client = ChatClient(specs["summarize"], cache=cache, stop=stop_event,
                                timeout=settings.graph_llm_timeout_seconds,
                                circuit_fails=settings.graph_circuit_fails)
            try:
                pages, stats = compile_pages(graph, units, out_dir=paths.work_dir / "wiki", language=schema.language,
                                             client=client, stage=lambda label: progress(label),
                                             narrate=not _env_flag("KB_GRAPH_VIEWS_NO_NARRATE"))
            finally:
                cache.close()
            graph["pages"] = [{k: v for k, v in p.items() if k != "narrate_text"} for p in pages]     # the narration input is not persisted
            graph.setdefault("stats", {})["compile"] = stats
            write_graph_file(paths.graph_file, graph)
            return stats

        compile_stats = run_phase("compile", compile_views, retries=int(retry_cfg["retries"]))
        if compile_stats is None:
            compile_stats = (json.loads(paths.graph_file.read_text(encoding="utf-8")).get("stats") or {}).get("compile") or {"skipped": True}
        result["compile"] = compile_stats
        result["steps"].append("compile")
        from .currency import next_change_day
        compiled_graph = json.loads(paths.graph_file.read_text(encoding="utf-8"))
        result["temporal_refresh_on"] = next_change_day(
            list(compiled_graph.get("specs") or []) + list(compiled_graph.get("relations") or []), today=corrections_day)

        # Compare before publication/GC, including full rebuilds. Never replay an old
        # assertion just because its evidence still exists; report it for inspection.
        from .comparison import compare_graphs, source_snapshot
        result["model_identity"] = {k: {"name": v.name, "model_id": v.model_id, "protocol": v.protocol}
                                    for k, v in specs.items()}
        try:
            with db.connect(settings.state_db) as con:
                prior_build = db.latest_successful_graph_build(con, source_key)
            if prior_build is not None and str(prior_build["graph_version"]) != graph_version:
                prior_paths = graph_paths(settings, source, str(prior_build["graph_version"]))
                if prior_paths.graph_file.exists() and prior_paths.units_file.exists():
                    result["comparison"] = compare_graphs(
                        json.loads(prior_paths.graph_file.read_text()), compiled_graph,
                        before_sources=source_snapshot(read_units(prior_paths.units_file)),
                        after_sources=source_snapshot(read_units(paths.units_file)),
                        before_manifest=json.loads(prior_build["manifest_json"] or "{}"), after_manifest=result)
                else:
                    result["comparison"] = {"after": graph_version, "status": "baseline_unavailable"}
            else:
                result["comparison"] = {"after": graph_version, "status": "no_previous_version"}
        except (OSError, ValueError, TypeError) as exc:
            result["comparison"] = {"after": graph_version, "status": "error", "error": str(exc)}

        # ── 4. Write vectors ──
        def enrich() -> dict[str, Any]:
            graph = json.loads(paths.graph_file.read_text(encoding="utf-8"))
            units_by_id = {u.unit_id: u for u in read_units(paths.units_file)}
            embedder = graph_embedder(settings, check_stop)
            # Incremental append: rows whose title/description is unchanged keep the previous vectors, no re-embedding
            reuse_from = None
            base_version = str(base_row["graph_version"]) if (incremental and base_row is not None) else None
            if base_version:
                reuse_from = {t: graph_collection_name(source.collection, t, base_version) for t in GRAPH_VECTOR_TYPES}
            return store.graph.write_vectors(
                embedder.embed, kb_id=source.kb_id, source_collection=source.collection,
                graph_version=graph_version, bundle=graph, units_by_id=units_by_id,
                vector_size=settings.embedding_dim, stage=lambda label: progress(label),
                reuse_from=reuse_from, base_version=base_version, embed_model=settings.embedding_model_id,
                check_stop=check_stop,
            )

        enrich_result = run_phase("enrich", enrich, retries=int(retry_cfg["retries"]))
        result["enrich"] = enrich_result if enrich_result is not None else {"skipped": True, "reason": "done in a previous run"}
        result["steps"].append("enrich")

        # ── 5. Graph database import ──
        chunks = build_chunks
        should_activate = activate_aliases
        should_import = activate_aliases if import_neo4j is None else bool(import_neo4j)
        active_doc_count = len({c["doc_id"] for c in chunks if c.get("doc_id")})
        input_rows = int((input_manifest or {}).get("documents") or 0)
        if settings.graph_neo4j_import_after_build and should_import:
            content_hash = source_snapshot_hash(chunks)

            def neo4j_import() -> dict[str, Any]:
                return store.graph.import_version(
                    source_key=source_key, source=source, graph_version=graph_version,
                    replace=True, activate=False, dry_run=False, batch_size=settings.graph_neo4j_import_batch_size,
                    build_record={
                        "graph_build_id": build_id, "source_key": source_key, "kb_id": source.kb_id,
                        "source_collection": source.collection, "graph_version": graph_version,
                        "status": "running", "input_rows": input_rows, "active_chunk_count": len(chunks),
                        "active_doc_count": active_doc_count, "source_content_hash": content_hash,
                        "output_dir": str(paths.output_dir),
                    },
                    require_qdrant_aliases=False,
                )

            neo4j_result = run_phase("neo4j_import", neo4j_import, retries=int(retry_cfg["retries"]))
            result["neo4j_import"] = neo4j_result if neo4j_result is not None else {"skipped": True, "reason": "done in a previous run"}
            result["steps"].append("neo4j_import")
        elif settings.graph_neo4j_import_after_build:
            result["neo4j_import"] = {"skipped": True, "reason": "aliases not activated and import_neo4j not requested"}
        else:
            result["neo4j_import"] = {"skipped": True, "reason": "GRAPH_NEO4J_IMPORT_AFTER_BUILD=false"}

        # ── 6. Switch version ──
        check_stop()                 # a stop signal swallowed in the last phase: stop before publishing
        if should_activate:
            live_corrections = load_corrections(corrections_path(settings, source.kb_id))
            live_status = status_fingerprint(live_corrections, [c.get("rel_path", "") for c in build_chunks], today=time.strftime("%Y-%m-%d"))
            if (live_corrections.get("errors") or effective_sha(live_corrections) != result["corrections_sha"]
                    or live_status != result["document_status_sha"]
                    or (result.get("temporal_refresh_on") and result["temporal_refresh_on"] <= time.strftime("%Y-%m-%d"))):
                raise GraphBuildInterrupted("Corrections or effective document status changed during build; resume to refresh derived phases")
            from .schema_flow import RegistryUnreadable

            try:
                if not dry_run and not kb_still_active(settings, source.kb_id):
                    # The KB was turned off during the build (final review F02): this version is not published, the
                    # record says cancelled; cache and artifacts stay so a resume can follow once it is re-enabled
                    raise GraphBuildCalledOff("The knowledge base was turned off during the build; this version is not published")
                switched_off = graph_switched_off(settings, source, paused_at_start=paused_at_start)
            except RegistryUnreadable as exc:
                # Neither "still on" nor "turned off" could be read (C6): the version is held back and the record
                # ends failed -- not cancelled, and nothing claims a pause; the finished phases stay, so a resume
                # publishes it once the state database reads again
                raise RegistryUnreadable(exc.kb_id, exc.cause, outcome="this version is not published; resume the "
                                         "build once the state database can be read") from exc.cause
            if switched_off:
                # the same for a graph turned off or paused: normally the process has already been stopped, and
                # getting here means it was not found at the time
                raise GraphBuildCalledOff(f"{switched_off}; this version is not published")
            stage("Switching version aliases")
            alias_result = store.graph.activate_vectors(source_collection=source.collection, graph_version=graph_version)
            result["qdrant_alias_activation"] = alias_result
            # Aliases left by legacy types (the old pipeline's communities, the removed summary tree) no longer
            # represent the current graph
            result["stale_aliases_dropped"] = store.graph.drop_aliases(source.collection, LEGACY_GRAPH_VECTOR_TYPES)
            result["steps"].append("activate_qdrant_aliases")
            if settings.graph_neo4j_import_after_build:
                try:
                    result["neo4j_activation"] = store.graph.activate(source=source, graph_version=graph_version)
                except Exception:
                    try:
                        store.graph.restore_vectors(alias_result["previous"])
                        result["steps"].append("rollback_qdrant_aliases")
                    except Exception as rollback_exc:
                        result["inconsistent"] = {"qdrant_aliases": "new", "neo4j": "old", "rollback_error": repr(rollback_exc)}
                        result["steps"].append("rollback_failed_INCONSISTENT")
                        print(f"[graph] alias rollback failed; Qdrant and Neo4j versions now disagree: {rollback_exc!r}", flush=True)
                    raise
                result["steps"].append("activate_neo4j")

        # -- 7. Record the success --
        # Once the aliases and Neo4j point at this version it is the live one: record done and commit first, clean
        # up afterwards. The GC (including the grace period for searches in flight) used to run before done was
        # written; a stop during that window recorded the live version as cancelled, the next round redid the
        # work from the old baseline, and with KEEP=1 the old artifacts were already gone, so that append cost
        # about as much as a full rebuild (2026-09-29 audit).
        stage("Done")
        with db.connect(settings.state_db) as con:
            db.finish_graph_build(
                con, build_id, status="done", input_rows=input_rows, active_chunk_count=len(chunks),
                active_doc_count=active_doc_count, source_content_hash=source_snapshot_hash(chunks),
                output_dir=str(paths.output_dir), manifest=result,
            )
        with db.connect(settings.state_db) as con:
            # Record endpoint usage as diagnostics for the next schema extraction;
            # observed frequency never overrides predicate endpoint constraints. Only a published version speaks for
            # the library: a version built not to be published (a candidate, a trial) leaves the account as it was
            if not dry_run and doc_ids is None and schema_entry is not None and should_activate:
                from .schema_flow import record_schema_observation

                observed = ((merge_stats or {}).get("merge") or {}).get("endpoint_observed")
                if observed:
                    try:
                        written = record_schema_observation(con, source.kb_id, version_id=str(schema_entry.get("id")),
                                                            observed=observed, graph_version=graph_version)
                    except Exception as obs_exc:
                        written = False
                        print(f"[graph] schema account write failed: {obs_exc!r}", flush=True)
                    result["schema_observed"] = {
                        "version_id": str(schema_entry.get("id")), "written": bool(written),
                        "predicates": len(observed.get("edges") or {}), "suggested": len(observed.get("suggested") or []),
                    }
                    print(f"[graph] schema account: version={schema_entry.get('id')} written={written} "
                          f"suggested_pairs={len(observed.get('suggested') or [])}", flush=True)
        if should_activate or candidate:
            if should_activate:
                print(f"[graph] build published kb={source.kb_id}({source.source_root}) version={graph_version}", flush=True)
            try:
                from .comparison import save_report
                # a candidate's report is kept too: it is what people check before publishing
                save_report(settings.graph_work_dir / "reports" / paths.source_short,
                            {**result["comparison"], **({"candidate": True} if candidate else {})})
            except OSError as exc:
                result["comparison_write_error"] = str(exc)

        # -- 8. Clean up -- the version is recorded as done: a failing clean-up step only goes into the manifest,
        # a stop signal ends the remaining clean-up, and neither changes the terminal state
        stopped: BaseException | None = None
        try:
            if run_gc and should_activate:
                stage("Cleaning up old versions")
                gc = gc_graph_versions(settings, source, storage=store, graph_version=graph_version,
                                       grace_seconds=int(getattr(settings, "graph_gc_grace_seconds", 0) or 0))
                result.update(gc["result"])
                result["steps"].extend(gc["steps"])
                if gc["errors"]:
                    result["graph_gc_errors"] = gc["errors"]
                    result["graph_gc_error"] = "; ".join(f"{k}: {v}" for k, v in gc["errors"].items())
            # The extraction and facts caches are content-addressed, so rows left by deleted documents or changed
            # text will never hit again; clean them up after a full-corpus build that went live. A build that is not
            # published leaves both caches as the live version needs them (C16(a): it pruned what the live version
            # still used, and discarding the candidate then meant extracting those units again)
            if not dry_run and doc_ids is None and should_activate and paths.units_file.exists():
                pruned = prune_unit_caches(settings, source, paths.units_file)
                result.update(pruned)
                if any(pruned.values()):
                    print(f"[graph] unit caches pruned extraction_rows={pruned['extraction_cache_pruned']} "
                          f"fact_rows={pruned['facts_cache_pruned']} kb={source.kb_id}", flush=True)
            # The response cache is managed per version: after a full build that skipped no phase (a phase skipped
            # by a resume never tags entries; phases_done holds every phase once the run ends, so use resumed_phases
            # as recorded at the start), delete the responses this version did not use; incremental appends never
            # prune, nor does a build that is not published (the live version's responses stay)
            if (not dry_run and doc_ids is None and not incremental and should_activate
                    and not result.get("resumed_phases")):
                llm_cache = LLMCache(paths.cache_file)
                try:
                    result["llm_cache_pruned"] = llm_cache.prune_unused(build_id)
                    result["llm_cache_rows"] = llm_cache.count()
                finally:
                    llm_cache.close()
                print(f"[graph] llm cache pruned rows={result['llm_cache_pruned']} kept={result['llm_cache_rows']} kb={source.kb_id}", flush=True)
        except (GraphBuildInterrupted, LLMInterrupted) as stop_exc:
            stopped = stop_exc
            result["interrupted_during_gc"] = repr(stop_exc)
            print(f"[graph] stopped during clean-up; version {graph_version} is already live and recorded as done: {stop_exc!r}",
                  flush=True)
        except Exception as post_exc:
            result["post_publish_error"] = repr(post_exc)
            print(f"[graph] clean-up after publishing failed (the build stays done): {post_exc!r}", flush=True)
        if not dry_run and build_id != "dry-run":
            try:
                with db.connect(settings.state_db) as con:
                    db.update_graph_build_manifest(con, build_id, result)
                stage("Done")                     # the stage read "Cleaning up old versions" during the GC
            except Exception as manifest_exc:
                print(f"[graph] manifest update failed: {manifest_exc!r}", flush=True)
        print(f"[graph] build done kb={source.kb_id}({source.source_root}) version={graph_version} "
              f"steps={','.join(result.get('steps') or [])}", flush=True)
        if stopped is not None:
            raise stopped        # tells the caller (the check-rebuild loop) to stop instead of building the next base
        return result
    except Exception as exc:
        if result:
            result["error"] = repr(exc)
        # A signal interruption is not a failure: record cancelled, the panel shows "stopped", and the cache and
        # extracted units stay for the next resume.
        # A run that received a stop signal ends as interrupted whatever it raised: the signal may have been wrapped
        # into another exception on its way (client libraries wrap any exception), same rule as _run_phase
        terminal_status = ("cancelled" if isinstance(exc, (GraphBuildInterrupted, LLMInterrupted)) or interrupted.is_set()
                           else "failed")
        if terminal_status == "cancelled" and received_signals and not isinstance(exc, GraphBuildCalledOff):
            # Whether the machine was shutting down when the signal arrived is recorded on the spot: the scheduled
            # check resumes only builds a shutdown stopped (db.interrupted_full_build). The error text cannot tell
            # afterwards -- a person's stop and a shutdown write the same, and a checkpoint re-raising a swallowed
            # signal does not even carry the signal number
            result["stopped_by"] = {"signals": sorted(set(received_signals)), **_shutdown_probe()}
        if candidate and not dry_run and build_id == "dry-run":
            from .candidates import withdraw_request
            try:
                withdraw_request(settings, source, graph_version)
            except Exception as withdraw_exc:
                exc.add_note(f"the candidate request could not be withdrawn: {withdraw_exc!r}")
        if not dry_run and build_id != "dry-run":
            with db.connect(settings.state_db) as con:
                record_build_outcome(
                    con, build_id, status=terminal_status,
                    input_rows=int((input_manifest or {}).get("documents") or 0),
                    active_chunk_count=len(build_chunks),
                    active_doc_count=len({c["doc_id"] for c in build_chunks if c.get("doc_id")}),
                    source_content_hash=source_snapshot_hash(build_chunks) if build_chunks else None,
                    output_dir=str(paths.output_dir), manifest=result, error=repr(exc),
                )
        raise
    finally:
        LLMCache.build_tag = None
        stop_event.set()
        restore_signals()
        if lock is not None:
            lock.release()


def record_build_outcome(con, build_id: str, *, status: str, manifest: dict[str, Any] | None, error: str | None,
                         **counts: Any) -> str:
    """Write the terminal state (failed / cancelled) of a build that raised or was interrupted. When the version
    is already live and recorded as done -- it was the clean-up afterwards that went wrong -- only the manifest
    is updated and the terminal state stays: the aliases and Neo4j point at it, and recording it as cancelled
    would make the next round redo the work from the old baseline. Returns the resulting status."""
    row = con.execute("SELECT status, input_rows, active_chunk_count, active_doc_count, source_content_hash "
                      "FROM graph_builds WHERE graph_build_id = ?", (build_id,)).fetchone()
    if row is not None and str(row["status"]) == "done":
        db.update_graph_build_manifest(con, build_id, manifest)
        return "done"
    if row is not None and not counts.get("source_content_hash"):
        # stopped before the corpus was prepared (blocked by the graph switch at the start, stopped during label
        # extraction): the record keeps the corpus figures it already had. Whether a resume of the same version can
        # reuse the phases the previous run finished is checked against the corpus fingerprint; wiped, every
        # finished phase would run again next time
        counts = {**counts, "input_rows": int(row["input_rows"] or 0),
                  "active_chunk_count": int(row["active_chunk_count"] or 0),
                  "active_doc_count": int(row["active_doc_count"] or 0),
                  "source_content_hash": row["source_content_hash"]}
    db.finish_graph_build(con, build_id, status=status, manifest=manifest, error=error, **counts)
    return status


def _cached_extract_summary(settings: Settings, source: KBSource, schema: ExtractionSchema, specs: dict[str, LLMSpec],
                            paths: GraphPaths) -> dict[str, Any]:
    """When a resume skips the extraction phase, compute an extraction summary from the current cache asset: same
    field names as extract() writes (units / cached / failed_units / failed_documents / truncated_cached /
    fingerprint); extracted and truncated_units count "new calls this round", which is 0 when a resume made none."""
    from .units import read_units

    units = read_units(paths.units_file)
    det = deterministic_extractor(settings, source, units)
    det_units = [u for u in units if det.wants(u)]
    extractor = GraphExtractor(ChatClient(specs["extract"], cache=LLMCache(None)), schema,
                               max_gleanings=source.graph_max_gleanings)
    fingerprint = extractor.fingerprint
    fingerprints = unit_cache.fingerprints(fingerprint, units, {u.unit_id for u in det_units}, table_extractor(units, schema, paths))
    with db.connect(settings.state_db) as con:
        rows = unit_cache.load(con, source.kb_id, fingerprints)
        have = unit_cache.valid_ids(rows)
        flags = {"truncated": sum(bool(r.get("stats", {}).get("truncated")) for r in rows.values())}
    failed = [u for u in units if u.unit_id not in have]
    return {
        "units": len(units), "cached": len(units) - len(failed), "extracted": 0,
        "deterministic_units": len(det_units), "failed_units": len(failed), "rejected_units": 0, "truncated_units": 0,
        "truncated_cached": flags.get("truncated", 0), "failed_documents": sorted({u.doc_id for u in failed}),
        "fingerprint": fingerprint, "unit_fingerprints": fingerprints,
    }


def _prune_graph_workspaces(settings: Settings, source: KBSource, *, keep_version: str, retention_days: int,
                            keep_latest: int | None = None, discard_versions: Iterable[str] = (),
                            protect_versions: Iterable[str] = (), dry_run: bool = False) -> dict[str, Any]:
    """Delete this base's superseded per-version workspace directories with the same rule as the Qdrant /
    Neo4j GC: with ``keep_latest`` the ``keep_version`` (active) directory plus the ``keep_latest - 1`` newest
    other directories are kept unconditionally and everything older is deleted, age plays no part; without
    ``keep_latest`` directories whose mtime is past the retention are deleted. ``keep_version`` is always kept;
    the LLM cache is shared across versions and untouched. Directories are ranked by the timestamp in the
    version id (mtime when the name is not a version id).
    ``discard_versions``: cancelled / failed / rolled-back versions take no keep slot and are deleted outright.
    ``protect_versions``: the version kept for a resume is neither deleted nor counted against the keep window."""
    short = graph_collection_short_name(source.collection)
    cutoff = time.time() - max(1, retention_days) * 86400
    protect = {str(v) for v in protect_versions if str(v)}
    discard = {str(v) for v in discard_versions if str(v)} - {keep_version} - protect
    removed: list[str] = []
    parent = settings.graph_work_dir / "work" / short
    if parent.is_dir():
        dirs: list[tuple[float, float, Path]] = []
        for version_dir in parent.iterdir():
            if not version_dir.is_dir():
                continue
            try:
                mtime = version_dir.stat().st_mtime
            except OSError:
                continue
            stamp = graph_version_timestamp(version_dir.name)
            dirs.append((float(stamp) if stamp is not None else mtime, mtime, version_dir))
        dirs.sort(key=lambda item: -item[0])
        slots: int | None = None
        if keep_latest is not None:
            slots = max(0, int(keep_latest) - (1 if keep_version and (parent / keep_version).is_dir() else 0))
        rank = 0
        for _stamp, mtime, version_dir in dirs:
            if version_dir.name == keep_version or version_dir.name in protect:
                continue
            if version_dir.name in discard:
                if not dry_run:
                    shutil.rmtree(version_dir, ignore_errors=True)
                removed.append(str(version_dir))
                continue
            if slots is not None:
                keep = rank < slots
                rank += 1
            else:
                keep = mtime >= cutoff
            if keep:
                continue
            if not dry_run:
                shutil.rmtree(version_dir, ignore_errors=True)
            removed.append(str(version_dir))
    return {"removed_dirs": removed, "retention_days": retention_days, "keep_latest": keep_latest,
            "discard_versions": sorted(discard), "protect_versions": sorted(protect), "dry_run": dry_run}


def gc_graph_versions(settings: Settings, source: KBSource, *, q: Any = None, storage: Any = None, graph_version: str,
                      keep_latest: int | None = None, discard: set[str] | None = None,
                      protect: set[str] | None = None,
                      grace_seconds: int = 0, dry_run: bool = False) -> dict[str, Any]:
    """One base's version GC, shared by the end of a build, a rollback and the nightly graph-gc: Qdrant
    collections, workspace directories and Neo4j versions are cleaned with the same "graph_version (active)
    plus the keep_latest - 1 newest others" rule, then the build records are pruned. The four steps are
    independent: one failing does not drag the others down (2026-09-13: deleting old Neo4j versions hit the
    transaction memory limit). When ``discard`` is not given it is read from the records (cancelled / failed /
    rolled-back versions).
    ``protect``: the version kept for a resume, neither deleted nor counted against the keep window (given by
    the nightly GC; the end of a build and a rollback do not give it, the newest record is then the successful
    version itself).
    ``grace_seconds``: wait after switching versions so searches still running at the switch finish with the
    old collections before they are deleted.
    A stop signal (GraphBuildInterrupted / LLMInterrupted) is not swallowed as a failed step; it is passed on
    to the caller.
    Returns {"result": per-step results, "steps": step names to record, "errors": failed steps}."""
    store = storage if storage is not None else get_storage(settings, vector_client=q)
    keep = max(1, int(keep_latest if keep_latest is not None else getattr(settings, "graph_gc_keep_versions", 3) or 3))
    result: dict[str, Any] = {}
    steps: list[str] = []
    errors: dict[str, str] = {}

    def gc_step(name: str, fn: Callable[[], Any], *, step: bool = True) -> None:
        try:
            result[name] = fn()
            if step:
                steps.append(name)
        except (GraphBuildInterrupted, LLMInterrupted):
            raise
        except Exception as gc_exc:
            errors[name] = repr(gc_exc)
            print(f"[graph] gc step {name} failed: {gc_exc!r}", flush=True)

    if discard is None:
        discard = set()
        try:
            with db.connect(settings.state_db) as con:
                discard = db.unsuccessful_graph_versions(con, source.kb_id) - {graph_version}
        except Exception as gc_exc:
            errors["discard"] = repr(gc_exc)
    protect = {str(v) for v in (protect or ()) if str(v)} - {graph_version}
    discard = set(discard) - protect
    result["graph_gc_discard"] = sorted(discard)
    if protect:
        result["graph_gc_protect"] = sorted(protect)
        print(f"[graph] gc: resumable versions kept outside the quota: {sorted(protect)}", flush=True)
    if discard:
        print(f"[graph] gc: unsuccessful versions discarded outright: {sorted(discard)}", flush=True)
    if grace_seconds > 0 and not dry_run:
        print(f"[graph] gc: waiting {grace_seconds}s for searches in flight before deleting superseded versions", flush=True)
        time.sleep(grace_seconds)
    # Use the same timestamp fallback as workspace GC for custom build names. Otherwise their vector
    # collections would outlive the workspace and their retained build records could be pruned early.
    version_timestamps: dict[tuple[str, str], int] = {}
    short = graph_collection_short_name(source.collection)
    parent = settings.graph_work_dir / "work" / short
    if parent.is_dir():
        for version_dir in parent.iterdir():
            try:
                if version_dir.is_dir():
                    version_timestamps[(short, version_dir.name)] = int(version_dir.stat().st_mtime)
            except OSError:
                continue
    gc_step("graph_gc", lambda: store.graph.collect_vectors(
        source_collections=[source.collection], retention_days=settings.graph_gc_retention_days, dry_run=dry_run,
        keep_latest=keep, discard_versions=discard, protect_versions=protect, version_timestamps=version_timestamps))
    gc_step("workspace_gc", lambda: _prune_graph_workspaces(
        settings, source, keep_version=graph_version, retention_days=settings.graph_gc_retention_days,
        keep_latest=keep, discard_versions=discard, protect_versions=protect, dry_run=dry_run), step=False)
    if settings.graph_neo4j_import_after_build:
        gc_step("neo4j_graph_gc", lambda: store.graph.collect_versions(
            sources=[source], retention_days=settings.neo4j_graph_retention_days, dry_run=dry_run,
            keep_latest=keep, discard_versions=discard, protect_versions=protect))
    # The kept versions (active, inside the keep window, kept for a resume) keep their records too: the status
    # card still has their sizes and figures after a rollback to them
    kept = {graph_version} | protect | {
        str(r.get("graph_version") or "") for r in (result.get("graph_gc") or {}).get("skipped_collections", [])
        if r.get("reason") in ("aliased", "active_version", "within_keep_latest", "within_retention", "resumable",
                               "unparseable_version_timestamp")}

    def prune_records() -> int:
        if dry_run or errors:
            return 0
        from .candidates import candidate_file, unpublished_candidate
        query = "SELECT graph_version, manifest_json FROM graph_builds WHERE kb_id = ?"
        with db.connect(settings.state_db) as con:
            before = {str(r["graph_version"] or ""): r for r in con.execute(query, (source.kb_id,)).fetchall()}
            pruned = db.prune_graph_builds(con, source.kb_id, keep_versions=kept)
            left = {str(r["graph_version"] or "") for r in con.execute(query, (source.kb_id,)).fetchall()}
        # Committed. An unpublished candidate whose record went takes its request along: kept, its record ids stayed
        # taken with no candidate to see (2026-12-02 joint review, round 6). Only the versions pruned here: a request
        # with no record yet belongs to a candidate build about to start, which reads it. A published candidate's
        # records are in the corrections file; its request stays and keeps their ids reserved
        removed = []
        for version, row in before.items():
            if version and version not in left and unpublished_candidate(row):
                try:
                    path = candidate_file(settings, source, version)
                except ValueError:
                    continue
                if path.exists():
                    path.unlink()
                    removed.append(version)
        if removed:
            result["candidate_requests_removed"] = removed
        return pruned

    gc_step("build_records_pruned", prune_records, step=False)
    return {"result": result, "steps": steps, "errors": errors}


def _shutdown_probe() -> dict[str, Any]:
    """Is the machine shutting down: only the system manager (PID1) reporting stopping counts. PID1 reports stopping as
    soon as the shutdown transaction is queued, before anything is stopped, and the system bus stops after the user
    manager, so the build can still ask it when SIGTERM arrives. The user manager also reports stopping when it alone
    goes down (restart / stop user@, loginctl terminate-user, systemctl --user exit), which is a person stopping
    things, so its state is only recorded for reference. When nothing can be asked (no systemd, a timeout) the answer
    is "not shutting down" -- better not to resume on its own. is-system-running exits 0 only when running and prints
    the other states all the same, so only the output is read, not the exit code."""
    if os.getenv("KB_RUNTIME") == "container":
        from kb_runtime.queue import state_dir
        return {"system_state": {"runtime": "container"}, "shutdown": (state_dir() / "container-stopping").exists()}
    states: dict[str, str] = {}
    for scope, cmd in (("user", ["systemctl", "--user", "is-system-running"]),
                       ("system", ["systemctl", "is-system-running"])):
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
            states[scope] = (done.stdout or "").strip() or f"exit {done.returncode}"
        except Exception as exc:
            states[scope] = type(exc).__name__
    return {"system_state": states, "shutdown": states.get("system") == "stopping"}


def _install_build_signal_handlers(stop_event: threading.Event | None = None,
                                   interrupted: threading.Event | None = None,
                                   received: list[int] | None = None):
    """Turn SIGTERM/SIGINT into an exception handled by build_graph's failure path; also set the stop event so
    worker threads waiting on the LLM exit as soon as possible. Returns a function that restores the original
    handlers.
    interrupted is set only here (stop is also set by a circuit break or a thread-pool error): when the raised
    exception is swallowed on its way, the checkpoints recognise the stop signal by it.
    received records which signals arrived: an exception swallowed on its way and re-raised by a checkpoint does
    not carry the signal number."""
    def handler(signum, _frame):
        if received is not None:
            received.append(int(signum))
        if interrupted is not None:
            interrupted.set()
        if stop_event is not None:
            stop_event.set()
        raise GraphBuildInterrupted(f"Graph build interrupted by signal {signum}")

    previous: dict[int, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            previous[sig] = signal.signal(sig, handler)
        except (ValueError, OSError):  # cannot register outside the main thread
            pass

    def restore() -> None:
        for sig, old in previous.items():
            try:
                signal.signal(sig, old)
            except (ValueError, OSError):
                pass

    return restore


# ── Rebuild policy, append decision and baseline adoption ────────────────

def _chunk_keys(entries: Iterable[tuple[str, ...]]) -> dict[str, tuple[str, str]]:
    """{point_id: (content_version, text_sha)}; old ledgers / old callers only have 2-tuples, whose fingerprint is
    recorded as an empty string."""
    out: dict[str, tuple[str, str]] = {}
    for entry in entries:
        point = str(entry[0] or "")
        version = str(entry[1] or "") if len(entry) > 1 else ""
        sha = str(entry[2] or "") if len(entry) > 2 else ""
        out[point] = (version, sha)
    return out


def _doc_changed(base: dict[str, tuple[str, str]], cur: dict[str, tuple[str, str]]) -> bool:
    if set(base) != set(cur):
        return True
    for point, (version, sha) in cur.items():
        base_version, base_sha = base[point]
        if version != base_version:
            return True
        if sha and base_sha and sha != base_sha:      # compare only if both have one; old ledgers lack it, not a change
            return True
    return False


def document_delta(base_docs: dict[str, set[tuple[str, ...]]], chunks: list[dict[str, str]]) -> dict[str, Any]:
    """Document-level delta: the chunk ledger frozen by the baseline version vs the active chunks now. A document
    counts as modified when any of its chunk point_id set, content_version or text fingerprint text_sha differs:
    chunks replaced wholesale after a re-parse is one case; profile not upgraded, chunk ids unchanged and only the
    text changed (as in the chunking overhaul of 2026-09-05) is another. Fingerprints are only compared when both
    sides recorded them, so old ledgers without fingerprints do not raise false positives."""
    current: dict[str, set[tuple[str, str, str]]] = {}
    for c in chunks:
        current.setdefault(str(c.get("doc_id") or ""), set()).add(
            (str(c.get("point_id") or ""), str(c.get("content_version") or ""), str(c.get("text_sha") or "")))
    added = sorted(d for d in current if d not in base_docs)
    removed = sorted(d for d in base_docs if d not in current)
    modified = sorted(d for d in current if d in base_docs and _doc_changed(_chunk_keys(base_docs[d]), _chunk_keys(current[d])))
    base_points = {(e[0], e[1] if len(e) > 1 else "") for group in base_docs.values() for e in group}
    cur_points = {(e[0], e[1]) for group in current.values() for e in group}
    return {
        "added_docs": added, "removed_docs": removed, "modified_docs": modified,
        "unchanged_docs": len(current) - len(added) - len(modified),
        "new_chunks": len(cur_points - base_points), "removed_chunks": len(base_points - cur_points),
        "documents": len(current), "base_documents": len(base_docs),
    }


def llm_ready(settings: Settings, source: KBSource, steps: tuple[str, ...] | None = None) -> str | None:
    """Whether the model slots a build needs are all set (steps; by default those of a full build now, see
    build_llm_steps); if not, returns a plain-language reason (the timer check skips quietly on it instead of
    erroring every round). The delete-and-rebuild order relies on it: with only the label model chosen, the timer
    leaves the knowledge base alone while its labels are extracted by hand."""
    try:
        resolve_llm_specs(settings, source, steps if steps is not None else build_llm_steps(settings, source))
    except RuntimeError as exc:
        return str(exc)
    return None


def evaluate_append(settings: Settings, *, source_key: str, source: KBSource,
                    ignore_auto_flag: bool = False) -> dict[str, Any]:
    """Whether new / changed documents should be appended incrementally to the current graph. Sits beside
    evaluate_rebuild: a full rebuild looks at the policy conditions, an append only asks "has the corpus changed at
    document level relative to the current version" (deleted documents trigger it too and leave the graph on
    append). When due, includes base_version and the delta; otherwise a reason. ignore_auto_flag: a manual trigger
    ignores the auto switch."""
    out: dict[str, Any] = {"source": source_key, "kb_id": source.kb_id,
                           "graph_enabled": bool(source.graph_enabled), "due": False}
    if not source.graph_enabled:
        return {**out, "reason": "disabled"}
    if source.graph_paused:
        return {**out, "reason": "paused_by_operator"}
    if not ignore_auto_flag and not source.graph_auto_append:
        return {**out, "reason": "auto_append_off"}
    chunks = active_source_chunks(settings, source)
    if not chunks:
        return {**out, "reason": "no_active_content"}
    db.init_db(settings.state_db)
    with db.connect(settings.state_db) as con:
        base = db.latest_successful_graph_build(con, source_key)
        if base is None:
            return {**out, "reason": "no_successful_build"}      # the first build belongs to the rebuild policy
        base_docs = db.graph_build_doc_chunks(con, str(base["graph_build_id"]))
    out["base_version"] = str(base["graph_version"])
    delta = document_delta(base_docs, chunks)
    out["delta"] = delta
    try:
        base_manifest = json.loads(base["manifest_json"] or "{}")
    except (ValueError, TypeError, IndexError, KeyError):
        base_manifest = {}
    corr = load_corrections(corrections_path(settings, source.kb_id))
    if corr.get("errors"):
        return {**out, "reason": "invalid_corrections", "errors": corr["errors"]}
    current_corr = effective_sha(corr)
    current_status = status_fingerprint(corr, [c.get("rel_path", "") for c in chunks], today=time.strftime("%Y-%m-%d"))
    out["document_status_changed"] = current_status != str(base_manifest.get("document_status_sha") or "")
    out["corrections_changed"] = current_corr != str(base_manifest.get("corrections_sha") or "")
    out["temporal_refresh_due"] = bool(base_manifest.get("temporal_refresh_on") and base_manifest["temporal_refresh_on"] <= time.strftime("%Y-%m-%d"))
    out["changed"] = bool(delta["added_docs"] or delta["removed_docs"] or delta["modified_docs"] or out["corrections_changed"] or out["document_status_changed"] or out["temporal_refresh_due"])
    try:
        same_config = str(base["cache_fingerprint"] or "") == graph_cache_fingerprint(settings, source)
    except RuntimeError as exc:
        return {**out, "reason": "llm_not_configured", "detail": str(exc)}
    if not same_config:
        # Config changed: the previous version's extraction and resolution cannot be reused. With new documents the
        # timer check turns this into a full rebuild (cli check-rebuild)
        return {**out, "reason": "config_changed_needs_full_rebuild"}
    if not out["changed"]:
        return {**out, "reason": "source_unchanged"}
    return {**out, "due": True}


def check_kind(decision: dict[str, Any]) -> str:
    """Compress one check-rebuild round's verdict for one KB into a single word: full / append / deferred / skipped /
    none / error. The status card phrases it in plain words from this (health check D7)."""
    if decision.get("error"):
        return "error"
    append = decision.get("append") or {}
    skipped = decision.get("build_skipped") or append.get("build_skipped")
    if skipped:
        return "deferred" if skipped.get("retry") else "skipped"
    if decision.get("build") is not None:
        return "full"
    if append.get("build") is not None:
        return "append"
    return "none"


def stage_weights_from_phases(started_at: int, timestamps: list[tuple[str, int]]) -> dict[str, float]:
    """Weight the progress bar by the actual duration (seconds) of each phase in the last completed build (health
    check D8). Phase markers only carry completion times: each phase = its completion − the previous completion,
    the first counted from the build start. With fewer than three phases of data nothing is returned (phases
    skipped by a resume get no new marker) and the frontend falls back to fixed weights."""
    weights: dict[str, float] = {}
    prev = int(started_at or 0)
    done = dict(timestamps)
    for phase, _label in GRAPH_PHASES:
        ts = done.get(phase)
        if ts is None or ts < prev:
            continue
        weights[phase] = float(max(1, ts - prev))
        prev = ts
    return weights if len(weights) >= 3 else {}


def merge_stage_weights(candidates: list[dict[str, float]]) -> dict[str, float]:
    """Take the per-phase maximum across several builds: the run whose extraction hit the cache took seconds, and
    weighting by it alone would make the next from-scratch build's progress bar jump through "Entity extraction"
    in one step. The slowest run in history is the one that resembles the real pace."""
    merged: dict[str, float] = {}
    for weights in candidates:
        for phase, seconds in (weights or {}).items():
            merged[phase] = max(merged.get(phase, 0.0), float(seconds))
    return merged if len(merged) >= 3 else {}


def evaluate_rebuild(settings: Settings, *, source_key: str, source: KBSource) -> dict[str, Any]:
    if not source.graph_enabled:
        return {"source": source_key, "graph_enabled": False, "due": False, "reason": "disabled"}
    if source.graph_paused:
        # Paused means "do not look": checked before scanning the KB, and no active_chunk_count is reported.
        return {"source": source_key, "graph_enabled": True, "due": False, "reason": "paused_by_operator"}

    chunks = active_source_chunks(settings, source)
    if not chunks:
        return {"source": source_key, "graph_enabled": True, "due": False, "reason": "no_active_content", "active_chunk_count": 0}
    current_ids = {str(chunk["point_id"]) for chunk in chunks if chunk.get("point_id")}
    now = int(time.time())

    with db.connect(settings.state_db) as con:
        latest = db.latest_successful_graph_build(con, source_key)
        if latest is None:
            return {"source": source_key, "graph_enabled": True, "due": True, "reason": "no_successful_build",
                    "active_chunk_count": len(current_ids)}
        # Baseline = the last full version. Appends do not count: otherwise each append would reset the "new
        # content" counter and the clock, and a full rebuild would never come around.
        baseline = db.latest_successful_graph_build(con, source_key, kind="full") or latest
        baseline_ids = db.graph_build_point_ids(con, str(baseline["graph_build_id"]))
        appends_since_full = db.count_graph_builds_since(
            con, source.kb_id, kind="append", since_ts=int(baseline["finished_at"] or baseline["started_at"] or 0))

    policy = source.graph_rebuild_policy
    operator = str(policy.operator or "or").strip().lower()
    if operator not in {"or", "and"}:
        # The console dropdown cannot produce other values, only the CLI / manual DB edits can; one KB's bad value
        # must not stop the whole check-rebuild round for the other KBs (health check B12): treat it as or and log
        print(f"[graph] {source_key}: rebuild operator {policy.operator!r} is neither 'or' nor 'and'; treating it as 'or'", flush=True)
        operator = "or"

    conditions: list[tuple[str, bool, dict[str, Any]]] = []
    if policy.interval_days is not None:
        finished_at = int(baseline["finished_at"] or baseline["started_at"] or 0)
        elapsed_days = (now - finished_at) / 86400
        conditions.append(("interval", elapsed_days >= policy.interval_days,
                           {"interval_days": policy.interval_days, "elapsed_days": round(elapsed_days, 3), "last_finished_at": finished_at}))
    new_ids = current_ids - baseline_ids
    if policy.new_chunk_count is not None:
        conditions.append(("new_chunk_count", len(new_ids) >= policy.new_chunk_count,
                           {"threshold": policy.new_chunk_count, "new_chunks": len(new_ids),
                            "active_chunk_count": len(current_ids), "baseline_chunk_count": len(baseline_ids)}))
    if policy.new_chunk_ratio is not None:
        denominator = len(baseline_ids & current_ids)
        ratio = (len(new_ids) / denominator) if denominator else (1.0 if new_ids else 0.0)
        conditions.append(("new_chunk_ratio", ratio >= policy.new_chunk_ratio,
                           {"threshold": policy.new_chunk_ratio, "ratio": round(ratio, 6), "new_chunks": len(new_ids),
                            "active_baseline_denominator": denominator,
                            "deleted_or_inactive_baseline_chunks": len(baseline_ids - current_ids),
                            "active_chunk_count": len(current_ids), "baseline_chunk_count": len(baseline_ids)}))
    if not conditions:
        return {"source": source_key, "graph_enabled": True, "due": False, "reason": "no_policy",
                "latest_graph_version": latest["graph_version"], "baseline_graph_version": baseline["graph_version"],
                "appends_since_full": appends_since_full, "active_chunk_count": len(current_ids)}

    due = all(item[1] for item in conditions) if operator == "and" else any(item[1] for item in conditions)
    unchanged_reason = None
    if due:
        # Skip only when the corpus has not changed one bit since the last **full** version; unchanged since the
        # latest append does not count, since appends follow the corpus anyway
        previous_hash = str(baseline["source_content_hash"] or "")
        if previous_hash and previous_hash == source_snapshot_hash(chunks):
            due = False
            unchanged_reason = "source_unchanged_since_last_build"
    return {
        "source": source_key, "graph_enabled": True, "due": due,
        **({"skipped_reason": unchanged_reason} if unchanged_reason else {}),
        "operator": operator, "latest_graph_version": latest["graph_version"],
        "latest_graph_build_id": latest["graph_build_id"],
        "baseline_graph_version": baseline["graph_version"], "appends_since_full": appends_since_full,
        "conditions": [{"name": name, "due": cond_due, **details} for name, cond_due, details in conditions],
    }


def adopt_current_graph(settings: Settings, *, source_key: str, source: KBSource, graph_version: str | None = None) -> dict[str, Any]:
    if not source.graph_enabled:
        raise ValueError(f"source {source_key!r} has graph_enabled=false")
    # under the build lock, after an interrupted candidate publish is settled: adopting what the aliases name in the
    # middle of one recorded an unpublished candidate as the live version (2026-12-02 joint review)
    guard = GraphBuildLock(settings)
    guard.acquire()
    try:
        store = get_storage(settings)
        from .candidates import recover_publish
        recover_publish(settings, source, store)
        return _adopt_current_graph(settings, source_key=source_key, source=source, graph_version=graph_version,
                                    store=store)
    finally:
        guard.release()


def _adopt_current_graph(settings: Settings, *, source_key: str, source: KBSource, graph_version: str | None,
                         store: Any) -> dict[str, Any]:
    aliases = store.graph.vector_aliases()
    inferred_versions: dict[str, str] = {}
    targets: dict[str, str | None] = {}
    for graph_type in GRAPH_VECTOR_TYPES:
        alias = graph_collection_alias(source.collection, graph_type)
        target = aliases.get(alias)
        targets[graph_type] = target
        if target:
            parsed = parse_graph_collection_name(target)
            if parsed:
                inferred_versions[graph_type] = str(parsed["graph_version"])

    selected_version = graph_version
    if selected_version is None:
        versions = set(inferred_versions.values())
        if len(versions) != 1:
            raise RuntimeError(f"cannot infer one graph version from aliases for {source.collection}: {targets}")
        selected_version = versions.pop()

    missing = [t for t in GRAPH_VECTOR_TYPES if t not in GRAPH_OPTIONAL_TYPES
               and targets.get(t) != graph_collection_name(source.collection, t, selected_version)]
    if missing:
        raise RuntimeError(f"graph aliases do not all point to version {selected_version}: missing/mismatched={missing}")

    chunks = active_source_chunks(settings, source)
    paths = graph_paths(settings, source, selected_version)
    manifest: dict[str, Any] = {}
    if paths.manifest_file.exists():
        try:
            manifest = json.loads(paths.manifest_file.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    with db.connect(settings.state_db) as con:
        existing = con.execute(
            "SELECT graph_build_id FROM graph_builds WHERE source_collection = ? AND graph_version = ? LIMIT 1",
            (source.collection, selected_version),
        ).fetchone()
        if existing:
            build_id = str(existing["graph_build_id"])
        else:
            build_id = db.begin_graph_build(con, source_key=source_key, kb_id=source.kb_id,
                                            source_collection=source.collection, graph_version=selected_version)
        db.replace_graph_build_chunks(con, build_id, chunks)
        db.finish_graph_build(
            con, build_id, status="done", input_rows=int(manifest.get("documents") or 0),
            active_chunk_count=len(chunks),
            active_doc_count=len({chunk["doc_id"] for chunk in chunks if chunk.get("doc_id")}),
            source_content_hash=source_snapshot_hash(chunks), output_dir=str(paths.output_dir),
            manifest={"adopted": True, "aliases": targets, "input_manifest": manifest},
        )
    return {
        "source": source_key, "kb_id": source.kb_id, "source_collection": source.collection,
        "graph_version": selected_version, "graph_build_id": build_id,
        "active_chunk_count": len(chunks),
        "active_doc_count": len({chunk["doc_id"] for chunk in chunks if chunk.get("doc_id")}),
        "aliases": targets,
    }


def rollback_graph_version(settings: Settings, *, source_key: str, source: KBSource, graph_version: str,
                           q: Any = None, storage: Any = None, grace_seconds: int | None = None, force: bool = False) -> dict[str, Any]:
    """Roll the live graph back to an earlier version that is still kept. Switches the Qdrant aliases,
    activates the Neo4j version (re-imported from the workspace when its projection is gone), records it
    (the target becomes the latest successful build; newer successful versions are marked rolled_back) and
    finally deletes the rejected version together with anything beyond the keep window, with the usual GC
    rule. The target's workspace (graph.json) must still exist: incremental appends replay from it.
    The target has to be a version that was built (its record is done or rolled_back): a half-finished version
    left by a paused / failed build, or a version without a record, is refused unless ``force`` is given. Before
    the switch the point counts of its collections and its Neo4j projection are compared with the figures
    recorded when it was built; a projection that does not match is re-imported from the workspace.
    Shares the build lock with builds: refused while a build is running."""
    if not source.graph_enabled:
        raise ValueError(f"source {source_key!r} has graph_enabled=false")
    graph_version = str(graph_version or "").strip()
    if not graph_version:
        raise ValueError("graph_version is required")
    from .candidates import publish_candidate, unpublished_candidate
    with db.connect(settings.state_db) as con:
        target_row = db.graph_build_by_version(con, source.collection, graph_version)
    if unpublished_candidate(target_row):
        # A candidate never published goes live only as a publish: the checks of what it was built against, its
        # records added to the corrections file, the switch, the record. Rolled back to, it went live with records the
        # corrections file did not hold (2026-12-02 joint review, item 1)
        return {**publish_candidate(settings, source_key=source_key, source=source, graph_version=graph_version,
                                    q=q, storage=storage), "via": "candidate_publish"}
    guard = GraphBuildLock(settings)          # same lock as a build: never switch versions under a running build
    guard.acquire()
    try:
        store = storage if storage is not None else get_storage(settings, vector_client=q)
        from .candidates import recover_publish
        recovered = recover_publish(settings, source, store)       # a candidate publish that stopped midway, first
        current_versions: set[str] = set()
        for target in store.graph.alias_targets(source.collection).values():
            parsed = parse_graph_collection_name(str(target)) if target else None
            if parsed:
                current_versions.add(str(parsed["graph_version"]))
        current = next(iter(current_versions)) if len(current_versions) == 1 else None
        if graph_version in current_versions:
            if recovered:              # the recovery of an interrupted publish put it back just now
                return {"source": source_key, "kb_id": source.kb_id, "graph_version": graph_version,
                        "steps": ["recovered"], "recovered": recovered}
            raise ValueError(f"{graph_version} is already the active graph version of {source.kb_id}")
        required = [t for t in GRAPH_VECTOR_TYPES if t not in GRAPH_OPTIONAL_TYPES]
        missing = [graph_collection_name(source.collection, t, graph_version) for t in required
                   if not store.graph.vector_exists(graph_collection_name(source.collection, t, graph_version))]
        if missing:
            raise ValueError(f"cannot roll back {source.kb_id} to {graph_version}: graph collection(s) missing: {missing}")
        paths = graph_paths(settings, source, graph_version)
        if not paths.graph_file.exists():
            raise ValueError(f"cannot roll back {source.kb_id} to {graph_version}: workspace {paths.graph_file} is gone "
                             "(incremental appends replay from it)")
        target = _rollback_target_check(settings, source, store, graph_version=graph_version, force=force)
        result: dict[str, Any] = {"source": source_key, "kb_id": source.kb_id, "source_collection": source.collection,
                                  "from_graph_version": current, "graph_version": graph_version, "steps": [],
                                  "target": target["summary"], **({"recovered": recovered} if recovered else {})}
        use_neo4j = bool(getattr(settings, "graph_neo4j_import_after_build", False))
        if use_neo4j:
            intact = store.graph.projection_matches(source.kb_id, graph_version, target["neo4j_expected"])
            if not intact:
                # The target's Neo4j projection is gone, or does not match the recorded counts (a half-written
                # projection): re-import it from the workspace, without activating
                result["neo4j_reimport"] = store.graph.import_version(
                    source_key=source_key, source=source, graph_version=graph_version,
                    replace=True, activate=False, require_qdrant_aliases=False)
                result["steps"].append("neo4j_reimport")
        alias_result = store.graph.activate_vectors(source_collection=source.collection, graph_version=graph_version)
        result["qdrant_alias_activation"] = alias_result
        result["steps"].append("activate_qdrant_aliases")
        if use_neo4j:
            try:
                result["neo4j_activation"] = store.graph.activate(source=source, graph_version=graph_version)
            except Exception:
                try:
                    store.graph.restore_vectors(alias_result["previous"])
                    result["steps"].append("rollback_qdrant_aliases")
                except Exception as rollback_exc:
                    result["inconsistent"] = {"qdrant_aliases": "new", "neo4j": "old", "rollback_error": repr(rollback_exc)}
                    print(f"[graph] alias restore failed during rollback; Qdrant and Neo4j versions now disagree: {rollback_exc!r}", flush=True)
                raise
            result["steps"].append("activate_neo4j")
        chunks = active_source_chunks(settings, source)
        with db.connect(settings.state_db) as con:
            result["records"] = _record_rollback(con, settings, source, source_key=source_key, graph_version=graph_version,
                                                 rolled_back_from=current, chunks=chunks, output_dir=str(paths.output_dir))
        result["steps"].append("record")
        grace = int(grace_seconds if grace_seconds is not None else getattr(settings, "graph_gc_grace_seconds", 0) or 0)
        gc = gc_graph_versions(settings, source, storage=store, graph_version=graph_version, grace_seconds=grace)
        result.update(gc["result"])
        result["steps"].extend(gc["steps"])
        if gc["errors"]:
            result["graph_gc_errors"] = gc["errors"]
        print(f"[graph] rollback {source.kb_id}: {current} -> {graph_version}; rejected={result['records'].get('rejected')}", flush=True)
        return result
    finally:
        guard.release()


def _rollback_target_check(settings: Settings, source: KBSource, store: Any, *, graph_version: str, force: bool) -> dict[str, Any]:
    """Whether the rollback target is a version that was built and is still complete. A record that is not done
    / rolled_back (paused, failed, still running), or no record at all, is refused unless ``force`` is given:
    with KEEP=1 such half-finished versions are the only ones a rollback could reach, and switching to one also
    marks the good live version rolled_back and deletes it (2026-09-29 audit). Collections whose point count
    differs from the figure recorded at build time are always refused, forced or not: they were written only
    in part. Returns {"summary": goes into the result, "neo4j_expected": the Neo4j counts recorded at build
    time, empty when none were recorded}."""
    with db.connect(settings.state_db) as con:
        row = db.graph_build_by_version(con, source.collection, graph_version)
    status = str(row["status"]) if row is not None else ""
    if row is None and not force:
        raise ValueError(f"cannot roll back {source.kb_id} to {graph_version}: no build record for this version; "
                         "pass --force to adopt it as built")
    if row is not None and status not in ("done", "rolled_back") and not force:
        raise ValueError(f"cannot roll back {source.kb_id} to {graph_version}: its build record is {status!r}, "
                         "not a finished build; pass --force only if you are sure the version is complete")
    manifest: dict[str, Any] = {}
    if row is not None:
        try:
            manifest = json.loads(row["manifest_json"] or "{}") or {}
        except (TypeError, ValueError):
            manifest = {}
    recorded = ((manifest.get("enrich") or {}).get("collections") or {}) if isinstance(manifest.get("enrich"), dict) else {}
    counts: dict[str, dict[str, Any]] = {}
    mismatched: list[str] = []
    for graph_type in GRAPH_VECTOR_TYPES:
        collection = graph_collection_name(source.collection, graph_type, graph_version)
        if not store.graph.vector_exists(collection):
            continue                      # required types were checked by the caller; an optional type without a collection had no rows
        actual = store.graph.vector_count(collection)
        want = (recorded.get(graph_type) or {}).get("points") if isinstance(recorded.get(graph_type), dict) else None
        counts[graph_type] = {"points": actual, "recorded": want}
        if want is not None and int(want) != actual:
            mismatched.append(f"{collection}: points={actual} recorded={want}")
        elif want is None and graph_type not in GRAPH_OPTIONAL_TYPES and actual <= 0:
            mismatched.append(f"{collection}: empty")
    if mismatched:
        raise ValueError(f"cannot roll back {source.kb_id} to {graph_version}: graph collection(s) incomplete: {mismatched}")
    expected = (manifest.get("neo4j_import") or {}).get("expected_counts") if isinstance(manifest.get("neo4j_import"), dict) else None
    return {"summary": {"record_status": status or None, "forced": bool(force), "collections": counts},
            "neo4j_expected": dict(expected) if isinstance(expected, dict) else {}}


def _record_rollback(con, settings: Settings, source: KBSource, *, source_key: str, graph_version: str,
                     rolled_back_from: str | None, chunks: list[dict[str, str]], output_dir: str) -> dict[str, Any]:
    """Build records after a rollback: the target becomes the latest successful build (finished_at bumped to
    now, so the append baseline follows it); newer successful versions are marked rolled_back, which makes
    them non-resumable and deleted at the next GC. When the target has no record any more (pruned long ago)
    one is created under the current configuration: the fingerprint of the current config, the corpus snapshot
    of the active chunks now."""
    now = int(time.time())
    row = con.execute("SELECT * FROM graph_builds WHERE source_collection = ? AND graph_version = ? LIMIT 1",
                      (source.collection, graph_version)).fetchone()
    target_ts = int(row["finished_at"] or row["started_at"] or 0) if row is not None else None
    if target_ts is not None:
        newer = con.execute(
            "SELECT graph_build_id, graph_version FROM graph_builds WHERE kb_id = ? AND status = 'done' "
            "AND graph_version != ? AND COALESCE(finished_at, started_at) > ?",
            (source.kb_id, graph_version, target_ts)).fetchall()
    else:
        newer = con.execute(
            "SELECT graph_build_id, graph_version FROM graph_builds WHERE kb_id = ? AND status = 'done' AND graph_version != ?",
            (source.kb_id, graph_version)).fetchall()
    rejected = sorted(str(r["graph_version"]) for r in newer)
    for r in newer:
        con.execute("UPDATE graph_builds SET status = 'rolled_back', error = ? WHERE graph_build_id = ?",
                    (f"rolled back to {graph_version}", str(r["graph_build_id"])))
    note = {"at": now, "from": rolled_back_from, "rejected": rejected}
    if row is not None:
        try:
            manifest = json.loads(row["manifest_json"] or "{}")
        except (TypeError, ValueError):
            manifest = {}
        manifest["rollback"] = note
        # the version is live now: a build made without publishing (--no-activate-aliases) becomes the baseline
        manifest["intent"] = {**(manifest.get("intent") if isinstance(manifest.get("intent"), dict) else {}), "publish": True}
        con.execute("UPDATE graph_builds SET status = 'done', finished_at = ?, error = NULL, manifest_json = ? WHERE graph_build_id = ?",
                    (now, json.dumps(manifest, ensure_ascii=False), str(row["graph_build_id"])))
        return {"graph_build_id": str(row["graph_build_id"]), "record": "updated", "rejected": rejected}
    fingerprint = ""
    try:
        fingerprint = graph_cache_fingerprint(settings, source)
    except Exception:
        pass
    build_id = db.begin_graph_build(con, source_key=source_key, kb_id=source.kb_id, source_collection=source.collection,
                                    graph_version=graph_version, cache_fingerprint=fingerprint, build_kind="full")
    db.replace_graph_build_chunks(con, build_id, chunks)
    db.finish_graph_build(con, build_id, status="done", active_chunk_count=len(chunks),
                          active_doc_count=len({c["doc_id"] for c in chunks if c.get("doc_id")}),
                          source_content_hash=source_snapshot_hash(chunks), output_dir=output_dir,
                          manifest={"adopted": True, "rollback": note})
    return {"graph_build_id": build_id, "record": "created", "rejected": rejected}


def graph_retirable(settings: Settings, source: KBSource) -> list[str]:
    """The versions to retire (the version numbers that were completed) when a KB has been emptied while its graph
    remains; empty when nothing should be retired.
    "Emptied" = no active chunks, and the directory still exists but holds no file that can be ingested. Chunks
    alone are not enough: after a KB is turned off and on again, or deleted files are put back, the chunk count is
    also 0 until the restore jobs finish, but then the directory has files and the graph is usable again once they
    are restored. A directory that no longer exists is left to the KB's deactivation and garbage collection."""
    from ..localfs.scanner import list_source_files

    if source.physical_base is None or not Path(source.physical_base).is_dir():
        return []
    if active_source_chunks(settings, source):
        return []
    with db.connect(settings.state_db) as con:
        rows = con.execute("SELECT graph_version FROM graph_builds WHERE kb_id = ? AND status = 'done'",
                           (source.kb_id,)).fetchall()
    versions = sorted({str(r["graph_version"]) for r in rows if r["graph_version"]})
    if not versions or list_source_files(source, limit=1, hash_content=False):
        return []
    return versions


def retire_graph(settings: Settings, *, source_key: str, source: KBSource, q: Any = None, storage: Any = None,
                 grace_seconds: int | None = None) -> dict[str, Any] | None:
    """Retire the graph of a KB that has been emptied. Without a corpus no append or rebuild ever happens, so the
    current version would keep its aliases and search would go on returning entities, facts and pages of deleted
    documents. The Qdrant aliases are dropped, the active Neo4j version is deactivated, the completed records are
    marked rolled_back (no longer the current version, and no longer a baseline for appends / rebuilds), and the
    artifacts are deleted by the same rule as the old-version cleanup. The graph switch, labels, extraction and
    response caches are left alone: when files come in again it is handled as a first build, and units extracted
    before hit the cache directly.
    Returns None when there is nothing to retire (see graph_retirable). Shares the build lock with builds: refused
    while a build is running."""
    guard = GraphBuildLock(settings)
    guard.acquire()
    try:
        store = storage if storage is not None else get_storage(settings, vector_client=q)
        from .candidates import recover_publish
        recover_publish(settings, source, store)                    # a candidate publish that stopped midway, first
        versions = graph_retirable(settings, source)
        if not versions:
            return None
        result: dict[str, Any] = {"source": source_key, "kb_id": source.kb_id, "retired_versions": versions, "steps": []}
        result["aliases_dropped"] = store.graph.drop_aliases(source.collection, ALL_GRAPH_VECTOR_TYPES)
        result["steps"].append("drop_qdrant_aliases")
        if getattr(settings, "graph_neo4j_import_after_build", False):
            result["neo4j_deactivation"] = store.graph.deactivate(source)
            result["steps"].append("deactivate_neo4j")
        with db.connect(settings.state_db) as con:
            con.execute("UPDATE graph_builds SET status = 'rolled_back', error = ? WHERE kb_id = ? AND status = 'done'",
                        ("retired: the knowledge base has no active content", source.kb_id))
        result["steps"].append("record")
        grace = int(grace_seconds if grace_seconds is not None else getattr(settings, "graph_gc_grace_seconds", 0) or 0)
        gc = gc_graph_versions(settings, source, storage=store, graph_version="", grace_seconds=grace)
        result.update(gc["result"])
        result["steps"].extend(gc["steps"])
        if gc["errors"]:
            result["graph_gc_errors"] = gc["errors"]
        print(f"[graph] retired kb={source.kb_id}({source.source_root}): no active content; versions={versions}", flush=True)
        return result
    finally:
        guard.release()
