"""图谱的结构化查询口:agent 自己一步步走图、列清单(多跳关联推理放在 agent 侧,盲目扩展三五跳在评测里没有任何收益)。
四个接口都只读现行图版本、不做任何生成:
· 邻域:给一个实体(名字、id、旧 id 或外部编号),返回一跳关系:谓语、方向、权重、对端实体、证据切片(可直接拿去 /context),
  每条关系带一段提到对端的原文摘录,另给这个实体各类关系的条数;
  名字先按标题 / 别名 / 外部编号精确匹配,匹配不到就按向量给几个候选让 agent 挑;
· 列实体:按类型(含子类型)/ 上层类 / 类与实例 / 名字列实体,带总数与翻页(「全部 / 所有」类问题);
· 查事实:按主体 / 属性 / 文档 / 冲突列限定事实,带总数与翻页,行结构与 /search 的 specs 相同;
· 编译页:按类别 / 标题 / 实体 / 文档列编译页,可带全文。
关系与事实默认保留历史、冲突与未来日期的原文声明,并遵循显式文档治理结果。as_of 按原文时间筛选,
history 包含被治理规则隐藏的文档;status 表示查询范围,不裁定业务有效性。口径见 kb_pipeline.graph.currency。
另有 /search 附带的「主体的一跳邻域」(neighborhoods):题目里点名的实体各列几条权重最高的关系,agent 看了再决定往哪走。
列出来的是图谱里登记的内容(模型抽取的结果),不是资料里的完整清单。"""
from __future__ import annotations
from contextlib import nullcontext

from kb_pipeline.chunking.context import payload_text
from kb_pipeline.graph.facts import when_text

import json
import math
import threading
import time
from typing import Any, Iterable

from kb_pipeline.config import Settings
from kb_pipeline.graph.quality import violation_weight
from kb_pipeline.models import KBSource

from .text import place, position

ENTITY_FIELDS = ("id", "title", "type", "upper", "type_path", "kind", "scope", "description", "pagerank", "degree", "aliases",
                 "external_ids", "doc_count", "first_seen", "last_seen")
ENTITY_RETURN = ", ".join(f"e.{k} AS {k}" for k in ENTITY_FIELDS)
# 关系的时间与状态字段(建图时写在 RELATED_TO 边上),每条邻居关系原样带回、再按口径算 status
RELATION_TIME_FIELDS = ("valid_from", "valid_until", "observed_first", "observed_last", "observed_at", "period_text", "time_source", "time_basis", "superseded_by", "superseded_on", "doc_status",
                        "lapses", "polarity", "target_polarity", "modality", "conditions_json", "quality_state", "traversable",
                        "human_verified", "human_verified_unchecked")
EVIDENCE_PER_RELATION = 3
EVIDENCE_PER_FACT = 3
# Every relation carries an excerpt of the original text: only the few sentences of the evidence that name the far
# end, so the caller need not read a chunk back to check one relation; the full text still comes from /context.
# Measured on four entities on 2026-10-02 (20 relations per hop): the full evidence text is 19,000-30,000 characters
# per hop, 200-character excerpts are about 3,600-3,900, the same order as the model-written descriptions already
# returned (2,200-5,900); for 19-20 of 20 relations the far end's name is found literally in the evidence
EXCERPT_CHARS = 200
EXCERPT_PAYLOAD_KEYS = ["text", "block_type", "visual_ref"]
EXCERPT_BOUNDS = "\n。；;！？!?"
_MATCH_RANK = {"both": 0, "other": 1, "center": 2, "none": 3}
NEIGHBORHOOD_SIZE = 8               # subject neighbourhoods of /search: how many of its strongest relations each subject lists
NEIGHBORHOOD_SCAN = 4               # same: to give each far end one line only, take this many times NEIGHBORHOOD_SIZE and then dedupe
NEIGHBORHOOD_KINDS = 8              # same: at most how many predicates the per-predicate counts list
NAME_MIN_CHARS = 2
NAME_MAX_CHARS = 48                 # longest name looked for in a question (99% of the names in a graph are under 35 characters; longer ones never appear whole in a question)
CANDIDATE_LIMIT = 5
LIST_LIMIT_MAX = 200
LIST_DESCRIPTION_CHARS = 200        # a listing keeps only the start of each description; the full text comes from the neighbours endpoint
LIST_DOCS_PER_ENTITY = 3            # how many of the documents mentioning it most a listed entity carries (for citations); the document count comes with them
PROPERTY_SUMMARY_LIMIT = 50
CONCEPT_KEYS_MAX = 200
# Payload keys fetched from the main collection for an evidence chunk: the locators of /context, the position
# string, whether it is still active
EVIDENCE_PAYLOAD_KEYS = ["is_active", "doc_id", "rel_path", "filename", "chunk_index", "content_version", "page_idx",
                         "slide_idx", "sheet_name", "row_start", "row_end", "section_path", "section_paths", "source_locator",
                         "code_context", "code_context_sources", "source_regions"]
# Entities a listing leaves out: those found only on boilerplate pages and reference numbers (the same rule graph
# recall uses for its seeds).
# e.id IS NOT NULL does not change the result (every entity has an id); it is only there so that the plan uses
# the (kb_id, graph_version, id) index; without it the query is a label scan across all knowledge bases
LIVE_ENTITY = "e.id IS NOT NULL AND coalesce(e.boilerplate, false) = false AND coalesce(e.reference, false) = false"
_FACT_TEXT_KEYS = ("f.property", "f.symbol", "f.concept")
FACT_MATCH = {
    "exact": "(" + " OR ".join(f"toLower(coalesce({k}, '')) = $p" for k in _FACT_TEXT_KEYS) + ")",
    "contains": "(" + " OR ".join(f"toLower(coalesce({k}, '')) CONTAINS $p" for k in _FACT_TEXT_KEYS) + ")",
}
# The basic graph-database fields a fact falls back to when its payload cannot be fetched from the fact
# collection (the alias is switching versions); doc_id is also used to give every row its source document (the
# payload projection does not carry it)
_FACT_BASIC = ("id", "subject", "property", "symbol", "concept", "concept_key", "value", "min", "typ", "max", "unit", "unit_canonical",
               "valid_from", "valid_until", "series_key", "series_index", "conflict_group", "section", "doc_id",
               "observed", "superseded_by", "superseded_on", "doc_status", "source_kind", "lapses",
               "fact_kind", "time_basis", "observed_at", "period_text", "time_source", "subject_origin", "quality_state", "flag_status", "extraction_evidence",
               "source_locator", "evidence_precision", "evidence_unit_ids", "subject_origin", "value_json", "human_verified",
               "human_verified_unchecked")
SERIES_MEMBERS_MAX = 40             # 一条序列最多带几档(体检指标一年一档,几十档已经很长)
PAGE_KINDS = ("subject", "timeline", "source", "index")
PAGE_SCROLL = 256


def kb_name(source: Any) -> str | None:
    """The knowledge base's folder name (its top-level directory under the mirror): callers build the cited
    path as "folder name / rel_path"."""
    root = getattr(source, "source_root", None)
    return str(root) if root else None


def _entity_row(rec: Any) -> dict[str, Any]:
    return {k: rec.get(k) for k in ENTITY_FIELDS}


def time_scope(*, history: bool = False, as_of: str | None = None, today: str | None = None) -> dict[str, Any]:
    """接口的时间口径:{"mode": current | as_of | history, "day": YYYY-MM-DD};见 currency.query_scope。"""
    from kb_pipeline.graph.currency import query_scope

    return query_scope(history=history, as_of=as_of, today=today)


def in_effect(var: str, *, observed: str, scope: dict[str, Any]) -> str:
    """Cypher 条件:这条关系边 / 事实节点按口径算不算数;history 一律算。"""
    from kb_pipeline.graph.currency import cypher_in_scope

    return cypher_in_scope(var, observed=observed, scope=scope)


def with_status(row: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
    from kb_pipeline.graph.currency import mark_status

    mark_status(row, scope)
    if "conditions_json" in row:
        import json
        row["conditions"] = json.loads(row.pop("conditions_json") or "{}")
    row.pop("lapses", None)             # 会不会过期只用来定状态,不返回
    return row


def time_echo(scope: dict[str, Any], hidden: int | None = None) -> dict[str, Any]:
    """回给调用方的口径说明;hidden 是同样条件下按口径筛掉的条数(带 history 能看到它们)。"""
    out: dict[str, Any] = {"mode": scope["mode"], "day": scope["day"]}
    if hidden is not None and scope["mode"] != "history":
        out["hidden"] = int(hidden)
    return out


def resolve_entity(session: Any, kb_id: str, gv: str, *, entity_id: str | None, name: str | None) -> list[dict[str, Any]]:
    """按 id 或名字找实体;同名多个按 pagerank 降序全部返回,调用方决定用哪个。
    id:现在的 id,或归并进来的成员原来的 id(ids;别名归并、更正文件强制合并之后,代表换了也查得到)。
    名字:标题 / 别名 / 外部编号,不分大小写、不计空格;外部编号「体系:编号」只给编号也算。
    不计空格:问题里写「Demo 365」、图里登记的是「Demo365」,这类只差空格的写法算同一个名字。"""
    if getattr(session, "domain_reader", False):
        return session.resolve(entity_id, name)
    if entity_id:
        rows = session.run(
            f"MATCH (e:Entity {{kb_id: $kb, graph_version: $gv, id: $id}}) RETURN {ENTITY_RETURN}", kb=kb_id, gv=gv, id=str(entity_id)).data()
        if not rows:
            rows = session.run(
                "MATCH (e:Entity {kb_id: $kb, graph_version: $gv}) WHERE e.id IS NOT NULL AND $id IN coalesce(e.ids, []) "
                f"RETURN {ENTITY_RETURN} LIMIT 5", kb=kb_id, gv=gv, id=str(entity_id)).data()
        return [_entity_row(r) for r in rows]
    key = "".join(str(name or "").casefold().split())
    if not key:
        return []
    # e.id IS NOT NULL does not change the result (every entity has an id); it is only there so that the plan uses
    # the (kb_id, graph_version, id) index; without it the query is a label scan across all knowledge bases
    rows = session.run(
        "MATCH (e:Entity {kb_id: $kb, graph_version: $gv}) "
        "WHERE e.id IS NOT NULL AND coalesce(e.boilerplate, false) = false "
        "AND (replace(toLower(e.title), ' ', '') = $name OR any(a IN coalesce(e.aliases, []) WHERE replace(toLower(a), ' ', '') = $name) "
        "OR any(x IN coalesce(e.external_ids, []) WHERE replace(toLower(x), ' ', '') = $name OR replace(toLower(x), ' ', '') ENDS WITH ':' + $name)) "
        f"RETURN {ENTITY_RETURN} ORDER BY coalesce(e.pagerank, 0) DESC LIMIT 10",
        kb=kb_id, gv=gv, name=key).data()
    return [_entity_row(r) for r in rows]


def dense_candidates(settings: Settings, source: KBSource, name: str, *, limit: int = CANDIDATE_LIMIT, q: Any = None,
                     version: str | None = None) -> list[dict[str, Any]]:
    """When the name has no exact match, take the few most similar entities from the entity collection
    by vector for the caller to choose from (with ids, so the next query can go by id directly)."""
    from kb_pipeline.graph.recall import _query_points, seed_filter
    from kb_pipeline.vector.qdrant import client as qdrant_client, graph_collection_alias

    from .channels import embed_question

    vector = embed_question(settings, name, timeout=10.0)
    if q is None:
        q = qdrant_client(settings.qdrant_url, settings.qdrant_api_key)
    from kb_pipeline.vector.qdrant import graph_collection_name
    collection = graph_collection_name(source.collection, "entity", version) if version else graph_collection_alias(source.collection, "entity")
    rows = _query_points(q, collection, vector, int(limit), seed_filter())
    return [{"id": r.get("gr_id"), "title": r.get("title"), "type": r.get("type"), "upper": r.get("upper"), "kind": r.get("kind"),
             "scope": r.get("scope"), "description": str(r.get("description") or "")[:200],
             "score": round(float(r.get("_score") or 0.0), 4)} for r in rows]


def neighbor_rows(session: Any, kb_id: str, gv: str, entity_id: str, *, limit: int, types: list[str] | None,
                  direction: str, scope: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """一跳关系:谓语、方向、权重、对端实体、时间与状态;按权重降序,样板关系与引用类对端不要,按口径筛掉不算数的
    (scope 见 time_scope;不给就是现行)。"""
    if getattr(session, "domain_reader", False):
        return session.neighbor_rows(entity_id, limit, types, direction, scope or time_scope())
    scope = scope or time_scope()
    times = ", ".join(f"r.{k} AS {k}" for k in RELATION_TIME_FIELDS)
    rows = session.run(
        f"""
        MATCH (e:Entity {{kb_id: $kb, graph_version: $gv, id: $id}})-[r:RELATED_TO]-(n:Entity)
        WHERE coalesce(r.boilerplate, false) = false AND coalesce(n.reference, false) = false
          AND ($types = [] OR r.type IN $types) AND {in_effect("r", observed="observed_first", scope=scope)}
        WITH r, n, (startNode(r).id = $id) AS outgoing
        WHERE $direction = 'both' OR ($direction = 'out' AND outgoing) OR ($direction = 'in' AND NOT outgoing)
        RETURN r.id AS relation_id, r.type AS type, outgoing AS outgoing, coalesce(r.directed, false) AS directed,
               r.weight AS weight, r.npmi AS npmi, r.cooccur AS cooccur, r.description AS description,
               coalesce(r.type_violation, false) AS type_violation, {times},
               n.id AS other_id, n.title AS other_title, n.type AS other_type, n.upper AS other_upper, n.kind AS other_kind,
               n.scope AS other_scope, n.pagerank AS other_pagerank, n.degree AS other_degree, n.aliases AS other_aliases
        ORDER BY coalesce(r.weight, 0) DESC, coalesce(n.pagerank, 0) DESC
        LIMIT $limit
        """, kb=kb_id, gv=gv, id=str(entity_id), types=[str(t) for t in (types or [])], direction=direction, limit=int(limit),
        day=scope["day"]).data()
    out = []
    for r in rows:
        row = {
            "relation_id": r.get("relation_id"), "type": r.get("type"), "direction": "out" if r.get("outgoing") else "in",
            "directed": bool(r.get("directed")), "weight": r.get("weight"), "npmi": r.get("npmi"), "cooccur": r.get("cooccur"),
            "description": r.get("description"), "type_violation": bool(r.get("type_violation")),
            **{k: r.get(k) for k in RELATION_TIME_FIELDS if r.get(k) not in (None, "")},
            # degree:对端自己有多少条关系,调用方据此判断值不值得继续往那边走
            "other": {"id": r.get("other_id"), "title": r.get("other_title"), "type": r.get("other_type"), "upper": r.get("other_upper"),
                      "kind": r.get("other_kind"), "scope": r.get("other_scope"), "pagerank": r.get("other_pagerank"),
                      "degree": r.get("other_degree")},
            "evidence": [],
            "_names": [r.get("other_title"), *(r.get("other_aliases") or [])],       # 截摘录时用来在原文里定位对端,不返回
        }
        out.append(with_status(row, scope))
    return out


def neighbor_kinds(session: Any, kb_id: str, gv: str, entity_id: str, *, direction: str,
                   scope: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """这个实体各类关系(谓语)各有多少条,不受 limit 与谓语筛选限制,按同一口径数:一个实体常有上千条关系而一次只返回
    权重最高的几十条,调用方据此知道还有哪些种类可以按谓语去取,拿到的是不是全部也由它算出来。"""
    if getattr(session, "domain_reader", False):
        return session.neighbor_kinds(entity_id, direction, scope or time_scope())
    scope = scope or time_scope()
    rows = session.run(
        f"""
        MATCH (e:Entity {{kb_id: $kb, graph_version: $gv, id: $id}})-[r:RELATED_TO]-(n:Entity)
        WHERE coalesce(r.boilerplate, false) = false AND coalesce(n.reference, false) = false
          AND {in_effect("r", observed="observed_first", scope=scope)}
        WITH r, (startNode(r).id = $id) AS outgoing
        WHERE $direction = 'both' OR ($direction = 'out' AND outgoing) OR ($direction = 'in' AND NOT outgoing)
        RETURN r.type AS type, count(r) AS n ORDER BY n DESC, type
        """, kb=kb_id, gv=gv, id=str(entity_id), direction=direction, day=scope["day"]).data()
    return [{"type": r.get("type"), "count": int(r.get("n") or 0)} for r in rows]


def fact_count(session: Any, kb_id: str, gv: str, entity_id: str, *, scope: dict[str, Any] | None = None) -> int:
    """这个实体名下登记了多少条限定事实(按同一口径数;调用方据此知道查事实接口有没有东西可取)。"""
    if getattr(session, "domain_reader", False):
        return session.fact_count(entity_id, scope or time_scope())
    scope = scope or time_scope()
    rows = session.run(f"MATCH (e:Entity {{kb_id: $kb, graph_version: $gv, id: $id}})-[:HAS_SPEC]->(f:Spec) "
                       f"WHERE {in_effect('f', observed='observed', scope=scope)} RETURN count(f) AS n",
                       kb=kb_id, gv=gv, id=str(entity_id), day=scope["day"]).data()
    return int((rows or [{}])[0].get("n") or 0)


def attach_evidence(session: Any, kb_id: str, gv: str, rows: list[dict[str, Any]], *, per_relation: int = EVIDENCE_PER_RELATION) -> None:
    """Attach a few evidence chunks to each relation (back to the chunk snapshot via EVIDENCES ->
    CONTRIBUTES_TO), together with the locators /context needs."""
    if getattr(session, "domain_reader", False):
        return session.attach_evidence(rows, per_relation)
    rids = [str(r["relation_id"]) for r in rows if r.get("relation_id")]
    if not rids:
        return
    data = session.run(
        """
        UNWIND $ids AS rid
        MATCH (tu:TextUnit {kb_id: $kb, graph_version: $gv})-[:EVIDENCES]->(rel:Relation {kb_id: $kb, graph_version: $gv, id: rid})
        WHERE coalesce(tu.kind, 'body') <> 'boilerplate'
        MATCH (c:QdrantChunkSnapshot)-[:CONTRIBUTES_TO]->(tu)
        RETURN rid, c.point_id AS point_id, c.chunk_uid AS chunk_uid, c.rel_path AS rel_path, c.doc_id AS doc_id,
               c.chunk_index AS chunk_index, c.content_version AS content_version, c.page_idx AS page_idx
        """, ids=rids, kb=kb_id, gv=gv).data()
    by_rid: dict[str, list[dict[str, Any]]] = {}
    for d in data:
        slot = by_rid.setdefault(str(d["rid"]), [])
        if len(slot) >= per_relation or any(x["point_id"] == str(d.get("point_id")) for x in slot):
            continue
        slot.append({"point_id": str(d.get("point_id")), "chunk_uid": d.get("chunk_uid"), "rel_path": d.get("rel_path"), "doc_id": d.get("doc_id"),
                     "chunk_index": d.get("chunk_index"), "content_version": d.get("content_version"), "page_idx": d.get("page_idx")})
    for r in rows:
        r["evidence"] = by_rid.get(str(r.get("relation_id")), [])


def entity_docs(session: Any, kb_id: str, gv: str, entity_id: str, *, limit: int = 12) -> list[str]:
    if getattr(session, "domain_reader", False):
        return session.entity_docs(entity_id, limit)
    rows = session.run(
        "MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: $id})-[:MENTIONED_IN]->(c:QdrantChunkSnapshot) "
        "WHERE c.rel_path IS NOT NULL RETURN DISTINCT c.rel_path AS rel_path LIMIT $limit", kb=kb_id, gv=gv, id=str(entity_id), limit=int(limit)).data()
    return sorted(str(r["rel_path"]) for r in rows if r.get("rel_path"))


def point_payloads(q: Any, collection: str, point_ids: Iterable[Any], *, keys: list[str] | None = None,
                   timeout: float | None = None, store: Any = None) -> dict[str, dict[str, Any]]:
    """Payloads of source chunks in the main collection (locators and active state; keys names other payload keys
    to fetch instead); points the main collection does not have are absent from the result."""
    if store is not None:
        return store.payloads(collection, list(point_ids), active_only=False, timeout=timeout)
    ids = sorted({str(p) for p in point_ids if p})
    meta: dict[str, dict[str, Any]] = {}
    extra = {"timeout": max(1, math.ceil(float(timeout)))} if timeout else {}      # Qdrant takes whole seconds only
    for start in range(0, len(ids), 256):
        for rec in q.retrieve(collection_name=collection, ids=ids[start:start + 256], with_payload=keys or EVIDENCE_PAYLOAD_KEYS,
                              with_vectors=False, **extra):
            meta[str(rec.id)] = dict(rec.payload or {})
    return meta


def _ascii_word(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _name_spans(low: str, name: Any) -> list[tuple[int, int]]:
    """Where a name occurs in the (lower-cased) text, as start / end offsets. A name that starts or ends with a
    letter or digit must not sit inside a longer word ("AI" must not match in "FAIL"); for a name written with
    spaces, like "ZK 200", the spelling without them counts too."""
    key = " ".join(str(name or "").lower().split())
    out: list[tuple[int, int]] = []
    for variant in dict.fromkeys((key, key.replace(" ", ""))):
        if len(variant) < NAME_MIN_CHARS:
            continue
        start = low.find(variant)
        while start >= 0 and len(out) < 16:
            end = start + len(variant)
            inside = (_ascii_word(variant[0]) and start > 0 and _ascii_word(low[start - 1])) \
                or (_ascii_word(variant[-1]) and end < len(low) and _ascii_word(low[end]))
            if not inside:
                out.append((start, end))
            start = low.find(variant, start + 1)
    return out


def excerpt_of(text: Any, names: Iterable[Any], anchors: Iterable[Any], *, limit: int = EXCERPT_CHARS) -> tuple[str, str]:
    """Cut the few sentences that name the far end out of one evidence chunk. names: the far end's title and
    aliases; anchors: the centre entity's title and aliases. Returns (excerpt, what was found): both = the names of
    both ends are in this chunk, other = only the far end, center = only the centre entity, none = neither (the
    excerpt is the head of the chunk). The search is literal, no model is involved; when both ends are present the
    occurrence of the far end closest to the centre entity is taken. The window starts at the beginning of a
    sentence (or line) where it can and ends at the end of one; a cut side gets an ellipsis."""
    raw = str(text or "")
    low = raw.lower()
    if len(low) != len(raw):          # lower-casing lengthens a few characters and the offsets no longer line up: search the text as it is
        low = raw
    other = sorted({s for n in names for s in _name_spans(low, n)})
    center = sorted({s for n in anchors for s in _name_spans(low, n)})
    if other:
        hit = min(other, key=lambda s: min(abs(s[0] - c[0]) for c in center)) if center else other[0]
        match = "both" if center else "other"
    elif center:
        hit, match = center[0], "center"
    else:
        hit, match = (0, 0), "none"
    lo = max(0, hit[0] - limit // 3)
    cut = max(raw.rfind(b, lo, hit[0]) for b in EXCERPT_BOUNDS)
    start = cut + 1 if cut >= 0 else lo
    end = min(len(raw), start + limit)
    if end < len(raw):
        tail = max(raw.rfind(b, max(start + limit // 2, hit[1]), end) for b in EXCERPT_BOUNDS)
        if tail >= 0:
            end = tail + 1
    body = " ".join(raw[start:end].split())
    if start > 0 and raw[start - 1] not in EXCERPT_BOUNDS:
        body = "…" + body
    if end < len(raw) and raw[end - 1] not in EXCERPT_BOUNDS:
        body += "…"
    return body, match


def evidence_entry(ev: dict[str, Any], payload: dict[str, Any] | None) -> dict[str, Any]:
    """Complete one evidence chunk with the locators /context needs (doc_id / chunk index / version), the
    position string for people, and whether it is still active; a point the main collection does not have is
    marked active=False."""
    if payload is None:
        ev["active"] = False
        return ev
    ev["active"] = bool(payload.get("is_active", True))
    for key in ("doc_id", "rel_path", "filename", "chunk_index", "content_version", "page_idx"):
        if ev.get(key) in (None, "") and payload.get(key) not in (None, ""):
            ev[key] = payload.get(key)
    ev["position"] = position(payload) or None
    ev["place"] = place(payload) or None
    return ev


def _squash(text: Any) -> str:
    return "".join(str(text or "").casefold().split())


def locate_facts(q: Any, collections: dict[str, str], specs: list[dict[str, Any]], sources: list[dict[str, Any]], *,
                 timeout: float | None = None, store: Any = None) -> list[str]:
    """Give every fact of /search the chunks it rests on (EVIDENCE_PER_FACT at most): the locators /context needs,
    the place string and whether the chunk is still active, in the row shape of the facts endpoint's evidence. A
    fact comes from one extraction unit that may span several chunks, and extraction does not record which chunk
    holds the value: when the value's wording appears in the text of exactly one of them (the property name is
    tried when the value does not settle it), that chunk moves to the front and is marked located, so the caller's
    citation and read-back land on it; otherwise the order stays and nothing is marked. Chunks already among the
    sources reuse their rows, the rest are fetched from the main collection; inactive or missing chunks go last.
    When one knowledge base cannot be read, its chunks keep only their ids (unknown, not marked inactive) and the
    return value carries a degraded note."""
    by_point = {str(s.get("point_id")): s for s in sources if s.get("point_id")}
    cited = [[str(p) for p in (sp.get("point_ids") or [])[:EVIDENCE_PER_FACT]] for sp in specs]
    fetched: dict[str, dict[str, Any]] = {}
    failed: set[str] = set()
    degraded: list[str] = []
    for kb, collection in collections.items():
        want = {p for sp, pids in zip(specs, cited) if sp.get("kb_id") == kb for p in pids if p not in by_point}
        if want:
            try:
                fetched.update(point_payloads(q, collection, want, keys=EVIDENCE_PAYLOAD_KEYS + ["text"], timeout=timeout, **({"store": store} if store is not None else {})))
            except Exception as exc:
                failed.add(kb)
                degraded.append(f"{kb}:spec_evidence: {type(exc).__name__}")
    squashed: dict[str, str] = {}

    def body(pid: str) -> str:
        if pid not in squashed:
            squashed[pid] = _squash(payload_text(by_point.get(pid) or fetched.get(pid) or {}))
        return squashed[pid]

    for sp, pids in zip(specs, cited):
        entries: list[dict[str, Any]] = []
        for pid in pids:
            row = by_point.get(pid)
            if row is not None:
                entries.append({"point_id": pid, "active": True, "doc_id": row.get("doc_id"), "rel_path": row.get("rel_path"),
                                "filename": row.get("doc"), "chunk_index": row.get("chunk_index"), "content_version": row.get("content_version"),
                                "page_idx": row.get("page_idx"), "position": row.get("position") or None, "place": row.get("place") or None})
            elif sp.get("kb_id") in failed:
                entries.append({"point_id": pid})
            else:
                entries.append(evidence_entry({"point_id": pid}, fetched.get(pid)))
        live = [i for i, ev in enumerate(entries) if ev.get("active")]
        if len(live) > 1:
            values = [v for v in (_squash(sp.get(k)) for k in ("value", "min", "typ", "max")) if len(v) >= 2]     # a value of one or two characters matches by chance
            held = [i for i in live if any(v in body(pids[i]) for v in values)]
            if len(held) != 1:
                name = _squash(sp.get("property"))
                named = [i for i in (held or live) if len(name) >= 2 and name in body(pids[i])]
                held = named if len(named) == 1 else []
            if held:
                entries[held[0]]["located"] = True
                entries.insert(0, entries.pop(held[0]))
        entries.sort(key=lambda ev: {True: 0, None: 1, False: 2}[ev.get("active")])       # stable: live chunks first, the caller reads back the first one
        if entries:
            sp["evidence"] = entries
    return degraded


def backfill_evidence(q: Any, collection: str, rows: list[dict[str, Any]], *, anchors: list[Any] | None = None, store: Any = None) -> None:
    """Chunk snapshot nodes carry no doc_id / chunk index / version; fill them in from the main
    collection by point_id so the evidence can be fed straight to /context; deactivated points are
    marked.
    With anchors (the centre entity's title and aliases) the original text is excerpted along the way: of a
    relation's active evidence chunks one is picked - chunks that name the far end before those that do not, among
    them text chunks before picture chunks (the text of a picture chunk is a description written by the vision
    model, not the document's own words), then whether both ends are named - the excerpt goes on that evidence
    entry (excerpt / excerpt_match) and the entry moves to the front; one taken from a picture chunk is marked
    visual=true."""
    ids = [ev.get("point_id") for r in rows for ev in r.get("evidence") or [] if ev.get("point_id")]
    if not ids or (q is None and store is None):
        return
    meta = point_payloads(q, collection, ids, **({"store": store} if store is not None else {}), keys=EVIDENCE_PAYLOAD_KEYS + EXCERPT_PAYLOAD_KEYS if anchors is not None else None)
    for r in rows:
        best: tuple[tuple[bool, bool, int, bool, int], dict[str, Any], str, str, dict[str, Any]] | None = None
        for i, ev in enumerate(r.get("evidence") or []):
            payload = meta.get(str(ev.get("point_id")))
            evidence_entry(ev, payload)
            if anchors is None or payload is None or not ev.get("active") or not payload.get("text"):
                continue
            body, match = excerpt_of(payload_text(payload), r.get("_names") or [], anchors)
            named, visual = match in ("both", "other"), bool(payload.get("visual_ref"))
            rank = (not named, visual and named, _MATCH_RANK[match], visual, i)
            if best is None or rank < best[0]:
                best = (rank, ev, body, match, payload)
        if best is not None:
            _, ev, body, match, payload = best
            ev["excerpt"], ev["excerpt_match"] = body, match
            if payload.get("block_type"):
                ev["block_type"] = payload["block_type"]
            if payload.get("visual_ref"):
                ev["visual"] = True
            r["evidence"].sort(key=lambda e: e is not ev)


def neighbors(settings: Settings, source: KBSource, *, entity: str | None, entity_id: str | None, limit: int = 20,
              types: list[str] | None = None, direction: str = "both", history: bool = False, as_of: str | None = None,
              q: Any = None, expected_graph_version: str | None = None, driver: Any = None, timeout: float | None = None, native: Any = None, store: Any = None,
              read_version: str | None = None) -> dict[str, Any]:
    """q / driver:服务共用的 Qdrant 客户端与 Neo4j driver;不传 driver 就现建、用完关掉。
    read_version:读这个保留着的版本(候选),不读现行版本。
    history / as_of:时间口径(见 time_scope);各类关系的条数、总数、实体名下的事实数都按同一口径数,
    time.hidden 是同样条件下被口径筛掉的关系条数。
    timeout:各条 Neo4j 查询的事务超时(秒),查现行版本号的那一条点查除外。"""
    from kb_pipeline.graph.neo4j_import import active_neo4j_graph_version, neo4j_driver
    from kb_pipeline.graph.recall import TimedSession

    direction = direction if direction in ("both", "out", "in") else "both"
    scope = time_scope(history=history, as_of=as_of)
    from . import docstatus
    if scope["mode"] == "current" and docstatus.graph_refresh_pending(settings, source, read_version):
        raise ValueError("graph_refresh_pending: source validity changed; current graph answers are temporarily unavailable")
    own_driver = driver is None and native is None
    if own_driver:
        driver = neo4j_driver(settings)
    try:
        gv = native.version if native is not None else (read_version or active_neo4j_graph_version(driver, source.kb_id))
        if expected_graph_version is not None and gv != expected_graph_version:
            from .library import StaleReference
            raise StaleReference("graph_version_changed: repeat the original lookup for a current graph reference")
        if not gv:
            raise KeyError(f"{source.kb_id} has no active graph")
        with (nullcontext(native) if native is not None else driver.session()) as session:
            if timeout and native is None:
                session = TimedSession(session, timeout)
            matches = resolve_entity(session, source.kb_id, gv, entity_id=entity_id, name=entity)
            if not matches:
                cands = native.dense_candidates(entity) if native is not None else dense_candidates(settings, source, entity or "", q=q, version=read_version) if entity else []
                return {"kb_id": source.kb_id, "graph_version": gv, "found": False, "entity": None, "matches": [], "candidates": cands,
                        "neighbors": [], "note": "no entity with that title or alias; pick one of the candidates by id"}
            if len(matches) > 1:
                return {"kb_id": source.kb_id, "kb_name": kb_name(source), "graph_version": gv,
                        "found": False, "ambiguous": True, "entity": None, "matches": matches, "candidates": matches,
                        "neighbors": [], "note": "multiple identities match; select an entity_id using type, scope and sources"}
            matches.sort(key=lambda m: (-int(m.get("degree") or 0), -float(m.get("pagerank") or 0.0)))
            center = matches[0]
            rows = neighbor_rows(session, source.kb_id, gv, str(center["id"]), limit=max(1, min(100, int(limit))), types=types,
                                 direction=direction, scope=scope)
            kinds = neighbor_kinds(session, source.kb_id, gv, str(center["id"]), direction=direction, scope=scope)
            every = kinds if scope["mode"] == "history" else neighbor_kinds(
                session, source.kb_id, gv, str(center["id"]), direction=direction, scope=time_scope(history=True))
            attach_evidence(session, source.kb_id, gv, rows)
            center["docs"] = entity_docs(session, source.kb_id, gv, str(center["id"]))
            center["facts"] = fact_count(session, source.kb_id, gv, str(center["id"]), scope=scope)
    finally:
        if own_driver:
            driver.close()
    backfill_evidence(q, source.collection, rows, store=native.store.chunks if native is not None else store, anchors=[center.get("title"), *(center.get("aliases") or [])])
    for r in rows:
        r.pop("_names", None)
    # Number of relations under the same filter (not bounded by limit): tells the caller whether what it got is everything
    wanted = {str(t) for t in (types or [])}
    total = sum(k["count"] for k in kinds if not wanted or str(k["type"]) in wanted)
    total_all = sum(k["count"] for k in every if not wanted or str(k["type"]) in wanted)
    return {"kb_id": source.kb_id, "kb_name": kb_name(source), "graph_version": gv, "found": True, "entity": center, "matches": matches[1:],
            "candidates": [], "neighbors": rows, "count": len(rows), "total": total, "has_more": total > len(rows),
            "predicates": kinds, "direction": direction, "types": list(types or []), "time": time_echo(scope, total_all - total)}


_names_lock = threading.Lock()
_names: dict[str, dict[str, Any]] = {}      # kb_id -> {"gv", "names": {normalized name: [(entity id, is it the title)]}, "entities": {id: title / type / relation count}}


def _name_key(name: Any) -> str:
    return "".join(str(name or "").casefold().split())


def name_index(session: Any, kb_id: str, gv: str) -> dict[str, Any]:
    """The names of every entity in this knowledge base's current graph version (titles and aliases, case and
    spaces ignored), kept in the process and rebuilt when the graph version changes.
    Finding entities by name in a question means checking every span of the question against every name; asking
    the graph database each time is a scan of the whole knowledge base, whereas after one read it is a few hundred
    dictionary lookups per question. Measured on 2026-10-02: a knowledge base of 49,000 entities takes 0.7 s to
    read and about 9 MB, three smaller ones 0.1-0.2 s. Entities that only appear on boilerplate pages and
    reference-number entities are left out."""
    with _names_lock:
        cur = _names.get(kb_id)
        if cur is not None and cur["gv"] == gv:
            return cur
    rows = session.run(
        "MATCH (e:Entity {kb_id: $kb, graph_version: $gv}) WHERE " + LIVE_ENTITY +
        " RETURN e.id AS id, e.title AS title, e.type AS type, e.scope AS scope, e.aliases AS aliases, e.degree AS degree", kb=kb_id, gv=gv).data()
    names: dict[str, list[tuple[str, bool]]] = {}
    entities: dict[str, dict[str, Any]] = {}
    for r in rows:
        eid = str(r.get("id") or "")
        if not eid:
            continue
        entities[eid] = {"id": eid, "title": r.get("title"), "type": r.get("type"), "scope": r.get("scope"), "degree": int(r.get("degree") or 0)}
        for i, name in enumerate([r.get("title"), *(r.get("aliases") or [])]):
            key = _name_key(name)
            if NAME_MIN_CHARS <= len(key) <= NAME_MAX_CHARS:
                names.setdefault(key, []).append((eid, i == 0))
    built = {"gv": gv, "names": names, "entities": entities}
    with _names_lock:
        _names[kb_id] = built
    return built


def named_entities(question: str, index: dict[str, Any]) -> list[dict[str, Any]]:
    """Entities the question names: a title or alias appears whole in the question (case and spaces ignored; names
    in scripts without word spacing count too).
    A name of letters / digits must not sit inside a longer word; an occurrence wholly covered by a longer name does
    not count (the "Northwind" inside "Northwind Gateway"). Shared names retain every matching identity and are
    marked ambiguous; connection counts must not silently decide which identity a question means.
    Each carries _rank: 2 for a name with letters or digits or of four characters and more, 1 for three characters,
    0 for a two-character word without them (a common word can be an entity too; whether such a short name counts is
    for the caller to decide); the result is ordered by _rank, then by relation count."""
    question = str(question or "")
    flat: list[str] = []
    at: list[int] = []                 # where each character of flat sits in the question (word boundaries are checked in the original after whitespace is dropped and case folded)
    for i, ch in enumerate(question):
        if ch.isspace():
            continue
        for c in ch.casefold():
            flat.append(c)
            at.append(i)
    text = "".join(flat)
    names = index["names"]
    spans: list[tuple[int, int]] = []
    for start in range(len(text)):
        if _ascii_word(text[start]) and at[start] > 0 and _ascii_word(question[at[start] - 1]):
            continue
        for end in range(start + NAME_MIN_CHARS, min(len(text), start + NAME_MAX_CHARS) + 1):
            if text[start:end] not in names:
                continue
            last = at[end - 1]
            if _ascii_word(text[end - 1]) and last + 1 < len(question) and _ascii_word(question[last + 1]):
                continue
            spans.append((start, end))
    spans.sort(key=lambda s: (s[0] - s[1], s[0]))
    kept: list[tuple[int, int]] = []
    for s in spans:
        if not any(k[0] <= s[0] and s[1] <= k[1] and k[1] - k[0] > s[1] - s[0] for k in kept):
            kept.append(s)
    entities = index["entities"]
    found: dict[str, dict[str, Any]] = {}
    for start, end in kept:
        key = text[start:end]
        rank = 2 if len(key) >= 4 or any(_ascii_word(c) for c in key) else len(key) - 2
        ids = sorted({eid for eid, _ in names[key]})
        for eid in ids:
            if eid not in found or rank > found[eid]["_rank"]:
                found[eid] = {**entities[eid], "_rank": rank, "_key": key, "ambiguous": len(ids) > 1}
    return sorted(found.values(), key=lambda e: (-e["_rank"], -e["degree"], str(e.get("title") or "")))


def neighborhoods(settings: Settings, sources: dict[str, KBSource], graph_versions: dict[str, str], question: str,
                  seeds: list[dict[str, Any]], *, limit: int, per_entity: int = NEIGHBORHOOD_SIZE, driver: Any = None,
                  timeout: float | None = None, scope: dict[str, Any] | None = None,
                  hit_points: list[tuple[str, str]] | None = None) -> list[dict[str, Any]]:
    """/search 附带的「主体的一跳邻域」:调用方(agent)看了它再决定要不要调邻域接口继续走,不必先为每个主体各查一次。
    graph_versions:选中的、有图的库 → 现行图版本(按选库的顺序);seeds:图路返回的实体行(带 kb_id,已按得分降序)。
    主体先取题目里点名的实体(named_entities),不够再按图路种子的得分补,几个库合在一起一共 limit 个:
    · 图路种子是与问题语义最接近的实体,常常不是题目问的那个主体(2026-10-02 实测一道对比题:得分前五是对比维度的小实体,
      被比的两个主体都没进前五),所以点名的优先;
    · 两三个字的中文名字太容易误中(泛指词可能碰巧与实体名相同),
      这类短名字要同时是图路种子才算数;
    · 补位的种子同一个库里同名的只取第一个(同名不同作用域的实体常常一起命中),在图里什么都没连着的不占位置。
    每个主体给:关系总数、名下事实条数、各类关系(谓语)的条数、权重最高的 per_entity 条关系(谓语、方向、对端及对端
    自己的关系数);同一个对端只列权重最高的那一条(两个实体之间常有好几条谓语不同的关系,不让一个对端占满)。
    只给线索,不带证据和摘录:要核对某条关系时调邻域接口。关系与事实按 /search 的时间口径数(scope,默认现行)。"""
    from kb_pipeline.graph.neo4j_import import neo4j_driver
    from kb_pipeline.graph.recall import TimedSession

    deadline = time.monotonic() + timeout if timeout else None
    scope = scope or time_scope()
    own_driver = driver is None
    if own_driver:
        driver = neo4j_driver(settings)
    try:
        with driver.session() as session:
            if timeout:
                session = TimedSession(session, timeout, deadline=deadline)
            if hit_points is not None:
                from kb_pipeline.graph.neo4j_import import graph_uid
                from . import docstatus
                if scope["mode"] == "current":
                    graph_versions = {kb: gv for kb, gv in graph_versions.items()
                                      if not docstatus.graph_refresh_pending(settings, sources[kb], gv)}
                chunk_uids = [graph_uid(kb, graph_versions[kb], "QdrantChunkSnapshot", point)
                              for kb, point in hit_points if kb in graph_versions]
                if chunk_uids:
                    seeds = session.run(
                        f"""UNWIND $uids AS uid
                        MATCH (c:QdrantChunkSnapshot {{uid: uid}})<-[m:MENTIONED_IN]-(e:Entity)
                        WHERE e.kb_id = c.kb_id AND e.graph_version = c.graph_version AND {LIVE_ENTITY}
                        RETURN e.kb_id AS kb_id, e.id AS id, count(DISTINCT c) AS overlap,
                               sum(coalesce(m.count, 1)) AS mentions
                        ORDER BY overlap DESC, mentions DESC, kb_id, id LIMIT 4""",
                        uids=chunk_uids).data()
            seeded = {(str(e.get("kb_id")), str(e.get("id"))) for e in seeds}
            indexes = {kb: name_index(session, kb, gv) for kb, gv in graph_versions.items()}
            named = [{**e, "kb_id": kb, "named": True} for kb, index in indexes.items() for e in named_entities(question, index)
                     if e["_rank"] >= 2 or (kb, e["id"]) in seeded]
            order = {kb: i for i, kb in enumerate(graph_versions)}
            named.sort(key=lambda e: (-e["_rank"], order[e["kb_id"]], -e["degree"]))
            subjects = named[:limit]
            taken = {(s["kb_id"], s["id"]) for s in subjects}
            used = {(s["kb_id"], s["_key"]) for s in subjects}
            for seed in seeds:
                if len(subjects) >= limit:
                    break
                kb, eid = str(seed.get("kb_id")), str(seed.get("id") or "")
                entity = (indexes.get(kb) or {"entities": {}})["entities"].get(eid)
                if entity is None or (kb, eid) in taken or (kb, _name_key(entity.get("title"))) in used:
                    continue
                taken.add((kb, eid))
                used.add((kb, _name_key(entity.get("title"))))
                subjects.append({**entity, "kb_id": kb, "named": False})
            rel_rows: dict[tuple[str, str], dict[str, Any]] = {}
            facts: dict[tuple[str, str], int] = {}
            for kb in graph_versions:
                from . import docstatus
                if hit_points is None and scope["mode"] == "current" and docstatus.graph_refresh_pending(settings, sources[kb], graph_versions[kb]):
                    continue
                ids = [s["id"] for s in subjects if s["kb_id"] == kb and not s.get("ambiguous")]
                if not ids:
                    continue
                for r in session.run(
                        f"""
                        UNWIND $ids AS eid
                        MATCH (e:Entity {{kb_id: $kb, graph_version: $gv, id: eid}})-[r:RELATED_TO]-(n:Entity)
                        WHERE coalesce(r.boilerplate, false) = false AND coalesce(n.reference, false) = false
                          AND coalesce(r.traversable, false) = true
                          AND ($vf > 0 OR coalesce(r.type_violation, false) = false)
                          AND {in_effect("r", observed="observed_first", scope=scope)}
                        WITH eid, r, n, (startNode(r).id = eid) AS outgoing,
                             coalesce(r.weight, 0) * (CASE WHEN coalesce(r.type_violation, false) THEN $vf ELSE 1.0 END) AS w
                        ORDER BY w DESC, coalesce(n.pagerank, 0) DESC, r.id, n.id
                        RETURN eid, count(r) AS total, collect(r.type) AS kinds,
                               collect({{relation_id: r.id, type: r.type, outgoing: outgoing, directed: coalesce(r.directed, false), weight: w,
                                        type_violation: coalesce(r.type_violation, false),
                                        other_id: n.id, other_title: n.title, other_type: n.type, other_degree: n.degree}})[0..$k] AS top
                        """, ids=ids, kb=kb, gv=graph_versions[kb], k=int(per_entity) * NEIGHBORHOOD_SCAN, day=scope["day"],
                        vf=violation_weight()).data():
                    rel_rows[(kb, str(r.get("eid")))] = r
                for r in session.run(
                        "UNWIND $ids AS eid MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: eid}) "
                        f"RETURN eid, size([(e)-[:HAS_SPEC]->(f:Spec) WHERE {in_effect('f', observed='observed', scope=scope)} | 1]) AS facts",
                        ids=ids, kb=kb, gv=graph_versions[kb], day=scope["day"]).data():
                    facts[(kb, str(r.get("eid")))] = int(r.get("facts") or 0)
    finally:
        if own_driver:
            driver.close()
    out: list[dict[str, Any]] = []
    for s in subjects:
        if s.get("ambiguous"):
            out.append({"kb_id": s["kb_id"], "id": s["id"], "title": s.get("title"), "type": s.get("type"),
                        "scope": s.get("scope"), "graph_version": graph_versions[s["kb_id"]],
                        "named": True, "ambiguous": True, "neighbors": []})
            continue
        key = (s["kb_id"], s["id"])
        row = rel_rows.get(key) or {}
        counts: dict[str, int] = {}
        for kind in row.get("kinds") or []:
            counts[str(kind)] = counts.get(str(kind), 0) + 1
        total = int(row.get("total") or 0)
        if not s["named"] and not total and not facts.get(key):
            continue
        top: dict[str, dict[str, Any]] = {}
        for t in row.get("top") or []:
            if len(top) < per_entity:
                top.setdefault(str(t.get("other_id")), t)
        out.append({"kb_id": s["kb_id"], "id": s["id"], "title": s.get("title"), "type": s.get("type"), "named": bool(s["named"]),
                    "scope": s.get("scope"), "graph_version": graph_versions[s["kb_id"]],
                    "relations": total, "facts": facts.get(key, 0),
                    "predicates": [{"type": k, "count": n} for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:NEIGHBORHOOD_KINDS]],
                    "neighbors": [{"relation_id": t.get("relation_id"), "type": t.get("type"), "direction": "out" if t.get("outgoing") else "in",
                                   "directed": bool(t.get("directed")), "weight": t.get("weight"),
                                   "other": {"id": t.get("other_id"), "title": t.get("other_title"), "type": t.get("other_type"),
                                             "degree": t.get("other_degree")}} for t in top.values()]})
    return out


def _lowered(values: Iterable[Any] | None) -> list[str]:
    return sorted({str(v).strip().casefold() for v in (values or []) if str(v).strip()})


ENTITY_KINDS = ("instance", "class", "all")


def list_entities(settings: Settings, source: KBSource, *, types: list[str] | None = None, uppers: list[str] | None = None,
                  kind: str = "all", name: str | None = None, limit: int = 50, offset: int = 0, driver: Any = None,
                  timeout: float | None = None, native: Any = None, read_version: str | None = None) -> dict[str, Any]:
    """按类型 / 上层类 / 类与实例 / 名字列出现行图版本里的实体,带总数与翻页,按 pagerank 降序(「全部 / 所有」类问题用)。
    第一页(offset=0)另带各类型的实体数(含其中几个是类别名),调用方据此看这个库有哪些类型、各有多少。
    每个实体带提到它最多的几份文档(docs)和文档总数(doc_count),清单里的条目可以直接引用。
    types 按类型链匹配(给父类型就连子类型一起列);uppers 是八个上层类;两者不分大小写、各自取并集、两者之间取交集。
    kind 默认都列(每行带 kind);instance 只列具体的,class 只列类别名(「传感器」这种泛指的)。默认不筛是因为模型对
    专业术语的判法偏「类」:泛指术语经常标成 class(10-24 一组评估中占四分之三),筛掉就列不全了。
    name 是标题、别名或外部编号里包含的一段文字。
    列出的是图谱里登记的实体(模型抽取的结果),不是资料里的完整清单;只出现在样板页上的与引用编号类的不列。"""
    from kb_pipeline.graph.neo4j_import import active_neo4j_graph_version, neo4j_driver
    from kb_pipeline.graph.recall import TimedSession

    limit = max(1, min(LIST_LIMIT_MAX, int(limit)))
    offset = max(0, int(offset))
    kind = kind if kind in ENTITY_KINDS else "all"
    filters = {"types": _lowered(types), "uppers": _lowered(uppers), "kind": kind, "name": str(name or "").strip().casefold()}
    where = (LIVE_ENTITY + " AND ($types = [] OR any(t IN coalesce(e.type_path, [toLower(e.type)]) WHERE t IN $types))"
             " AND ($uppers = [] OR toLower(coalesce(e.upper, 'entity')) IN $uppers)"
             " AND ($kind = 'all' OR coalesce(e.kind, 'instance') = $kind)"
             " AND ($name = '' OR toLower(e.title) CONTAINS $name OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) CONTAINS $name)"
             " OR any(x IN coalesce(e.external_ids, []) WHERE toLower(x) CONTAINS $name))")
    own_driver = driver is None and native is None
    if own_driver:
        driver = neo4j_driver(settings)
    try:
        gv = native.version if native is not None else (read_version or active_neo4j_graph_version(driver, source.kb_id))
        if not gv:
            raise KeyError(f"{source.kb_id} has no active graph")
        params = {"kb": source.kb_id, "gv": gv, "types": filters["types"], "uppers": filters["uppers"], "kind": kind,
                  "name": filters["name"]}
        with (nullcontext(native) if native is not None else driver.session()) as session:
            if timeout and native is None:
                session = TimedSession(session, timeout)
            if native is not None:
                total, rows, type_rows, doc_rows = native.list_entities(filters, offset, limit)
            else:
                head = "MATCH (e:Entity {kb_id: $kb, graph_version: $gv}) WHERE "
                total = int((session.run(head + where + " RETURN count(e) AS total", **params).data() or [{}])[0].get("total") or 0)
                rows = session.run(
                    head + where + f" RETURN {ENTITY_RETURN} "
                    "ORDER BY coalesce(e.pagerank, 0) DESC, e.id SKIP $offset LIMIT $limit", offset=offset, limit=limit, **params).data()
                type_rows = None
                if offset == 0:
                    type_rows = session.run(
                        head + LIVE_ENTITY + " RETURN e.type AS etype, coalesce(e.upper, 'entity') AS upper, count(e) AS n, "
                        "sum(CASE WHEN e.kind = 'class' THEN 1 ELSE 0 END) AS classes ORDER BY n DESC, etype LIMIT 100",
                        kb=source.kb_id, gv=gv).data()
                # 每个实体出自哪些文档:清单里的条目要能直接引用,不必为了找出处再各查一次
                doc_rows = session.run(
                    "UNWIND $ids AS eid "
                    "MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: eid})-[:MENTIONED_IN]->(c:QdrantChunkSnapshot) "
                    "WHERE c.rel_path IS NOT NULL "
                    "WITH eid, c.rel_path AS rel_path, count(c) AS mentions ORDER BY mentions DESC, rel_path "
                    "RETURN eid, collect(rel_path)[..$top] AS docs, count(rel_path) AS doc_count",
                    ids=[str(r.get("id")) for r in rows], kb=source.kb_id, gv=gv, top=LIST_DOCS_PER_ENTITY).data() if rows else []
    finally:
        if own_driver:
            driver.close()
    docs_of = {str(d.get("eid")): d for d in doc_rows}
    entities = []
    for r in rows:
        row = _entity_row(r)
        row["description"] = str(row.get("description") or "")[:LIST_DESCRIPTION_CHARS] or None
        found = docs_of.get(str(row.get("id"))) or {}
        row["docs"] = [str(d) for d in (found.get("docs") or [])]
        # 文档数以建图时记的全数为准(出现在几份文档里,来源只存前几个);老一点的节点没有就按提及数
        row["doc_count"] = int(row.get("doc_count") or found.get("doc_count") or 0)
        entities.append(row)
    out = {"kb_id": source.kb_id, "kb_name": kb_name(source), "graph_version": gv, "filters": filters,
           "total": total, "offset": offset, "limit": limit, "count": len(entities), "has_more": offset + len(entities) < total,
           "entities": entities}
    if type_rows is not None:
        out["types"] = [{"type": r.get("etype"), "upper": r.get("upper"), "count": int(r.get("n") or 0),
                         "classes": int(r.get("classes") or 0)} for r in type_rows]
    return out


def series_members(session: Any, kb_id: str, gv: str, keys: Iterable[Any], *,
                   scope: dict[str, Any] | None = None, doc_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Series evidence uses the same time scope as the fact rows it accompanies."""
    wanted = sorted({str(k) for k in keys if k})
    if not wanted:
        return {}
    scope = scope or time_scope()
    effect = in_effect("f", observed="observed", scope=scope)
    rows = session.run(
        f"MATCH (f:Spec {{kb_id: $kb, graph_version: $gv}}) WHERE f.series_key IN $keys AND {effect} "
        "AND ($doc IS NULL OR f.doc_id = $doc) "
        "RETURN f.series_key AS series_key, f.id AS id, f.value AS value, f.min AS min, f.typ AS typ, f.max AS max, f.unit AS unit, "
        "f.unit_canonical AS unit_canonical, f.valid_from AS valid_from, f.valid_until AS valid_until, f.time_basis AS time_basis, f.period_text AS period_text, f.observed_at AS observed_at, f.observed AS observed, f.axis AS axis, f.series_index AS series_index "
        "ORDER BY series_key, coalesce(f.series_index, 0), f.id", kb=kb_id, gv=gv, keys=wanted, day=scope["day"], doc=doc_id).data()
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        members = out.setdefault(str(r["series_key"]), [])
        if len(members) < SERIES_MEMBERS_MAX:
            members.append({**{k: r.get(k) for k in ("id", "value", "min", "typ", "max", "unit", "unit_canonical", "valid_from", "valid_until", "time_basis", "period_text", "observed_at", "observed", "series_index")},
                            "when": when_text(r) or None})
    return out


def list_facts(settings: Settings, source: KBSource, *, subject: str | None = None, subject_id: str | None = None,
               prop: str | None = None, match: str = "auto", doc_id: str | None = None, conflict_only: bool = False,
               history: bool = False, as_of: str | None = None,
               limit: int = 50, offset: int = 0, fields: tuple[str, ...] | None = None, q: Any = None, expected_graph_version: str | None = None, content_version: str | None = None, driver: Any = None,
               timeout: float | None = None, native: Any = None, store: Any = None, read_version: str | None = None) -> dict[str, Any]:
    """按主体 / 属性 / 文档列出现行图版本里的限定事实,带总数与翻页(「某主体的全部参数」「某属性在各主体上的值」
    「这份文档里登记了哪些事实」「哪些值在不同文档里对不上」用)。
    主体按 id 或名字(标题 / 别名)找,沿 HAS_SPEC 边取它名下的事实;同名多个时返回候选,由调用方选定 ID。
    属性按名字 / 符号 / 规范概念名匹配:match=auto 先精确、一条都没有再按包含;命中的概念键下的各种写法一并带回
    (「TC」「总胆固醇测量结果」被概念规范化折成一个的那些)。
    doc_id 只要出自这份文档的事实;conflict_only 只要带跨文档冲突组的事实,同一组排在一起。各条件之间取交集;
    属性先精确后包含的那次试探也在文档 / 冲突的范围里做,免得精确写法只在别的文档里有、这份文档里一条都取不到。
    事实行取自事实集合的负载,与 /search 的 specs 同一个投影,所以线索串、序列、冲突、来源核验的口径都一样;
    每行另带证据切片的定位(可直接拿去 /context)、挂在哪个实体下(subject_id)、出自哪份文档(doc_id)。
    给了主体或文档时,第一页附这个范围里的属性清单。
    时间口径(history / as_of,见 time_scope):默认保留各时间点的原文声明,series_text 补齐同一查询范围的时间档位;
    属性试探不受口径影响(只认写法),总数、清单、属性清单都按口径数,time.hidden 是被筛掉的条数。"""
    from kb_pipeline.graph.neo4j_import import active_neo4j_graph_version, neo4j_driver
    from kb_pipeline.graph.recall import TimedSession, spec_result_row
    from kb_pipeline.graph.vectors import point_id_for
    from kb_pipeline.vector.qdrant import graph_collection_alias, graph_collection_name

    from .evidence import numbered, spec_rows

    limit = max(1, min(LIST_LIMIT_MAX, int(limit)))
    offset = max(0, int(offset))
    needle = str(prop or "").strip().lower()
    match = match if match in ("auto", "exact", "contains") else "auto"
    tscope = time_scope(history=history, as_of=as_of)
    from . import docstatus
    if tscope["mode"] == "current" and docstatus.graph_refresh_pending(settings, source, read_version):
        raise ValueError("graph_refresh_pending: source validity changed; current graph answers are temporarily unavailable")
    effect = in_effect("f", observed="observed", scope=tscope)
    base = {"kb_id": source.kb_id, "kb_name": kb_name(source)}
    own_driver = driver is None and native is None
    if own_driver:
        driver = neo4j_driver(settings)
    try:
        gv = native.version if native is not None else (read_version or active_neo4j_graph_version(driver, source.kb_id))
        if expected_graph_version is not None and gv != expected_graph_version:
            from .library import StaleReference
            raise StaleReference("graph_version_changed: repeat the original lookup for a current graph reference")
        if not gv:
            raise KeyError(f"{source.kb_id} has no active graph")
        if content_version is not None:
            from .library import require_document_version
            if not doc_id:
                raise ValueError("content_version requires a document")
            require_document_version(settings, source, doc_id, content_version, graph_version=gv)
        base["graph_version"] = gv
        with (nullcontext(native) if native is not None else driver.session()) as session:
            if timeout and native is None:
                session = TimedSession(session, timeout)
            center: dict[str, Any] | None = None
            matches: list[dict[str, Any]] = []
            if subject or subject_id:
                matches = resolve_entity(session, source.kb_id, gv, entity_id=subject_id, name=subject)
                if not matches:
                    cands = native.dense_candidates(subject) if native is not None else dense_candidates(settings, source, subject or "", q=q, version=read_version) if subject else []
                    return {**base, "found": False, "subject": None, "matches": [], "candidates": cands, "total": 0, "count": 0, "facts": [],
                            "note": "no entity with that title or alias; pick one of the candidates by id"}
                if len(matches) > 1:
                    return {**base, "found": False, "ambiguous": True, "subject": None, "matches": matches, "candidates": matches,
                            "total": 0, "count": 0, "facts": [], "note": "multiple identities match; select a subject_id"}
                matches.sort(key=lambda m: (-int(m.get("degree") or 0), -float(m.get("pagerank") or 0.0)))
                center = matches[0]
            if native is not None:
                picked, subject_ids, members, properties, matched, keys, every, total = native.select_facts(
                    center, needle, match, doc_id, conflict_only, tscope, offset, limit)
            else:
                scope = ("MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: $sid})-[:HAS_SPEC]->(f:Spec)" if center is not None
                         else "MATCH (f:Spec {kb_id: $kb, graph_version: $gv})")
                params: dict[str, Any] = {"kb": source.kb_id, "gv": gv, "p": needle, "keys": [], "day": tscope["day"]}
                if center is not None:
                    params["sid"] = str(center["id"])
                # The document and conflict conditions go into the property probe, the count and the listing; the property
                # summary is scoped by the document only (it answers "which properties does this scope have")
                in_doc = "f.doc_id = $doc" if doc_id else ""
                if doc_id:
                    params["doc"] = str(doc_id)
                narrow = " AND ".join(c for c in (in_doc, "f.conflict_group IS NOT NULL" if conflict_only else "") if c)
                also = f" AND {narrow}" if narrow else ""
                where, matched, keys = "true", None, []
                if needle:
                    for mode in (("exact", "contains") if match == "auto" else (match,)):
                        found_keys = session.run(f"{scope} WHERE {FACT_MATCH[mode]}{also} RETURN DISTINCT f.concept_key AS key LIMIT $top",
                                                 top=CONCEPT_KEYS_MAX, **params).data()
                        if found_keys:
                            matched, keys = mode, [str(r["key"]) for r in found_keys if r.get("key")]
                            break
                    params["keys"] = keys
                    # every spelling under the matched concept keys, plus the facts the text matches directly (facts of
                    # older graphs without concept keys can only be reached by the latter)
                    where = f"(f.concept_key IN $keys OR {FACT_MATCH[matched]})" if matched else "false"
                where += also
                every = None
                if tscope["mode"] != "history":
                    every = int((session.run(f"{scope} WHERE {where} RETURN count(f) AS total", **params).data() or [{}])[0].get("total") or 0)
                where += f" AND {effect}"
                total = int((session.run(f"{scope} WHERE {where} RETURN count(f) AS total", **params).data() or [{}])[0].get("total") or 0)
                order = "coalesce(f.concept, f.property, ''), coalesce(f.valid_from, ''), coalesce(f.series_index, 0), f.id"
                if center is None:
                    order = "coalesce(f.subject, ''), " + order
                if conflict_only:
                    order = "coalesce(f.conflict_group, ''), " + order          # the facts of one conflict group side by side
                row_map = "f {" + ", ".join(f".{k}" for k in _FACT_BASIC) + "}"
                if center is not None:
                    listing = f"{scope} WHERE {where} RETURN {row_map} AS row, e.id AS subject_id ORDER BY {order} SKIP $offset LIMIT $limit"
                else:
                    # Sort and page first, then find the subjects: one lookup for each of this page's few dozen facts. A fact
                    # can hang under several subjects; the smallest id is taken so the result is stable. Aggregation drops
                    # the row order, so the rows are sorted again by the same order before returning
                    listing = (f"{scope} WHERE {where} WITH f ORDER BY {order} SKIP $offset LIMIT $limit "
                               "OPTIONAL MATCH (s:Entity {kb_id: $kb, graph_version: $gv})-[:HAS_SPEC]->(f) "
                               f"WITH f, min(s.id) AS subject_id RETURN {row_map} AS row, subject_id ORDER BY {order}")
                records = session.run(listing, offset=offset, limit=limit, **params).data() if total else []
                picked = [dict(r.get("row") or {}) for r in records]
                subject_ids = [r.get("subject_id") for r in records]
                members = series_members(session, source.kb_id, gv, (r.get("series_key") for r in picked), scope=tscope, doc_id=doc_id)
                properties = None
                if (center is not None or doc_id) and offset == 0:
                    properties = session.run(
                        f"{scope} WHERE {in_doc or 'true'} AND {effect} "
                        "RETURN coalesce(f.concept, f.property) AS concept, f.concept_key AS concept_key, count(f) AS n "
                        "ORDER BY n DESC, concept LIMIT $top", top=PROPERTY_SUMMARY_LIMIT, **params).data()
    finally:
        if own_driver:
            driver.close()
    degraded: list[str] = []
    payloads: dict[str, dict[str, Any]] = {}
    fact_ids = [str(r["id"]) for r in picked]
    if (q is not None or native is not None) and fact_ids:
        by_point = {point_id_for(gv, fid): fid for fid in fact_ids}
        try:
            ids = list(by_point)
            if native is not None:
                payloads = {by_point[pid]: pl for pid, (pl, _) in native.store.graph.vectors.lookup(
                    native.collection("spec"), ids).items() if pid in by_point}
            else:
                for start in range(0, len(ids), 256):
                    spec_collection = (graph_collection_name(source.collection, "spec", read_version) if read_version
                                       else graph_collection_alias(source.collection, "spec"))
                    for rec in q.retrieve(collection_name=spec_collection, ids=ids[start:start + 256],
                                          with_payload=True, with_vectors=False):
                        pl = dict(rec.payload or {})
                        if str(pl.get("graph_version") or gv) == gv and str(rec.id) in by_point:
                            payloads[by_point[str(rec.id)]] = pl
        except Exception as exc:
            degraded.append(f"spec_payload: {type(exc).__name__}")
    raw = [spec_result_row(payloads[fid]) if fid in payloads else {**{k: r.get(k) for k in _FACT_BASIC}, "point_ids": []}
           for fid, r in zip(fact_ids, picked)]
    for row in raw:
        if isinstance(row.get("source_locator"), str):
            try:
                row["source_locator"] = json.loads(row["source_locator"])
            except (ValueError, TypeError):
                row["source_locator"] = None
    for row, r, sid in zip(raw, picked, subject_ids):
        # the payload projection (shared with /search) carries neither: the source document comes from the graph
        # database, with the payload's as a fallback
        row["doc_id"] = r.get("doc_id") or (payloads.get(str(r["id"])) or {}).get("doc_id")
        row["subject_id"] = sid
        # 时间与状态以图库为准(负载与它同一次建图写入,图库这份不受别名切换影响)
        for k in ("observed", "superseded_by", "superseded_on", "doc_status", "source_kind", "lapses",
                  "fact_kind", "time_basis", "observed_at", "subject_origin", "quality_state", "flag_status", "extraction_evidence"):
            if r.get(k) not in (None, ""):
                row[k] = r[k]
        if row.get("series_key") and members.get(str(row["series_key"])):
            row["series_members"] = members[str(row["series_key"])]
        with_status(row, tscope)
    missing = sum(1 for fid in fact_ids if fid not in payloads)
    if missing and not degraded:
        # the alias of the fact collection points at another version (the few seconds of a publish switch): only
        # the basic graph-database fields are available
        degraded.append(f"spec_payload_missing: {missing}")
    cited = {fid: [str(p) for p in (row.get("point_ids") or [])[:EVIDENCE_PER_FACT]] for fid, row in zip(fact_ids, raw)}
    meta: dict[str, dict[str, Any]] | None = None
    if (q is not None or native is not None) and any(cited.values()):
        try:
            meta = point_payloads(q, source.collection, [p for pids in cited.values() for p in pids], store=native.store.chunks if native is not None else store)
        except Exception as exc:
            degraded.append(f"point_meta: {type(exc).__name__}")
    # conclusions only from source points that were checked: when the main collection gave nothing back the state
    # is "unknown", not "no longer valid"
    point_active = None if meta is None else {p: bool(meta[p].get("is_active", True)) if p in meta else False
                                              for pids in cited.values() for p in pids}
    shaped = spec_rows(raw, source_ns={}, limit_hints=len(raw), point_active=point_active)
    for fid, row in zip(fact_ids, shaped):
        row["evidence"] = [evidence_entry({"point_id": p}, meta.get(p)) if meta is not None else {"point_id": p} for p in cited[fid]]
    facts = numbered(shaped, tuple(dict.fromkeys(tuple(fields or ()) + ("evidence",))))
    for i, row in enumerate(facts):
        row["n"] = offset + i + 1
    out = {**base, "found": True, "subject": center, "matches": matches[1:], "candidates": [],
           "property": {"query": str(prop).strip(), "matched": matched, "concepts": len(keys)} if needle else None,
           "total": total, "offset": offset, "limit": limit, "count": len(facts), "has_more": offset + len(facts) < total,
           "facts": facts, "time": time_echo(tscope, (every - total) if every is not None else None)}
    if properties is not None:
        out["properties"] = [{"concept": r.get("concept"), "concept_key": r.get("concept_key"), "count": int(r.get("n") or 0)}
                             for r in properties]
    if doc_id or conflict_only:
        out["filters"] = {k: v for k, v in (("doc_id", doc_id), ("conflict_only", True if conflict_only else None)) if v}
    if degraded:
        out["degraded"] = degraded
    return out


def list_pages(settings: Settings, source: KBSource, *, kind: str | None = None, title: str | None = None, page_id: str | None = None,
               entity_id: str | None = None, doc_id: str | None = None, with_text: bool = True, limit: int = 20, offset: int = 0,
               paths: dict[str, str] | None = None, q: Any = None, history: bool = False, as_of: str | None = None, native: Any = None) -> dict[str, Any]:
    """编译页(主体页 / 时间线页 / 来源页 / 索引页)的清单与全文:调用方要整页读,不必靠检索碰运气命中。
    页面集合很小(每库几百个点),整个集合 scroll 一遍、在进程里筛选排序翻页,比给每种筛选建 payload 索引简单;
    走别名,读到的就是现行版本。集合不存在(这个库没有图谱或没生成页面)→ KeyError。
    entity_keys 换成实体 id(与实体集合、图库里实体的 id 同一个算法),调用方可以直接拿去查邻域 / 事实;
    doc_ids 按 paths(状态库的 doc_id → rel_path)换成路径,换不到的位置留空、doc_id 照留。
    kinds 是整个集合按类别的计数,不受筛选影响。页面正文在写入时已截到 8000 字以内。"""
    from kb_pipeline.graph.vectors import entity_id as entity_id_for
    from kb_pipeline.vector.qdrant import client as qdrant_client, graph_collection_alias

    limit = max(1, min(100, int(limit)))
    offset = max(0, int(offset))
    if native is not None:
        pages = native.payloads("page")
        paths = paths or {r["doc_id"]: r.get("rel_path") for r in native.nodes("Document")}
    else:
        if q is None:
            q = qdrant_client(settings.qdrant_url, settings.qdrant_api_key)
        alias = graph_collection_alias(source.collection, "page")
        pages: list[dict[str, Any]] = []
        cursor = None
        try:
            while True:
                points, cursor = q.scroll(collection_name=alias, limit=PAGE_SCROLL, offset=cursor, with_payload=True, with_vectors=False)
                pages.extend(dict(p.payload or {}) for p in points)
                if cursor is None or not points:
                    break
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:          # no such collection: no graph, or this graph version generated no pages
                raise KeyError(f"{source.kb_id} has no compiled pages") from exc
            raise
    from . import docstatus
    scope = time_scope(history=history, as_of=as_of)
    pending = scope["mode"] == "current" and docstatus.graph_refresh_pending(settings, source)
    pages = [] if pending else [p for p in pages if docstatus.page_allowed(settings, source, p, scope, paths=paths)]
    kinds = {k: 0 for k in PAGE_KINDS}
    for p in pages:
        if p.get("kind") in kinds:
            kinds[p["kind"]] += 1
    paths = paths or {}
    title_key = _squash(title)
    rows = []
    for p in pages:
        eids = [entity_id_for(k) for k in p.get("entity_keys") or []]
        docs = [str(d) for d in p.get("doc_ids") or []]
        if kind and p.get("kind") != kind:
            continue
        if title_key and title_key not in _squash(p.get("title")):
            continue
        if page_id and str(p.get("gr_id")) != str(page_id):
            continue
        if entity_id and str(entity_id) not in eids:
            continue
        if doc_id and str(doc_id) not in docs:
            continue
        rows.append((p, eids, docs))
    order = {k: i for i, k in enumerate(PAGE_KINDS)}
    rows.sort(key=lambda r: (order.get(str(r[0].get("kind")), len(order)), str(r[0].get("title") or ""), str(r[0].get("gr_id") or "")))
    out_pages = []
    for i, (p, eids, docs) in enumerate(rows[offset:offset + limit]):
        text = str(p.get("text") or "")
        row: dict[str, Any] = {"n": offset + i + 1, "id": p.get("gr_id"), "kind": p.get("kind"), "title": p.get("title"),
                               "summary": p.get("description"), "compiled_day": p.get("compiled_day"),
                               "time_mode": p.get("time_mode"), "source_paths": list(p.get("source_paths") or [])}
        if with_text:
            row["text"] = text
        row.update({"text_chars": len(text), "series": list(p.get("series") or []), "docs": [paths.get(d) for d in docs], "doc_ids": docs,
                    "entity_ids": eids, "concept_keys": list(p.get("concept_keys") or []), "path": p.get("path")})
        out_pages.append(row)
    gv = native.version if native is not None else next((str(p["graph_version"]) for p in pages if p.get("graph_version")), None)
    return {"kb_id": source.kb_id, "kb_name": kb_name(source), "graph_version": gv, "total": len(rows), "offset": offset, "limit": limit,
            "count": len(out_pages), "has_more": offset + len(out_pages) < len(rows), "kinds": kinds, "pages": out_pages,
            "time": scope, "degraded": ["graph_refresh_pending"] if pending else []}


def version_stats(driver: Any, kb_id: str, *, timeout: float | None = None) -> tuple[str | None, dict[str, Any]]:
    """现行图版本与它在导入时算好的整版统计(GraphVersion.stats_json,见 kb_pipeline.graph.stats);没有生效版本 → (None, {})。"""
    import json

    from kb_pipeline.graph.recall import TimedSession

    with driver.session() as session:
        if timeout:
            session = TimedSession(session, timeout)
        rows = session.run(
            "MATCH (kb:KB {kb_id: $kb}) WHERE kb.active_graph_version IS NOT NULL "
            "MATCH (gv:GraphVersion {kb_id: $kb, graph_version: kb.active_graph_version}) "
            "RETURN gv.graph_version AS graph_version, gv.stats_json AS stats LIMIT 1", kb=kb_id).data()
    if not rows:
        return None, {}
    try:
        stats = json.loads(rows[0].get("stats") or "{}")
    except ValueError:
        stats = {}
    return str(rows[0]["graph_version"]), stats if isinstance(stats, dict) else {}
