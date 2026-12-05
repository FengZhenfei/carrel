"""Graph recall: question → entity / relation vector seeds → Neo4j expansion along RELATED_TO →
aggregation into chunks.

Used in two places: the graph route of the search service (kb_search/channels.graph_channel) and `kb graph query`
for manual checks. Scoring follows plan 4.7: entity = sim × pagerank_norm; relation = sim × weight_norm; the score at hop
i = seed score / (2 + i); chunk score = the scores of the entities hitting it (via MENTIONED_IN, weighted by hit
count and idf) + relation scores (via EVIDENCES → CONTRIBUTES_TO, likewise by idf). It returns chunk ids with
scores so the layer above can treat it as one recall route and fuse it with vectors and BM25 by RRF.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from typing import Any, Callable, Iterable

from neo4j import Query

from ..config import Settings
from ..embedding.client import EmbeddingClient
from ..models import KBSource
from ..vector.qdrant import client as qdrant_client, graph_collection_alias, graph_collection_name
from .neo4j_import import active_neo4j_graph_version, neo4j_driver
from .quality import edge_factor, relation_semantics, traversable_relation, violation_weight
from .facts import when_text


def mention_weight(entity_score: float, *, count: int, df: int, n_chunks: int) -> float:
    """Contribution of one "entity → chunk" attribution to the chunk score: entity score × idf × saturated count.

    idf is the key. The device name in the question is a seed entity of every question and appears in hundreds
    of chunks: the document history page, the ordering information table and the contents page were pushed to
    the top on every question by it, while what really tells the answer apart are entities like PE# and tAS that
    appear in only a few chunks. In the evaluation of kb_003's 32 capability questions, the chunks from graph
    recall could not answer 10 of them without idf, although for several of those the relation seeds themselves
    had already hit the answer.
    """
    idf = math.log1p(max(1, n_chunks) / max(1, df))
    return float(entity_score) * idf * (1.0 + math.log1p(max(0, int(count or 0))))


def evidence_weight(relation_score: float, *, df: int, n_chunks: int) -> float:
    """Contribution of relation evidence (EVIDENCES → CONTRIBUTES_TO) to a chunk, with idf over the chunks it
    covers as well, so it stays on the same scale as entity attribution: a relation is usually supported by only
    one or two units (a few chunks), and that is exactly what pins the chunk to where the answer is."""
    idf = math.log1p(max(1, n_chunks) / max(1, df))
    return float(relation_score) * idf


# ── Second stage: re-rank candidate chunks by "question ↔ chunk text" ───────────────────────────────────
# The graph score only gathers the candidates (for an evaluation set of 26 answerable questions the top 60
# candidates always contain the answer chunk); ranking is left to the chunk's own similarity to the question +
# lexical overlap: hit@5 was 11/26 ordered by graph score and 20/26 after re-ranking, against 17/26 for vector
# search alone and 15/26 for BM25.
CANDIDATE_LIMIT = 60
TEXT_VECTOR_NAME = "text"     # name of the text vector in the main collection (two named vectors: text + visual)
LEX_WEIGHT = 0.3
GRAPH_PRIOR = 0.5
_CJK_STOP = {"是什", "什么", "么？", "的是", "在什", "如何", "哪些", "有何", "分别", "是多", "多少", "少？", "些？", "何不", "不同"}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_#]+(?:[\[\]:./+-][A-Za-z0-9_#]+)*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def _tokens(text: str) -> tuple[set[str], set[str]]:
    alnum = {t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 2}
    cjk: set[str] = set()
    for run in _CJK_RE.findall(text or ""):
        cjk.update(run[k:k + 2] for k in range(len(run) - 1))
    return alnum, cjk


def lexical_overlap(question: str, text: str) -> float:
    """Share of the question's symbols (alphanumeric runs such as part numbers, parameter names, pin names) and
    CJK bigrams that appear in the chunk text; alphanumeric runs weigh double, since almost all the
    discrimination in datasheet questions lies in symbols like tAS, PE#, IDCODE. Ranges 0–3."""
    qa, qc = _tokens(question)
    qc -= _CJK_STOP
    ta, tc = _tokens(text)
    a = len(qa & ta) / len(qa) if qa else 0.0
    c = len(qc & tc) / len(qc) if qc else 0.0
    return 2.0 * a + c


EXPAND_FETCH_FACTOR = 4         # 第一跳:每个实体先按关系强度取几倍邻边,再按与问题的相关度留 per_node 条(后面的跳数不多取)
EXPAND_RELEVANCE_WEIGHT = 3.0   # 没有问题向量时的退路:相关度系数 = 1 + 3 × 词重合,封顶 3
EXPAND_RELEVANCE_MAX = 3.0
# Relevance selects neighbours without multiplying their retrieval scores.


def expansion_relevance(question: str, anchor: str, neighbour: dict[str, Any]) -> float:
    """一跳邻边与问题的相关度系数(1–3):问题里去掉起点自己的名字,剩下的记号在「对端名字 + 关系类型 + 关系描述」里
    出现的比例。中心实体的每条边都带着它自己的名字,不去掉的话条条都算相关;问题只点了实体名时系数都是 1,
    排序和只按强度一样(强度高的边不一定与本次问题相关)。"""
    q = re.sub(re.escape(anchor), " ", question, flags=re.IGNORECASE) if anchor else question
    text = f"{neighbour.get('title') or ''} {neighbour.get('type') or ''} {neighbour.get('description') or ''}"
    return min(EXPAND_RELEVANCE_MAX, 1.0 + EXPAND_RELEVANCE_WEIGHT * lexical_overlap(q, text))


def relation_cosines(q: Any, relation_collection: str, graph_version: str, vector: list[float] | None,
                     rids: list[str]) -> dict[str, float]:
    """候选邻边与问题的余弦:关系向量建图时已经写进图集合,点编号由版本和关系编号算出来,一次取回;取不到就是空。"""
    if vector is None or not rids:
        return {}
    from .vectors import point_id_for

    ids = {point_id_for(graph_version, rid): rid for rid in dict.fromkeys(rids)}
    try:
        points = q.retrieve(collection_name=relation_collection, ids=list(ids), with_payload=False, with_vectors=True)
    except Exception:
        return {}
    out: dict[str, float] = {}
    for p in points or []:
        vec = p.vector
        if isinstance(vec, dict):
            vec = next(iter(vec.values()), None)
        rid = ids.get(str(p.id))
        if rid and vec is not None:
            out[rid] = _cosine(vector, list(vec))
    return out


def pick_neighbours(neighbours: list[dict[str, Any]], per_node: int, cosines: dict[str, float], question: str,
                    anchor: str) -> list[dict[str, Any]]:
    """一个实体留哪 per_node 条邻边:有关系向量时按与问题的余弦挑(平局按强度);没有(只走词法、向量取不回来)
    就按「强度 × 词重合系数」(expansion_relevance)。候选本来就是按强度取的前几倍,强度的先验已经在里面。"""
    if cosines:
        ranked = sorted(neighbours, key=lambda nb: (-cosines.get(str(nb.get("rid") or ""), -1.0), -float(nb.get("weight") or 1.0)))
    else:
        ranked = sorted(neighbours, key=lambda nb: -expansion_relevance(question, anchor, nb) * float(nb.get("weight") or 1.0))
    return ranked[: max(0, int(per_node))]


def rerank_score(cos: float, lex: float, graph_rank: int) -> float:
    """Final score of a candidate chunk: cosine similarity + lexical overlap + a small graph-rank prior (higher
    ranked candidates get a slight edge)."""
    return float(cos or 0.0) + LEX_WEIGHT * float(lex or 0.0) + GRAPH_PRIOR / (10.0 + max(1, int(graph_rank or 1)))


def _cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


ENTITY_PART_WEIGHT = 0.5      # weight of entity attribution relative to relation evidence
ENTITY_TOP_K = 3              # a chunk is scored on its three strongest entity attributions only
EVIDENCE_TOP_K = 5            # likewise for relation evidence, the five strongest


def chunk_score(entity_weights: list[float], evidence_weights: list[float], *, hub: int, mean_hub: float) -> float:
    """Graph recall score of one chunk.

    Relation evidence is the main signal: the chunks of the units supporting a relation are where the answer is
    (the evidence for "tAS is a timing parameter" is in the AC table, that for "uses a 361-ball FCBGA" in the
    ordering table). Entity attribution is the secondary signal, and only the strongest few count: the document
    history page, the ordering information table and the contents page list dozens of names from a datasheet,
    and summing "how many seed entities are mentioned" ranked them first on every question; the chunk's own
    total mention count (hub) then applies a BM25-like length normalization.
    """
    ent = sorted((float(w) for w in entity_weights), reverse=True)[:ENTITY_TOP_K]
    evi = sorted((float(w) for w in evidence_weights), reverse=True)[:EVIDENCE_TOP_K]
    norm = 1.0 + math.log1p(max(0, int(hub or 0)) / max(mean_hub, 1e-9)) if mean_hub > 0 else 1.0
    return sum(evi) + ENTITY_PART_WEIGHT * sum(ent) / norm


# Rank lexical matches by cosine similarity plus a small name bonus when a question vector is available.
# Use fixed scores only when there is no vector to compare.
LEXICAL_SEED_SCORE = {"title": 0.85, "alias": 0.8, "relation": 0.8}
LEXICAL_MATCH_BONUS = 0.05
LEXICAL_MAX_TOKENS = 8
LEXICAL_PER_TOKEN = 5


def identifier_variants(token: str) -> list[str]:
    """A symbol from the question may appear in the graph as any of tAS / TAS / t_AS."""
    tok = str(token or "").strip()
    out: list[str] = []
    for v in (tok, tok.upper(), tok.lower(), tok.replace("_", ""), tok.replace(" ", "")):
        if v and v not in out:
            out.append(v)
    return out


def lexical_tokens(question: str) -> list[str]:
    """Symbols worth an exact entity lookup by name: containing letters, not a bare number / unit (667, MHz do not
    count), at most a few."""
    from .merge import _VALUE_TOKEN_RE, question_identifiers

    out: list[str] = []
    for tok in question_identifiers(question):
        if len(tok) < 2 or _VALUE_TOKEN_RE.match(tok) or not any(ch.isalpha() for ch in tok):
            continue
        if sum(1 for ch in tok if ch.isalpha()) < 2:
            continue
        out.append(tok)
        if len(out) >= LEXICAL_MAX_TOKENS:
            break
    return out


# ── Graph names in the question ──
# Match titles and aliases from the queried graph version. Match CJK names as substrings ignoring spaces,
# and other names as whole words. Prefer the longest match so a word inside it does not create a second seed.

NAME_MAX_WORDS = 8
NAME_TITLES_PER_MATCH = 3        # entities looked up for one name found in the question: the one so called first
NAME_SHORT_CASE = 3              # a one-word Latin name this short must be written as in the graph ("IT" is not "it")
NAME_CJK_MAX = 48                # longest substring tried against the names written in Chinese characters
NAME_INDEX_KEEP = 8              # graph versions whose name index one process keeps (least recently used dropped)
NAME_INDEX_TTL = 600.0           # seconds after which an index is rebuilt in the background (a version can be rebuilt)
NAME_RETRY_AFTER = 60.0          # seconds before a failed build is tried again
NAME_WAIT = 30.0                 # seconds a caller that may block waits for a build another caller started
_NAME_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ɏͰ-ϿЀ-ӿ]+")
_CJK_CHAR_RE = re.compile(r"[぀-ヿ㐀-鿿가-힯豈-﫿]")    # kana, ideographs, Hangul
_ASCII_ALNUM = frozenset("0123456789abcdefghijklmnopqrstuvwxyz")
_NAME_LOCK = threading.Lock()
_NAME_INDEXES: "OrderedDict[str, tuple[float, dict[str, Any]]]" = OrderedDict()
_NAME_BUILDING: dict[str, threading.Event] = {}
_NAME_FAILED: dict[str, float] = {}
_NAME_GENERATION = [0]


def _fold(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).casefold()


# How a Latin name is written around and between its words. Three kinds of character:
# - identity marks, which make another name when they stand at its ends: # (RESET#, C#), + (USB_D+, Apple TV+) and a
#   hyphen or minus (USB_D-, --input, -12V; the en and em dashes of prose are not); between two words # and + (VDD+5V,
#   Invoice #4471), and there a dash in the question rules out a + in the name (VDD-5V is not VDD+5V);
# - word joiners, ways of writing one name: spaces, _ . / every dash and the single quotes (System One, system_one,
#   Kullback–Leibler and Kullback-Leibler, O'Brien and O’Brien);
# - decoration, everything else: brackets, quotes, : , ? ! & and a trailing () / or period (main(), assets/, ACME Inc.,
#   《Attention Is All You Need》). The question need not write it, but a title written as the question writes it is
#   preferred to one only tolerated (question_name_spans).
# Codex review of the second version and an independent review, 2026-11-29.
_SINGLE_QUOTES = frozenset("'‘’‚‛ʼ′")


def _is_dash(ch: str) -> bool:
    return ch == "−" or unicodedata.category(ch) == "Pd"


def _is_joiner(ch: str) -> bool:
    return ch.isspace() or ch in "_./" or ch in _SINGLE_QUOTES or _is_dash(ch)


_SIGN_DASHES = frozenset("-−‐‑")       # hyphen-minus, minus, hyphen, non-breaking hyphen: not the – and — of prose


def _is_end_mark(ch: str) -> bool:
    """An identity mark at the end of a name: #, + or a hyphen or minus (USB_D-, -12V, --input)."""
    return ch in "#+" or ch in _SIGN_DASHES


def _signs(text: str) -> str:
    """Identity marks as compared: the hyphen, minus and hyphen dashes are one sign."""
    return "".join("-" if ch in _SIGN_DASHES else ch for ch in text)


def _gap_frame(gap: str) -> tuple[str, str, str]:
    """What decides between two words: (the # and + written right after the first word, the sign or mark written
    between the two with nothing else, the # and + written right before the second word). C# programming is
    ("#", "", ""), C++ Primer ("++", "", ""), Invoice #4471 ("", "", "#"), VDD+5V ("", "+", ""), VDD-5V ("", "-", ""),
    Agents SDK, Agents–SDK, system_one ("", "", "")."""
    if gap and all(ch in "#+" or ch in _SIGN_DASHES for ch in gap):
        return "", _signs(gap), ""
    i = 0
    while i < len(gap) and gap[i] in "#+":
        i += 1
    j = len(gap)
    while j > i and gap[j - 1] in "#+":
        j -= 1
    return gap[:i], "", gap[j:]


def _gap_fits(name_gap: tuple[str, str, str], question_gap: tuple[str, str, str]) -> bool:
    """Marks attached to a word are its own, both ways (C programming is not C# programming; Invoice#4471 is
    Invoice #4471); a sign between two words the question writes must be the name's, its dash rules out a + or #
    (VDD-5V is not VDD+5V), and writing neither it fits either (VDD 5V is VDD+5V and VDD-5V)."""
    left, infix, right = name_gap
    q_left, q_infix, q_right = question_gap
    if left or right or q_left or q_right:            # marks attached to a word: the same marks there, spaced or not
        return left + infix + right == q_left + q_infix + q_right
    if "+" in q_infix or "#" in q_infix:
        return infix == q_infix
    if q_infix:
        return "+" not in infix and "#" not in infix
    return True


def _name_frame(name: Any) -> tuple[str, str, tuple[tuple[str, str, str], ...], str, str] | None:
    """How a Latin name is written around and between its words, case folded: (what comes before its first word, the
    identity marks right before it, each gap between two words (_gap_frame), what comes after its last word, the
    identity marks right after it). RESET# is ("", "", (), "#", "#"), --input ("--", "--", (), "", ""), main()
    ("", "", (), "()", ""); a name written without marks ("", "", (("", "", ""), ...), "", "")."""
    text = unicodedata.normalize("NFKC", str(name or "")).strip()
    words = list(_NAME_WORD_RE.finditer(text))
    if not words:
        return None
    prefix = text[:words[0].start()].strip().casefold()
    suffix = text[words[-1].end():].strip().casefold()
    k = len(prefix)
    while k > 0 and _is_end_mark(prefix[k - 1]):
        k -= 1
    j = 0
    while j < len(suffix) and _is_end_mark(suffix[j]):
        j += 1
    # a hyphen between two words of a name decides nothing (_gap_fits compares only its + and #): a word joiner
    gaps = tuple(_PLAIN_GAP if g[1] and not g[0] and not g[2] and set(g[1]) == {"-"} else g
                 for g in (_gap_frame(text[a.end():b.start()]) for a, b in zip(words, words[1:])))
    return prefix, _signs(prefix[k:]), gaps, suffix, _signs(suffix[:j])


_PLAIN_GAP = ("", "", "")


def _plain_frame(n_words: int) -> tuple[str, str, tuple[tuple[str, str, str], ...], str, str]:
    return "", "", (_PLAIN_GAP,) * max(0, n_words - 1), "", ""


def name_key(name: Any) -> tuple[str, str, str | None] | None:
    """(kind, key, spelling) of one graph name: ("cjk", the folded name without spaces, None) for a name with Chinese,
    Japanese or Korean characters; ("latin", its folded words joined by one space, the spelling a short one-word
    name must have in the question or None) otherwise. None for a name with fewer than two letters (numbers, values,
    single characters) or more than NAME_MAX_WORDS words."""
    text = unicodedata.normalize("NFKC", str(name or "")).strip()
    folded = text.casefold()
    if sum(1 for ch in folded if ch.isalpha()) < 2:
        return None
    if _CJK_CHAR_RE.search(folded):
        key = "".join(folded.split())
        return ("cjk", key[:NAME_CJK_MAX], None) if 2 <= len(key) <= NAME_CJK_MAX else None
    words = _NAME_WORD_RE.findall(text)
    if not words or len(words) > NAME_MAX_WORDS:
        return None
    spelling = words[0] if len(words) == 1 and len(words[0]) <= NAME_SHORT_CASE else None
    return "latin", " ".join(w.casefold() for w in words), spelling


def build_name_index(entities: Iterable[tuple[Any, ...]]) -> dict[str, Any]:
    """(title, aliases[, degree]) of every seedable entity -> the name index: for each name key the titles carrying
    it with their degree, the titles that are themselves that name, the spellings short names must have, and, for a
    Latin key some name of which is written with marks around or between its words, each way its names are written
    there and the titles so written ("frames", _name_frame; a key without them has only names written without marks)."""
    index: dict[str, Any] = {"latin": {}, "cjk": {}, "exact": {}, "case": {}, "frames": {}}
    for row in entities:
        title = str(row[0] or "").strip() if row else ""
        if not title:
            continue
        aliases = row[1] if len(row) > 1 else None
        aliases = [aliases] if isinstance(aliases, str) else list(aliases or [])
        try:
            degree = int(row[2] or 0) if len(row) > 2 else 0
        except (TypeError, ValueError):
            degree = 0
        own = name_key(title)
        for name in [title, *aliases]:
            got = name_key(name)
            if not got:
                continue
            kind, key, spelling = got
            bucket = index[kind].setdefault(key, {})
            bucket[title] = max(degree, bucket.get(title, 0))
            if kind == "latin":
                index["frames"].setdefault(key, {}).setdefault(_name_frame(name), set()).add(title)
            if own and own[0] == kind and own[1] == key:
                index["exact"].setdefault(key, set()).add(title)
            if kind == "latin" and spelling:
                index["case"].setdefault(key, set()).add(spelling)
    # kept only for the keys with a name written with marks: the others are matched by their words alone
    index["frames"] = {key: by_frame for key, by_frame in index["frames"].items()
                       if any(f != _plain_frame(len(key.split())) for f in by_frame)}
    return index


def _titles_for(index: dict[str, Any], kind: str, key: str, fitting: Iterable[str]) -> list[str]:
    """The entities one name found in the question stands for, out of those whose name is written as the question
    writes it there (question_name_spans): the entity so called first, then the best connected, at most
    NAME_TITLES_PER_MATCH (an alias shared by many entities must not fill the term budget)."""
    bucket = index[kind][key]
    exact = index["exact"].get(key, set())
    return sorted(fitting, key=lambda t: (t not in exact, -int(bucket[t] or 0), t))[:NAME_TITLES_PER_MATCH]


def scroll_entity_names(q: Any, entity_collection: str) -> Iterable[tuple[Any, Any, Any]]:
    """(title, aliases, degree) of the seedable entities of one collection (boilerplate-only and reference entities
    left out, as for seeds)."""
    offset = None
    while True:
        points, offset = q.scroll(collection_name=entity_collection, scroll_filter=seed_filter(), limit=1024, offset=offset,
                                  with_payload=["title", "aliases", "degree"], with_vectors=False)
        for p in points or []:
            payload = p.payload or {}
            yield payload.get("title"), payload.get("aliases"), payload.get("degree")
        if offset is None:
            break


def clear_name_indexes() -> None:
    """Drop every cached name index; a build still running is not kept (tests reuse collection names with other data)."""
    with _NAME_LOCK:
        _NAME_INDEXES.clear()
        _NAME_FAILED.clear()
        _NAME_GENERATION[0] += 1


def _store_name_index(collection: str, index: dict[str, Any] | None, generation: int) -> None:
    with _NAME_LOCK:
        event = _NAME_BUILDING.pop(collection, None)
        if generation == _NAME_GENERATION[0]:
            if index is not None:
                _NAME_INDEXES[collection] = (time.monotonic(), index)
                _NAME_INDEXES.move_to_end(collection)
                _NAME_FAILED.pop(collection, None)
                while len(_NAME_INDEXES) > NAME_INDEX_KEEP:
                    _NAME_INDEXES.popitem(last=False)
            else:
                _NAME_FAILED[collection] = time.monotonic()
    if event is not None:
        event.set()


def _build_name_index(collection: str, entities: Callable[[], Iterable[tuple[Any, ...]]], generation: int) -> dict[str, Any] | None:
    try:
        index = build_name_index(entities())
    except Exception as exc:
        import sys

        print(f"[graph] name index of {collection} not built: {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)
        index = None
    _store_name_index(collection, index, generation)
    return index


def name_index(collection: str, entities: Callable[[], Iterable[tuple[Any, ...]]], *,
               wait: bool = True) -> dict[str, Any] | None:
    """The name index of one versioned entity collection, built once per process from entities() and kept for the
    NAME_INDEX_KEEP most recently used versions. wait=False (a query under the discovery deadline): when it is not
    built yet, it is built in the background and None is returned, so that question looks up its identifiers only.
    wait=True: built here, or awaited when another caller is building it. An index older than NAME_INDEX_TTL is
    still served while a fresh one is built in the background; a failed build is tried again after NAME_RETRY_AFTER."""
    now = time.monotonic()
    with _NAME_LOCK:
        cached = _NAME_INDEXES.get(collection)
        index = None
        if cached is not None:
            _NAME_INDEXES.move_to_end(collection)
            index = cached[1]
        building = _NAME_BUILDING.get(collection)
        failed = _NAME_FAILED.get(collection)
        generation = None
        if (cached is None or now - cached[0] >= NAME_INDEX_TTL) and building is None \
                and (failed is None or now - failed >= NAME_RETRY_AFTER):
            building = _NAME_BUILDING[collection] = threading.Event()
            generation = _NAME_GENERATION[0]
    if generation is not None:
        if index is None and wait:
            return _build_name_index(collection, entities, generation)
        try:
            threading.Thread(target=_build_name_index, args=(collection, entities, generation), daemon=True,
                             name="graph-names").start()
        except Exception:
            _store_name_index(collection, None, generation)          # cannot start a thread now: count it as failed
        return index
    if index is None and wait and building is not None:
        building.wait(NAME_WAIT)
        with _NAME_LOCK:
            cached = _NAME_INDEXES.get(collection)
        return cached[1] if cached else None
    return index


def _joins(text: str, pos: int) -> bool:
    """A letter, digit, Chinese character or # at pos: a sign next to it stands between two names."""
    return 0 <= pos < len(text) and (text[pos].isalnum() or text[pos] == "#")


def _marks_after(text: str, end: int) -> str:
    """The identity marks the question writes right after position end for a name that has none there: a # (not
    one numbering, #2), or a + or hyphen not followed by another name (flomo+Notion, 飞书+Notion)."""
    pos = end
    while pos < len(text) and text[pos] == "#":
        pos += 1
    if pos > end:
        return "" if pos < len(text) and text[pos].isdigit() else text[end:pos]
    while pos < len(text) and (text[pos] == "+" or text[pos] in _SIGN_DASHES):
        pos += 1
    return _signs(text[end:pos]) if pos > end and not _joins(text, pos) else ""


def _marks_before(text: str, start: int) -> str:
    """The identity marks the question writes right before position start for a name that has none there: a #, or a +
    or hyphen not preceded by another name (the + of RESET#+PWDN# is no mark of PWDN#)."""
    pos = start
    while pos > 0 and text[pos - 1] == "#":
        pos -= 1
    if pos < start:
        return text[pos:start]
    while pos > 0 and (text[pos - 1] == "+" or text[pos - 1] in _SIGN_DASHES):
        pos -= 1
    return _signs(text[pos:start]) if pos < start and not _joins(text, pos - 1) else ""      # RESET#+PWDN#


def question_name_spans(index: dict[str, Any], question: str) -> list[tuple[int, int, list[str], str]]:
    """Graph names occurring in the question, as (start, end, entity titles, kind) on the NFKC-normalized question:
    Latin names as whole words (letters and digits; spaces or punctuation between the words of one name; a short
    one-word name only as written in the graph), names with Chinese, Japanese or Korean characters as substrings with
    the spaces inside them ignored (a Latin letter or digit at an end of the name must not continue the question's
    word there; a space before or after the name ends that word); longest first, never overlapping.

    A name must also be written as the question writes it (Codex review of the second version and an independent
    review, 2026-11-29; the kinds of character are described above _is_dash):
    - the identity marks at its ends are the question's there, both ways: RESET does not find RESET#, RESET# not
      RESET, USB_D+ not USB_D-, ".NET / C" not ".NET / C#". The question's # right against a name always counts;
      its + or dash only when no letter or digit follows (precedes), else it separates two names (flomo+Notion);
    - between two words, a # or + the question writes must be the name's, and a dash it writes rules out a + there;
      writing neither, it fits either (VDD 5V is VDD+5V and VDD-5V);
    - decoration need not be written, but titles written with the question's decoration are taken before the others
      (main for "main", main() as well for "main()");
    - a name does not end inside a word of the question bound by _ or by a dot between digits: RESET_N is not RESET,
      GPT-4.1 not GPT-4, Python 3.12 not Python 3.
    A name written otherwise is no match, and the question's identifier is still looked up as question_identifiers
    reads it (lexical_terms). A Chinese name's key keeps its marks already; only the question's marks right against it
    and the binding count."""
    text = unicodedata.normalize("NFKC", str(question or ""))
    size_t = len(text)

    def word_char(pos: int) -> bool:
        return 0 <= pos < size_t and bool(_NAME_WORD_RE.match(text[pos]))

    def has_after(end: int, marks: str) -> bool:
        """A name's own end marks are written right after position end: exactly, or followed by signs that join the
        next name (RESET#-pin, RESET#+PWDN#), not by more marks of its own (Notepad+ is not in Notepad++)."""
        pos = end
        while pos < size_t and _is_end_mark(text[pos]):
            pos += 1
        run = _signs(text[end:pos])
        return run == marks or (run.startswith(marks) and _joins(text, pos) and "#" not in run[len(marks):])

    def has_before(start: int, marks: str) -> bool:
        pos = start
        while pos > 0 and _is_end_mark(text[pos - 1]):
            pos -= 1
        run = _signs(text[pos:start])
        return run == marks or (run.endswith(marks) and _joins(text, pos - 1)
                                and "#" not in run[:len(run) - len(marks)])

    def bound(start: int, end: int) -> bool:
        """The name would end inside a word of the question bound by _ or by a dot between digits (RESET_N does not
        name RESET, GPT-4.1 not GPT-4). A hyphen does not bind: deepseek-r1-14b still names DeepSeek-R1."""
        if end < size_t and text[end] == "_" and word_char(end + 1):
            return True
        if end < size_t - 1 and text[end] == "." and text[end - 1].isdigit() and text[end + 1].isdigit():
            return True
        if start > 0 and text[start - 1] == "_" and word_char(start - 2):
            return True
        return start > 1 and text[start - 1] == "." and text[start].isdigit() and text[start - 2].isdigit()

    cands: list[tuple[int, int, str, str, list[str]]] = []
    words = list(_NAME_WORD_RE.finditer(text))
    for i in range(len(words)):
        parts: list[str] = []
        for n in range(i, min(len(words), i + NAME_MAX_WORDS)):
            if n > i:
                gap = text[words[n - 1].end():words[n].start()]
                if len(gap) > 3 or _CJK_CHAR_RE.search(gap):
                    break
            parts.append(words[n].group(0).casefold())
            key = " ".join(parts)
            if key not in index["latin"]:
                continue
            spellings = index["case"].get(key)
            if n == i and spellings and words[i].group(0) not in spellings:
                continue
            start, end = words[i].start(), words[n].end()
            if bound(start, end):
                continue
            q_pre, q_suf = _marks_before(text, start), _marks_after(text, end)
            q_gaps = [_gap_frame(text[words[k].end():words[k + 1].start()]) for k in range(i, n)]
            before, after = text[:start].casefold(), text[end:].casefold()

            def tolerated(frame: tuple[str, str, tuple[tuple[str, str, str], ...], str, str]) -> bool:
                # a name's own end marks must be written right against it (Disney+ in "Disney+的订阅"); a name without
                # them takes the question's marks there as they read (none in "flomo+Notion")
                _, pre_id, gaps, _, suf_id = frame
                if not has_before(start, pre_id) if pre_id else q_pre:
                    return False
                if not has_after(end, suf_id) if suf_id else q_suf:
                    return False
                return all(_gap_fits(g, q) for g, q in zip(gaps, q_gaps))

            def as_written(frame: tuple[str, str, tuple[tuple[str, str, str], ...], str, str]) -> bool:
                return before.endswith(frame[0]) and after.startswith(frame[3])

            frames = index.get("frames", {}).get(key)
            if frames is None:                    # every name of this key is written without marks
                fitting = list(index["latin"][key]) if tolerated(_plain_frame(n - i + 1)) else []
            else:
                ok = [(frame, titles) for frame, titles in frames.items() if tolerated(frame)]
                best = [titles for frame, titles in ok if as_written(frame)] or [titles for _, titles in ok]
                fitting = sorted(set().union(*best)) if best else []
            if fitting:
                cands.append((start, end, key, "latin", fitting))
    chars = [(pos, c) for pos, ch in enumerate(text) if not ch.isspace() for c in ch.casefold()]
    stripped = "".join(c for _, c in chars)
    if index["cjk"] and _CJK_CHAR_RE.search(stripped):
        size = len(stripped)

        def joined(a: int) -> bool:
            """Folded characters a and a + 1 are written together in the question, no space between them."""
            return chars[a + 1][0] - chars[a][0] <= 1

        for i in range(size):
            for j in range(i + 2, min(size, i + NAME_CJK_MAX) + 1):
                key = stripped[i:j]
                if key not in index["cjk"]:
                    continue
                # AI助手 is not in OpenAI助手, but is in "SDK AI助手"; 模块X is in "模块X v2" but not in 模块Xv2
                if key[0] in _ASCII_ALNUM and i > 0 and stripped[i - 1] in _ASCII_ALNUM and joined(i - 1):
                    continue
                if key[-1] in _ASCII_ALNUM and j < size and stripped[j] in _ASCII_ALNUM and joined(j - 1):
                    continue
                start, end = chars[i][0], chars[j - 1][0] + 1
                if bound(start, end) or _marks_before(text, start) or _marks_after(text, end):    # 模块X# not 模块X
                    continue
                cands.append((start, end, key, "cjk", list(index["cjk"][key])))
    cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    taken: list[tuple[int, int, str, str, list[str]]] = []
    for cand in cands:
        if not any(cand[0] < e and s < cand[1] for s, e, *_ in taken):
            taken.append(cand)
    return [(start, end, _titles_for(index, kind, key, fitting), kind) for start, end, key, kind, fitting in taken]


def lexical_terms(question: str, index: dict[str, Any] | None = None) -> list[str]:
    """What the lexical route looks up, at most LEXICAL_MAX_TOKENS: first the question's identifiers (lexical_tokens),
    each where the question writes it (case folded):
    - where it lies inside a longer matched name, nothing;
    - where the question writes right against it identity marks it leaves off (a + or a hyphen or minus, not the en or
      em dash, with no letter, digit, Chinese character or # beyond them: question_identifiers reads VIN in "VIN+ 的",
      USB_D in USB_D-, config_file in --config_file) and a graph name so written is matched there, that name's first
      title (the entity so called first; the others come with the names);
    - elsewhere the identifier, written as the graph writes it when a matched name differs from it only in case. Once a
      name has taken one of its places, a short identifier (NAME_SHORT_CASE) counts elsewhere only where written as the
      question's identifier is ("in" is not IN).
    Then the titles of the graph names found in the question, the longest first, two-character Chinese names after the
    others and single-word Latin names last. Without an index: the identifiers alone."""
    tokens = lexical_tokens(question)
    if not index:
        return tokens
    spans = question_name_spans(index, question)
    if not spans:
        return tokens
    text = unicodedata.normalize("NFKC", str(question or ""))
    from .merge import _QUESTION_TOKEN_RE

    graph_spelling: dict[str, str] = {}
    for _, _, titles, _ in spans:
        for title in titles:
            graph_spelling.setdefault(_fold(title), title)
    # Where the question writes VIN+, a bare VIN looked up found the other signal, and eight identifiers in, VIN+ came
    # after the limit (Codex review of the third version, 2026-11-29): the name so written takes the identifier's place,
    # one place for one, and English "in" is no other occurrence of IN (an independent review of that fix).
    identifiers: list[str] = []
    for tok in tokens:
        t = _fold(tok)
        places = [(m.start(), m.end()) for m in _QUESTION_TOKEN_RE.finditer(text) if m.group(0).casefold() == t]
        if not places:
            identifiers.append(graph_spelling.get(t, tok))
        found: list[tuple[str | None, str]] = []      # per place: the title taking it, or None, and what is written there
        for a, b in places:
            around = [(s, e, titles) for s, e, titles, _ in spans if s <= a and b <= e]
            if any(e - s > b - a for s, e, _ in around):
                continue                                        # SDK in "Agents SDK": looked up as that name
            here = [titles for s, e, titles in around if (s, e) == (a, b)]
            marked = bool(here) and bool(_marks_after(text, b) or _marks_before(text, a))
            found.append((here[0][0] if marked else None, text[a:b]))
        replaced = any(title for title, _ in found)
        for title, written in found:
            if title:
                identifiers.append(title)
            elif not replaced or len(written) > NAME_SHORT_CASE or written == tok:
                identifiers.append(graph_spelling.get(t, tok))
    long_names: list[str] = []
    two_chars: list[str] = []
    single_words: list[str] = []
    for start, end, titles, kind in spans:
        segment = text[start:end]
        if kind == "cjk":
            (two_chars if len("".join(segment.split())) <= 2 else long_names).extend(titles)
        elif len(_NAME_WORD_RE.findall(segment)) > 1:
            long_names.extend(titles)
        else:
            single_words.extend(titles)
    out: list[str] = []
    seen: set[str] = set()
    for term in [*identifiers, *long_names, *two_chars, *single_words]:
        cf = _fold(term)
        if cf and cf not in seen:
            seen.add(cf)
            out.append(term)
    return out[:LEXICAL_MAX_TOKENS]


def lexical_seeds(q: Any, entity_collection: str, relation_collection: str, question: str, *,
                  per_token: int = LEXICAL_PER_TOKEN, scope: dict[str, Any] | None = None,
                  vector: list[float] | None = None, terms: list[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按问题中的记号和图里的名字精确找种子(标题、别名、外部编号以及关系端点),补充稠密召回。
    terms:要查的词(lexical_terms,含问题里出现的图名);不传就只查问题里的记号(lexical_tokens)。
    短记号在向量中可能分量不足,但对定位相关证据很重要。关系按时间口径筛(scope,默认现行)。
    有问题向量时,名字对得上的实体和端点对得上的关系都按与问题的相关度取前几条,分数取各自的相似度再加
    LEXICAL_MATCH_BONUS:名字对得上只是候选,排在前面要靠相关(2026-11-29 对比)。只走词法(没有向量)时
    按存储顺序取,分数仍是 LEXICAL_SEED_SCORE。关系是在时间口径之内取前几条(_first_in_scope)。"""
    from qdrant_client.http import models as qm

    from .currency import in_scope, query_scope

    scope = scope or query_scope()
    tokens = terms if terms is not None else lexical_tokens(question)
    if not tokens:
        return [], []
    exclude = seed_filter().must_not
    rel_must = relation_filter(scope).must
    entities: dict[str, dict[str, Any]] = {}
    relations: dict[str, dict[str, Any]] = {}
    for tok in tokens:
        variants = identifier_variants(tok)
        e_filter = qm.Filter(should=[qm.FieldCondition(key="title", match=qm.MatchAny(any=variants)),
                                     qm.FieldCondition(key="aliases", match=qm.MatchAny(any=variants)),
                                     qm.FieldCondition(key="external_ids", match=qm.MatchAny(any=variants))],
                             must_not=exclude)
        ranked = None
        if vector is not None:
            try:
                ranked = _query_points(q, entity_collection, vector, per_token, e_filter)
            except Exception:
                ranked = None
        if ranked is not None:
            for payload in ranked:
                eid = str(payload.get("gr_id") or "")
                if not eid or eid in entities:
                    continue
                payload["_score"] = min(1.0, float(payload["_score"]) + LEXICAL_MATCH_BONUS)
                payload["_token"] = tok
                entities[eid] = payload
        else:
            points, _ = q.scroll(collection_name=entity_collection, scroll_filter=e_filter, limit=per_token,
                                 with_payload=True, with_vectors=False)
            for p in points:
                payload = dict(p.payload or {})
                eid = str(payload.get("gr_id") or "")
                if not eid or eid in entities:
                    continue
                exact = str(payload.get("title") or "") in variants
                payload["_score"] = LEXICAL_SEED_SCORE["title" if exact else "alias"]
                payload["_point_id"] = str(p.id)
                payload["_token"] = tok
                entities[eid] = payload
        r_filter = qm.Filter(should=[qm.FieldCondition(key="source", match=qm.MatchAny(any=variants)),
                                     qm.FieldCondition(key="target", match=qm.MatchAny(any=variants))],
                             must=rel_must, must_not=exclude)
        found = None
        if vector is not None:
            try:
                found = _first_in_scope(_ranked_pages(lambda n, o, w: _query_points(q, relation_collection, vector, n, r_filter, offset=o,
                                                                                    with_payload=w), per_token * 2),
                                        per_token * 2, scope, _retriever(q, relation_collection))
            except Exception:
                found = None
        if found is None:
            found = _first_in_scope(_scroll_pages(q, relation_collection, r_filter, per_token * 2), per_token * 2, scope,
                                    _retriever(q, relation_collection))
        for row in found:
            payload = dict(row)
            rid = str(payload.get("gr_id") or "")
            if not rid or rid in relations or not in_scope(payload, scope):
                continue
            if vector is not None and payload.get("_score") is not None:      # taken by relevance: keep its cosine
                payload["_score"] = min(1.0, float(payload["_score"]) + LEXICAL_MATCH_BONUS)
            else:
                payload["_score"] = LEXICAL_SEED_SCORE["relation"]
            payload["_token"] = tok
            relations[rid] = payload
    return list(entities.values()), list(relations.values())


SPEC_VECTOR_NAMES = ("text", "property", "value")
WINDOW_IN_BOOST = 1.1
WINDOW_OUT_PENALTY = 0.8


def _spec_dense_rows(q: Any, spec_collection: str, vector: list[float], limit: int, query_filter: Any = None) -> list[dict[str, Any]]:
    """Dense hits in the facts collection: new collections have three named vectors text / property / value,
    queried separately and merged (the same fact takes its highest score, plus a small bonus when both the property
    and the value side hit); old collections have a single vector, queried as the unnamed vector."""
    merged: dict[str, dict[str, Any]] = {}
    named_ok = False
    for name in SPEC_VECTOR_NAMES:
        try:
            rows = _query_points(q, spec_collection, vector, limit, query_filter, using=name)
        except Exception:
            break
        named_ok = True
        for r in rows:
            sid = str(r.get("gr_id") or "")
            if not sid:
                continue
            cur = merged.get(sid)
            if cur is None:
                r["_via"] = f"vector:{name}"
                r["_named_hits"] = {name}
                merged[sid] = r
            else:
                cur["_named_hits"].add(name)
                if float(r["_score"]) > float(cur["_score"]):
                    cur["_score"] = float(r["_score"])
                    cur["_via"] = f"vector:{name}"
    if not named_ok:
        rows = _query_points(q, spec_collection, vector, limit, query_filter)
        for r in rows:
            sid = str(r.get("gr_id") or "")
            if sid:
                r["_via"] = "vector"
                merged[sid] = r
        return list(merged.values())
    for r in merged.values():
        hits = r.pop("_named_hits", set())
        if {"property", "value"} <= hits:
            r["_score"] = min(1.0, float(r["_score"]) + 0.05)     # both property and value side match: more likely the answer
        r["_via"] = "vector"
    return sorted(merged.values(), key=lambda r: -float(r["_score"]))[:limit]


def greedy_cover(seeds: list[dict[str, Any]], question: str, *, limit: int) -> list[dict[str, Any]]:
    """Greedy cover (OG-RAG): cover the question's symbols and CJK bigrams with as few facts as possible, each
    time picking the fact covering the most uncovered tokens, ties going to the higher score; once everything is
    covered or the limit is reached, the rest are appended by score. Returns the re-ordered list."""
    qa, qc = _tokens(question)
    needles = {t for t in qa | (qc - _CJK_STOP) if len(t) >= 2}
    if not needles or not seeds:
        return seeds
    fields = {}
    for s in seeds:
        text = " ".join(str(s.get(k) or "") for k in ("subject", "property", "symbol", "concept", "values_text", "conditions_text", "search_text"))
        ta, tc = _tokens(text)
        fields[id(s)] = (ta | tc) & needles
    uncovered = set(needles)
    chosen: list[dict[str, Any]] = []
    pool = list(seeds)
    while pool and uncovered and len(chosen) < limit:
        best = max(pool, key=lambda s: (len(fields[id(s)] & uncovered), float(s.get("_score") or 0)))
        gain = fields[id(best)] & uncovered
        if not gain:
            break
        chosen.append(best)
        pool.remove(best)
        uncovered -= gain
    rest = sorted(pool, key=lambda s: -float(s.get("_score") or 0))
    return (chosen + rest)[:max(limit, len(chosen))]


def fact_content_key(row: dict[str, Any]) -> tuple:
    """一条事实说的内容:主体、属性(有概念键用概念键)、取值、时间,加上真正起区分作用的条件 ——
    条件值已经写在主体或属性名里的(「位点名称: rs0000111」配属性「GENE_A rs0000111 …」)不算区别。
    时间与建图侧同一个口径(reconcile.fact_axis):生效日期,没有就用观测日期,再没有才是文档的日期 ——
    两次检查读数相同、观测日期不同的,是两条事实。"""
    subject = str(row.get("subject_id") or row.get("subject") or "").casefold()
    concept = str(row.get("concept_key") or row.get("property") or "").casefold()
    named = f"{row.get('subject') or ''} {row.get('property') or ''} {row.get('symbol') or ''}".casefold()
    conditions = row.get("conditions") or {}
    if isinstance(conditions, str):
        try:
            conditions = json.loads(conditions)
        except ValueError:
            conditions = {"_": conditions}
    kept = tuple(sorted((str(k).casefold(), str(v).casefold()) for k, v in dict(conditions).items()
                        if str(v).strip() and str(v).casefold() not in named))
    from .reconcile import fact_axis, unit_of
    from .quality import fact_quality
    values = tuple(str(row.get(k) or "").strip().casefold() for k in ("value", "min", "typ", "max")) + (unit_of(row),)
    return (subject, concept, values, fact_axis(row), kept,
            str(row.get("fact_kind") or "observation"), fact_quality(row))


def collapse_duplicate_facts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """内容相同的几条事实(同一行在报告里重复列了几次、两份报告各抄了一遍)只留排在最前的一条,来源切片并进去、
    记下重复了几条。rows 已按分数从高到低排(10-24 评估:同一个事实在证据里占了 12 条里的 8 条)。
    只靠名字找到的那一份所带的正文证据分数(_exact_score)也并进来,取组内最高:按相似度排在前面的那一份
    可能没有它(审查 2026-11-29)。"""
    out: list[dict[str, Any]] = []
    first: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        key = fact_content_key(r)
        keep = first.get(key)
        if keep is None:
            first[key] = r
            out.append(r)
            continue
        keep["point_ids"] = list(dict.fromkeys([*(keep.get("point_ids") or []), *(r.get("point_ids") or [])]))
        keep["_duplicates"] = int(keep.get("_duplicates") or 0) + 1
        if r.get("_exact_score") is not None:      # a copy found by name keeps its chunk-evidence claim for the group
            keep["_exact_score"] = max(float(keep.get("_exact_score") or 0), float(r["_exact_score"]))
    return out


def _spec_lexical_rows(q: Any, spec_collection: str, vector: list[float], limit: int, query_filter: Any,
                       offset: int = 0, with_payload: Any = True) -> list[dict[str, Any]]:
    """Facts inside a lexical filter, the most relevant first: the whole-sentence vector of the facts collection, the
    unnamed one for an old single-vector collection."""
    try:
        return _query_points(q, spec_collection, vector, limit, query_filter, using="text", offset=offset, with_payload=with_payload)
    except Exception:
        return _query_points(q, spec_collection, vector, limit, query_filter, offset=offset, with_payload=with_payload)


LEXICAL_SCOPE_PAGE = 1024        # the largest page a lookup reads when the time scope is judged after reading


def _page_payload(first: bool) -> Any:
    """What a page of a lexical lookup reads: the whole payload on the first page, which is all the current and history
    scopes ever read; on the later ones only what the time scope is judged by (currency.SCOPE_FIELDS)."""
    from .currency import SCOPE_FIELDS

    return True if first else ["gr_id", *SCOPE_FIELDS]


def _ranked_pages(fetch: Callable[..., list[dict[str, Any]]], limit: int) -> Iterable[list[dict[str, Any]]]:
    """Pages of a filtered vector query, the most relevant first: fetch(n, offset, with_payload) reads n rows after the
    first offset. The first page is `limit` rows, each next one 4 times the last (at most LEXICAL_SCOPE_PAGE); a
    short page is the last."""
    offset, n = 0, max(1, int(limit))
    while True:
        rows = fetch(n, offset, _page_payload(offset == 0))
        yield rows
        if len(rows) < n:
            return
        offset += len(rows)
        n = min(n * 4, LEXICAL_SCOPE_PAGE)


def _scroll_pages(q: Any, collection: str, query_filter: Any, limit: int) -> Iterable[list[dict[str, Any]]]:
    """Pages of the points matching a filter in stored order (the lexical route without a question vector), sized
    and read as _ranked_pages reads them."""
    offset, n, first = None, max(1, int(limit)), True
    while True:
        more = {"offset": offset} if offset is not None else {}      # the first page is read exactly as before
        points, offset = q.scroll(collection_name=collection, scroll_filter=query_filter, limit=n,
                                  with_payload=_page_payload(first), with_vectors=False, **more)
        yield [{**dict(p.payload or {}), "_point_id": str(p.id)} for p in points]
        if offset is None or len(points) < n:
            return
        n, first = min(n * 4, LEXICAL_SCOPE_PAGE), False


def _retriever(q: Any, collection: str) -> Callable[[list[str]], dict[str, dict[str, Any]]]:
    """point ids -> their whole payloads (the rows a lexical lookup chose from its later pages)."""
    def retrieve(ids: list[str]) -> dict[str, dict[str, Any]]:
        points = q.retrieve(collection_name=collection, ids=list(ids), with_payload=True, with_vectors=False)
        return {str(p.id): dict(p.payload or {}) for p in points}

    return retrieve


def _first_in_scope(pages: Iterable[list[dict[str, Any]]], limit: int, scope: dict[str, Any],
                    retrieve: Callable[[list[str]], dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """The first `limit` rows in the query's time scope, reading the pages of a lexical lookup (_ranked_pages,
    _scroll_pages) only as far as needed.

    The current scope is decided by the Qdrant filter already (relation_filter) and history keeps everything: the
    first page, `limit` whole rows, is all that is read, as before. An as_of scope is judged here (currency.in_scope;
    dates compared at their own precision are no Qdrant filter), so the next pages are read until `limit` rows are in
    scope or the matching rows run out, and only the fields the scope is judged by; the whole payloads of the rows
    chosen from them are then read in one call. Applying the scope before the limit preserves older results.
    Each row is read once. A failing first page raises, as the one query did; a failing later page or
    retrieval (the discovery deadline) ends the reading with the whole rows in scope found so far. Light judges the
    scope before ranking."""
    from .currency import in_scope

    kept: list[dict[str, Any]] = []
    later: set[str] = set()                  # rows of a later page: only their scope fields were read
    seen: set[str] = set()
    first = True
    pages = iter(pages)
    while len(kept) < limit:
        try:
            rows = next(pages)
        except StopIteration:
            break
        except Exception:
            if first:
                raise
            break
        for r in rows:
            pid = str(r.get("_point_id") or r.get("gr_id") or id(r))
            if pid in seen or not in_scope(r, scope):
                continue
            seen.add(pid)
            kept.append(r)
            if not first:
                later.add(pid)
        first = False
    kept = kept[:limit]
    wanted = [str(r.get("_point_id")) for r in kept if str(r.get("_point_id")) in later]
    if not wanted:
        return kept
    try:
        whole = retrieve(wanted)
    except Exception:
        whole = {}
    out = []
    for r in kept:
        pid = str(r.get("_point_id"))
        if pid not in later:
            out.append(r)
        elif pid in whole:                   # read whole; one that could not be is left out, never returned half
            out.append({**whole[pid], **{k: r[k] for k in ("_score", "_point_id") if k in r}})
    return out


def spec_seeds(q: Any, spec_collection: str, vector: list[float] | None, question: str, *, limit: int = 12,
               per_token: int = LEXICAL_PER_TOKEN, window: dict[str, str] | None = None,
               scope: dict[str, Any] | None = None, native: Any = None,
               terms: list[str] | None = None) -> list[dict[str, Any]]:
    """限定事实种子:稠密检索(属性侧 / 值侧 / 整句)+ 记号精确匹配(主体 / 符号 / 属性)+ 时间窗加权 + 贪心覆盖。
    按时间口径筛;默认保留历史声明,仅排除显式文档治理范围。
    集合不存在(旧图)就返回空。"""
    from qdrant_client.http import models as qm

    from .currency import in_scope, query_scope
    from .reconcile import fact_axis
    from .temporal import in_window

    scope = scope or query_scope()
    flt_status = relation_filter(scope)
    try:
        rows = (native.spec_dense(vector, limit, scope) if native is not None else _spec_dense_rows(q, spec_collection, vector, limit, flt_status)) if vector is not None else []
    except Exception:
        return []
    seeds: dict[str, dict[str, Any]] = {}
    for r in rows:
        sid = str(r.get("gr_id") or "")
        if sid and in_scope(r, scope):
            seeds[sid] = r
    # Lexical lookup: facts whose symbol or property is a looked-up term, and with a question vector also the facts of
    # a named subject. A subject's facts are taken by relevance only, the most relevant few: all of them would be no
    # evidence for this question (a product has hundreds). Without a vector: symbol / property in stored order, the
    # fixed score, as before. Both are taken within the time scope (_first_in_scope). terms: lexical_terms (graph
    # names found in the question included); None = identifiers.
    tokens = terms if terms is not None else lexical_tokens(question)
    per_term = per_token * 4
    for tok in tokens:
        variants = identifier_variants(tok)
        flt = qm.Filter(should=[qm.FieldCondition(key="symbol", match=qm.MatchAny(any=variants)),
                                qm.FieldCondition(key="property", match=qm.MatchAny(any=variants))],
                        must=flt_status.must)
        try:
            if native is not None:
                found = native.lexical_facts(variants, per_term, scope, vector=vector)
            elif vector is not None:
                found = _first_in_scope(_ranked_pages(lambda n, o, w: _spec_lexical_rows(q, spec_collection, vector, n, flt, offset=o,
                                                                                         with_payload=w), per_term),
                                        per_term, scope, _retriever(q, spec_collection))
            else:
                found = _first_in_scope(_scroll_pages(q, spec_collection, flt, per_term), per_term, scope, _retriever(q, spec_collection))
        except Exception:
            break
        by_subject: list[dict[str, Any]] = []
        if vector is not None:
            sflt = qm.Filter(should=[qm.FieldCondition(key="subject", match=qm.MatchAny(any=variants))], must=flt_status.must)
            try:
                by_subject = (native.lexical_facts(variants, per_term, scope, vector=vector, fields=("subject",)) if native is not None
                              else _first_in_scope(_ranked_pages(lambda n, o, w: _spec_lexical_rows(q, spec_collection, vector, n, sflt,
                                                                                                    offset=o, with_payload=w), per_term),
                                                   per_term, scope, _retriever(q, spec_collection)))
            except Exception:
                by_subject = []
        for payload, strong in [*((p, True) for p in found), *((p, False) for p in by_subject)]:
            sid = str(payload.get("gr_id") or "")
            if not sid or not in_scope(payload, scope):
                continue
            relevance = vector is not None and payload.get("_score") is not None      # taken by relevance: keeps its cosine
            score = min(1.0, float(payload["_score"]) + LEXICAL_MATCH_BONUS) if relevance else LEXICAL_SEED_SCORE["title"]
            cur = seeds.get(sid)
            if cur is None:
                payload["_score"] = score
                payload["_via"] = "lexical"
                payload["_token"] = tok
                if strong and relevance:
                    payload["_exact"] = True          # a named symbol / property scored by relevance (spec_evidence_seeds)
                seeds[sid] = payload
            elif strong and cur.get("_via") == "vector":
                # Both dense and a symbol / property hit: the two signals stack, ranked first. A subject match does
                # not stack: the subject-hit bonus below already counts it
                cur["_score"] = min(1.0, float(cur["_score"]) + 0.1)
                cur["_via"] = "vector+lexical"
            elif strong and relevance and cur.get("_via") == "lexical":
                cur["_exact"] = True                  # found through its subject first
    # The more of the question's symbols a fact hits, the likelier it is the answer (subject + symbol matches rank
    # first)
    tokens_cf = {t.casefold() for t in tokens}
    identifiers_cf = {t.casefold() for t in lexical_tokens(question)}       # what the fixed rule counted
    for r in seeds.values():
        fields = [str(r.get("subject") or ""), str(r.get("symbol") or ""), str(r.get("property") or ""), str(r.get("concept") or "")]
        hits = sum(1 for t in tokens_cf if any(t == f.casefold() or t in f.casefold() for f in fields))
        r["_hits"] = hits
        r["_score"] = float(r["_score"]) + 0.05 * hits
        # The question has a time window ("these two years", 2024 to 2026): facts inside get a small boost, those
        # outside a small penalty, no filtering
        factor = 1.0
        if window:
            when = fact_axis(r)          # 生效日期 → 观测日期 → 文档的日期,与去重用的是同一个
            factor = WINDOW_IN_BOOST if in_window(when, window) else WINDOW_OUT_PENALTY
            r["_score"] = float(r["_score"]) * factor
        if r.get("_exact"):
            # the score the fixed rule gave this hit, its hits counted over the identifiers as it counted them: it
            # decides chunk evidence as before (spec_evidence_seeds)
            fixed_hits = sum(1 for t in identifiers_cf if any(t == f.casefold() or t in f.casefold() for f in fields))
            r["_exact_score"] = (LEXICAL_SEED_SCORE["title"] + 0.05 * fixed_hits) * factor
    ranked = collapse_duplicate_facts(sorted(seeds.values(), key=lambda r: -float(r["_score"])))
    return greedy_cover(ranked[: limit * 2], question, limit=limit)


SPEC_EVIDENCE_LIMIT = 4
SPEC_EVIDENCE_MIN_SCORE = 0.8
CONCLUSION_BOOST = 1.25


def spec_evidence_seeds(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Which facts' source chunks enter the candidates: only the top few with a high enough score (dense similarity
    or symbol hit). The facts themselves are all still returned to the caller; this only limits their influence on
    chunk ranking, so a pile of weakly related table pages does not push out the body text. A symbol / property hit
    found only lexically scored by its similarity once there is a question vector; it is admitted as its fixed score
    admitted it, time window included (_exact_score: out of the window it stays out). Without a vector nothing
    changed: the fixed score is the score."""
    return [sp for sp in specs[:SPEC_EVIDENCE_LIMIT]
            if max(float(sp.get("_score") or 0), float(sp.get("_exact_score") or 0)) >= SPEC_EVIDENCE_MIN_SCORE]


def graph_collections_for(source_collection: str, graph_version: str | None = None) -> dict[str, str]:
    """The four graph collections to query (entities, relations, facts, pages): without a version, go through the
    aliases (the active version); with one, query by version name directly (to evaluate a trial build whose
    aliases were not switched, or to compare two versions)."""
    types = ("entity", "relation", "spec", "page")
    if graph_version:
        return {t: graph_collection_name(source_collection, t, graph_version) for t in types}
    return {t: graph_collection_alias(source_collection, t) for t in types}


PAGE_SEED_LIMIT = 6
PAGE_TEXT_LIMIT = 6000
PAGE_EVIDENCE_MIN_SCORE = 0.6


def page_seeds(q: Any, page_collection: str, vector: list[float], question: str, *,
               limit: int = PAGE_SEED_LIMIT, native: Any = None) -> list[dict[str, Any]]:
    """Dense hits among view pages (subject / timeline / source / index pages); returns empty when the collection
    does not exist. Not filtered by the question's time window: timeline and subject pages span time by nature."""
    try:
        rows = native.dense("page", vector, limit, None) if native is not None else _query_points(q, page_collection, vector, limit)
    except Exception:
        return []
    for r in rows:
        r["_via"] = "vector"
        r["lex"] = round(lexical_overlap(question, str(r.get("text") or "")), 4)
        r["_score"] = float(r["_score"]) + 0.1 * float(r["lex"])
    return sorted(rows, key=lambda r: -float(r["_score"]))


def seed_filter() -> Any:
    """Seeds only come from body-text entities / relations: those found only on boilerplate pages (contents,
    revision records), references and demoted types are never seeds. Older graphs lack these two fields, and
    must_not does not apply to points missing the field, so their behaviour is unchanged."""
    from qdrant_client.http import models as qm

    return qm.Filter(must_not=[
        qm.FieldCondition(key="boilerplate", match=qm.MatchValue(value=True)),
        qm.FieldCondition(key="reference", match=qm.MatchValue(value=True)),
    ])


def relation_filter(scope: dict[str, Any] | None = None) -> Any:
    """关系 / 事实种子:在 seed_filter 之上按时间口径先在 Qdrant 里筛掉被取代的、来源文档标了状态的(现行口径);
    回看某一天与 history 不在这里筛,取回来按 currency.in_scope 判。"""
    from qdrant_client.http import models as qm

    from .currency import qdrant_current_conditions

    base = seed_filter()
    must = qdrant_current_conditions() if (scope or {"mode": "current"})["mode"] == "current" else None
    return qm.Filter(must=must, must_not=base.must_not)


def _query_points(q: Any, collection: str, vector: list[float], limit: int, query_filter: Any = None,
                  using: str | None = None, offset: int = 0, with_payload: Any = True) -> list[dict[str, Any]]:
    """using: the name of a named vector (text / property / value of the facts collection); None queries the
    unnamed vector. offset: skip that many of the best; with_payload: the fields to read (the later pages of a
    lexical lookup, _first_in_scope)."""
    try:
        kwargs = {"using": using} if using else {}
        if offset:
            kwargs["offset"] = offset
        response = q.query_points(collection_name=collection, query=vector, limit=limit, with_payload=with_payload,
                                  query_filter=query_filter, **kwargs)
        points = response.points
    except AttributeError:
        points = q.search(collection_name=collection, query_vector=(using, vector) if using else vector, limit=limit,
                          with_payload=with_payload, query_filter=query_filter, **({"offset": offset} if offset else {}))
    out: list[dict[str, Any]] = []
    for p in points:
        payload = dict(p.payload or {})
        payload["_score"] = float(p.score)
        payload["_point_id"] = str(p.id)
        out.append(payload)
    return out


SOURCE_SAMPLE = 16
SERIES_MEMBERS_MAX = 40
RELATION_TIME_KEYS = ("valid_from", "valid_until", "observed_first", "observed_last", "observed_at", "period_text", "time_source", "time_basis", "superseded_by", "superseded_on", "doc_status",
                      "lapses", "polarity", "target_polarity", "modality", "conditions_json", "quality_state", "traversable")


def spread(items: list[Any], limit: int) -> list[Any]:
    """With more than limit items, take limit of them at even spacing: taking the first limit would put the whole
    sample on the first few documents."""
    return items if len(items) <= limit else [items[i * len(items) // limit] for i in range(limit)]


def source_points(rows: list[dict[str, Any]], owner_key: str, *, limit: int = SOURCE_SAMPLE) -> dict[str, list[str]]:
    """Each entity / relation carries a few representative source points, so the search service can check that
    its sources are still active (when a document is deleted or re-parsed, the graph only catches up with the next
    version). One point per document: a deleted document, changed content or an upgraded parse profile all replace
    the chunks of a whole document at once. With many documents they are sorted by path and taken at even spacing."""
    by_owner: dict[str, dict[str, str]] = {}
    for row in rows:
        pid = str(row.get("point_id") or "")
        if pid:
            by_owner.setdefault(str(row[owner_key]), {}).setdefault(str(row.get("rel_path") or pid), pid)
    return {owner: [by_doc[d] for d in spread(sorted(by_doc), limit)] for owner, by_doc in by_owner.items()}


def spec_result_row(sp: dict[str, Any]) -> dict[str, Any]:
    """Payload of one point of the fact collection -> the fact row handed to the caller. Shared by graph recall
    and the "facts by subject / property" endpoint (kb_search.graphwalk), so the two row shapes cannot drift
    apart."""
    return {
        "id": sp.get("gr_id"), "subject": sp.get("subject"), "property": sp.get("property"), "symbol": sp.get("symbol"),
        "concept": sp.get("concept"), "concept_key": sp.get("concept_key"),
        "value": sp.get("value"), "min": sp.get("min"), "typ": sp.get("typ"), "max": sp.get("max"), "unit": sp.get("unit"),
        "flag": sp.get("flag"), "ref_min": sp.get("ref_min"), "ref_max": sp.get("ref_max"), "bound_distance": sp.get("bound_distance"),
        "when": sp.get("when"), "valid_from": sp.get("valid_from"), "valid_until": sp.get("valid_until"),
        "series_key": sp.get("series_key"), "conflict_group": sp.get("conflict_group"),
        "conditions": sp.get("conditions") or {}, "conditions_text": sp.get("conditions_text"), "text": sp.get("text"), "note": sp.get("note"),
        "unit_canonical": sp.get("unit_canonical"), "kinds": sp.get("kinds") or {}, "quality": sp.get("quality"),
        "evidence_conflict": sp.get("evidence_conflict"), "comparable": sp.get("comparable"), "confidence": sp.get("confidence"),
        "series_index": sp.get("series_index"), "series_len": sp.get("series_len"), "axis": sp.get("axis"), "values_text": sp.get("values_text"),
        "rel_path": sp.get("rel_path"), "section": sp.get("section"), "point_ids": list(sp.get("point_ids") or []),
        "source_locator": sp.get("source_locator"), "evidence_precision": sp.get("evidence_precision"),
        "evidence_unit_ids": sp.get("evidence_unit_ids"), "subject_origin": sp.get("subject_origin"),
        "value_json": sp.get("value_json"),
        **({"human_verified": sp["human_verified"]} if sp.get("human_verified") else {}),      # fact.confirm
        **({"human_verified_unchecked": sp["human_verified_unchecked"]} if sp.get("human_verified_unchecked") else {}),
        # 时间与状态(方案附录第 3 条):观察时间、被哪条取代、来源文档状态、出自表格 / 叙述
        "fact_kind": sp.get("fact_kind"), "subject_origin": sp.get("subject_origin"),
        "quality_state": sp.get("quality_state"), "flag_status": sp.get("flag_status"), "extraction_evidence": sp.get("extraction_evidence"),
        "time_basis": sp.get("time_basis"), "observed_at": sp.get("observed_at"),
        "period_text": sp.get("period_text"), "time_source": sp.get("time_source"),
        "observed": sp.get("observed"), "superseded_by": sp.get("superseded_by"), "superseded_on": sp.get("superseded_on"),
        "doc_status": sp.get("doc_status"), "source_kind": sp.get("source_kind"), "lapses": sp.get("lapses"),
    }


class TimedSession:
    """Adds a transaction timeout to every query of the session: Neo4j sets no limit by default, and a query
    keeps running after the caller has given up at its deadline, holding a connection and a thread."""

    def __init__(self, session: Any, timeout: float, *, deadline: float | None = None) -> None:
        self._session, self._timeout, self._deadline = session, float(timeout), deadline

    def run(self, text: str, **params: Any) -> Any:
        remaining = self._timeout if self._deadline is None else min(self._timeout, self._deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("graph discovery budget exhausted")
        return self._session.run(Query(text, timeout=remaining), **params)


class _DeadlineClient:
    """Apply one discovery deadline to the existing Qdrant read operations."""

    def __init__(self, client: Any, deadline: float) -> None:
        self.client, self.deadline = client, deadline

    def __getattr__(self, name: str) -> Any:
        method = getattr(self.client, name)
        if name not in ("query_points", "scroll", "retrieve"):
            return method

        def read(*args: Any, **kwargs: Any) -> Any:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("graph discovery budget exhausted")
            # Qdrant's server timeout is an integer number of seconds.
            kwargs["timeout"] = min(kwargs.get("timeout") or 10**9, max(1, int(remaining)))
            return method(*args, **kwargs)

        return read


def discovery_sources(session: Any, kb: str, gv: str, entities: dict[str, dict[str, Any]],
                      relations: dict[str, dict[str, Any]]) -> None:
    """Bounded provenance samples. These are locators, never chunk-ranking candidates."""
    patterns = (
        (entities, "MATCH (e:Entity {kb_id:$kb, graph_version:$gv, id:owner})-[:MENTIONED_IN]->(c:QdrantChunkSnapshot)"),
        (relations, "MATCH (r:Relation {kb_id:$kb, graph_version:$gv, id:owner})<-[:EVIDENCES]-(tu:TextUnit)"
                    "<-[:CONTRIBUTES_TO]-(c:QdrantChunkSnapshot)"),
    )
    for owners, pattern in patterns:
        if not owners:
            continue
        rows = session.run(
            "UNWIND $ids AS owner CALL { WITH owner " + pattern +
            " WHERE coalesce(c.kind, 'body') <> 'boilerplate' "
            "RETURN DISTINCT c.point_id AS point_id, c.rel_path AS rel_path "
            "ORDER BY rel_path, point_id LIMIT $sample } RETURN owner, point_id, rel_path",
            ids=list(owners), kb=kb, gv=gv, sample=SOURCE_SAMPLE + 1).data()
        for oid, slot in owners.items():
            found = [r for r in rows if str(r.get("owner")) == oid]
            sample = found[:SOURCE_SAMPLE]
            slot["point_ids"] = [str(r["point_id"]) for r in sample if r.get("point_id")]
            slot["docs"] = sorted({str(r["rel_path"]) for r in sample if r.get("rel_path")})
            slot["sources_truncated"] = len(found) > SOURCE_SAMPLE


STATS_TTL = 600.0
_version_stats: dict[str, tuple[str, float, dict[str, float]]] = {}      # kb_id -> (graph version, computed at, statistics)


def version_stats(session: Any, kb_id: str, gv: str) -> dict[str, float]:
    """Three whole-graph statistics of a graph version: the maximum pagerank, the number of chunks and the total
    number of mentions. A version's content no longer changes once it is active, so they need not be recomputed
    for every query (the mention total expands every MENTIONED_IN, about half a second on a large KB); each KB
    keeps one copy, for its active version, recomputed after a while so that a version re-imported by hand is
    picked up too. The mention total carries e.id IS NOT NULL so that the (kb_id, graph_version, id) composite
    index is used: with only the first two equality conditions the plan falls back to a label scan across all KBs."""
    cached = _version_stats.get(kb_id)
    if cached and cached[0] == gv and time.time() - cached[1] < STATS_TTL:
        return cached[2]
    max_rank = session.run(
        "MATCH (e:Entity {kb_id: $kb, graph_version: $gv}) RETURN max(e.pagerank) AS m", kb=kb_id, gv=gv,
    ).single()
    n_chunks = session.run(
        "MATCH (c:QdrantChunkSnapshot {kb_id: $kb, graph_version: $gv}) RETURN count(c) AS n", kb=kb_id, gv=gv,
    ).single()
    total_mentions = session.run(
        "MATCH (e:Entity {kb_id: $kb, graph_version: $gv})-[m:MENTIONED_IN]->() WHERE e.id IS NOT NULL RETURN count(m) AS n",
        kb=kb_id, gv=gv,
    ).single()
    stats = {"max_rank": float((max_rank or {}).get("m") or 0.0) or 1.0,
             "n_chunks": int((n_chunks or {}).get("n") or 0),
             "total_mentions": int((total_mentions or {}).get("n") or 0)}
    _version_stats[kb_id] = (gv, time.time(), stats)
    return stats


def graph_query(
    settings: Settings,
    source: KBSource,
    question: str,
    *,
    top_entities: int = 12,
    top_relations: int = 12,
    hops: int = 2,
    per_node: int = 8,
    chunk_limit: int = 12,
    graph_version: str | None = None,
    with_text: bool = True,
    explain: bool = False,
    candidate_limit: int = CANDIDATE_LIMIT,
    vector: list[float] | None = None,
    lexical_only: bool = False,
    q: Any = None,
    driver: Any = None,
    timeout: float | None = None,
    history: bool = False,
    as_of: str | None = None,
    include_chunks: bool = True,
    native: Any = None,
) -> dict[str, Any]:
    """history / as_of:关系与事实的时间口径(currency.query_scope;默认现行)。实体没有时间,不受影响。
    vector:调用方已经算好的问题向量(检索服务里一次嵌入三路共用);lexical_only:嵌入服务不可用时
    只走词法种子(记号精确匹配实体 / 关系 / 事实的符号与属性),稠密种子、页面与余弦项全部为空(Q19)。
    q / driver:常驻的检索服务把自己共用的 Qdrant 客户端和 Neo4j driver 传进来;不传(命令行)就现建、用完关掉。
    timeout:图路各条 Neo4j 查询的事务超时(秒),查现行版本号的那一条点查除外;不传不限时。Qdrant 那边的超时跟着传进来的客户端走。"""
    from .currency import cypher_in_scope, in_scope, mark_status, query_scope
    from .temporal import question_time_window

    scope = query_scope(history=history, as_of=as_of)
    if graph_version:          # a stored version read by name (a candidate): its own document status applies
        scope["pinned_versions"] = {source.kb_id: graph_version}
    from kb_search import docstatus
    if scope["mode"] == "current" and docstatus.graph_refresh_pending(settings, source, graph_version):
        return {"kb_id": source.kb_id, "degraded": ["graph_refresh_pending"], "entities": [], "relations": [], "specs": [], "pages": [], "chunks": []}
    if vector is None and not lexical_only:
        embedder = EmbeddingClient(
            base_url=settings.embedding_base_url, api_key=settings.embedding_api_key,
            model_id=settings.embedding_model_id, dim=settings.embedding_dim, batch_size=1,
        )
        vector = embedder.embed([question])[0]
    if q is None and native is None:
        q = qdrant_client(settings.qdrant_url, settings.qdrant_api_key)
    deadline = time.monotonic() + float(timeout) if timeout and not include_chunks else None
    # the name index is built outside any request deadline: the search service hands over a client already bound to
    # its deadline (StandardStorage.with_deadline), and a build is shared by later requests
    plain_q = q
    while isinstance(plain_q, _DeadlineClient):
        plain_q = plain_q.client
    if deadline is not None and native is None:
        q = _DeadlineClient(q, deadline)
    seeds_only = seed_filter()
    collections = graph_collections_for(source.collection, native.version if native is not None else graph_version)
    entity_alias, relation_alias = collections["entity"], collections["relation"]
    window = question_time_window(question)
    if vector is not None:
        entity_seeds = native.dense("entity", vector, top_entities, scope) if native is not None else _query_points(q, entity_alias, vector, top_entities, seeds_only)
        relation_seeds = native.dense("relation", vector, top_relations, scope) if native is not None else [r for r in _query_points(q, relation_alias, vector, top_relations, relation_filter(scope)) if in_scope(r, scope)]
    else:
        entity_seeds, relation_seeds = [], []
    # 词法种子:问题里的记号按名字精确命中的实体 / 关系,与稠密种子合并(同 id 取高分)
    # 词法要查的词:问题里的记号,有问题向量时再加问题里出现的图名(名字表按版本建,检索时限内还没建好的
    # 这一题只查记号;只走词法时不找名字,分数口径也照旧)
    index = None
    if vector is not None:
        if native is not None:
            index = native.name_index()
        else:
            seen_gv = next((str(s.get("graph_version")) for s in entity_seeds if s.get("graph_version")), "")
            if seen_gv:
                concrete = graph_collection_name(source.collection, "entity", seen_gv)
                index = name_index(concrete, lambda: scroll_entity_names(plain_q, concrete), wait=deadline is None)
    terms = lexical_terms(question, index)
    lex_entities, lex_relations = (native.lexical_seeds(question, scope, vector, terms=terms) if native is not None else lexical_seeds(q, entity_alias, relation_alias, question, scope=scope, vector=vector, terms=terms))
    dense_e = {str(s.get("gr_id")): s for s in entity_seeds}
    for s in lex_entities:
        cur = dense_e.get(str(s.get("gr_id")))
        if cur is None or float(s["_score"]) > float(cur["_score"]):
            s["_via"] = "lexical"
            dense_e[str(s.get("gr_id"))] = s
    entity_seeds = list(dense_e.values())
    dense_r = {str(s.get("gr_id")): s for s in relation_seeds}
    for s in lex_relations:
        cur = dense_r.get(str(s.get("gr_id")))
        if cur is None or float(s["_score"]) > float(cur["_score"]):
            s["_via"] = "lexical"
            dense_r[str(s.get("gr_id"))] = s
    relation_seeds = list(dense_r.values())
    specs = spec_seeds(q, collections["spec"], vector, question, limit=top_relations, window=window, scope=scope, native=native,
                       terms=terms)
    pages = page_seeds(q, collections["page"], vector, question, native=native) if vector is not None else []
    doc_paths: dict[str, str] = {}          # 页面 doc_ids -> 文件路径;评测按它判主体页出自哪份文档
    series_of: dict[str, list[dict[str, Any]]] = {}      # 事实序列键 -> 全部档位(不按时间口径筛)
    seed_summary = {"entities": len(entity_seeds), "relations": len(relation_seeds), "specs": len(specs), "pages": len(pages),
                    **({"terms": list(terms)} if vector is not None else {}),
                    "lexical_entities": sum(1 for s in entity_seeds if s.get("_via") == "lexical"), "lexical_only": vector is None}

    own_driver = driver is None and native is None
    if own_driver:
        driver = neo4j_driver(settings)
    try:
        if native is not None:
            gv = native.version
        elif deadline is not None and not graph_version:
            with driver.session() as version_session:
                record = TimedSession(version_session, timeout, deadline=deadline).run(
                    "MATCH (k:KB {kb_id: $kb}) RETURN k.active_graph_version AS gv", kb=source.kb_id).single()
                gv = str(record["gv"]) if record and record.get("gv") else None
        else:
            gv = graph_version or active_neo4j_graph_version(driver, source.kb_id)
        if not gv:
            raise RuntimeError(f"Neo4j has no active graph version for {source.kb_id}")
        if any(str(seed.get("graph_version") or gv) != gv for seed in entity_seeds + relation_seeds + specs + pages):
            raise RuntimeError("The Qdrant graph collections and the active Neo4j version disagree; the alias switch may be incomplete")

        entity_scores: dict[str, dict[str, Any]] = {}
        for seed in entity_seeds:
            eid = str(seed.get("gr_id") or "")
            if not eid:
                continue
            entity_scores[eid] = {"id": eid, "title": seed.get("title"), "type": seed.get("type"),
                                  "upper": seed.get("upper"), "kind": seed.get("kind"),
                                  "description": seed.get("description"), "scope": seed.get("scope"),
                                  "score": seed["_score"], "hop": 0, "via": seed.get("_via") or "vector"}
        relation_scores: dict[str, dict[str, Any]] = {}
        for seed in relation_seeds:
            rid = str(seed.get("gr_id") or "")
            if rid:
                relation_scores[rid] = {"id": rid, "source": seed.get("source"), "target": seed.get("target"),
                                        "source_id": seed.get("source_id"), "target_id": seed.get("target_id"),
                                        "type": seed.get("type"), "description": seed.get("description"),
                                        "score": seed["_score"], "hop": 0, "via": seed.get("_via") or "vector",
                                        **{k: seed.get(k) for k in RELATION_TIME_KEYS if seed.get(k) not in (None, "")},
                                        **relation_semantics(seed), "type_violation": bool(seed.get("type_violation"))}
                if not traversable_relation(seed):
                    continue
                for end in (seed.get("source_id"), seed.get("target_id")):
                    end = str(end or "")
                    if not end:
                        continue
                    # an endpoint reached through a type-unverified edge starts lower (R1). A shared endpoint keeps the
                    # best contribution of the relation seeds that reach it, whatever order they come in (landing
                    # review: the first seed used to set it); a direct entity hit keeps its own score and origin
                    contribution = seed["_score"] / 2 * edge_factor(seed)
                    slot = entity_scores.get(end)
                    if slot is None or (slot.get("via") == "relation" and contribution > slot["score"]):
                        entity_scores[end] = {"id": end, "title": None, "type": None, "score": contribution,
                                              "hop": 0, "via": "relation"}

        from contextlib import nullcontext
        with (nullcontext(native) if native is not None else driver.session()) as session:
            if timeout and native is None:
                session = TimedSession(session, timeout, deadline=deadline)
            stats = (native.ranking_stats() if native is not None else version_stats(session, source.kb_id, gv)) if include_chunks else {"max_rank": 1.0}
            max_rank = stats["max_rank"]          # pagerank normalization factor
            frontier = list(entity_scores)
            seed_ids = set(entity_scores)          # relations with both ends seeded (in-network) do not decay by hop (GraphRAG local)
            # R1: type-unverified edges are ranked at their effective weight before each node's cut, and what is
            # reached through them scores lower; weight 0 leaves them out of the walk (the "do not walk" control)
            vf = violation_weight()
            for hop in range(1, max(0, int(hops)) + 1):
                if not frontier:
                    break
                rows = (native.expand(frontier, int(per_node) * (EXPAND_FETCH_FACTOR if hop == 1 else 1), scope) if native is not None else session.run(
                    """
                    UNWIND $ids AS eid
                    MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: eid})-[r:RELATED_TO]-(n:Entity)
                    WHERE coalesce(r.boilerplate, false) = false AND coalesce(n.reference, false) = false
                      AND coalesce(r.traversable, false) = true
                      AND ($vf > 0 OR coalesce(r.type_violation, false) = false)
                      AND """ + cypher_in_scope("r", observed="observed_first", scope=scope) + """
                    WITH eid, r, n, coalesce(r.weight, 1.0) * (CASE WHEN coalesce(r.type_violation, false) THEN $vf ELSE 1.0 END) AS w
                    ORDER BY w DESC
                    WITH eid, collect({rid: r.id, type: r.type, weight: w, type_violation: coalesce(r.type_violation, false),
                                       description: r.description,
                                       valid_from: r.valid_from, valid_until: r.valid_until, observed_first: r.observed_first,
                                       observed_at: r.observed_at, period_text: r.period_text, time_source: r.time_source, time_basis: r.time_basis,
                                       observed_last: r.observed_last, superseded_by: r.superseded_by, superseded_on: r.superseded_on,
                                       polarity: r.polarity, target_polarity: r.target_polarity, modality: r.modality,
                                       conditions_json: r.conditions_json, quality_state: r.quality_state, traversable: r.traversable,
                                       doc_status: r.doc_status, lapses: r.lapses,
                                       nid: n.id, title: n.title, ntype: n.type, nupper: n.upper, nkind: n.kind, scope: n.scope,
                                       pagerank: n.pagerank, degree: n.degree})[0..$k] AS neighbours
                    RETURN eid, neighbours
                    """,
                    ids=frontier, kb=source.kb_id, gv=gv, k=int(per_node) * (EXPAND_FETCH_FACTOR if hop == 1 else 1), day=scope["day"],
                    vf=vf,
                ).data())
                next_frontier: list[str] = []
                cosines = (native.relation_cosines(vector, [str(nb.get("rid") or "") for row in rows for nb in row["neighbours"] or [] if nb.get("rid")]) if native is not None else relation_cosines(q, relation_alias, gv, vector,
                                           [str(nb.get("rid") or "") for row in rows for nb in row["neighbours"] or [] if nb.get("rid")])) \
                    if hop == 1 and EXPAND_FETCH_FACTOR > 1 else {}
                for row in rows:
                    base = entity_scores.get(str(row["eid"]), {}).get("score", 0.0)
                    anchor = str(entity_scores.get(str(row["eid"]), {}).get("title") or "")
                    for nb in pick_neighbours(list(row["neighbours"] or []), per_node, cosines, question, anchor):
                        nid = str(nb["nid"])
                        rank = float(nb.get("pagerank") or 0.0) / max_rank
                        degree = int(nb.get("degree") or 0)
                        hub_penalty = 1.0 / (1.0 + math.log1p(max(0, degree - 20))) if degree > 20 else 1.0
                        score = base / (2 + hop) * (0.5 + 0.5 * rank) * hub_penalty * (vf if nb.get("type_violation") else 1.0)
                        slot = entity_scores.get(nid)
                        if slot is None or score > slot["score"]:
                            if slot is None:
                                next_frontier.append(nid)
                            entity_scores[nid] = {"id": nid, "title": nb.get("title"), "type": nb.get("ntype"),
                                                  "upper": nb.get("nupper"), "kind": nb.get("nkind"),
                                                  "scope": nb.get("scope"), "score": score, "hop": hop, "via": "expand"}
                        rid = str(nb.get("rid") or "")
                        if rid:
                            in_network = nid in seed_ids and hop == 1
                            rscore = (base if in_network else base / (2 + hop)) * (float(nb.get("weight") or 1.0) / 10.0)
                            rslot = relation_scores.get(rid)
                            if rslot is None or rscore > rslot["score"]:
                                relation_scores[rid] = {"id": rid, "source": None, "target": None,
                                                        "type": nb.get("type"), "description": nb.get("description"),
                                                        "score": rscore, "hop": hop, "via": "expand",
                                                        **{k: nb.get(k) for k in RELATION_TIME_KEYS if nb.get(k) not in (None, "")},
                                                        **relation_semantics(nb), "type_violation": bool(nb.get("type_violation"))}
                frontier = next_frontier
            # Fill in missing titles
            missing = [eid for eid, s in entity_scores.items() if not s.get("title")]
            if missing:
                for row in (native.entity_titles(missing) if native is not None else session.run(
                    "UNWIND $ids AS eid MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: eid}) "
                    "RETURN eid, e.title AS title, e.type AS type, e.upper AS upper, e.kind AS kind, e.scope AS scope",
                    ids=missing, kb=source.kb_id, gv=gv,
                ).data()):
                    entity_scores[str(row["eid"])].update({"title": row["title"], "type": row["type"], "upper": row.get("upper"),
                                                           "kind": row.get("kind"), "scope": row.get("scope")})
            rel_missing = [rid for rid, s in relation_scores.items() if not s.get("source")]
            if rel_missing:
                for row in (native.relation_titles(rel_missing) if native is not None else session.run(
                    "UNWIND $ids AS rid MATCH (r:Relation {kb_id: $kb, graph_version: $gv, id: rid}) "
                    "RETURN rid, r.source AS source, r.target AS target", ids=rel_missing, kb=source.kb_id, gv=gv,
                ).data()):
                    relation_scores[str(row["rid"])].update({"source": row["source"], "target": row["target"]})
            # 补齐同一查询范围内未进入事实排序结果的时间档位。
            series_keys = sorted({str(sp.get("series_key")) for sp in specs[:top_relations] if sp.get("series_key")})
            if series_keys:
                for row in (native.series_rows(series_keys, scope) if native is not None else session.run(
                    "MATCH (f:Spec {kb_id: $kb, graph_version: $gv}) WHERE f.series_key IN $keys AND "
                    + cypher_in_scope("f", observed="observed", scope=scope) + " "
                    "RETURN f.series_key AS series_key, f.id AS id, f.value AS value, f.min AS min, f.typ AS typ, f.max AS max, "
                    "f.unit AS unit, f.unit_canonical AS unit_canonical, f.valid_from AS valid_from, f.axis AS axis, "
                    "f.observed_at AS observed_at, f.observed AS observed, f.time_basis AS time_basis, f.period_text AS period_text, "
                    "f.series_index AS series_index ORDER BY series_key, coalesce(f.series_index, 0), f.id",
                    kb=source.kb_id, gv=gv, keys=series_keys, day=scope["day"],
                ).data()):
                    members = series_of.setdefault(str(row["series_key"]), [])
                    if len(members) < SERIES_MEMBERS_MAX:
                        members.append({**{k: row.get(k) for k in ("id", "value", "min", "typ", "max", "unit", "unit_canonical",
                                                                    "valid_from", "observed_at", "observed", "time_basis", "period_text", "series_index")},
                                        "when": when_text(row) or None})
            page_doc_ids = sorted({str(d) for pg in pages for d in (pg.get("doc_ids") or [])})
            if page_doc_ids:
                for row in (native.document_paths(page_doc_ids) if native is not None else session.run(
                    "MATCH (d:Document {kb_id: $kb, graph_version: $gv}) WHERE d.doc_id IN $ids "
                    "RETURN d.doc_id AS doc_id, d.rel_path AS rel_path", ids=page_doc_ids, kb=source.kb_id, gv=gv,
                ).data()):
                    if row.get("rel_path"):
                        doc_paths[str(row["doc_id"])] = str(row["rel_path"])

            # Chunk aggregation: entity attribution and relation evidence each weighted by idf (see mention_weight /
            # evidence_weight)
            chunk_scores: dict[str, dict[str, Any]] = {}
            if not include_chunks:
                # Only return the bounded frontier; source samples are not recall candidates.
                entity_scores = dict(sorted(entity_scores.items(), key=lambda item: -item[1]["score"])[:top_entities * 2])
                relation_scores = dict(sorted(relation_scores.items(), key=lambda item: -item[1]["score"])[:top_relations * 2])
                if native is not None:
                    native.discovery_sources(entity_scores, relation_scores)
                else:
                    discovery_sources(session, source.kb_id, gv, entity_scores, relation_scores)
            else:
                n_chunks = stats["n_chunks"]
                mean_hub = stats["total_mentions"] / n_chunks if n_chunks else 0.0
                mention_rows = (native.mentions(list(entity_scores)) if native is not None else session.run(
                    """
                    UNWIND $ids AS eid
                    MATCH (e:Entity {kb_id: $kb, graph_version: $gv, id: eid})-[m:MENTIONED_IN]->(c:QdrantChunkSnapshot)
                    WHERE coalesce(c.kind, 'body') <> 'boilerplate'
                    RETURN eid, c.point_id AS point_id, c.chunk_uid AS chunk_uid, c.rel_path AS rel_path, m.count AS count,
                           size([(c)<-[:MENTIONED_IN]-() | 1]) AS hub, coalesce(c.kind, 'body') AS kind
                    """,
                    ids=list(entity_scores), kb=source.kb_id, gv=gv,
                ).data())
                entity_df: dict[str, int] = {}
                entity_docs: dict[str, set[str]] = {}
                for row in mention_rows:
                    entity_df[str(row["eid"])] = entity_df.get(str(row["eid"]), 0) + 1
                    if row.get("rel_path"):
                        entity_docs.setdefault(str(row["eid"]), set()).add(str(row["rel_path"]))
                entity_points = source_points(mention_rows, "eid")
                for eid, slot in entity_scores.items():
                    slot["docs"] = sorted(entity_docs.get(eid, ()))      # docs of the chunks mentioning it; evaluation locates a cited entity's document by it
                    slot["point_ids"] = entity_points.get(eid, [])
                chunk_scores: dict[str, dict[str, Any]] = {}
                parts: dict[str, dict[str, Any]] = {}
                for row in mention_rows:
                    eid = str(row["eid"])
                    escore = entity_scores[eid]["score"]
                    pid = str(row["point_id"])
                    slot = chunk_scores.setdefault(pid, {"point_id": pid, "chunk_uid": row.get("chunk_uid"),
                                                         "rel_path": row.get("rel_path"), "score": 0.0, "entities": [], "relations": []})
                    part = parts.setdefault(pid, {"entity": [], "evidence": [], "hub": int(row.get("hub") or 0),
                                                  "entity_detail": [], "evidence_detail": []})
                    weight = mention_weight(escore, count=int(row.get("count") or 0), df=entity_df.get(eid, 1), n_chunks=n_chunks)
                    if str(row.get("kind") or "body") == "conclusion":
                        weight *= CONCLUSION_BOOST          # the document's own conclusion section: the same hit is likelier the answer
                    part["entity"].append(weight)
                    if explain:
                        part["entity_detail"].append({**{k: entity_scores[eid].get(k) for k in ("title", "type", "score", "hop", "via")},
                                                      "count": int(row.get("count") or 0), "df": entity_df.get(eid, 1), "weight": weight})
                    slot["entities"].append(entity_scores[eid].get("title"))
                if relation_scores:
                    evidence_rows = (native.evidences(list(relation_scores)) if native is not None else session.run(
                        """
                        UNWIND $ids AS rid
                        MATCH (tu:TextUnit {kb_id: $kb, graph_version: $gv})-[:EVIDENCES]->(r:Relation {kb_id: $kb, graph_version: $gv, id: rid})
                        WHERE coalesce(tu.kind, 'body') <> 'boilerplate'
                        MATCH (c:QdrantChunkSnapshot)-[:CONTRIBUTES_TO]->(tu)
                        RETURN rid, c.point_id AS point_id, c.chunk_uid AS chunk_uid, c.rel_path AS rel_path, coalesce(tu.kind, 'body') AS kind
                        """,
                        ids=list(relation_scores), kb=source.kb_id, gv=gv,
                    ).data())
                    relation_df: dict[str, int] = {}
                    for row in evidence_rows:
                        relation_df[str(row["rid"])] = relation_df.get(str(row["rid"]), 0) + 1
                    for rid, pids in source_points(evidence_rows, "rid").items():
                        relation_scores[rid]["point_ids"] = pids
                    for row in evidence_rows:
                        rid = str(row["rid"])
                        rscore = relation_scores[rid]["score"]
                        pid = str(row["point_id"])
                        slot = chunk_scores.setdefault(pid, {"point_id": pid, "chunk_uid": row.get("chunk_uid"),
                                                             "rel_path": row.get("rel_path"), "score": 0.0, "entities": [], "relations": []})
                        part = parts.setdefault(pid, {"entity": [], "evidence": [], "hub": 0,
                                                      "entity_detail": [], "evidence_detail": []})
                        weight = evidence_weight(rscore, df=relation_df.get(rid, 1), n_chunks=n_chunks)
                        if str(row.get("kind") or "body") == "conclusion":
                            weight *= CONCLUSION_BOOST
                        part["evidence"].append(weight)
                        r = relation_scores[rid]
                        if explain:
                            part["evidence_detail"].append({"label": f"{r.get('source')} -[{r.get('type')}]-> {r.get('target')}",
                                                            "score": r.get("score"), "hop": r.get("hop"), "via": r.get("via"),
                                                            "df": relation_df.get(rid, 1), "weight": weight})
                        slot["relations"].append(f"{r.get('source')} -[{r.get('type')}]-> {r.get('target')}")
                # Fact hits: their source chunks score as evidence (a fact is usually supported by a few chunks of one
                # unit, exactly where the answer is)
                for sp in spec_evidence_seeds(specs):
                    pids = [str(x) for x in (sp.get("point_ids") or [])]
                    for pid in pids:
                        slot = chunk_scores.setdefault(pid, {"point_id": pid, "chunk_uid": None, "rel_path": sp.get("rel_path"),
                                                             "score": 0.0, "entities": [], "relations": []})
                        part = parts.setdefault(pid, {"entity": [], "evidence": [], "hub": 0, "entity_detail": [], "evidence_detail": []})
                        weight = evidence_weight(float(sp["_score"]), df=len(pids) or 1, n_chunks=n_chunks)
                        part["evidence"].append(weight)
                        slot["relations"].append(f"spec: {sp.get('subject')} · {sp.get('property')}")
                        if explain:
                            part["evidence_detail"].append({"label": f"spec: {sp.get('text')}", "score": sp["_score"], "hop": 0,
                                                            "via": sp.get("_via"), "df": len(pids), "weight": weight})
                # Page hits: the source chunks of subject / timeline pages count as evidence too (the pages themselves
                # are returned separately)
                for pg in pages[:3]:
                    if float(pg.get("_score") or 0) < PAGE_EVIDENCE_MIN_SCORE:
                        continue
                    pids = [str(x) for x in (pg.get("point_ids") or [])][:8]
                    for pid in pids:
                        slot = chunk_scores.setdefault(pid, {"point_id": pid, "chunk_uid": None, "rel_path": None,
                                                             "score": 0.0, "entities": [], "relations": []})
                        part = parts.setdefault(pid, {"entity": [], "evidence": [], "hub": 0, "entity_detail": [], "evidence_detail": []})
                        weight = evidence_weight(float(pg["_score"]) * 0.8, df=len(pids) or 1, n_chunks=n_chunks)
                        part["evidence"].append(weight)
                        slot["relations"].append(f"page: {pg.get('title')}")
                for pid, part in parts.items():
                    chunk_scores[pid]["score"] = chunk_score(part["entity"], part["evidence"], hub=part["hub"], mean_hub=mean_hub)
                    if explain:
                        chunk_scores[pid]["explain"] = {"hub": part["hub"], "mean_hub": mean_hub, "n_chunks": n_chunks,
                                                        "entities": part["entity_detail"], "relations": part["evidence_detail"]}
    finally:
        if own_driver:
            driver.close()

    candidates = sorted(chunk_scores.values(), key=lambda c: -c["score"])[:max(int(candidate_limit), int(chunk_limit))]
    for rank, c in enumerate(candidates, 1):
        c["graph_score"] = c["score"]
        c["graph_rank"] = rank
    if candidates:
        if native is not None:
            ids = [c["point_id"] for c in candidates]
            payload_map = native.store.chunks.payloads(source.collection, ids)
            vector_map = native.store.chunks.vectors(source.collection, ids)
        else:
            points = q.retrieve(collection_name=source.collection, ids=[c["point_id"] for c in candidates],
                                with_payload=True, with_vectors=[TEXT_VECTOR_NAME])
            payload_map = {str(p.id): dict(p.payload or {}) for p in points}
            vector_map = {str(p.id): p.vector.get(TEXT_VECTOR_NAME) if isinstance(p.vector, dict) else p.vector for p in points}
        for c in candidates:
            payload = payload_map.get(c["point_id"], {})
            if not c.get("chunk_uid"):
                c["chunk_uid"] = payload.get("chunk_uid")
                c["rel_path"] = c.get("rel_path") or payload.get("rel_path")
            vec = vector_map.get(c["point_id"])
            text = str(payload.get("text") or "")
            c["cos"] = round(_cosine(vector, list(vec) if vec is not None else None), 4) if vector is not None else 0.0
            c["lex"] = round(lexical_overlap(question, text), 4)
            c["score"] = rerank_score(c["cos"], c["lex"], c["graph_rank"])
            c["section"] = " > ".join(str(s) for s in (payload.get("section_path") or []))
            if with_text:
                c["snippet"] = text[:400]
    if native is not None and candidates:
        candidates = [c for c in candidates if payload_map.get(c["point_id"], {}).get("is_active", False)]
    chunks = sorted(candidates, key=lambda c: -c["score"])[:chunk_limit]
    for c in chunks:
        c["entities"] = sorted({e for e in c["entities"] if e})[:8]
        c["relations"] = sorted(set(c["relations"]))[:6]
    spec_rows = [mark_status({**spec_result_row(sp), "score": round(float(sp.get("_score") or 0), 4), "via": sp.get("_via"),
                              "hits": sp.get("_hits", 0), **({"series_members": series_of[str(sp["series_key"])]}
                                                             if sp.get("series_key") and series_of.get(str(sp["series_key"])) else {})},
                             scope) for sp in specs[:top_relations]]
    for r in relation_scores.values():
        mark_status(r, scope)
    pages = [pg for pg in pages if docstatus.page_allowed(settings, source, pg, scope, paths=doc_paths)]
    page_rows = [{
        "id": pg.get("gr_id"), "kind": pg.get("kind"), "title": pg.get("title"), "score": round(float(pg.get("_score") or 0), 4),
        "summary": pg.get("description"), "text": str(pg.get("text") or "")[:PAGE_TEXT_LIMIT] if with_text else None,
        "series": list(pg.get("series") or [])[:80],
        "doc_ids": list(pg.get("doc_ids") or []), "spec_ids": list(pg.get("spec_ids") or [])[:32],
        "docs": sorted({doc_paths[str(d)] for d in (pg.get("doc_ids") or []) if doc_paths.get(str(d))}),
        # a page whose sources lead with what it shows (compile.page_point_ids, point_order) gives its first 16, as the
        # evidence above takes them: an even sample across all 32 left facts the page shows without a source (C14). A
        # page compiled before lists its mentions first, and keeps the even sample until the graph is built again (an
        # independent review: the first 16 of such a page are mentions only)
        "entity_keys": list(pg.get("entity_keys") or [])[:16],
        "point_ids": (list(pg.get("point_ids") or [])[:SOURCE_SAMPLE] if pg.get("point_order") == "shown_first"
                      else spread(list(pg.get("point_ids") or []), SOURCE_SAMPLE)),
        "path": pg.get("path"), "source_paths": pg.get("source_paths"),
        "compiled_day": pg.get("compiled_day"), "time_mode": pg.get("time_mode"),
    } for pg in pages]
    return {
        "question": question, "kb_id": source.kb_id, "graph_version": gv,
        "window": window, "time": {"mode": scope["mode"], "day": scope["day"]},
        "entities": sorted(entity_scores.values(), key=lambda e: -e["score"])[:top_entities * 2],
        "relations": sorted(relation_scores.values(), key=lambda r: -r["score"])[:top_relations * 2],
        "specs": spec_rows,
        "pages": page_rows,
        "chunks": chunks,
        "seeds": seed_summary,
    }


