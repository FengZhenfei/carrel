"""The lexical route of graph recall: graph names found in the question, and name matches taken and scored by their
relevance to the question (retrieval batch, 2026-11-29). Synthetic names only."""
import math
import threading
import time
from types import SimpleNamespace as NS
from unittest import mock

import pytest

from kb_pipeline.graph import recall
from kb_pipeline.storage.light_reader import LightReader
from kb_pipeline.vector.qdrant import graph_collection_name

SCOPE = {"mode": "history", "day": "2026-11-29"}
CURRENT = {"mode": "current", "day": "2026-11-29"}


def index(*entities):
    return recall.build_name_index(entities)


def titles(spans):
    return [t for _, _, ts, _ in spans for t in ts]


# ── names in the question ──

def test_name_keys_fold_and_leave_out_values_and_long_phrases():
    assert recall.name_key("星河 动力") == ("cjk", "星河动力", None)
    assert recall.name_key("Relay  SDK") == ("latin", "relay sdk", None)
    assert recall.name_key("ＱＸ Agent") == ("latin", "qx agent", None)          # NFKC: full-width letters
    assert recall.name_key("gpt-4o-transcribe") == ("latin", "gpt 4o transcribe", None)   # punctuation separates words
    assert recall.name_key("IT") == ("latin", "it", "IT")                         # short: the graph's spelling counts
    assert recall.name_key("ソニー")[0] == "cjk" and recall.name_key("삼성전자")[0] == "cjk"
    for value in ("5天", "667", "x", "", None, "a b c d e f g h i"):           # numbers, one letter, more than 8 words
        assert recall.name_key(value) is None


def test_chinese_names_match_as_substrings_and_latin_names_as_whole_words():
    idx = index(("星河动力", []), ("Relay SDK", ["Nova Relay SDK"]), ("SDK", []), ("relay", []), ("蓝鲸科技", ["蓝鲸"]))
    spans = recall.question_name_spans(idx, "星河 动力和蓝鲸科技都用 Nova Relay SDK 吗？relaysdk 不算")
    got = [ts for _, _, ts, _ in spans]
    assert ["星河动力"] in got                        # spaces inside a Chinese name are ignored
    assert got.count(["蓝鲸科技"]) == 1                # the alias 蓝鲸 lies inside the longer match
    assert ["Relay SDK"] in got                       # found through its longest alias, Nova Relay SDK
    assert ["SDK"] not in got and ["relay"] not in got                 # inside the longer name; relaysdk is one word
    for i, (s, e, _, _) in enumerate(spans):
        assert all(e <= s2 or e2 <= s for s2, e2, _, _ in spans[i + 1:])   # never overlapping
    assert [e - s for s, e, _, _ in spans] == sorted((e - s for s, e, _, _ in spans), reverse=True)   # longest first


def test_punctuation_ends_a_latin_name_and_does_not_join_words():
    idx = index(("flomo", []), ("notion", []), ("Relay SDK", []), ("gpt-4o-transcribe", []))
    for q, want in (("Tell me about flomo.", ["flomo"]), ("Does flomo's export work?", ["flomo"]),
                    ("Compare flomo/notion sync", ["flomo", "notion"]), ("What is Relay SDK's latency?", ["Relay SDK"]),
                    ("Which model, gpt-4o-transcribe or another?", ["gpt-4o-transcribe"])):
        assert sorted(titles(recall.question_name_spans(idx, q))) == sorted(want), q
    assert titles(recall.question_name_spans(idx, "Relay 和 SDK 是两回事")) == []     # Chinese between the words: no name


def test_latin_letters_at_the_end_of_a_chinese_name_must_not_continue_in_the_question():
    idx = index(("AI助手", []), ("助手", []))
    assert titles(recall.question_name_spans(idx, "OpenAI助手怎么用")) == ["助手"]      # not "AI助手" inside "OpenAI助手"
    assert titles(recall.question_name_spans(idx, "用 AI 助手写周报")) == ["AI助手"]
    assert titles(recall.question_name_spans(idx, "AI助手")) == ["AI助手"]


def test_short_one_word_names_must_be_written_as_in_the_graph():
    idx = index(("IT", []), ("AS", []), ("FDE", []))
    assert titles(recall.question_name_spans(idx, "reset it as soon as possible")) == []
    assert sorted(titles(recall.question_name_spans(idx, "IT 部门和 FDE 团队"))) == ["FDE", "IT"]


def test_japanese_and_korean_names_are_found():
    idx = index(("ソニー", []), ("삼성전자", []))
    assert sorted(titles(recall.question_name_spans(idx, "ソニーと삼성전자の比較"))) == ["ソニー", "삼성전자"]


def test_one_name_carried_by_many_entities_stands_for_a_few_with_the_one_so_called_first():
    many = [(f"A{i}", ["蓝鲸科技"], 100 - i) for i in range(8)]
    idx = index(*many, ("蓝鲸科技", [], 1), ("星河动力", []), ("协作平台", []))
    terms = recall.lexical_terms("蓝鲸科技和星河动力的协作平台有什么区别", idx)
    assert terms[0] == "蓝鲸科技"                                       # the entity so called, before the alias holders
    assert sum(1 for t in terms if t.startswith("A")) == recall.NAME_TITLES_PER_MATCH - 1   # then the best connected
    assert "星河动力" in terms and "协作平台" in terms


def test_identifiers_come_before_names_and_two_character_names_last():
    generic = [(w, []) for w in ("血压", "心率", "血糖", "体重", "睡眠", "饮食", "运动", "数据")]
    idx = index(*generic, ("低密度脂蛋白胆固醇", []))
    q = "血压心率血糖体重睡眠饮食运动数据里，低密度脂蛋白胆固醇 LDL-C 和 HbA1c 怎么变了"
    terms = recall.lexical_terms(q, idx)
    assert terms[:2] == ["LDL-C", "HbA1c"]                             # never crowded out by names
    assert terms[2] == "低密度脂蛋白胆固醇"                              # longer names before two-character ones
    assert len(terms) == recall.LEXICAL_MAX_TOKENS


def test_terms_drop_identifiers_lying_inside_longer_names():
    idx = index(("Relay SDK Live Transcription", []), ("Live Transcription API", []), ("Nova", []), ("tidepad", []))
    q = "Which transcription model does the Nova Relay SDK live transcription method use, and how fast is the Live Transcription API? tidepad"
    terms = recall.lexical_terms(q, idx)
    for inside in ("Relay", "SDK", "Live", "API"):
        assert inside not in terms                  # every occurrence lies inside a longer matched name
    assert terms[:3] == ["Which", "Nova", "Transcription"]   # identifiers outside every name, "Which transcription model"
    assert terms[3:5] == ["Relay SDK Live Transcription", "Live Transcription API"]
    assert terms[-1] == "tidepad"                   # a single-word name that is no identifier comes last
    assert recall.lexical_terms(q) == recall.lexical_tokens(q) == recall.lexical_terms(q, index())
    assert recall.lexical_terms("这是一个没有名字的问题") == []


def test_an_identifier_is_looked_up_as_the_graph_spells_it():
    idx = index(("Flomo", []), ("TidePad", []))
    assert recall.lexical_terms("FLOMO 的导出格式有哪些", idx) == ["Flomo"]
    assert recall.lexical_terms("Tidepad 和 FLOMO", idx) == ["TidePad", "Flomo"]


def test_terms_stop_at_the_limit():
    names = [(f"名字{c}{c}", []) for c in "甲乙丙丁戊己庚辛壬癸"]
    q = "".join(n for n, _ in names) + "？"
    assert len(recall.lexical_terms(q, index(*names))) == recall.LEXICAL_MAX_TOKENS


def test_finding_names_in_a_long_question_does_not_scan_every_name():
    idx = index(*[(f"实体名{i}号", []) for i in range(20000)], ("星河动力", []))
    q = "请比较" + "星河动力的情况，" * 120
    t = time.perf_counter()
    spans = recall.question_name_spans(idx, q)
    assert time.perf_counter() - t < 2.0 and "星河动力" in titles(spans)


# ── the name index cache ──

def _settle(collection, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with recall._NAME_LOCK:
            if collection not in recall._NAME_BUILDING:
                return
        time.sleep(0.01)


def test_name_index_is_built_once_per_version_and_never_blocks_a_deadline_query():
    calls = []

    def entities():
        calls.append(1)
        return [("星河动力", ["星河"])]

    assert recall.name_index("graph_kb_entity__v1", entities, wait=False) is None     # built in the background
    _settle("graph_kb_entity__v1")
    got = recall.name_index("graph_kb_entity__v1", entities, wait=False)
    assert set(got["cjk"]) == {"星河动力", "星河"} and len(calls) == 1
    assert recall.name_index("graph_kb_entity__v1", entities) is got and len(calls) == 1
    assert recall.name_index("graph_kb_entity__v2", entities) is not got and len(calls) == 2   # a new version: built anew


def test_concurrent_callers_share_one_build():
    gate, calls = threading.Event(), []

    def slow():
        calls.append(1)
        gate.wait(5)
        return [("星河动力", [])]

    results = []
    threads = [threading.Thread(target=lambda: results.append(recall.name_index("graph_kb_entity__v1", slow))) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.1)
    gate.set()
    for t in threads:
        t.join(5)
    assert len(calls) == 1 and len(results) == 4 and all(r is results[0] and r for r in results)


def test_a_failed_build_is_retried_only_after_a_pause():
    calls = []

    def broken():
        calls.append(1)
        raise RuntimeError("store unreachable")

    assert recall.name_index("graph_kb_entity__v9", broken, wait=False) is None
    _settle("graph_kb_entity__v9")
    assert recall.name_index("graph_kb_entity__v9", broken, wait=False) is None and len(calls) == 1
    assert recall.name_index("graph_kb_entity__v9", broken) is None and len(calls) == 1   # waiting does not retry either
    recall._NAME_FAILED["graph_kb_entity__v9"] -= recall.NAME_RETRY_AFTER          # the pause is over
    assert recall.name_index("graph_kb_entity__v9", broken, wait=False) is None
    _settle("graph_kb_entity__v9")
    assert len(calls) == 2


def test_a_thread_that_cannot_start_counts_as_a_failed_build():
    with mock.patch.object(recall.threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
        assert recall.name_index("graph_kb_entity__v3", lambda: [("星河动力", [])], wait=False) is None
    assert "graph_kb_entity__v3" not in recall._NAME_BUILDING and "graph_kb_entity__v3" in recall._NAME_FAILED


def test_the_least_recently_used_version_is_dropped_and_old_indexes_are_refreshed():
    build = lambda: [("星河动力", [])]
    for i in range(recall.NAME_INDEX_KEEP):
        recall.name_index(f"graph_kb_entity__v{i}", build)
    recall.name_index("graph_kb_entity__v0", build)                    # used again: now the most recent
    recall.name_index("graph_kb_entity__vnew", build)
    assert "graph_kb_entity__v0" in recall._NAME_INDEXES and "graph_kb_entity__v1" not in recall._NAME_INDEXES
    built_at, old = recall._NAME_INDEXES["graph_kb_entity__v0"]
    recall._NAME_INDEXES["graph_kb_entity__v0"] = (built_at - recall.NAME_INDEX_TTL, old)
    assert recall.name_index("graph_kb_entity__v0", lambda: [("蓝鲸科技", [])], wait=False) is old   # served while refreshed
    _settle("graph_kb_entity__v0")
    assert set(recall._NAME_INDEXES["graph_kb_entity__v0"][1]["cjk"]) == {"蓝鲸科技"}


def test_a_build_running_while_the_cache_is_cleared_is_not_kept():
    gate = threading.Event()

    def slow():
        gate.wait(5)
        return [("星河动力", [])]

    recall.name_index("graph_kb_entity__v1", slow, wait=False)
    recall.clear_name_indexes()
    gate.set()
    _settle("graph_kb_entity__v1")
    assert "graph_kb_entity__v1" not in recall._NAME_INDEXES


def test_entity_names_are_scrolled_page_by_page_without_boilerplate_seeds():
    pages = {None: ([NS(payload={"title": "A1", "aliases": ["a-one"], "degree": 3})], "next"), "next": ([NS(payload={"title": "B2"})], None)}
    seen = []

    class Q:
        def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
            seen.append((offset, sorted(c.key for c in scroll_filter.must_not), with_payload))
            return pages[offset]

    assert list(recall.scroll_entity_names(Q(), "graph_kb_entity__v1")) == [("A1", ["a-one"], 3), ("B2", None, None)]
    assert seen[0] == (None, ["boilerplate", "reference"], ["title", "aliases", "degree"]) and seen[1][0] == "next"


# ── seeds taken and scored by relevance ──

# entities, relations and facts of one synthetic graph: (id, payload, similarity to the question [1, 0])
ENTITIES = [("e1", {"gr_id": "e1", "title": "工具"}, 0.31), ("e2", {"gr_id": "e2", "title": "工具"}, 0.52),
            ("e3", {"gr_id": "e3", "title": "工具"}, 0.44), ("e4", {"gr_id": "e4", "title": "星河动力", "aliases": ["星河"]}, 0.78),
            ("e5", {"gr_id": "e5", "title": "工具", "boilerplate": True}, 0.99)]
RELATIONS = [("r1", {"gr_id": "r1", "source": "星河动力", "target": "协作平台", "type": "has_part"}, 0.71),
             ("r2", {"gr_id": "r2", "source": "星河动力", "target": "办公室", "type": "located_in"}, 0.22),
             ("r3", {"gr_id": "r3", "source": "工具", "target": "表格", "type": "related_to"}, 0.18),
             ("r4", {"gr_id": "r4", "source": "星河动力", "target": "旧址", "type": "located_in", "doc_status": "archived"}, 0.95)]
SPECS = [("s1", {"gr_id": "s1", "subject": "星河动力", "property": "成立时间", "value": "2019"}, 0.35),
         ("s2", {"gr_id": "s2", "subject": "星河动力", "property": "协作平台", "value": "星桥"}, 0.83),
         ("s3", {"gr_id": "s3", "subject": "表格", "symbol": "工具", "property": "列数", "value": "5"}, 0.12),
         ("s4", {"gr_id": "s4", "subject": "星河动力", "property": "旧名", "value": "河动", "doc_status": "archived"}, 0.97),
         ("s9", {"gr_id": "s9", "subject": "其他", "property": "无关", "value": "1", "dense": True}, 0.6)]
DATA = {"ent": ENTITIES, "rel": RELATIONS, "spec": SPECS}


def _cond(payload, cond):
    from qdrant_client.http import models as qm

    if isinstance(cond, qm.Filter):
        return _matches(payload, cond, dense_only=False)
    if isinstance(cond, qm.IsEmptyCondition):
        return payload.get(cond.is_empty.key) in (None, [], "")
    if isinstance(cond, qm.IsNullCondition):
        return payload.get(cond.is_null.key) is None
    value = payload.get(cond.key)
    values = value if isinstance(value, list) else [value]
    if isinstance(cond.match, qm.MatchAny):
        return any(v in cond.match.any for v in values if v is not None)
    if isinstance(cond.match, qm.MatchValue):
        return any(v == cond.match.value for v in values)
    raise NotImplementedError(repr(cond))


def _matches(payload, flt, dense_only=True):
    """A filter the way Qdrant reads it (must, should, must_not); an unfiltered dense query sees the facts marked dense."""
    if dense_only and (flt is None or not flt.should) and not payload.get("dense"):
        return False
    if flt is None:
        return True
    if flt.must and not all(_cond(payload, c) for c in flt.must):
        return False
    if flt.should and not any(_cond(payload, c) for c in flt.should):
        return False
    if flt.must_not and any(_cond(payload, c) for c in flt.must_not):
        return False
    return True


class FakeQ:
    """Qdrant stand-in: a filtered vector query ranks the matching points by their fixed similarity."""

    def __init__(self):
        self.used = []

    def query_points(self, collection_name, query, limit, with_payload, query_filter=None, using=None, **kw):
        self.used.append(("query", collection_name, tuple(sorted(c.key for c in (query_filter.should or []))) if query_filter else (), query_filter))
        rows = sorted((r for r in DATA[collection_name] if _matches(r[1], query_filter)), key=lambda r: -r[2])[:limit]
        return NS(points=[NS(id=i, score=s, payload=dict(p)) for i, p, s in rows])

    def scroll(self, collection_name, scroll_filter, limit, with_payload, with_vectors, **kw):
        self.used.append(("scroll", collection_name))
        rows = [r for r in DATA[collection_name] if _matches(r[1], scroll_filter, dense_only=False)][:limit]
        return [NS(id=i, payload=dict(p)) for i, p, _ in rows], None


def _unit(s):
    return [s, math.sqrt(max(0.0, 1 - s * s))]          # cosine with [1, 0] is s


class FakeVectors:
    """Light vectors stand-in with the same rows, under the collection names a reader of kb_x / v1 asks for."""

    TABLES = {graph_collection_name("kb_x", kind, "v1"): key for kind, key in (("entity", "ent"), ("relation", "rel"), ("spec", "spec"))}

    def __init__(self):
        self.reads = []

    def names(self):
        return set(self.TABLES)

    def rows(self, name):
        self.reads.append(("rows", name))
        return [{"id": i, "payload": p} for i, p, _ in DATA[self.TABLES[name]]]

    def lookup(self, name, ids):
        self.reads.append(("lookup", name))
        spec = self.TABLES[name] == "spec"
        return {i: (p, {"text": _unit(s), "property": _unit(0.0), "value": _unit(0.0)} if spec else _unit(s))
                for i, p, s in DATA[self.TABLES[name]] if i in set(ids)}

    def search_among(self, name, vector, limit, ids, *, using=None):
        """What Lance's exact search among ids gives: the most similar first, cosine in _score."""
        self.reads.append(("search_among", name, len(ids), limit, using))
        wanted = set(ids)
        rows = sorted(((s, i, p) for i, p, s in DATA[self.TABLES[name]] if i in wanted), key=lambda r: -r[0])[:limit]
        return [{**p, "_point_id": i, "_score": recall._cosine(vector, _unit(s))} for s, i, p in rows]


def light_reader():
    return LightReader(store=NS(graph=NS(vectors=FakeVectors())), source=NS(collection="kb_x"), version="v1", con=None)


def test_name_matches_are_taken_and_scored_by_relevance():
    ents, rels = recall.lexical_seeds(FakeQ(), "ent", "rel", "q", per_token=2, scope=SCOPE, vector=[1.0, 0.0], terms=["工具", "星河动力"])
    bonus = recall.LEXICAL_MATCH_BONUS
    # three entities called 工具 (a fourth is boilerplate): the two most relevant, at their own similarity plus the bonus
    assert {e["gr_id"]: round(e["_score"], 3) for e in ents} == {"e2": round(0.52 + bonus, 3), "e3": round(0.44 + bonus, 3), "e4": round(0.78 + bonus, 3)}
    assert {r["gr_id"]: round(r["_score"], 3) for r in rels} == {"r1": round(0.71 + bonus, 3), "r2": round(0.22 + bonus, 3),
                                                              "r3": round(0.18 + bonus, 3), "r4": 1.0}
    _, current = recall.lexical_seeds(FakeQ(), "ent", "rel", "q", per_token=2, scope=CURRENT, vector=[1.0, 0.0], terms=["星河动力"])
    assert "r4" not in {r["gr_id"] for r in current}                    # the current-scope filter still applies


def test_without_a_vector_the_lexical_route_keeps_stored_order_and_fixed_scores():
    q = FakeQ()
    ents, rels = recall.lexical_seeds(q, "ent", "rel", "q", per_token=2, scope=SCOPE, terms=["工具"])
    assert [(e["gr_id"], e["_score"]) for e in ents] == [("e1", 0.85), ("e2", 0.85)]
    assert [(r["gr_id"], r["_score"]) for r in rels] == [("r3", recall.LEXICAL_SEED_SCORE["relation"])]
    assert all(u[0] == "scroll" for u in q.used)


def test_facts_of_a_named_subject_come_by_relevance_with_a_vector_only():
    q = FakeQ()
    seeds = recall.spec_seeds(q, "spec", [1.0, 0.0], "星河动力的协作平台叫什么", scope=CURRENT, terms=["星河动力"])
    by = {s["gr_id"]: s for s in seeds}
    assert by["s2"]["_via"] == "lexical" and by["s1"]["_via"] == "lexical"          # the subject's own facts
    assert "s4" not in by                                                           # archived source: out of the current scope
    assert round(by["s2"]["_score"], 3) == round(0.83 + recall.LEXICAL_MATCH_BONUS + 0.05, 3)   # + the subject-hit bonus
    assert seeds[0]["gr_id"] == "s2" and not by["s2"].get("_exact")
    assert ("query", "spec", ("subject",)) in [u[:3] for u in q.used] and ("query", "spec", ("property", "symbol")) in [u[:3] for u in q.used]
    subject_filter = next(u[3] for u in q.used if u[:3] == ("query", "spec", ("subject",)))
    assert subject_filter.must == recall.relation_filter(CURRENT).must
    q2 = FakeQ()
    old = recall.spec_seeds(q2, "spec", None, "星河动力的协作平台叫什么", scope=SCOPE, terms=["工具"])
    assert [s["gr_id"] for s in old] == ["s3"] and old[0]["_score"] == pytest.approx(0.85 + 0.05)   # symbol / property only, fixed + hit
    assert not any(u[0] == "query" for u in q2.used)


def test_a_dense_hit_found_again_through_its_subject_does_not_stack():
    seeds = recall.spec_seeds(FakeQ(), "spec", [1.0, 0.0], "其他的无关", scope=SCOPE, terms=["其他"])
    s9 = next(s for s in seeds if s["gr_id"] == "s9")
    assert s9["_via"] == "vector" and s9["_score"] == pytest.approx(0.6 + 0.05 + 0.05)   # named vectors' +0.05, subject hit +0.05


def test_an_exact_symbol_hit_still_reaches_chunk_evidence():
    seeds = recall.spec_seeds(FakeQ(), "spec", [1.0, 0.0], "表格的工具", scope=SCOPE, terms=["工具"])
    s3 = next(s for s in seeds if s["gr_id"] == "s3")
    assert s3["_exact"] and s3["_score"] < recall.SPEC_EVIDENCE_MIN_SCORE
    assert s3["_exact_score"] == pytest.approx(recall.LEXICAL_SEED_SCORE["title"])   # the fixed rule: no identifier hit
    assert "s3" in {s["gr_id"] for s in recall.spec_evidence_seeds(seeds)}
    assert recall.spec_evidence_seeds([{"gr_id": "w", "_score": 0.5}]) == []          # a weak dense hit still does not


@pytest.mark.parametrize("scope", [SCOPE, CURRENT])
def test_light_reader_matches_the_standard_route(scope):
    reader = light_reader()
    idx = reader.name_index()
    assert idx["cjk"]["星河"] == {"星河动力": 0} and reader.name_index() is idx            # cached per version
    terms = recall.lexical_terms("星河的协作平台和工具", idx)
    assert terms[:2] == ["星河动力", "工具"]
    std = recall.lexical_seeds(FakeQ(), "ent", "rel", "q", per_token=recall.LEXICAL_PER_TOKEN, scope=scope, vector=[1.0, 0.0], terms=terms)
    lite = reader.lexical_seeds("q", scope, [1.0, 0.0], terms=terms)
    for a, b in zip(std, lite):
        assert {x["gr_id"]: round(x["_score"], 6) for x in a} == {x["gr_id"]: round(x["_score"], 6) for x in b}
    by_subject = reader.lexical_facts({"星河动力"}, 4, scope, vector=[1.0, 0.0], fields=("subject",))
    assert [r["gr_id"] for r in by_subject][:2] == (["s4", "s2"] if scope is SCOPE else ["s2", "s1"])
    assert [r["gr_id"] for r in reader.lexical_facts({"工具"}, 4, scope)] == ["s3"]           # no vector: stored order
    old_e, old_r = reader.lexical_seeds("q", scope, None, terms=["工具"])
    assert [(e["gr_id"], e["_score"]) for e in old_e] == [("e1", 0.85), ("e2", 0.85), ("e3", 0.85)]
    assert [(r["gr_id"], r["_score"]) for r in old_r] == [("r3", recall.LEXICAL_SEED_SCORE["relation"])]


def test_light_reads_each_table_once_per_query():
    reader = light_reader()
    terms = ["星河动力", "工具", "协作平台", "办公室"]
    reader.lexical_seeds("q", SCOPE, [1.0, 0.0], terms=terms)
    for t in terms:
        reader.lexical_facts({t}, 20, SCOPE, vector=[1.0, 0.0])
        reader.lexical_facts({t}, 20, SCOPE, vector=[1.0, 0.0], fields=("subject",))
    reads = reader.store.graph.vectors.reads
    rows = [r for r in reads if r[0] == "rows"]
    assert len(rows) == len(set(rows)) == 3                              # entity, relation and spec payloads, once each
    assert not [r for r in reads if r[0] == "lookup"]                    # no vectors read into Python
    searches = [r for r in reads if r[0] == "search_among"]
    assert searches and all(limit <= 20 for *_, limit, _ in searches)    # Lance ranks among the term's rows


# ── the whole recall under the service's deadline ──

def test_the_name_index_is_built_outside_the_request_deadline():
    import test_search as helpers

    concrete = "graph_001_entity__v1"

    class SlowNames(helpers._GraphQdrant):
        def __init__(self):
            super().__init__()
            self.name_scrolls = []

        def scroll(self, collection_name, scroll_filter, limit, with_payload, with_vectors, offset=None, **kw):
            if collection_name == concrete:
                self.name_scrolls.append(kw.get("timeout"))
                time.sleep(0.25)
                n = int(offset or 0)
                return [NS(id=f"x{n}", payload={"title": "浓度" if n == 0 else f"名字{n}号", "aliases": []})], (str(n + 1) if n < 3 else None)
            return super().scroll(collection_name, scroll_filter, limit, with_payload, with_vectors, **kw)

    class Session(helpers._GraphSession):
        def run(self, cypher, **kw):
            if "k.active_graph_version AS gv" in str(getattr(cypher, "text", cypher)):
                rows = [{"gv": "v1"}]
                return NS(data=lambda: rows, single=lambda: rows[0])
            return super().run(cypher, **kw)

    class Driver(helpers._GraphDriver):
        def session(self):
            return Session(self.log)

    raw = SlowNames()

    def query():
        q = recall._DeadlineClient(raw, time.monotonic() + 0.5)          # what StandardStorage.with_deadline hands over
        with mock.patch.dict(recall._version_stats, {}, clear=True):
            return helpers.GraphRecallTests()._query(q=q, driver=Driver(), include_chunks=False, timeout=5)

    first = query()
    assert first["seeds"]["terms"] == []                                # not built yet: identifiers only (none here)
    _settle(concrete)
    assert concrete in recall._NAME_INDEXES and len(raw.name_scrolls) == 4   # all four pages, past the 0.5 s budget
    assert all(t is None for t in raw.name_scrolls)                     # read with the plain client, no deadline
    assert query()["seeds"]["terms"] == ["浓度"]                         # the next question finds the graph's name


# ── Codex review of 2026-11-29: spellings, edges of Chinese names, the time scope, chunk evidence, Light in Lance ──

def test_names_folding_to_one_key_are_told_apart_by_how_the_question_writes_them():
    idx = index(("RESET", []), ("RESET#", []))
    assert recall.lexical_terms("RESET 的电平", idx) == ["RESET"]          # two signals, not one
    assert recall.lexical_terms("RESET# 的电平", idx) == ["RESET#"]
    assert recall.lexical_terms("reset 的电平", idx) == ["RESET"]          # case still folds
    assert titles(recall.question_name_spans(index(("Reset Signal", ["RESET#"]), ("RESET", [])), "RESET# 拉低时")) == ["Reset Signal"]
    for q, want in (("RESET#/PWDN# 的电平", ["RESET#"]), ("RESET#-pin 的作用", ["RESET#"]), ("RESET/PWDN 的电平", ["RESET"]),
                    ("拉低 RESET# 之后", ["RESET#"]), ("RESET#的电平", ["RESET#"])):
        assert titles(recall.question_name_spans(idx, q)) == want, q    # only the # written right at the name counts
    assert titles(recall.question_name_spans(index(("RESET#", []), ("#RESET", [])), "RESET 的电平")) == []


# (graph names, question, titles found): the identity marks, the joiners and decoration of question_name_spans
MARKED_NAMES = [
    # identity marks at a name's ends are the question's there, both ways (Codex review of the second version)
    (["RESET#"], "RESET 的电平", []), (["RESET"], "RESET# 的电平", []), (["RESET"], "RESET+ 的电平", []),
    (["USB_D+", "USB_D-"], "USB_D+ 的信号", ["USB_D+"]), (["USB_D+", "USB_D-"], "USB_D 的信号", []),
    ([".NET / C#"], "论文中 .NET / C 指的是什么？", []), ([".NET / C#"], "论文中 .NET / C# 指的是什么？", [".NET / C#"]),
    ([".NET / C#"], "NET / C# 是什么", [".NET / C#"]),                   # the leading dot is decoration
    (["--max-tokens"], "max-tokens 参数", []), (["--max-tokens"], "--max-tokens 参数", ["--max-tokens"]),
    (["--method"], "which method works", []), (["--input", "Input"], "How large is the input context window", ["Input"]),
    (["Apple TV"], "Apple TV+ 订阅", []), (["José", "José#"], "José# 的值", ["José#"]), (["José", "José#"], "José 的值", ["José"]),
    # a + or : the question writes between two names separates them; so do the dashes of prose
    (["flomo", "Notion"], "flomo+Notion 怎么联动", ["Notion", "flomo"]), (["Agents SDK", "MCP"], "Agents SDK+MCP", ["Agents SDK", "MCP"]),
    (["飞书", "Notion"], "飞书+Notion 怎么联动", ["Notion", "飞书"]), (["模块X"], "模块X+模块Y", ["模块X"]),
    (["MCP服务器"], "MCP服务器#2 的配置", ["MCP服务器"]),                    # a # before a digit numbers, it names nothing
    (["RESET", "RESET#", "PWDN", "PWDN#"], "RESET#+PWDN# 同时拉低", ["PWDN#", "RESET#"]),
    (["DeepSeek-R1"], "deepseek-r1:14b 的显存", ["DeepSeek-R1"]), (["flomo"], "Step 1：flomo导出", ["flomo"]),
    (["flomo"], "flomo——一个笔记工具", ["flomo"]), (["星河动力"], "星河动力——一家公司", ["星河动力"]),
    # between two words: the question's # or + must be the name's, its dash rules out a +, writing neither fits either
    (["VDD+5V", "VDD-5V"], "VDD 5V 的电压", ["VDD+5V", "VDD-5V"]), (["VDD+5V", "VDD-5V"], "VDD_5V", ["VDD+5V", "VDD-5V"]),
    (["VDD+5V", "VDD-5V"], "VDD−5V 的电压", ["VDD-5V"]), (["VDD+5V"], "VDD 5V 的电压", ["VDD+5V"]), (["VDD+5V"], "VDD-5V 的电压", []),
    (["Invoice #4471"], "Invoice 4471 的金额", []), (["Invoice 4471"], "Invoice #4471 的金额", []),   # a # is its word's
    (["C# programming"], "C programming 入门", []), (["C++ Primer"], "C Primer 这本书", []), (["C++ Primer"], "C++ Primer 这本书", ["C++ Primer"]),
    (["VCC+", "VCC-"], "VCC− 的电压", ["VCC-"]), (["VDD+5V", "VDD−5V"], "VDD-5V 的电压", ["VDD−5V"]),   # one hyphen, one minus
    (["IN+", "IN-"], "IN+ 的阻抗", ["IN+"]), (["VIN", "VIN+", "VIN-"], "VIN+ 的电压", ["VIN+"]),
    (["Google"], "Google+ 为何关闭", []), (["Disney+"], "Disney 的股价", []),
    # word joiners, Unicode dashes and quotes included
    (["Kullback–Leibler divergence", "divergence"], "Kullback-Leibler divergence 是什么", ["Kullback–Leibler divergence"]),
    (["Kullback–Leibler divergence"], "Kullback Leibler divergence", ["Kullback–Leibler divergence"]),
    (["gpt‑4o‑transcribe"], "gpt-4o-transcribe 的延迟", ["gpt‑4o‑transcribe"]), (["O‘Brien"], "Ask O'Brien.", ["O‘Brien"]),
    (["System One", "system_one"], "Jev（System One）的目标", ["System One", "system_one"]),
    (["MCP 服务器", "MCP服务器"], "Block 有多少个内部 MCP 服务器", ["MCP 服务器", "MCP服务器"]),
    # decoration need not be written; titles written with the question's decoration come first
    (["build_index()"], "build_index 做了什么", ["build_index()"]), (["assets/"], "assets 目录", ["assets/"]),
    ([".envrc"], "envrc 文件", [".envrc"]), (["Contoso Inc."], "Contoso Inc 的地址", ["Contoso Inc."]),
    (["What Is a Good Plan?"], "What Is a Good Plan", ["What Is a Good Plan?"]), (["Plan: Review"], "Plan Review", ["Plan: Review"]),
    (["Star Wars Episode IV"], "Star Wars: Episode IV", ["Star Wars Episode IV"]),
    (["《Attention Is All You Need》"], "Attention Is All You Need 这篇", ["《Attention Is All You Need》"]),
    (["main()", "main"], "main 做了什么", ["main"]), (["main()", "main"], "main() 做了什么", ["main", "main()"]),
    (["--data", "data"], "data 参数", ["data"]), (["--data", "data"], "--data 参数", ["--data"]), ([".NET", "NET"], "NET 框架", ["NET"]),
    # a name does not end inside a word bound by _ or by a dot between digits
    (["RESET"], "RESET_N 的电平", []), (["VDD"], "VDD_IO 的电压", []), (["GPT-4"], "GPT-4.1 的上下文", []),
    (["Python 3"], "Python 3.12 的特性", []), (["模块X"], "模块X_v2 的接口", []), (["模块X"], "模块X# 的接口", []),
    (["DeepSeek-R1"], "deepseek-r1-14b 的显存", ["DeepSeek-R1"]), (["VDD+5V", "VDD"], "VDD-5V 的电压", ["VDD"]),   # a hyphen does not bind
    (["Disney+"], "Disney+的订阅", ["Disney+"]), (["Invoice #4471"], "Invoice#4471 的金额", ["Invoice #4471"]),
    (["Notepad+"], "Notepad++ 的插件", []), (["C++ Primer"], "C++Primer", ["C++ Primer"]),
]


@pytest.mark.parametrize("names,question,want", MARKED_NAMES)
def test_a_name_is_found_where_the_question_writes_it_so(names, question, want):
    assert sorted(titles(recall.question_name_spans(index(*[(n, []) for n in names]), question))) == sorted(want)


def test_frames_record_identity_marks_and_decoration():
    assert recall._name_frame("RESET#") == ("", "", (), "#", "#")
    assert recall._name_frame("VDD+5V") == ("", "", (("", "+", ""),), "", "") and recall._name_frame("VDD−5V") == ("", "", (("", "", ""),), "", "")
    assert recall._name_frame("--input") == ("--", "--", (), "", "") and recall._name_frame("main()") == ("", "", (), "()", "")
    assert recall._name_frame(".NET / C#") == (".", "", (("", "", ""),), "#", "#")
    assert recall._name_frame("C# programming") == ("", "", (("#", "", ""),), "", "")
    assert recall._name_frame("Invoice #4471") == ("", "", (("", "", "#"),), "", "")
    plain = index(("System One", []), ("system_one", []), ("Kullback–Leibler divergence", []), ("O‘Brien", []))
    assert not plain["frames"]                                          # joiners only: nothing to check
    marked = index(("RESET#", []), ("RESET", []), ("main()", []))
    assert set(marked["frames"]) == {"reset", "main"} and marked["frames"]["reset"] == {("", "", (), "#", "#"): {"RESET#"},
                                                                                       ("", "", (), "", ""): {"RESET"}}
    assert not index(("Agents-SDK", []), ("VDD-5V", []), ("Agents SDK", []), ("gpt-4o-transcribe", []))["frames"]   # hyphens decide nothing
    assert titles(recall.question_name_spans(index(("Agents SDK", [], 2), ("Agents-SDK", [], 40)), "Agents SDK"))[0] == "Agents-SDK"
    assert recall.lexical_terms("论文中 .NET / C 指的是什么？", index((".NET / C#", []))) == ["NET"]   # the identifier, as before


@pytest.mark.parametrize("names,question,want", [
    (["RESET", "RESET#"], "RESET 的电平", ["RESET"]), (["RESET", "RESET#"], "RESET# 的电平", ["RESET#"]),
    (["RESET#"], "RESET 的电平", []), (["RESET#"], "RESET# 的电平", ["RESET#"]),
    (["RESET"], "RESET# 的电平", []), (["RESET"], "RESET 的电平", ["RESET"]),
    (["VDD+5V", "VDD-5V"], "VDD+5V 的电压", ["VDD+5V"]), (["VDD+5V", "VDD-5V"], "VDD-5V 的电压", ["VDD-5V"]),
    (["USB_D+", "USB_D-"], "USB_D+ 的信号", ["USB_D+"]), (["USB_D+", "USB_D-"], "USB_D- 的信号", ["USB_D-"]),
    (["System One", "system_one", "MCP服务器"], "System One", ["System One", "system_one"]),
    (["System One", "system_one", "MCP服务器"], "MCP 服务器", ["MCP服务器"]),
    # Codex review of the third version: the identifier read without the question's + or dash
    (["VIN", "VIN+", "VIN-"], "VIN+ 的电平", ["VIN+"]), (["VIN", "VIN+", "VIN-"], "VIN- 的电平", ["VIN-"]),
    (["VIN", "VIN+", "VIN-"], "比较 VIN 和 VIN+ 的电平", ["VIN", "VIN+"]),
    (["VIN", "VIN+", "VIN-"], "比较 MCU、ADC、DAC、GPIO、UART、SPI、I2C 和 VIN+ 的接口", ["VIN+"]),
    (["USB_D", "USB_D+", "USB_D-"], "USB_D+ 的信号", ["USB_D+"]), (["USB_D", "USB_D+", "USB_D-"], "USB_D- 的信号", ["USB_D-"]),
    (["--config_file", "config_file"], "--config_file 参数", ["--config_file"]),
    (["--config_file", "config_file"], "config_file 参数", ["config_file"]),
])
def test_identifiers_with_marks_end_to_end(names, question, want):
    """Codex's replays (evidence/codex-v2/replay_identifier_names.py, evidence/codex-v3/replay_signed_identifiers.py):
    each name an entity and the source of an edge in a local Qdrant, looked up through lexical_terms and lexical_seeds."""
    import uuid

    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm

    q = QdrantClient(":memory:")
    try:
        for coll in ("entity", "relation"):
            q.create_collection(coll, vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
            q.upsert(coll, [qm.PointStruct(id=str(uuid.UUID(int=k)), vector=[1.0, 0.0],
                                           payload={"gr_id": str(k), **({"title": n, "aliases": []} if coll == "entity" else
                                                                        {"source": n, "target": "Receiver", "type": "feeds"})})
                            for k, n in enumerate(names, start=1)])
        terms = recall.lexical_terms(question, index(*[(n, []) for n in names]))
        ents, rels = recall.lexical_seeds(q, "entity", "relation", question, scope=CURRENT, vector=[1.0, 0.0], terms=terms)
    finally:
        q.close()
    assert sorted(e["title"] for e in ents) == sorted(want) and sorted(r["source"] for r in rels) == sorted(want)


def test_an_identifier_written_with_a_mark_it_leaves_off_gives_its_place_to_the_name_so_written():
    """question_identifiers reads VIN in VIN+ (USB_D in USB_D-, config_file in --config_file): where the graph has the
    name the question writes there, that name is looked up in the identifier's place, and the bare one is not."""
    vin = index(("VIN", []), ("VIN+", []), ("VIN-", []))
    assert recall.lexical_terms("VIN+ 的电平", vin) == ["VIN+"]
    assert recall.lexical_terms("VIN− 的电平", vin) == ["VIN-"]                    # a minus sign marks as a hyphen does
    assert recall.lexical_terms("拉低 VIN+", vin) == ["VIN+"]                      # at the end of the question too
    assert recall.lexical_terms("比较 VIN 和 VIN+ 的电平", vin) == ["VIN", "VIN+"]   # written bare as well: both, in order
    eight = "比较 MCU、ADC、DAC、GPIO、UART、SPI、I2C 和 VIN+ 的接口"
    assert recall.lexical_terms(eight, vin) == ["MCU", "ADC", "DAC", "GPIO", "UART", "SPI", "I2C", "VIN+"]   # in the limit
    assert recall.lexical_terms("--config_file 参数", index(("--config_file", []), ("config_file", []))) == ["--config_file"]
    assert recall.lexical_terms("VIN+ 的电平", index(("正输入端", ["VIN+"]), ("VIN", []))) == ["正输入端"]   # by its alias
    # unchanged: no name so written (the identifier as before); a + right before a Chinese character, a letter or a
    # digit reads as joining two words there, so either name fits
    assert recall.lexical_terms("VIN+ 的电平", index(("VIN", []))) == ["VIN"]
    assert recall.lexical_terms("VIN+的电平", vin) == ["VIN", "VIN+"]
    assert recall.lexical_terms("VIN+ADC 的接法", index(("VIN", []), ("VIN+", []), ("ADC", []))) == ["VIN+ADC", "VIN", "VIN+", "ADC"]
    assert recall.lexical_terms("USB_D 的信号", index(("USB_D", []), ("USB_D+", []))) == ["USB_D"]


def test_a_name_takes_one_identifier_place_and_prose_is_no_other_occurrence():
    """Independent review of the fourth version: a name several entities carry puts only the entity so called first in
    the identifier's place, the others come with the names; a short identifier written otherwise elsewhere in the
    question is prose ("in" is not IN), a longer one counts in any case (as the name index matches them)."""
    others = [(w, []) for w in ("MCU", "ADC", "DAC", "GPIO", "UART", "SPI", "I2C")]
    shared = index(*[(f"U{i} 同相输入端", ["VIN+"]) for i in (1, 2, 3)], *others)
    assert recall.lexical_terms("VIN+ 接 MCU、ADC、DAC、GPIO、UART 还是 SPI？", shared) == \
        ["U1 同相输入端", "MCU", "ADC", "DAC", "GPIO", "UART", "SPI", "U2 同相输入端"]    # SPI is kept
    pins = index(("IN", []), ("IN+", []), ("IN-", []), *others)
    assert recall.lexical_terms("What does IN+ do in this circuit?", pins) == ["What", "IN+"]
    assert recall.lexical_terms("Is IN+ wired to MCU, ADC, DAC, GPIO, UART, SPI or I2C in this board?", pins) == \
        ["Is", "IN+", "MCU", "ADC", "DAC", "GPIO", "UART", "SPI"]
    assert recall.lexical_terms("比较 IN 和 IN+", pins) == ["IN", "IN+"]                  # written as the identifier
    assert recall.lexical_terms("VOUT+ 和 vout 的区别", index(("VOUT", []), ("VOUT+", []))) == ["VOUT+", "VOUT"]
    # the other side, kept as Codex's review asks: a bare name the marked one belongs to is not looked up either
    assert recall.lexical_terms("HER2+ 乳腺癌的靶向药", index(("HER2", []), ("HER2+", []))) == ["HER2+"]


def test_a_space_at_the_edge_of_a_chinese_name_ends_the_latin_word_there():
    idx = index(("AI助手", []), ("模块X", []))
    assert titles(recall.question_name_spans(idx, "比较 SDK AI助手")) == ["AI助手"]
    assert titles(recall.question_name_spans(idx, "模块X v2 的接口")) == ["模块X"]
    assert titles(recall.question_name_spans(idx, "OpenAI助手怎么用")) == []
    assert titles(recall.question_name_spans(idx, "模块Xv2 的接口")) == []
    assert titles(recall.question_name_spans(idx, "AI 助手和模块 X")) == ["AI助手", "模块X"]     # spaces inside a name: still one name


def _vec4(s, k=1):
    v = [0.0] * 4
    v[0], v[k] = s, math.sqrt(max(0.0, 1 - s * s))
    return v


Q4 = _vec4(1.0)
AS_OF = {"mode": "as_of", "day": "2022-12-31", "as_of": True}
NAMES = {kind: graph_collection_name("kb_x", kind, "v1") for kind in ("entity", "relation", "spec")}


def _dated_graph():
    """For each lexical lookup (relation end, symbol, property, subject) one row of 2021, the least similar, and 21 of
    2026, all more similar; a reset pair of entities; ids as (point id, payload, vector)."""
    ent = [("e-hub", {"gr_id": "hub", "title": "HUB01"}, _vec4(0.5)), ("e-xh", {"gr_id": "xh", "title": "星河动力"}, _vec4(0.4)),
           ("e-r", {"gr_id": "reset", "title": "RESET"}, _vec4(0.3)), ("e-rb", {"gr_id": "reset-b", "title": "RESET#"}, _vec4(0.35))]
    rel = [("r-old", {"gr_id": "rel-old", "source": "HUB01", "target": "OLD", "type": "related_to", "observed_first": "2021-02-01"}, _vec4(0.1))]
    rel += [(f"r-{i}", {"gr_id": f"rel-new{i}", "source": "HUB01", "target": f"N{i}", "type": "related_to", "observed_first": "2026-05-01"},
             _vec4(0.9 - i * 0.01)) for i in range(21)]
    low = {"text": _vec4(0.1), "property": _vec4(0.1, 2), "value": _vec4(0.1, 3)}
    olds = [("s-p", {"gr_id": "f-old-rpm", "subject": "Fan", "property": "RPM", "value": "900"}),
            ("s-s", {"gr_id": "f-old-tas", "subject": "Board", "symbol": "tAS", "property": "建立时间", "value": "2"}),
            ("s-j", {"gr_id": "f-old-staff", "subject": "星河动力", "property": "员工数", "value": "30"})]
    spec = [(pid, {**p, "observed_at": "2021-03-01"}, low) for pid, p in olds]
    for i in range(21):
        high = {"text": _vec4(0.9 - i * 0.01), "property": _vec4(0.9, 2), "value": _vec4(0.9, 3)}
        spec += [(f"s-p{i}", {"gr_id": f"f-new-rpm{i}", "subject": "Fan", "property": "RPM", "value": str(1000 + i), "observed_at": "2026-05-01"}, high),
                 (f"s-s{i}", {"gr_id": f"f-new-tas{i}", "subject": "Board", "symbol": "tAS", "property": "建立时间", "value": str(i), "observed_at": "2026-05-01"}, high),
                 (f"s-j{i}", {"gr_id": f"f-new-staff{i}", "subject": "星河动力", "property": f"指标{i}", "value": str(i), "observed_at": "2026-05-01"}, high)]
    return {"entity": ent, "relation": rel, "spec": spec}


class CountingQ:
    def __init__(self, q):
        self.q, self.queries = q, []

    def query_points(self, collection_name, query_filter=None, limit=10, **kw):
        keys = tuple(sorted(c.key for c in (query_filter.should or []))) if query_filter is not None and query_filter.should else ()
        self.queries.append((collection_name, keys, limit))
        return self.q.query_points(collection_name=collection_name, query_filter=query_filter, limit=limit, **kw)

    def __getattr__(self, name):
        return getattr(self.q, name)


@pytest.fixture
def stores(tmp_path):
    """The same synthetic graph in a local Qdrant (Standard) and a real Lance store (Light)."""
    import uuid

    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm

    graph = _dated_graph()
    q = QdrantClient(":memory:")
    cos = qm.Distance.COSINE
    for kind, rows in graph.items():
        cfg = {n: qm.VectorParams(size=4, distance=cos) for n in ("text", "property", "value")} if kind == "spec" else qm.VectorParams(size=4, distance=cos)
        q.create_collection(NAMES[kind], vectors_config=cfg)
        q.upsert(NAMES[kind], [qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, pid)), vector=vec, payload=p) for pid, p, vec in rows])
    reader = None
    if __import__("importlib").util.find_spec("lancedb") is not None:
        from kb_pipeline.storage.light_data import LightChunks
        from kb_pipeline.storage.light_vectors import LightVectors

        vectors = LightVectors(LightChunks(tmp_path / "storage"))
        for kind, rows in graph.items():
            vectors.ensure(NAMES[kind], 4, ["text", "property", "value"] if kind == "spec" else None)
            vectors.write(NAMES[kind], [pid for pid, _, _ in rows], [vec for _, _, vec in rows], [p for _, p, _ in rows])
        reader = LightReader(store=NS(graph=NS(vectors=vectors)), source=NS(collection="kb_x"), version="v1", con=None)
    try:
        yield CountingQ(q), reader
    finally:
        q.close()


LOOKUPS = (("RPM 是多少", "RPM", ("symbol", "property"), "f-old-rpm"), ("tAS 的值", "tAS", ("symbol", "property"), "f-old-tas"),
           ("星河动力的员工数", "星河动力", ("subject",), "f-old-staff"))


@pytest.mark.parametrize("question,term,fields,old", LOOKUPS)
def test_a_dated_fact_is_kept_when_more_similar_newer_ones_are_out_of_the_scope(stores, question, term, fields, old):
    q, reader = stores
    for vector in (Q4, None):
        if vector is None and fields == ("subject",):
            continue                                            # no subject lookup without a vector
        got = recall.spec_seeds(q, NAMES["spec"], vector, question, scope=AS_OF, terms=[term])
        assert [s["gr_id"] for s in got] == [old], vector    # the 2021 fact; none of the 2026 ones
    if reader is not None:
        lite = reader.lexical_facts(set(recall.identifier_variants(term)), 20, AS_OF, vector=Q4, fields=fields)
        assert [r["gr_id"] for r in lite] == [old]


def test_a_dated_relation_is_kept_and_the_current_scope_still_takes_one_query(stores):
    q, reader = stores
    _, rels = recall.lexical_seeds(q, NAMES["entity"], NAMES["relation"], "HUB01 连到哪里", scope=AS_OF, vector=Q4, terms=["HUB01"])
    assert [r["gr_id"] for r in rels] == ["rel-old"]
    _, rels = recall.lexical_seeds(q, NAMES["entity"], NAMES["relation"], "HUB01 连到哪里", scope=AS_OF, terms=["HUB01"])
    assert [r["gr_id"] for r in rels] == ["rel-old"]                   # without a vector: scrolled until found
    if reader is not None:
        assert [r["gr_id"] for r in reader.lexical_seeds("q", AS_OF, Q4, terms=["HUB01"])[1]] == ["rel-old"]
    q.queries.clear()
    recall.spec_seeds(q, NAMES["spec"], Q4, "RPM 是多少", scope=CURRENT, terms=["RPM"])
    recall.lexical_seeds(q, NAMES["entity"], NAMES["relation"], "HUB01 连到哪里", scope=CURRENT, vector=Q4, terms=["HUB01"])
    lexical = [x for x in q.queries if x[1]]
    assert sorted(x[1] for x in lexical) == [("aliases", "external_ids", "title"), ("property", "symbol"), ("source", "target"), ("subject",)]
    assert {x[2] for x in lexical if x[1] != ("aliases", "external_ids", "title")} <= {recall.LEXICAL_PER_TOKEN * 2, recall.LEXICAL_PER_TOKEN * 4}


def test_reset_and_reset_hash_are_looked_up_apart_end_to_end(stores):
    q, _ = stores
    idx = index(("RESET", []), ("RESET#", []), ("HUB01", []))
    for question, want in (("RESET 的电平", {"reset"}), ("RESET# 的电平", {"reset-b"})):
        ents, _ = recall.lexical_seeds(q, NAMES["entity"], NAMES["relation"], question, scope=CURRENT, vector=Q4,
                                       terms=recall.lexical_terms(question, idx))
        assert {e["gr_id"] for e in ents} == want, question


def _gate_q(dense_decoys):
    """One RPM fact of 2021; with dense_decoys, 12 more similar facts of other properties take every dense place."""
    import uuid

    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm

    q = QdrantClient(":memory:")
    q.create_collection("spec", vectors_config={n: qm.VectorParams(size=4, distance=qm.Distance.COSINE) for n in ("text", "property", "value")})
    rows = [("f", {"gr_id": "f", "subject": "Fan", "property": "RPM", "value": "900", "observed_at": "2021-03-01", "point_ids": ["c1"]},
             {n: _vec4(0.4) for n in ("text", "property", "value")})]
    if dense_decoys:
        rows += [(f"d{i}", {"gr_id": f"d{i}", "subject": "Pump", "property": f"压力{i}", "value": "x", "observed_at": "2021-03-01"},
                  {n: _vec4(0.9) for n in ("text", "property", "value")}) for i in range(12)]
    q.upsert("spec", [qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, pid)), vector=v, payload=p) for pid, p, v in rows])
    return q


class FlakyQ(CountingQ):
    """Fails the query numbered `fail_at` (1-based), as the discovery deadline does once the budget is spent."""

    def __init__(self, q, fail_at):
        super().__init__(q)
        self.fail_at, self.rows = fail_at, 0

    def query_points(self, collection_name, query_filter=None, limit=10, **kw):
        if len(self.queries) + 1 == self.fail_at:
            self.queries.append((collection_name, "failed", limit))
            raise TimeoutError("graph discovery budget exhausted")
        got = super().query_points(collection_name, query_filter=query_filter, limit=limit, **kw)
        self.rows += len(got.points)
        return got


def test_a_dated_lookup_reads_each_row_once_and_keeps_what_it_found_when_a_page_fails(stores):
    q, _ = stores
    inner = q.q
    look = lambda client: recall.lexical_seeds(client, NAMES["entity"], NAMES["relation"], "HUB01 连到哪里", scope=AS_OF,
                                               vector=Q4, terms=["HUB01"])[1]
    counted = FlakyQ(inner, fail_at=0)
    rels = look(counted)
    assert [r["gr_id"] for r in rels] == ["rel-old"] and rels[0]["target"] == "OLD"     # whole, though found on a later page
    rel_pages = [x for x in counted.queries if x[0] == NAMES["relation"]]
    assert counted.rows <= 4 + 22 and len(rel_pages) == 2                 # pages of 10 and 40: 22 relations, each once
    assert look(FlakyQ(inner, fail_at=3)) == []                            # entity query, first relation page, then the deadline
    got = recall.spec_seeds(FlakyQ(inner, fail_at=5), NAMES["spec"], Q4, "RPM 是多少", scope=AS_OF, terms=["RPM"])
    assert got == []                                                       # three dense queries, a first page, then the deadline

    # 6,000 newer rows more similar than the one of 2021: no cap on the rows read, each read once, dates only after the
    # first page, the chosen row read whole at the end
    rows = [{"_point_id": f"n{i}", "gr_id": f"n{i}", "observed_at": "2026-01-01", "text": "new"} for i in range(6000)]
    rows.append({"_point_id": "old", "gr_id": "old", "observed_at": "2021-01-01", "text": "old"})
    reads, fetched = [], []

    def fetch(n, offset, with_payload):
        reads.append((n, offset, with_payload is True))
        page = rows[offset:offset + n]
        return [dict(r) if with_payload is True else {k: r[k] for k in r if k == "_point_id" or k in with_payload} for r in page]

    def retrieve(ids):
        fetched.append(list(ids))
        return {r["_point_id"]: {k: v for k, v in r.items() if k != "_point_id"} for r in rows if r["_point_id"] in ids}

    got = recall._first_in_scope(recall._ranked_pages(fetch, 10), 10, AS_OF, retrieve)
    assert [(r["gr_id"], r["text"]) for r in got] == [("old", "old")] and fetched == [["old"]]
    assert all(b[1] == a[1] + a[0] for a, b in zip(reads, reads[1:])) and sum(n for n, _, _ in reads) >= len(rows)
    assert reads[0][2] and not any(whole for *_, whole in reads[1:])       # whole payloads on the first page only
    assert max(n for n, _, _ in reads) == recall.LEXICAL_SCOPE_PAGE
    assert recall._first_in_scope(recall._ranked_pages(fetch, 10), 10, AS_OF, lambda ids: 1 / 0) == []   # not returned half-read

    def failing(n, offset, with_payload):
        if offset:
            raise TimeoutError("graph discovery budget exhausted")
        return [{"_point_id": "old", "observed_at": "2021-01-01"}] + [{"_point_id": f"n{i}", "observed_at": "2026-01-01"} for i in range(n - 1)]

    assert [r["_point_id"] for r in recall._first_in_scope(recall._ranked_pages(failing, 10), 10, AS_OF, retrieve)] == ["old"]
    with pytest.raises(TimeoutError):                                      # a first page that fails raises, as one query did
        recall._first_in_scope(recall._ranked_pages(lambda n, o, w: failing(n, 1, w), 10), 10, AS_OF, retrieve)


def test_the_scope_is_judged_by_the_fields_a_later_page_reads():
    from kb_pipeline.graph import currency

    class Tracking(dict):
        def __init__(self, *a):
            super().__init__(*a)
            self.read = set()

        def get(self, key, default=None):
            self.read.add(key)
            return super().get(key, default)

        def __getitem__(self, key):
            self.read.add(key)
            return super().__getitem__(key)

    row = {"time_basis": "observed", "valid_from": "", "observed_at": "2021-01-01", "observed_first": "2020", "observed": "x",
           "lapses": True, "valid_until": "2021-06-30", "doc_status": "archived", "subject": "s", "text": "t"}
    for scope in (AS_OF, CURRENT, SCOPE):
        tracked = Tracking(row)
        currency.in_scope(tracked, scope)
        assert tracked.read <= set(currency.SCOPE_FIELDS), scope


@pytest.mark.parametrize("vector,decoys,question,admitted", [
    (None, False, "2021 年 RPM 的值？", True), (None, False, "2025 年 RPM 的值？", False),          # no vector: as before
    (Q4, True, "2021 年 RPM 的值？", True), (Q4, True, "2025 年 RPM 的值？", False),               # found by name only
    (Q4, False, "2021 年 RPM 的值？", False), (Q4, False, "2025 年 RPM 的值？", False),            # dense hit, stacked
])
def test_chunk_evidence_of_a_named_fact_follows_the_fixed_rule(vector, decoys, question, admitted):
    from kb_pipeline.graph.temporal import question_time_window

    q = _gate_q(decoys)
    try:
        specs = recall.spec_seeds(q, "spec", vector, question, scope=CURRENT, window=question_time_window(question), terms=["RPM"])
    finally:
        q.close()
    fact = next(s for s in specs if s["gr_id"] == "f")                  # the fact itself is returned in every case
    assert bool(fact.get("_exact")) == (vector is not None and decoys)
    assert ("f" in {s["gr_id"] for s in recall.spec_evidence_seeds(specs)}) == admitted


def test_a_merged_duplicate_keeps_the_chunk_evidence_of_its_copy_found_by_name():
    import uuid

    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qm

    q = QdrantClient(":memory:")
    q.create_collection("spec", vectors_config={n: qm.VectorParams(size=4, distance=qm.Distance.COSINE) for n in ("text", "property", "value")})
    fact = {"subject": "Fan", "property": "RPM", "value": "900", "observed_at": "2021-03-01"}
    rows = [("fa", {**fact, "gr_id": "fa", "rel_path": "a.pdf", "point_ids": ["c-fa"]}, {n: _vec4(0.6) for n in ("text", "property", "value")}),
            ("fb", {**fact, "gr_id": "fb", "rel_path": "b.pdf", "point_ids": ["c-fb"]}, {n: _vec4(0.3) for n in ("text", "property", "value")})]
    rows += [(f"d{i}", {"gr_id": f"d{i}", "subject": "Pump", "property": f"压力{i}", "value": "x"}, {n: _vec4(0.55) for n in ("text", "property", "value")})
             for i in range(11)]
    q.upsert("spec", [qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, pid)), vector=v, payload=p) for pid, p, v in rows])
    try:
        specs = recall.spec_seeds(q, "spec", Q4, "RPM 的值？", scope=CURRENT, terms=["RPM"])
    finally:
        q.close()
    kept = next(s for s in specs if s["gr_id"] in ("fa", "fb"))
    assert kept["gr_id"] == "fa" and kept["_via"] == "vector+lexical" and set(kept["point_ids"]) == {"c-fa", "c-fb"}
    assert kept["_exact_score"] == pytest.approx(recall.LEXICAL_SEED_SCORE["title"] + 0.05)        # from the copy fb
    assert kept in recall.spec_evidence_seeds(specs)                                             # as the fixed rule admitted it


def test_the_fixed_rule_counts_hits_over_the_identifiers_as_it_did():
    from kb_pipeline.graph.temporal import question_time_window

    q = _gate_q(True)
    question = "2025 年 Relay SDK 的 RPM？"
    terms = recall.lexical_terms(question, index(("Relay SDK", [])))
    assert terms == ["RPM", "Relay SDK"]                                  # Relay and SDK lie inside the name
    try:
        from qdrant_client.http import models as qm
        q.set_payload("spec", {"subject": "Relay SDK"}, points=qm.Filter(must=[qm.FieldCondition(key="gr_id", match=qm.MatchValue(value="f"))]))
        specs = recall.spec_seeds(q, "spec", Q4, question, scope=CURRENT, window=question_time_window(question), terms=terms)
    finally:
        q.close()
    fact = next(s for s in specs if s["gr_id"] == "f")
    assert fact["_exact_score"] == pytest.approx((recall.LEXICAL_SEED_SCORE["title"] + 0.05 * 3) * recall.WINDOW_OUT_PENALTY)
    assert fact in recall.spec_evidence_seeds(specs)                      # 0.80: admitted, as the fixed rule admitted it


def test_light_ranks_in_lance_as_standard_does_and_reads_no_vectors(stores):
    pytest.importorskip("lancedb")
    q, reader = stores
    from kb_pipeline.storage.light_vectors import LightVectors

    with mock.patch.object(LightVectors, "lookup", side_effect=AssertionError("vectors read into Python")):
        for scope in (SCOPE, CURRENT):
            std = recall.lexical_seeds(q, NAMES["entity"], NAMES["relation"], "q", scope=scope, vector=Q4, terms=["HUB01", "星河动力"])
            lite = reader.lexical_seeds("q", scope, Q4, terms=["HUB01", "星河动力"])
            for a, b in zip(std, lite):
                assert [x["gr_id"] for x in a] == [x["gr_id"] for x in b]
                assert [x["_score"] for x in a] == pytest.approx([x["_score"] for x in b], abs=1e-5)
