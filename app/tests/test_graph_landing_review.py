"""Counterexamples from Codex's landing review of the fix round (2026-11-26). Synthetic inputs, no external services.

A3: a fact reply cut off by the provider (finish_reason=length) is incomplete even when its JSON happens to be closed,
and a fact reply whose JSON is cut off is never cached, even when the provider called it finished. Both used to
publish or to be hit on every rerun."""
from __future__ import annotations

import json

from kb_pipeline.graph import facts as facts_mod
from kb_pipeline.graph.facts import FACTS_MAX_TOKENS, FactExtractor, facts_response_complete, facts_response_ok
from kb_pipeline.graph.llm import ChatClient, LLMCache

from test_graph_unit_failures import SPEC, build_env, counting, facts_json, facts_transport, live_version, unit

EMPTY = '{"facts": []}'


def test_fact_recovery_preserves_escaped_backslashes():
    for value in (r"A\To", r"A\\path", r'A\"part', r"A\_B", "a\nb", "trailing\\"):
        row = {"subject": value, "value": "10"}
        prefix = '{"facts": [' + json.dumps(row)
        cut = facts_mod.parse_facts_response(prefix + ', {"sub')
        assert cut == {"facts": [row], "malformed": 0, "truncated": True}
        # A separate invalid escape must not change the correctly escaped field.
        mixed = facts_mod.parse_facts_response(prefix + r', {"value": "a\|b"}]}')
        assert mixed["facts"] == [row, {"value": r"a\|b"}]


def test_unparseable_length_cut_uses_doubled_budget_without_format_retry(tmp_path):
    calls = []

    def chat(spec, messages, max_tokens=None, meta=None, **_):
        calls.append((max_tokens, len(messages)))
        cut = max_tokens == FACTS_MAX_TOKENS
        meta.update(truncated=cut, finish_reason="length" if cut else "stop")
        return '{"facts": [{"subject": "a\\u00' if cut else facts_json("Example")

    cache = LLMCache(tmp_path / "cache.sqlite")
    client = ChatClient(SPEC, chat=chat, cache=cache)
    result = FactExtractor(client).extract(unit())
    assert calls == [(FACTS_MAX_TOKENS, 1), (FACTS_MAX_TOKENS * 2, 1)]
    assert cache.count() == 1 and client.stats["malformed"] == 0
    assert len(result.facts) == 1 and result.stats["partial"] == 0


def test_unrecoverable_length_cuts_cannot_publish_empty_facts(tmp_path):
    def chat(spec, messages, meta=None, **_):
        meta.update(truncated=True, finish_reason="length")
        return '{"facts": [{"subject": "a\\u00'

    cache = LLMCache(tmp_path / "cache.sqlite")
    result = FactExtractor(ChatClient(SPEC, chat=chat, cache=cache)).extract(unit(text="short", tokens=2))
    assert result.stats["partial"] == 1 and cache.count() == 0


def test_a_closed_reply_the_provider_cut_off_is_not_a_unit_without_facts(tmp_path, monkeypatch):
    monkeypatch.setattr(facts_mod, "wants_facts", lambda u, kind=None: True)
    script: dict = {}
    chat, seen = counting(facts_transport(script), "F-CUT")
    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp sells 10 units. F-OK", 20)], chat)
    assert run("v1") is None and live_version(run) == ("v1", {"v1"})
    run.add_doc("cut", "Okay Corp revenue 10 M. F-CUT", 20)
    script["F-CUT"] = {"first": (EMPTY, True), "doubled": (EMPTY, True)}
    err = run("v2")                                                     # a full rebuild
    assert isinstance(err, RuntimeError) and "Structured facts are incomplete for 1 units" in str(err)
    assert record()[0] == "failed" and live_version(run) == ("v1", {"v1"})
    asked = seen["calls"]
    err = run("v3", incremental=True)                                   # an append
    assert isinstance(err, RuntimeError) and "Structured facts are incomplete" in str(err)
    assert live_version(run) == ("v1", {"v1"}) and seen["calls"] > asked   # asked again, nothing cached
    script["F-CUT"] = {"first": facts_json("Okay Corp")}                # the provider answers in full
    assert run("v4") is None
    assert record()[0] == "done" and live_version(run) == ("v4", {"v4"})


def test_a_cut_off_reply_the_provider_called_finished_is_asked_again_on_every_run(tmp_path, monkeypatch):
    monkeypatch.setattr(facts_mod, "wants_facts", lambda u, kind=None: True)
    cut = facts_json("Okay Corp", cut=True)                             # recoverable: one complete fact before the cut
    script = {"F-STOP": {"first": (cut, False), "doubled": (cut, False)}}
    chat, seen = counting(facts_transport(script), "F-STOP")
    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp sells 10 units. F-OK", 20),
                                                    ("stop", "Okay Corp revenue 10 M. F-STOP", 20)], chat)
    err = run("v1")
    assert isinstance(err, RuntimeError) and "Structured facts are incomplete for 1 units" in str(err)
    first = seen["calls"]
    err = run("v2")
    assert isinstance(err, RuntimeError) and "Structured facts are incomplete" in str(err)
    assert seen["calls"] - first >= first - 1                            # the same calls again: no cached cut-off reply
    script["F-STOP"] = {"first": facts_json("Okay Corp")}
    assert run("v3") is None and live_version(run) == ("v3", {"v3"})


def test_a_finished_empty_reply_is_a_unit_without_facts_and_is_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(facts_mod, "wants_facts", lambda u, kind=None: True)
    chat, seen = counting(facts_transport({"F-EMPTY": {"first": EMPTY}}), "F-EMPTY")
    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp sells 10 units. F-OK", 20),
                                                    ("empty", "Okay Corp has offices. F-EMPTY", 20)], chat)
    assert run("v1") is None and record()[0] == "done"
    asked = seen["calls"]
    assert run("v2") is None and seen["calls"] == asked                  # reused, not asked again


def test_the_client_returns_but_never_caches_an_incomplete_reply(tmp_path):
    cut = facts_json("Okay Corp", cut=True)
    assert facts_response_ok(cut) and not facts_response_complete(cut) and facts_response_complete(EMPTY)
    replies = [cut, cut, facts_json("Okay Corp")]

    def chat(spec, messages, meta=None, **_):
        meta is not None and meta.update(finish_reason="stop", truncated=False, cached=False)
        return replies.pop(0)

    cache = LLMCache(tmp_path / "cache.sqlite")
    client = ChatClient(SPEC, chat=chat, cache=cache, backoff_base=0.0, backoff_max=0.0)
    kw = dict(max_tokens=FACTS_MAX_TOKENS, validate=facts_response_ok, complete=facts_response_complete)
    assert client.chat("prompt", **kw) == cut and client.chat("prompt", **kw) == cut      # asked twice, not cached
    assert client.chat("prompt", **kw) == facts_json("Okay Corp")
    assert client.chat("prompt", **kw) == facts_json("Okay Corp") and client.stats["cache_hits"] == 1
    # an old cache entry holding a cut-off reply is dropped and asked again
    from kb_pipeline.graph.llm import as_messages, cache_key

    key = cache_key(SPEC, as_messages("other"), client._params(FACTS_MAX_TOKENS, client.temperature))
    cache.put(key, SPEC.model_id, cut)
    replies.append(EMPTY)
    assert client.chat("other", **kw) == EMPTY and client.stats["cache_evicted"] == 1


def test_the_extractor_counts_the_providers_cut_off_on_every_request():
    calls: list[int] = []

    def chat(spec, messages, max_tokens=None, meta=None, **_):
        calls.append(int(max_tokens or 0))
        meta is not None and meta.update(finish_reason="length", truncated=True, cached=False)
        return EMPTY

    client = ChatClient(SPEC, chat=chat, cache=LLMCache(None), backoff_base=0.0, backoff_max=0.0)
    res = FactExtractor(client).extract(unit(text="Okay Corp revenue 10 M.", tokens=20))
    assert calls[:2] == [FACTS_MAX_TOKENS, FACTS_MAX_TOKENS * 2]           # the doubled budget is tried as for a cut JSON
    assert res.stats.get("partial") == 1 or res.stats.get("truncated") == 1


# ── R1: a shared endpoint's score does not depend on seed order, and the type mark reaches search ──

def _graph_query_with_relation_seeds(seeds, neighbours=()):
    """The real graph_query over a fake Qdrant (relation seeds in the given order, no entity seeds) and a fake
    Neo4j session (the given neighbours of the seeds' ends)."""
    from types import SimpleNamespace
    from unittest import mock

    from kb_pipeline.graph import recall

    points = [SimpleNamespace(id=f"p-{s['gr_id']}", score=s.pop("_raw"), payload={**s, "graph_version": "v1"}) for s in seeds]

    class FakeQ:
        def query_points(self, collection_name, query, limit, with_payload, query_filter=None, **kw):
            return SimpleNamespace(points=points if collection_name == "graph_1_relation" else [])

        def scroll(self, **kw): return [], None
        def retrieve(self, **kw): return []

    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def run(self, query, **params):
            rows: list = []
            if "[r:RELATED_TO]" in query and neighbours:
                rows = [{"eid": eid, "neighbours": list(neighbours)} for eid in params.get("ids") or params.get("frontier") or ["e9"]][:1]
            elif "RETURN eid, e.title" in query:
                rows = [{"eid": eid, "title": eid.upper(), "type": "t"} for eid in params["ids"]]
            return SimpleNamespace(data=lambda: rows, single=lambda: {"m": 1.0, "n": 0})

    driver = SimpleNamespace(session=lambda: FakeSession(), close=lambda: None)
    settings = SimpleNamespace(qdrant_url="http://q", qdrant_api_key="")
    source = SimpleNamespace(kb_id="kb_1", collection="kb_1")
    with mock.patch.object(recall, "qdrant_client", return_value=FakeQ()), \
            mock.patch.object(recall, "neo4j_driver", return_value=driver), \
            mock.patch.object(recall, "active_neo4j_graph_version", return_value="v1"), \
            mock.patch.dict("os.environ", {"KB_GRAPH_VIOLATION_WEIGHT": "0.5"}):
        return recall.graph_query(settings, source, "question", vector=[0.1] * 4, hops=1)


def _rel_seed(rid, src, dst, raw, violation):
    return {"gr_id": rid, "_raw": raw, "source": src.upper(), "target": dst.upper(), "type": "supplies", "source_id": src,
            "target_id": dst, "type_violation": violation, "polarity": "affirmed", "target_polarity": "affirmed",
            "modality": "actual", "traversable": True}


def test_a_shared_endpoint_keeps_the_best_contribution_whatever_the_order():
    scores = []
    for order in ((True, False), (False, True)):
        seeds = [_rel_seed("r-bad", "e1", "e9", 0.98, True), _rel_seed("r-ok", "e2", "e9", 0.90, False)]
        seeds = seeds if order[0] else seeds[::-1]
        out = _graph_query_with_relation_seeds(seeds)
        scores.append(next(e["score"] for e in out["entities"] if e["id"] == "e9"))
    only_ok = _graph_query_with_relation_seeds([_rel_seed("r-ok", "e2", "e9", 0.90, False)])
    expected = next(e["score"] for e in only_ok["entities"] if e["id"] == "e9")
    assert scores[0] == scores[1] == expected                           # 0.45, not 0.245 when the unverified seed came first


def test_relation_seeds_and_expanded_relations_carry_the_type_mark():
    neighbour = {"rid": "r-far", "type": "supplies", "weight": 2.0, "description": "", "nid": "e5", "title": "E5", "ntype": "t",
                 "pagerank": 0.1, "degree": 1, "type_violation": True, "traversable": True}
    out = _graph_query_with_relation_seeds([_rel_seed("r-bad", "e1", "e9", 0.98, True), _rel_seed("r-ok", "e2", "e9", 0.90, False)],
                                           neighbours=[neighbour])
    marks = {r["id"]: r.get("type_violation") for r in out["relations"]}
    assert marks.get("r-bad") is True and marks.get("r-ok") is False
    assert marks.get("r-far") is True                                   # reached by expansion
    from kb_search.service import RELATION_FIELDS
    assert "type_violation" in RELATION_FIELDS


def test_the_skill_names_an_unverified_type_apart_from_a_relation_to_review():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "skills/carrel-search/scripts/carrel_search.py"
    spec = importlib.util.spec_from_file_location("carrel_search_skill", path)
    skill = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skill)
    assert skill.relation_notes({"type_violation": True}) == " [type_unverified]"
    assert skill.relation_notes({"quality_state": "needs_review"}) == " [needs_review]"
    assert skill.relation_notes({"type_violation": True, "quality_state": "needs_review"}) == " [type_unverified; needs_review]"
    assert skill.relation_notes({}) == ""


# ── B1: a refused rebuild leaves the operator's pause as it was ──

def _console_env(tmp_path, *, complete: bool):
    from types import SimpleNamespace

    from kb_pipeline import db as dbm, discovery
    from _support import _schema_entry

    state_db = tmp_path / "state.sqlite3"
    dbm.init_db(state_db)
    mirror = tmp_path / "mirror"
    (mirror / "docs").mkdir(parents=True)
    version = _schema_entry("s1", ["organization", "person"], definitions=None if complete else {"organization": "an org"})
    with dbm.connect(state_db) as con:
        source, _ = discovery.enroll(con, mirror, "docs")
        for name in ("m1", "m2", "m3"):
            dbm.upsert_llm(con, name=name, base_url="http://llm.invalid/v1", api_key="", model_id=name)
        discovery.set_config(con, source.kb_id, {"graph_enabled": True, "graph_paused": True,
                                                 "graph_llm": {"extract": "m1", "summarize": "m2", "tune": "m3"},
                                                 "graph_schema_versions": [version], "graph_schema_active": "s1"})
        con.execute("INSERT INTO graph_builds(graph_build_id, source_key, kb_id, source_collection, graph_version, status, "
                    "started_at, finished_at, build_kind) VALUES('g1',?,?,?,'v1','done',100,101,'full')",
                    (source.kb_id, source.kb_id, source.collection))
        con.commit()
    cfg = SimpleNamespace(state_db=state_db, mirror_root=mirror)
    return source, cfg


def _paused(cfg, kb_id):
    from kb_pipeline import db as dbm, discovery

    with dbm.connect(cfg.state_db) as con:
        return bool(discovery.get_config(con, kb_id).get("graph_paused"))


def test_a_rebuild_refused_for_incomplete_labels_keeps_the_pause_and_starts_nothing(tmp_path):
    import pytest
    from unittest import mock

    from kb_server import service

    source, cfg = _console_env(tmp_path, complete=False)
    with mock.patch.object(service, "settings", return_value=cfg), \
            mock.patch.object(service, "_spawn_graph_build", return_value={"started": True}) as spawn, \
            mock.patch.object(service, "trigger_graph_append", return_value={"append": True}) as append:
        for mode in ("rebuild", "build"):
            with pytest.raises(ValueError, match="extract the labels again"):
                service.trigger_graph_build(source.kb_id, mode=mode)
            assert _paused(cfg, source.kb_id) is True
        spawn.assert_not_called()
        append.assert_not_called()
        # an append keeps the live graph's labels: not refused, and the explicit run clears the pause as before
        with mock.patch.object(service, "_graph_run_decision", return_value={"kind": "append"}):
            assert service.trigger_graph_build(source.kb_id, mode="run") == {"append": True}
        append.assert_called_once_with(source.kb_id)
        assert _paused(cfg, source.kb_id) is False


def test_a_rebuild_with_complete_labels_resumes_as_before(tmp_path):
    from unittest import mock

    from kb_server import service

    source, cfg = _console_env(tmp_path, complete=True)
    with mock.patch.object(service, "settings", return_value=cfg), \
            mock.patch.object(service, "_spawn_graph_build", return_value={"started": True}) as spawn:
        assert service.trigger_graph_build(source.kb_id, mode="rebuild") == {"started": True}
    spawn.assert_called_once_with(cfg, source.kb_id, graph_version=None)
    assert _paused(cfg, source.kb_id) is False


# ── the eval tool reads what search reads: published chunks, on both backends ──

from test_publication_integrity import library  # noqa: E402,F401  (pytest fixture: a real parse on light and standard)


def test_the_eval_tool_takes_only_published_chunks_as_gold_and_as_samples(library):
    import uuid
    from types import SimpleNamespace
    from unittest import mock

    from kb_pipeline import db as dbm
    from kb_search import evalset

    h = library
    collection = h.source.collection
    published = dbm.active_chunk_refs(h.con, collection)[0]["point_id"]
    payload = h.store.chunks.payloads(collection, [published])[published]
    stray = str(uuid.uuid4())                                          # written to the store, never published
    h.store.chunks.raw.write(collection, [stray], [{"text": [0.0] * 4}], [{**payload, "chunk_uid": "unpublished"}], max_bytes=4096)
    settings = SimpleNamespace(sources={h.kb_id: SimpleNamespace(collection=collection)})
    with mock.patch("kb_search.service.runtime", return_value=(settings, None, h.store)):
        active = evalset._active_points([h.kb_id])
        assert active({"kbs": [h.kb_id]}, [published, stray]) == {published}
    picked = {pl["point_id"] for pl in evalset._sample_chunks(h.store, collection, 5, seed=1, min_chars=1)}
    assert published in picked and stray not in picked
