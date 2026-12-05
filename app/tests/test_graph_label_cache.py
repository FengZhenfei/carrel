"""Label extraction replies are owned by their schema version and survive graph build cleanup."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from kb_pipeline import db, discovery
from kb_pipeline.graph import llm as llm_mod, schema_flow
from kb_pipeline.graph.label_cache import LabelCache, label_cache_path, remove_label_cache
from kb_pipeline.graph.llm import LLMCache, LLMSpec

SPEC = LLMSpec(name="m", base_url="http://x/v1", api_key="", model_id="m", max_input_tokens=200_000)
ANSWERS = ["Job market reports", "Chinese", "You are an expert.",
           '{"entity_types": ["role", "skill"]}',
           '{"parent_types": {"role": "entity", "skill": "property"}}',
           '{"predicates": [{"name": "requires_skill", "description": "a role needs a skill", "source_parents": ["entity"], "target_parents": ["property"]}]}',
           '{"definitions": {"role": "a job role", "skill": "an ability"}}',
           '{"axis": "none"}']


def state(tmp: str):
    path = Path(tmp) / "s.db"
    db.init_db(path)
    config = {"graph_enabled": True}
    with db.connect(path) as con:
        con.execute("INSERT INTO kb_sources(kb_id, collection, source_root, status, first_seen_at, last_seen_at, config_json) "
                    "VALUES ('kb_x', 'kb_x', '库', 'active', 1, 1, ?)", (json.dumps(config),))
        con.commit()
    settings = SimpleNamespace(state_db=path, mirror_root=Path(tmp), graph_work_dir=Path(tmp) / "graph",
                               graph_llm_timeout_seconds=60)
    return settings, discovery.build_source(Path(tmp), "库", config, kb_id="kb_x", collection="kb_x")


def extract(settings, source, replies, *, docs=("sample",)):
    """One real extraction (schema_flow builds its own client and cache); only the transport is scripted."""
    queue = list(replies)

    def transport(spec, messages, **_kw):
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    class Client(llm_mod.ChatClient):
        def __init__(self, spec, **kw):
            kw.update(chat=transport, backoff_base=0.0, backoff_max=0.0)
            super().__init__(spec, **kw)

    with mock.patch.object(llm_mod, "ChatClient", Client):
        return schema_flow.suggest_schema_version(settings, source, origin=schema_flow.ORIGIN_MANUAL, adopt=False,
                                                  spec=SPEC, docs=list(docs))


def ring(settings):
    with db.connect(settings.state_db) as con:
        return [str(v["id"]) for v in discovery.get_config(con, "kb_x").get("graph_schema_versions") or []]


def test_a_version_owns_its_replies_and_the_build_clean_up_cannot_reach_them():
    with tempfile.TemporaryDirectory() as tmp:
        settings, source = state(tmp)
        out = extract(settings, source, ANSWERS)
        path = label_cache_path(settings, "kb_x")
        cache = LabelCache(path)
        owned = cache.owners()
        assert set(owned) == {out["version_id"]} and len(owned[out["version_id"]]) == cache.count() == len(ANSWERS)
        cache.close()
        # the build's clean-up works on the build cache, a different file: pruning it everything removes nothing here
        from kb_pipeline.graph.build import graph_paths

        build_cache = LLMCache(graph_paths(settings, source).cache_file)
        assert graph_paths(settings, source).cache_file != path
        build_cache.prune_unused("some-build")
        build_cache.close()
        assert llm_mod.cache_count(path) == len(ANSWERS)
        # a second click on the same sample is answered from the cache
        again = extract(settings, source, [])
        assert again["llm_stats"]["cache_hits"] == len(ANSWERS) and again["llm_stats"]["calls"] == 0


def test_a_failed_extraction_owns_nothing_and_its_replies_go_at_the_next_success():
    with tempfile.TemporaryDirectory() as tmp:
        settings, source = state(tmp)
        with pytest.raises(Exception):
            extract(settings, source, ANSWERS[:6] + ["not json"] * 6, docs=("first sample",))
        path = label_cache_path(settings, "kb_x")
        assert ring(settings) == [] and llm_mod.cache_count(path) == 6       # the six checked replies, owned by nobody
        out = extract(settings, source, ANSWERS, docs=("second sample",))
        cache = LabelCache(path)
        assert set(cache.owners()) == {out["version_id"]}
        assert cache.count() == len(ANSWERS)                                   # the failed attempt's replies are gone
        cache.close()


def test_a_reply_two_versions_share_stays_while_either_is_in_the_ring():
    with tempfile.TemporaryDirectory() as tmp:
        cache = LabelCache(Path(tmp) / "c.labels.sqlite")
        cache.put("shared", "m", "same answer")
        cache.put("only-a", "m", "a")
        cache.own("va")
        cache.touched = set()
        cache.get("shared")
        cache.put("only-b", "m", "b")
        cache.own("vb")
        assert cache.reclaim(["vb"]) == 1                    # va left the ring: only its own reply goes
        assert {k for v in cache.owners().values() for k in v} == {"shared", "only-b"}
        assert cache.get("shared") == "same answer"
        assert cache.reclaim([]) == 2 and cache.count() == 0
        cache.close()


def test_deleting_the_graph_deletes_the_label_replies():
    with tempfile.TemporaryDirectory() as tmp:
        settings = SimpleNamespace(graph_work_dir=Path(tmp))
        path = label_cache_path(settings, "kb_x")
        cache = LabelCache(path)
        cache.put("k", "m", "v")
        cache.close()
        assert remove_label_cache(settings, "kb_x") == [str(path)] and not path.exists()
    src = (Path(__file__).resolve().parents[1] / "kb_pipeline" / "maintenance.py").read_text(encoding="utf-8")
    assert "removed += remove_label_cache(settings, collection)" in src
