"""Candidate versions on a real Light store (governance foundation, item 7): through real parsing, build and the HTTP
search contracts, with only the model boundaries fixed. A candidate is staged, not published; search reads it by
version; publishing switches the published version; a publish whose switch fails leaves the live version and the
corrections file as they were."""
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch
import json

import pytest

pytest.importorskip("lancedb")
pytest.importorskip("duckdb")
from kb_pipeline import discovery
from kb_pipeline.graph import build
from kb_pipeline.graph.corrections import corrections_path, ensure_corrections_file
from kb_pipeline.graph.extract import ExtractionResult
from kb_pipeline.graph.llm import ChatClient, LLMSpec
from kb_pipeline.pipeline import parse_job, worker
from kb_pipeline.storage import get_storage
from kb_pipeline.storage.light import LightGraph
from test_scanner_worker import _parse_harness
from _support import _schema_entry


def test_a_candidate_on_light_is_read_by_version_and_published(tmp_path, monkeypatch):
    original_parse = parse_job._parse_blocks
    text = "# Synthetic products\n\nORION operates beside VEGA. Both products require an annual seal inspection."
    spec = LLMSpec(name="fixture", base_url="http://unused", api_key="", model_id="fixture", protocol="openai")

    class Extractor:
        fingerprint = "storage-contract-v1"
        max_tokens = 100

        def __init__(self, *args, **kwargs):
            pass

        def extract(self, unit):
            return ExtractionResult(unit_id=unit.unit_id, entities=[
                {"name": name, "type": "product", "types": {"product": 1}, "mentions": 1, "descriptions": [unit.text]}
                for name in ("ORION", "VEGA")], relations=[
                    {"source": "ORION", "target": "VEGA", "type": "related_to", "description": unit.text, "weight": 1}],
                calls=1, stats={"unit_kind": "body"})

    monkeypatch.setenv("KB_GRAPH_VIEWS_NO_NARRATE", "1")
    monkeypatch.setattr(build, "GraphExtractor", Extractor)
    monkeypatch.setattr(build, "resolve_llm_specs", lambda *a, **kw: {"extract": spec, "summarize": spec})
    monkeypatch.setattr(build, "graph_embedder", lambda *a, **kw: NS(embed=lambda texts: [[1., 0., 0., 0.] for _ in texts]))
    monkeypatch.setattr(build, "_phase_retry_config", lambda: {"retries": 1, "backoff": 0})
    monkeypatch.setattr(ChatClient, "chat", lambda *a, **kw: "1. no\n2. no\n3. no")
    with _parse_harness(str(tmp_path), text=text) as h, ExitStack() as stack:
        stack.enter_context(patch.object(parse_job, "_parse_blocks", original_parse))
        settings = h.settings
        settings.storage_backend, settings.storage_root = "light", tmp_path / "storage"
        settings.vlm_temperature, settings.vlm_top_p, settings.vlm_max_tokens, settings.vlm_structured_output = .1, .8, 64, True
        settings.runtime_dir, settings.graph_work_dir = tmp_path / "runtime", tmp_path / "graph"
        settings.corrections_dir = tmp_path / "corrections"
        settings.graph_neo4j_import_after_build, settings.graph_neo4j_import_batch_size = True, 32
        settings.graph_llm_timeout_seconds, settings.graph_llm_concurrency, settings.graph_circuit_fails = 2, 1, 0
        from kb_pipeline.ontology import entry_model, expand_model
        entry = _schema_entry("s1", ["product"])
        discovery.set_config(h.con, h.kb_id, {          # the effective fields as activating the version writes them
            "graph_enabled": True, "graph_schema_versions": [entry], "graph_schema_active": "s1",
            **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
        h.con.commit()
        assert worker.run_once(h.con, settings=settings).startswith("parse-done:")
        h.con.commit()
        source = discovery.enrolled_sources(settings.state_db, settings.mirror_root)[h.kb_id]
        settings.sources = {h.kb_id: source}
        ensure_corrections_file(settings, h.kb_id, folder="test", fresh=True)
        store = get_storage(settings)
        build.build_graph(settings, source_key=h.kb_id, source=source, graph_version="v1", run_gc=False)
        assert store.graph.stats(source.kb_id)[0] == "v1"

        # a candidate carrying one record of its own: ORION also goes by "Orion-7"
        from kb_server import governance
        from kb_pipeline.graph.candidates import publish_candidate, write_request
        state = governance.corrections(settings, h.kb_id)
        records = governance.candidate_records(settings, h.kb_id, [{
            "id": "a1", "action": "entity.aliases", "targets": [{"name": "ORION"}], "value": ["Orion-7"],
            "base_graph_version": "v1", "submitted_by": "reviewer", "evidence": ["document:synthetic"],
            "library_identity": state["identity"]}])
        write_request(settings, source, "c1", records)
        built = build.build_graph(settings, source_key=h.kb_id, source=source, graph_version="c1", candidate=True)
        assert built["intent"]["candidate"] and store.graph.stats(source.kb_id)[0] == "v1"     # staged, not published

        def aliases(**kw):
            found = store.graph.neighbors(source, entity="ORION", entity_id=None, **kw)
            return found["graph_version"], sorted(found["entity"].get("aliases") or [])

        assert built["correction_records"] == {"a1": "applied"}
        assert aliases() == ("v1", [])
        assert aliases(read_version="c1") == ("c1", ["Orion-7"])
        # the HTTP search contract reads the candidate by version and says which version it read
        from kb_search import service as search_service, channels
        from kb_search.config import load_search_settings
        from kb_search.main import create_app
        from fastapi.testclient import TestClient
        from kb_pipeline.config import load_settings
        from dataclasses import fields, replace
        import os
        with patch.dict(os.environ, {"KB_RUNTIME_DIR": str(settings.runtime_dir), "KB_STATE_DB": str(settings.state_db),
                                     "KB_MIRROR_ROOT": str(settings.mirror_root)}, clear=True):
            http_settings = load_settings(tmp_path / "empty.env")
        http_settings = replace(http_settings, **{f.name: getattr(settings, f.name) for f in fields(http_settings)
                                                  if hasattr(settings, f.name)})
        search_settings = load_search_settings({"KB_SEARCH_TOKEN": "synthetic", "KB_SEARCH_RERANK": "0",
                                                "KB_SEARCH_VISUAL": "0", "KB_SEARCH_TEXT_DISCOVERY": "true"})
        with patch.object(search_service, "runtime", return_value=(http_settings, search_settings, get_storage(http_settings))), \
             patch.object(channels, "embed_question", return_value=[1., 0., 0., 0.]):
            client = TestClient(create_app())
            headers = {"Authorization": "Bearer synthetic"}
            live = client.post("/search", json={"question": "ORION", "kbs": [h.kb_id]}, headers=headers).json()
            pinned = client.post("/search", json={"question": "ORION", "kbs": [h.kb_id], "graph_versions": {h.kb_id: "c1"}},
                                 headers=headers).json()
            assert live["retrieval_summary"]["graph"]["versions"] == {h.kb_id: "v1"}
            assert pinned["retrieval_summary"]["graph"]["versions"] == {h.kb_id: "c1"}
            wrong = client.post("/search", json={"question": "ORION", "kbs": [h.kb_id], "graph_versions": {h.kb_id: "nope"}},
                                headers=headers)
            assert wrong.status_code == 422 or wrong.status_code == 400, wrong.text
            near = client.post("/graph/neighbors", json={"kb_id": h.kb_id, "entity": "ORION", "read_version": "c1"},
                               headers=headers).json()
            assert near["graph_version"] == "c1"

        # a publish whose switch fails changes nothing; one that succeeds switches Light to the candidate
        path = corrections_path(settings, h.kb_id)
        before = path.read_bytes()
        with patch.object(LightGraph, "activate", side_effect=RuntimeError("activation interrupted")):
            with pytest.raises(RuntimeError, match="activation interrupted"):
                publish_candidate(settings, source_key=h.kb_id, source=source, graph_version="c1", storage=store)
        assert store.graph.stats(source.kb_id)[0] == "v1" and path.read_bytes() == before
        result = publish_candidate(settings, source_key=h.kb_id, source=source, graph_version="c1", storage=store)
        assert result["steps"][-1] == "record" and store.graph.stats(source.kb_id)[0] == "c1"
        assert aliases() == ("c1", ["Orion-7"])
        assert [r["id"] for r in governance.corrections(settings, h.kb_id)["records"]] == ["a1"]
