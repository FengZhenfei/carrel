"""Builds require complete label versions. Definition and profile generation retries use smaller samples."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from kb_pipeline import db, discovery
from kb_pipeline.graph import schema as graph_schema, schema_flow
from kb_pipeline.graph.llm import LLMMalformedResponse
from kb_pipeline.graph.sampling_budget import estimate_text
from kb_pipeline.graph.schema import LabelInductionIncomplete, focus_text, induce_definitions, induce_profile

from _support import _client, _schema_entry


class Fake:
    """Answers a scripted reply per call and records the prompts; a reply that fails the caller's check raises the
    format error the real client raises once its correction is used up."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts: list[str] = []

    def chat(self, prompt, max_tokens=None, validate=None, **_kw):
        self.prompts.append(prompt if isinstance(prompt, str) else str(prompt[-1]["content"]))
        reply = self.script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if validate is not None and not validate(reply):
            raise LLMMalformedResponse("not in the requested format")
        return reply


def docs(n: int, words: int = 10) -> list[str]:
    return [f"doc{i:03d} " + "word " * words for i in range(n)]


def defs(**named) -> str:
    return json.dumps({"types": {k: {"definition": v, "scope": "global"} for k, v in named.items()}})


# ── the two steps ──

def test_the_focused_part_is_bounded_and_spread_over_the_sample():
    sample = docs(200, 400)
    assert sum(estimate_text(d) for d in sample) > 60_000
    for budget in graph_schema.FOCUS_TOKEN_BUDGETS:
        text = focus_text(sample, budget)
        picked = [d for d in sample if d in text]
        assert sum(estimate_text(d) for d in picked) <= budget
        assert "doc000 " in text and "doc199 " in text            # the beginning and the end of the sample
    small = docs(3)
    assert focus_text(small, 8_000) == " ".join(small)            # a small sample goes in whole
    assert focus_text(docs(1, 20_000), 8_000) == docs(1, 20_000)[0]   # at least one text


def test_types_a_reply_leaves_out_are_asked_again_on_their_own():
    fake = Fake([defs(alpha="the first kind"), defs(beta="the second kind")])
    got, scopes = induce_definitions(fake, docs(3), persona="p", domain="d", entity_types=["alpha", "beta"],
                                     parent_types={"alpha": "agent"})
    assert got == {"alpha": "the first kind", "beta": "the second kind"}
    assert scopes == {"alpha": "global", "beta": "global"}
    assert "- beta (parent: entity)" in fake.prompts[1] and "alpha" not in fake.prompts[1].split("Sample text")[0]


def test_a_failed_definitions_call_is_repeated_on_a_smaller_part():
    fake = Fake([LLMMalformedResponse("cut off"), defs(alpha="a", beta="b")])
    got, _ = induce_definitions(fake, docs(200, 400), persona="p", domain="d", entity_types=["alpha", "beta"], parent_types={})
    assert got == {"alpha": "a", "beta": "b"}
    assert len(fake.prompts[1]) < len(fake.prompts[0]) / 1.5


def test_definitions_that_stay_incomplete_stop_the_extraction():
    # the reply never defines beta: asked again, then on a smaller part twice; then it stops, naming the step
    fake = Fake([defs(alpha="a"), defs(alpha="a"), defs(alpha="a"), defs(alpha="a")])
    with pytest.raises(LabelInductionIncomplete) as err:
        induce_definitions(fake, docs(3), persona="p", domain="d", entity_types=["alpha", "beta"], parent_types={})
    assert err.value.step == "definitions" and "1/2 entity types got no definition" in str(err.value)
    assert str(err.value).startswith("Label extraction stopped at the type definitions step")
    assert len(fake.prompts) == 4


def test_the_profile_needs_a_valid_axis():
    fake = Fake(['{"axis": "auto", "subject_types": ["alpha"]}', '{"axis": "date", "subject_types": ["alpha"]}'])
    profile = induce_profile(fake, docs(200, 400), persona="p", domain="d", typed="- alpha", predicates_text="- (none)",
                             entity_types=["alpha"], predicates=[])
    assert profile["axis"] == "date" and profile["subject_types"] == ["alpha"]
    assert len(fake.prompts[1]) < len(fake.prompts[0])
    fake = Fake(["no json"] * 3)
    with pytest.raises(LabelInductionIncomplete) as err:
        induce_profile(fake, docs(3), persona="p", domain="d", typed="- alpha", predicates_text="- (none)",
                       entity_types=["alpha"], predicates=[])
    assert err.value.step == "profile"


# ── what counts as complete ──

EXAMPLE_TYPES = [f"type{i}" for i in range(30)]


def test_an_extracted_version_is_incomplete_and_an_upload_is_not_held_to_it():
    incomplete = _schema_entry("v123", EXAMPLE_TYPES, definitions={}, profile={"axis": "date", "subject_types": ["type0"]},
                          origin="manual")
    assert schema_flow.version_problems(incomplete) == ["30/30 entity types have no definition"]
    assert schema_flow.version_problems(_schema_entry("v2", EXAMPLE_TYPES, origin="manual")) == []
    no_profile = _schema_entry("v3", ["alpha"], profile={}, origin="auto_rebuild")
    assert schema_flow.version_problems(no_profile) == ["the scenario profile has no valid axis"]
    upload = _schema_entry("v4", EXAMPLE_TYPES, definitions={}, profile={}, origin="upload")
    assert schema_flow.version_problems(upload) == []
    config = {"graph_schema_versions": [incomplete], "graph_schema_active": incomplete["id"]}
    assert schema_flow.active_version_problems(config) == ["label version v123: 30/30 entity types have no definition"]
    assert schema_flow.active_version_problems({}) == []                          # nothing in effect: a build extracts one
    # a version extracted but never saved is adopted by a build only when it is complete
    assert schema_flow.adoptable_version({"graph_schema_versions": [incomplete]}) is None
    assert schema_flow.needs_label_extraction({"graph_schema_versions": [incomplete]})


# ── the three ways in ──

ANSWERS = ["Job market reports", "Chinese", "You are an expert.",
           '{"entity_types": ["role", "skill"]}',
           '{"parent_types": {"role": "entity", "skill": "property"}}',
           '{"predicates": [{"name": "requires_skill", "description": "a role needs a skill", "source_parents": ["entity"], "target_parents": ["property"]}]}']


def state(tmp: str, config: dict):
    path = Path(tmp) / "s.db"
    db.init_db(path)
    with db.connect(path) as con:
        con.execute("INSERT INTO kb_sources(kb_id, collection, source_root, status, first_seen_at, last_seen_at, config_json) "
                    "VALUES ('kb_x', 'kb_x', '库', 'active', 1, 1, ?)", (json.dumps(config, ensure_ascii=False),))
        con.commit()
    settings = SimpleNamespace(state_db=path, mirror_root=Path(tmp), graph_llm_timeout_seconds=60)
    return settings, discovery.build_source(Path(tmp), "库", config, kb_id="kb_x", collection="kb_x")


def config_of(settings):
    with db.connect(settings.state_db) as con:
        return discovery.get_config(con, "kb_x")


def test_a_manual_extraction_that_stops_keeps_the_version_in_effect():
    with tempfile.TemporaryDirectory() as tmp:
        kept = _schema_entry("v1", ["role"], origin="manual")
        settings, source = state(tmp, {"graph_enabled": True, "graph_schema_versions": [kept], "graph_schema_active": "v1"})
        bad = _client(ANSWERS + ["not json", "still not json"] * 3)
        with pytest.raises(LabelInductionIncomplete) as err:
            schema_flow.suggest_schema_version(settings, source, origin=schema_flow.ORIGIN_MANUAL, adopt=False,
                                               client=bad, docs=["sample"])
        assert err.value.step == "definitions"
        config = config_of(settings)
        assert [v["id"] for v in config["graph_schema_versions"]] == ["v1"] and config["graph_schema_active"] == "v1"
        assert schema_flow.suggest_in_progress(settings, "kb_x") is None          # the claim is released
        # answered in full, the same extraction makes a version
        good = _client(ANSWERS + ['{"definitions": {"role": "a job role", "skill": "an ability"}}', '{"axis": "none"}'])
        out = schema_flow.suggest_schema_version(settings, source, origin=schema_flow.ORIGIN_MANUAL, adopt=False,
                                                 client=good, docs=["sample"])
        entry = next(v for v in config_of(settings)["graph_schema_versions"] if v["id"] == out["version_id"])
        assert schema_flow.version_problems(entry) == []


def test_a_build_without_labels_does_not_adopt_an_incomplete_one_and_stops_when_extraction_fails():
    with tempfile.TemporaryDirectory() as tmp:
        legacy = _schema_entry("v0", EXAMPLE_TYPES, definitions={}, origin="manual")       # extracted, never saved
        settings, source = state(tmp, {"graph_enabled": True, "graph_schema_versions": [legacy]})
        stop = LabelInductionIncomplete(step="definitions", detail="2/30 entity types got no definition")
        with mock.patch.object(schema_flow, "suggest_schema_version", side_effect=stop) as suggest:
            with pytest.raises(LabelInductionIncomplete):
                schema_flow.ensure_schema_before_build(settings, source)
        assert suggest.call_args.kwargs["origin"] == schema_flow.ORIGIN_BLANK          # it extracted instead of adopting
        config = config_of(settings)
        assert not config.get("graph_schema_active") and [v["id"] for v in config["graph_schema_versions"]] == ["v0"]


def run_threshold_check(settings, source, *, resuggest_error):
    from kb_pipeline import cli

    built: list[dict] = []
    checks: list[dict] = []
    stub = SimpleNamespace(state_db=settings.state_db, sources={"kb_x": source})
    args = argparse.Namespace(graph_command="check-rebuild", execute=True, dry_run=False, force_full=False,
                              env_file=None, source=None, collection=None, all=False)
    with mock.patch.object(cli, "load_settings", return_value=stub), \
            mock.patch.object(cli, "_fresh_source", side_effect=lambda s, src: src), \
            mock.patch.object(cli, "evaluate_rebuild", return_value={"source": "kb_x", "due": True, "reason": "interval"}), \
            mock.patch.object(cli, "llm_ready", return_value=None), \
            mock.patch.object(cli, "_rebuild_blocked", return_value=None), \
            mock.patch.object(cli, "build_graph", side_effect=lambda s, **kw: built.append(kw) or {"ok": True}), \
            mock.patch.object(schema_flow, "resuggest_for_rebuild", side_effect=resuggest_error), \
            mock.patch.object(cli.db, "record_graph_check", side_effect=lambda con, kb, d: checks.append(d)):
        rc = cli.cmd_graph(args)
    return rc, built, checks


def test_a_failed_reextraction_rebuilds_with_a_complete_version_and_records_the_failure():
    with tempfile.TemporaryDirectory() as tmp:
        settings, source = state(tmp, {"graph_enabled": True, "graph_schema_versions": [_schema_entry("v1", ["role"], origin="manual")],
                                       "graph_schema_active": "v1"})
        rc, built, checks = run_threshold_check(settings, source, resuggest_error=LabelInductionIncomplete(
            step="profile", detail="no answer with a valid axis (date, version or none)"))
        assert rc == 0 and len(built) == 1
        refresh = built[0]["schema_refresh"]
        assert refresh["failed_step"] == "profile" and "LabelInductionIncomplete" in refresh["error"]
        assert checks[0]["label_refresh_step"] == "profile" and checks[0]["skipped_reason"] is None


def test_a_failed_reextraction_on_an_incomplete_version_skips_the_rebuild():
    """An active version with types but no definitions. The rebuild is skipped, the graph in use stays,
    and the console is told to extract the labels again."""
    with tempfile.TemporaryDirectory() as tmp:
        incomplete = _schema_entry("v123", EXAMPLE_TYPES, definitions={}, origin="manual")
        settings, source = state(tmp, {"graph_enabled": True, "graph_schema_versions": [incomplete], "graph_schema_active": incomplete["id"]})
        rc, built, checks = run_threshold_check(settings, source, resuggest_error=RuntimeError("model down"))
        assert rc == 0 and built == []
        assert checks[0]["skipped_reason"] == "labels_incomplete"
        assert checks[0]["skipped_detail"] == "label version v123: 30/30 entity types have no definition"
        assert "RuntimeError" in checks[0]["label_refresh_error"]


def test_a_full_build_refuses_an_incomplete_version_and_the_console_says_so(tmp_path, monkeypatch):
    from kb_server import service
    from test_graph_unit_failures import build_env, entity_transport

    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp makes parts. MARK-OK", 20)], entity_transport({}))
    with db.connect(run.settings.state_db) as con:
        discovery.set_config(con, run.source.kb_id, {"graph_schema_versions": [_schema_entry("s1", ["organization"], definitions={})],
                                                     "graph_schema_active": "s1"})
    err = run("v1")
    assert isinstance(err, schema_flow.LabelsIncomplete) and "1/1 entity types have no definition" in str(err)
    assert record()[0] == "failed"
    with pytest.raises(ValueError, match="extract the labels again"):
        service._refuse_incomplete_labels(config_of_kb(run))
    service._refuse_incomplete_labels({})                       # no labels yet: the build extracts them


def config_of_kb(run):
    with db.connect(run.settings.state_db) as con:
        return discovery.get_config(con, run.source.kb_id)
