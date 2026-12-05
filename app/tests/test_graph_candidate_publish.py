"""Candidate versions (governance foundation, item 7): build a version that is not published, with correction records
of its own kept out of the corrections file, read it by version, and publish it after review, only while what it was
built against is still what is live."""
from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest

from kb_pipeline import db
from kb_pipeline.graph.corrections import corrections_path, effective_sha, ensure_corrections_file, load_corrections
from test_correction_records import DOCS, TYPES, acme, acmes, api, submit
from test_graph_candidates import harness

RETYPE = {"id": "k1", "action": "entity.type", "targets": [{"name": "Acme"}], "value": "customer"}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    h = harness(tmp_path, monkeypatch, types=TYPES, extract=acme)
    ensure_corrections_file(h.settings, h.source.kb_id, folder="test", fresh=True)
    h.set_corpus([(path, path, text) for path, text in DOCS.items()])
    h.run("v1")
    from kb_pipeline.storage import get_storage
    h.store = get_storage(h.settings, vector_client=h.q)
    monkeypatch.setattr(type(h.store.graph), "projection_matches", lambda self, *a: True)    # Neo4j is faked
    return h


def candidate(h, version, records=()):
    from kb_pipeline.graph.candidates import write_request
    from kb_server import governance

    state = api(h)
    payloads = [{**r, "base_graph_version": state["last_build_version"], "submitted_by": "reviewer",
                 "evidence": ["document:test"], "library_identity": state["identity"]} for r in records]
    write_request(h.settings, h.source, version, governance.candidate_records(h.settings, h.source.kb_id, payloads))
    return h.run(version, candidate=True)


def publish(h, version):
    from kb_pipeline.graph.candidates import publish_candidate
    return publish_candidate(h.settings, source_key=h.source.kb_id, source=h.source, graph_version=version, storage=h.store)


def record_of(h, version):
    with db.connect(h.settings.state_db) as con:
        row = db.graph_build_by_version(con, h.source.collection, version)
    return json.loads(row["manifest_json"])


def test_a_candidate_carries_its_own_records_and_is_published_after_review(lib):
    built = candidate(lib, "c1", [RETYPE])
    assert lib.live["version"] == "v1"                                         # not published
    assert built["intent"] == {"publish": False, "full_corpus": True, "candidate": True}
    assert built["candidate"]["baseline"] == "v1" and built["candidate"]["records"] == ["k1"]
    assert not built["neo4j_import"].get("skipped")                            # readable by version
    assert acmes(lib, "c1") == [("Acme", "customer", ["Acme Inc"])]
    assert acmes(lib, "v1") == [("Acme", "organization", ["Acme Inc"])]
    assert api(lib)["records"] == []                     # the record stays out of the corrections file...
    from kb_server.governance import graph_comparisons
    assert {"after": "c1", "candidate": True}.items() <= next(
        r for r in graph_comparisons(lib.settings, lib.source.kb_id)["reports"] if r["after"] == "c1").items()
    # ...until the candidate is published: then the file has it, and reads as the candidate was built
    result = publish(lib, "c1")
    assert lib.live["version"] == "c1" and result["steps"][-1] == "record"
    state = api(lib)
    assert [r["id"] for r in state["records"]] == ["k1"]
    assert state["last_build_version"] == "c1" and state["last_build_outcomes"] == {"k1": "applied"}
    manifest = record_of(lib, "c1")
    assert manifest["intent"]["publish"] is True and manifest["published"]["from"] == "v1"
    file_sha = effective_sha(load_corrections(corrections_path(lib.settings, lib.source.kb_id)))
    assert file_sha == manifest["corrections_sha"]          # so the scheduler sees no change to merge again


def change_baseline(h):
    h.run("v2")


def change_documents(h):
    h.set_corpus([(path, path, text) for path, text in {**DOCS, "notes/extra.md": "Acme hired staff."}.items()])


def change_corrections(h):
    submit(h, "other", "entity.aliases", [{"name": "Falcon gateway"}], ["Falcon"])


def change_labels(h):
    from _support import _schema_entry
    from kb_pipeline import discovery
    from kb_pipeline.ontology import entry_model, expand_model

    entry = _schema_entry("s2", TYPES + [("place", "entity")])
    with db.connect(h.settings.state_db) as con:
        versions = json.loads(con.execute("SELECT config_json FROM kb_sources").fetchone()[0])["graph_schema_versions"]
        discovery.set_config(con, h.source.kb_id, {"graph_schema_versions": [entry, *versions], "graph_schema_active": "s2",
                                                   **{k: v for k, v in expand_model(entry_model(entry)).items() if v}})
    h.reload()


@pytest.mark.parametrize("change, reason", [(change_baseline, "published_version_changed"),
                                            (change_documents, "documents_changed"),
                                            (change_corrections, "corrections_changed"),
                                            (change_labels, "labels_changed")])
def test_a_candidate_is_not_published_over_a_change_it_did_not_see(lib, change, reason):
    candidate(lib, "c1", [RETYPE])
    before = corrections_path(lib.settings, lib.source.kb_id).read_bytes()
    change(lib)
    live = lib.live["version"]
    with pytest.raises(ValueError, match=reason):
        publish(lib, "c1")
    assert lib.live["version"] == live and record_of(lib, "c1")["intent"]["publish"] is False
    if reason != "corrections_changed":
        assert corrections_path(lib.settings, lib.source.kb_id).read_bytes() == before


def test_only_a_finished_candidate_is_published(lib):
    with pytest.raises(ValueError, match="not a candidate"):
        publish(lib, "v1")
    with pytest.raises(ValueError, match="not a finished build"):
        publish(lib, "nowhere")


def test_a_failed_switch_leaves_the_live_version_and_the_corrections_file_as_they_were(lib, monkeypatch):
    from kb_pipeline.graph import neo4j_import as ni

    candidate(lib, "c1", [RETYPE])
    path = corrections_path(lib.settings, lib.source.kb_id)
    before, aliases = path.read_bytes(), lib.store.graph.alias_targets(lib.source.collection)

    def broken(*a, **kw):
        raise RuntimeError("neo4j went away")

    monkeypatch.setattr(ni, "activate_neo4j_graph_version", broken)
    with pytest.raises(RuntimeError, match="went away"):
        publish(lib, "c1")
    assert path.read_bytes() == before
    assert lib.store.graph.alias_targets(lib.source.collection) == aliases
    assert lib.live["version"] == "v1" and record_of(lib, "c1")["intent"]["publish"] is False


def test_search_reads_only_finished_versions_of_the_library(lib):
    from kb_search.service import readable_versions

    candidate(lib, "c1")
    kb = lib.source.kb_id
    assert readable_versions(lib.settings, {kb: "c1"}) == {kb: "c1"}
    with pytest.raises(ValueError, match="not a finished graph version"):
        readable_versions(lib.settings, {kb: "nowhere"})
    with pytest.raises(KeyError):
        readable_versions(lib.settings, {"kb_other": "c1"})


def test_the_light_store_reads_the_version_asked_for():
    """Light: the graph walk and the graph channel open the projection of the version a request names."""
    from kb_pipeline.storage.light import LightGraph

    opened = []
    graph = LightGraph.__new__(LightGraph)

    @contextmanager
    def reader(source, version=None, *, timeout=None):
        opened.append(version)
        yield NS(version=version or "live")

    graph.reader = reader
    graph.settings = NS()
    import kb_search.graphwalk as graphwalk
    import kb_search.channels as channels

    original_walk, original_channel = graphwalk.neighbors, channels.graph_channel
    graphwalk.neighbors = lambda settings, source, native=None, **kw: {"graph_version": native.version}
    channels.graph_channel = lambda settings, source, question, native=None, **kw: {"graph_version": native.version}
    try:
        assert graph.neighbors(NS(kb_id="kb"), entity="x", read_version="c1")["graph_version"] == "c1"
        assert graph.query(NS(kb_id="kb"), "q", limit=1, hops=1, graph_version="c1")["graph_version"] == "c1"
        assert graph.neighbors(NS(kb_id="kb"), entity="x")["graph_version"] == "live"
    finally:
        graphwalk.neighbors, channels.graph_channel = original_walk, original_channel
    assert opened == ["c1", "c1", None]


def test_a_record_accepted_while_a_publish_fails_is_not_lost(lib, monkeypatch):
    """Publish put the corrections file back to the bytes it read before adding the candidate's records, without the
    corrections API's lock: a record the API accepted during the switch was lost when the switch failed (review of
    item 7). The switch now runs without the database lock, so the API is not held up by a slow store, and a failed
    publish takes back only the candidate's own records."""
    import threading

    candidate(lib, "c1", [RETYPE])
    done = {}

    def commit():              # a reviewer reads, previews and commits while the stores are being switched
        done["result"] = submit(lib, "concurrent", "entity.aliases", [{"name": "Falcon gateway"}], ["Falcon"])

    def switch_while_someone_commits(self, **kw):
        worker = threading.Thread(target=commit)
        worker.start()
        worker.join(timeout=30)
        raise RuntimeError("alias switch failed")

    monkeypatch.setattr(type(lib.store.graph), "activate_vectors", switch_while_someone_commits)
    with pytest.raises(RuntimeError, match="alias switch failed"):
        publish(lib, "c1")
    assert "named" in done["result"]
    assert [r["id"] for r in api(lib)["records"]] == ["concurrent"]
    assert record_of(lib, "c1")["intent"]["publish"] is False and lib.live["version"] == "v1"


def test_build_now_does_not_carry_on_a_candidate_that_stopped(lib, monkeypatch):
    """"Build" resumed the newest build record whatever it was: a candidate that failed was started again without
    --candidate and published unchecked (review of item 7). It starts a new version instead."""
    from kb_server import service

    with db.connect(lib.settings.state_db) as con:
        build_id = db.begin_graph_build(con, source_key=lib.source.kb_id, kb_id=lib.source.kb_id,
                                        source_collection=lib.source.collection, graph_version="c9", cache_fingerprint="fp")
        con.execute("UPDATE graph_builds SET status = 'failed', manifest_json = ? WHERE graph_build_id = ?",
                    (json.dumps({"intent": {"publish": False, "full_corpus": True, "candidate": True}}), build_id))
        con.commit()
    spawned = []
    monkeypatch.setattr(service, "settings", lambda: lib.settings)
    monkeypatch.setattr(service, "_graph_action_gate", lambda con, cfg, kb: (
        None, {}, con.execute("SELECT * FROM graph_builds WHERE kb_id=? ORDER BY started_at DESC LIMIT 1", (kb,)).fetchone()))
    monkeypatch.setattr(service, "_refuse_incomplete_labels", lambda config: None)
    monkeypatch.setattr(service, "_spawn_graph_build", lambda cfg, kb, **kw: spawned.append(kw) or {"started": True})
    service.trigger_graph_build(lib.source.kb_id, mode="build")
    assert spawned == [{"graph_version": None}]


def test_the_queue_refuses_a_candidate_append(monkeypatch, tmp_path):
    from kb_runtime import queue

    monkeypatch.setattr(queue, "connect", lambda: (_ for _ in ()).throw(AssertionError("not queued")))
    with pytest.raises(ValueError, match="flags"):
        queue.enqueue("graph-build", {"kb_id": "kb_001", "candidate": True, "append": True})


def test_a_candidate_needs_labels_in_effect(lib):
    from kb_pipeline import discovery

    with db.connect(lib.settings.state_db) as con:
        discovery.set_config(con, lib.source.kb_id, {"graph_schema_active": None})
    lib.reload()
    from kb_pipeline.graph.candidates import write_request
    write_request(lib.settings, lib.source, "c1", [])          # as the console starts a candidate without records
    with pytest.raises(ValueError, match="label version in effect"):
        lib.run("c1", candidate=True)


def test_reading_a_candidate_reads_what_the_candidate_holds(lib):
    """Search filtered documents by the corrections file alone, and compared the file with the live version's record:
    a candidate's own document status did not apply when reading it, and a record committed after the live build
    blocked reading a candidate built with it (review of item 7)."""
    import time
    from kb_search import docstatus

    submit(lib, "r1", "entity.aliases", [{"name": "Falcon gateway"}], ["Falcon"])        # in the file, not live yet
    candidate(lib, "c1", [{"id": "d1", "action": "document.status", "targets": [{"path": "notes/meeting.md"}],
                           "value": {"status": "archived"}}])
    kb, day = lib.source.kb_id, time.strftime("%Y-%m-%d")
    live_scope, pinned_scope = {"mode": "current", "day": day}, {"mode": "current", "day": day, "pinned_versions": {kb: "c1"}}
    assert docstatus.allowed(lib.settings, lib.source, "notes/meeting.md", live_scope)
    assert not docstatus.allowed(lib.settings, lib.source, "notes/meeting.md", pinned_scope)
    assert docstatus.graph_refresh_pending(lib.settings, lib.source)                 # the live build lacks r1
    assert not docstatus.graph_refresh_pending(lib.settings, lib.source, "c1")       # the candidate has it


def test_a_published_candidate_is_read_as_the_live_version(lib):
    """After publishing, the candidate's request file stays; a read naming its version (every live read does, once it
    is live) added its records a second time and failed on the repeated ids (second review)."""
    import time
    from kb_search import docstatus

    candidate(lib, "c1", [RETYPE])
    publish(lib, "c1")
    corr = docstatus.corrections_of(lib.settings, lib.source, "c1")
    assert not corr.get("errors") and [r["id"] for r in corr["records"]] == ["k1"]
    scope = {"mode": "current", "day": time.strftime("%Y-%m-%d"), "pinned_versions": {lib.source.kb_id: "c1"}}
    assert docstatus.allowed(lib.settings, lib.source, "notes/meeting.md", scope)
    assert not docstatus.graph_refresh_pending(lib.settings, lib.source, "c1")


def test_candidate_pages_are_filtered_by_the_candidates_own_document_status(lib):
    import time
    from kb_search import docstatus

    candidate(lib, "c1", [{"id": "d1", "action": "document.status", "targets": [{"path": "notes/meeting.md"}],
                           "value": {"status": "archived"}}])
    page = {"source_paths": ["notes/meeting.md"], "compiled_day": time.strftime("%Y-%m-%d")}
    day = time.strftime("%Y-%m-%d")
    assert docstatus.page_allowed(lib.settings, lib.source, page, {"mode": "current", "day": day})
    assert not docstatus.page_allowed(lib.settings, lib.source, page,
                                      {"mode": "current", "day": day, "pinned_versions": {lib.source.kb_id: "c1"}})


def test_an_id_a_candidate_holds_is_not_given_again(lib):
    """The API checked new ids against the corrections file only: an id a pending candidate holds could be committed,
    and that candidate would then read as published (third review)."""
    candidate(lib, "c1", [RETYPE])
    with pytest.raises(ValueError, match="used by a candidate"):
        submit(lib, "k1", "entity.aliases", [{"name": "Falcon gateway"}], ["Falcon"])
    with pytest.raises(ValueError, match="already used"):
        candidate(lib, "c2", [RETYPE])


def test_a_publish_that_cannot_take_its_records_back_says_so(lib, monkeypatch):
    from kb_pipeline.graph import candidates as gc

    candidate(lib, "c1", [RETYPE])

    def switch_fails(self, **kw):
        raise RuntimeError("alias switch failed")

    monkeypatch.setattr(type(lib.store.graph), "activate_vectors", switch_fails)
    monkeypatch.setattr(gc, "_take_back", lambda *a: (_ for _ in ()).throw(RuntimeError("database is locked")))
    monkeypatch.setattr(gc.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="alias switch failed") as failed:
        publish(lib, "c1")
    assert any("records left in the corrections file: ['k1']" in note for note in failed.value.__notes__)
