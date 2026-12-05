"""A3: the entity and fact phases record where each failed unit stopped (first model call / a later call of the same
unit / saving or post-processing) and what a later failure had already produced; a phase that aborts keeps these
counts in the build record. Recording only: failure handling is unchanged. Synthetic inputs, no external services."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from kb_pipeline import db, discovery
from kb_pipeline.graph import failures, prompts
from kb_pipeline.graph.extract import EXTRACT_MAX_TOKENS, ExtractionSchema, GraphExtractor
from kb_pipeline.graph.facts import FACTS_MAX_TOKENS, FactExtractor
from kb_pipeline.graph.llm import ChatClient, LLMCache, LLMInputRejected, LLMSpec
from kb_pipeline.graph.units import Unit

SPEC = LLMSpec(name="m", base_url="http://x/v1", api_key="", model_id="model-a", protocol="openai")
SCHEMA = ExtractionSchema(entity_types=("organization", "person"))
DONE = prompts.COMPLETION_DELIMITER


def ent(*names: str, kind: str = "ORGANIZATION") -> str:
    return "\n##\n".join(f'("entity"<|>{n}<|>{kind}<|>{n} appears in the text)' for n in names)


def facts_json(*subjects: str, cut: bool = False) -> str:
    rows = ", ".join(json.dumps({"subject": s, "property": "revenue", "value": "10", "unit": "M"}) for s in subjects)
    # cut inside a key: the parser recovers the complete objects and drops the fragment
    return '{"facts": [' + rows + (', {"subject": "Cut", "prop' if cut else "]}")


def reply(chat_replies: dict, kind: str, meta):
    item = chat_replies.get(kind, DONE)
    if isinstance(item, BaseException):
        raise item
    text, cut = item if isinstance(item, tuple) else (item, False)
    if meta is not None:
        meta.update(finish_reason="length" if cut else "stop", truncated=cut, cached=False)
    return text


def entity_client(**replies) -> ChatClient:
    """One reply per kind of call (first / doubled / gleaning / question); an exception fails that call on every
    attempt; (text, True) is a reply cut off by max_tokens."""
    def chat(spec, messages, max_tokens=None, meta=None, **_):
        last = str(messages[-1]["content"])
        kind = ("gleaning" if last == prompts.CONTINUE_PROMPT else "question" if last == prompts.LOOP_PROMPT
                else "doubled" if int(max_tokens or 0) > EXTRACT_MAX_TOKENS else "first")
        return reply(replies, kind, meta)
    return ChatClient(SPEC, chat=chat, cache=LLMCache(None), backoff_base=0.0, backoff_max=0.0, attempts=2)


def unit(uid: str = "u", *, text: str = "Acme and Beta and Gamma work together.", tokens: int = 500,
         path: str = "a.pdf") -> Unit:
    return Unit(unit_id=uid, doc_id="d" + uid, rel_path=path, section_path=["S"], block_ids=["b"], chunk_uids=["c" + uid],
                point_ids=["p" + uid], n_tokens=tokens, text=text)


def traced(fn):
    trace: dict = {}
    with failures.tracing(trace):
        try:
            fn()
            err = None
        except Exception as exc:          # noqa: BLE001 - the failure is the subject of the test
            err = exc
    return trace, err


# ── the extractors note their progress ──

def test_entity_extraction_failures_are_told_apart():
    run = lambda **r: traced(lambda: GraphExtractor(entity_client(**r), SCHEMA, max_gleanings=2).extract(unit()))
    down = RuntimeError("service down")

    trace, err = run(first=down)
    assert err is not None and failures.classify(trace) == failures.FIRST_CALL
    assert trace["step"] == "first_call" and failures.produced(trace) == {}

    # the first reply was cut off; the doubled retry fails: the cut reply's records go with the unit
    trace, err = run(first=(ent("Acme"), True), doubled=down)
    assert err is not None and failures.classify(trace) == failures.FOLLOWUP_CALL
    assert trace["step"] == "retry_doubled"
    assert failures.produced(trace) == {"entities": 1, "relations": 0}

    trace, err = run(first=ent("Acme", "Beta") + DONE, gleaning=down)
    assert err is not None and failures.classify(trace) == failures.FOLLOWUP_CALL
    assert trace["step"] == "gleaning" and failures.produced(trace) == {"entities": 2, "relations": 0}

    trace, err = run(first=ent("Acme", "Beta") + DONE, gleaning=ent("Gamma") + DONE, question=down)
    assert err is not None and failures.classify(trace) == failures.FOLLOWUP_CALL
    assert trace["step"] == "continue_question" and failures.produced(trace) == {"entities": 3, "relations": 0}

    trace, err = run(first=ent("Acme") + DONE, gleaning=DONE, question="N")
    assert err is None and trace["step"] == "postprocess" and trace["returned"] == 3
    # outside tracing nothing is noted and nothing changes
    res = GraphExtractor(entity_client(first=ent("Acme") + DONE, gleaning=DONE, question="N"), SCHEMA,
                         max_gleanings=2).extract(unit())
    assert [e["name"] for e in res.entities] == ["Acme"] and res.calls == 3


def facts_client(**replies) -> ChatClient:
    """first / doubled / left / right (the halves of a split unit; their prompts carry LEFT or RIGHT) / part1 /
    part2 (the parts of a table unit split before it is sent)."""
    def chat(spec, messages, max_tokens=None, meta=None, **_):
        prompt = str(messages[0]["content"])
        if "LEFT" in prompt or "RIGHT" in prompt:
            kind = "left" if "LEFT" in prompt and "RIGHT" not in prompt else "right" if "RIGHT" in prompt and "LEFT" not in prompt \
                else ("doubled" if int(max_tokens or 0) > FACTS_MAX_TOKENS else "first")
        elif "E01" in prompt and "E03" not in prompt:
            kind = "part1"
        elif "E03" in prompt and "E01" not in prompt:
            kind = "part2"
        else:
            kind = "doubled" if int(max_tokens or 0) > FACTS_MAX_TOKENS else "first"
        return reply(replies, kind, meta)
    return ChatClient(SPEC, chat=chat, cache=LLMCache(None), backoff_base=0.0, backoff_max=0.0, attempts=2)


HALVES = ("LEFT " + "a" * 230 + ".\n\nRIGHT " + "b" * 230 + ".")
TABLE = "SHEET: Sheet\nROWS: 1-3\nHEADER: ID | Name | Owner | Price\nE01 | Widget | Alice | 100\nE02 | Widget | Bob | 200\nE03 | Other | Cara | 300"


def test_fact_extraction_failures_are_told_apart():
    down = RuntimeError("service down")
    long_unit = unit(text=HALVES)

    def run(u=long_unit, max_facts=120, **r):
        return traced(lambda: FactExtractor(facts_client(**r), max_facts=max_facts).extract(u))

    trace, err = run(first=down)
    assert err is not None and failures.classify(trace) == failures.FIRST_CALL and trace["step"] == "first_call"

    trace, err = run(first=(facts_json("Acme", cut=True), True), doubled=down)
    assert err is not None and failures.classify(trace) == failures.FOLLOWUP_CALL
    assert (trace["step"], failures.produced(trace)) == ("retry_doubled", {"facts": 1})

    # cut off twice: the unit is split in half; the second half fails
    trace, err = run(first=(facts_json("Acme", cut=True), True), doubled=(facts_json("Acme", "Beta", cut=True), True),
                     left=facts_json("Acme"), right=down)
    assert err is not None and failures.classify(trace) == failures.FOLLOWUP_CALL
    assert (trace["step"], failures.produced(trace)) == ("split_half", {"facts": 2, "facts_in_finished_halves": 1})

    # the first half returned (none, or three new facts), the second fails: the half's facts are listed apart from
    # the cut-off reply's candidate, not added to it (the half may repeat what that reply held)
    for left, expected in ((facts_json(), 0), (facts_json("Acme", "Beta", "Gamma"), 3)):
        trace, err = run(first=(facts_json("Acme", cut=True), True), doubled=(facts_json("Acme", cut=True), True),
                         left=left, right=down)
        assert err is not None and (failures.classify(trace), trace["step"]) == (failures.FOLLOWUP_CALL, "split_half")
        assert failures.produced(trace) == {"facts": 1, "facts_in_finished_halves": expected}
    # a table unit split before it is sent: the first part is done, the second part's first call fails
    trace, err = run(u=unit(text=TABLE, path="rows.xlsx"), max_facts=4, part1=facts_json("Widget"), part2=down)
    assert err is not None and failures.classify(trace) == failures.FOLLOWUP_CALL
    assert trace["step"] == "next_part" and failures.produced(trace) == {"facts": 1}

    trace, err = run(first=facts_json("Acme"))
    assert err is None and trace["step"] == "postprocess" and failures.produced(trace) == {}


def test_summary_adds_up_and_keeps_no_error_text():
    failed = [(NS(unit_id="a"), RuntimeError("secret words from the document")),
              (NS(unit_id="b"), LLMInputRejected("rejected")),
              (NS(unit_id="c"), RuntimeError("x")),
              (NS(unit_id="d"), OSError("disk"))]
    traces = {"a": {"step": "first_call"},
              "b": {"step": "gleaning", "returned": 1, "output": {"entities": 2, "relations": 1}},
              "c": {"step": "retry_doubled", "returned": 1, "pending": {"entities": 3, "relations": 0}},
              "d": {"step": "save", "returned": 2, "output": {"entities": 4, "relations": 2}}}
    out = failures.summarize(failed, traces, rejected=LLMInputRejected)
    assert (out["first_call"], out["followup_call"], out["other"]) == (1, 2, 1)
    assert out["first_call"] + out["followup_call"] + out["other"] == len(failed)
    assert out["steps"] == {"first_call": {"first_call": 1}, "followup_call": {"gleaning": 1, "retry_doubled": 1},
                            "other": {"save": 1}}
    assert out["output_lost"] == {"entities": 9, "relations": 3}
    assert [u.get("rejected", False) for u in out["units"]] == [False, True, False, False]
    assert "secret" not in json.dumps(out)


# ── the build records them, and keeps them when the phase aborts ──

def build_env(tmp_path, monkeypatch, docs, transport, *, circuit_fails: int = 0, spec: LLMSpec = SPEC, config: dict | None = None):
    """A knowledge base whose documents are one chunk each ([(name, text, tokens)]), built with the real
    orchestration, SQLite and extractors; only the model transport, the vector store and the embedder are fake.
    config: knowledge base settings on top of the defaults (a profile, say), in place before the source is read."""
    from kb_pipeline.graph import build as gb, units as gu
    from _support import _schema_entry

    settings = NS(state_db=tmp_path / "state.db", runtime_dir=tmp_path / "runtime", graph_work_dir=tmp_path / "graph",
                  mirror_root=tmp_path / "mirror", corrections_dir=tmp_path / "corrections", qdrant_url="unused",
                  qdrant_api_key="", graph_neo4j_import_after_build=False, graph_llm_timeout_seconds=2,
                  graph_llm_concurrency=1, graph_circuit_fails=circuit_fails, embedding_dim=4, embedding_model_id="synthetic")
    (settings.mirror_root / "test").mkdir(parents=True)
    settings.corrections_dir.mkdir()
    db.init_db(settings.state_db)
    with db.connect(settings.state_db) as con:
        source, _ = discovery.enroll(con, settings.mirror_root, "test")
        discovery.set_config(con, source.kb_id, {
            "graph_enabled": True, "graph_schema_versions": [_schema_entry("s1", ["organization"])],
            "graph_schema_active": "s1", "graph_entity_types": ["organization"],
            "graph_parent_types": {"organization": "entity"}, **(config or {})})
        source = discovery.source_from_row(settings.mirror_root, con.execute("SELECT * FROM kb_sources").fetchone())
    corpus, refs = [], []

    def add_doc(name, text, tokens):
        c = gu.ChunkRef(point_id=name, chunk_uid=name, doc_id=f"{source.kb_id}:{name}", content_version=name,
                        chunk_index=0, block_id="b1", block_type="text", section_path=["Body"], text=text,
                        n_tokens=tokens, rel_path=f"{name}.pdf", filename=f"{name}.pdf")
        corpus.append(c)
        refs.append({"point_id": name, "chunk_uid": name, "doc_id": c.doc_id, "rel_path": c.rel_path,
                     "content_version": name, "text_sha": db.chunk_text_sha(text)})

    for name, text, tokens in docs:
        add_doc(name, text, tokens)

    class Client(ChatClient):
        def __init__(self, spec, **kw):
            kw.update(chat=transport, backoff_base=0.0, backoff_max=0.0, attempts=2)
            super().__init__(spec, **kw)

    from qdrant_client import QdrantClient
    q = QdrantClient(":memory:")
    monkeypatch.setenv("KB_GRAPH_VIEWS_NO_NARRATE", "1")
    monkeypatch.setattr("kb_pipeline.storage.standard.vector_client", lambda *a, **kw: q)
    monkeypatch.setattr(db, "active_chunk_refs", lambda *a, **kw: list(refs))
    monkeypatch.setattr(gu, "fetch_chunk_payloads", lambda *a, **kw: list(corpus))
    monkeypatch.setattr(gb, "ChatClient", Client)
    monkeypatch.setattr(gb, "resolve_llm_specs", lambda *a, **kw: {"extract": spec, "summarize": spec})
    monkeypatch.setattr(gb, "graph_embedder", lambda *a, **kw: NS(embed=lambda texts: [[1., 0., 0., 0.] for _ in texts]))
    monkeypatch.setattr(gb, "_phase_retry_config", lambda: {"retries": 1, "backoff": 0})

    def run(version="v1", incremental=False):
        try:
            gb.build_graph(settings, source_key=source.kb_id, source=source, graph_version=version, run_gc=False,
                           incremental=incremental)
        except Exception as exc:          # noqa: BLE001 - the abort is what is being recorded
            return exc
        return None

    run.add_doc = add_doc
    run.settings, run.source, run.qdrant = settings, source, q

    def record():
        with db.connect(settings.state_db) as con:
            row = con.execute("SELECT status, manifest_json FROM graph_builds ORDER BY started_at DESC, rowid DESC LIMIT 1").fetchone()
        return row["status"], json.loads(row["manifest_json"] or "{}")

    return run, record


DOWN = RuntimeError("service down")


def entity_transport(script):
    """script: {marker in the unit text: {kind: reply}}; other units answer with their first word as an entity."""
    def chat(spec, messages, max_tokens=None, meta=None, **_):
        first = str(messages[0]["content"])
        last = str(messages[-1]["content"])
        if int(max_tokens or 0) in (EXTRACT_MAX_TOKENS, EXTRACT_MAX_TOKENS * 2, 8):
            kind = ("gleaning" if last == prompts.CONTINUE_PROMPT else "question" if last == prompts.LOOP_PROMPT
                    else "doubled" if int(max_tokens) > EXTRACT_MAX_TOKENS else "first")
            for marker, replies in script.items():
                if marker in first:
                    return reply(replies, kind, meta)
            return reply({"first": ent("Okay Corp") + DONE, "gleaning": DONE, "question": "N"}, kind, meta)
        if meta is not None:
            meta.update(finish_reason="stop", truncated=False, cached=False)
        return "1. no\n2. no\n3. no"
    return chat


ENTITY_DOCS = [("ok", "Okay Corp makes parts. MARK-OK", 20),
               ("first", "Okay Corp is late. MARK-FIRST", 20),
               ("double", "Okay Corp and Acme Corp. MARK-DOUBLE", 20),
               ("glean", "Okay Corp and Acme Corp and Beta Corp. MARK-GLEAN " + "words " * 400, 400),
               ("save", "Save Target pays Okay Corp. MARK-SAVE", 20)]


def test_entity_phase_counts_the_four_kinds_and_keeps_them_when_it_aborts(tmp_path, monkeypatch):
    script = {"MARK-FIRST": {"first": DOWN},
              "MARK-DOUBLE": {"first": (ent("Okay Corp"), True), "doubled": DOWN},
              "MARK-GLEAN": {"first": ent("Okay Corp", "Acme Corp") + DONE, "gleaning": DOWN},
              "MARK-SAVE": {"first": ent("Save Target", "Okay Corp") + DONE}}
    real_save = db.save_graph_extraction

    def save(con, **kw):
        if any(e.get("name") == "Save Target" for e in kw.get("entities") or []):
            raise OSError("disk full")
        return real_save(con, **kw)

    monkeypatch.setattr(db, "save_graph_extraction", save)
    run, record = build_env(tmp_path, monkeypatch, ENTITY_DOCS, entity_transport(script))
    err = run()
    assert isinstance(err, RuntimeError) and "Entity extraction failed for 4/5 units" in str(err)
    status, manifest = record()
    assert status == "failed"
    stats = manifest["extract"]                      # kept although the phase raised before returning its stats
    assert stats["aborted"] is True and stats["failed_units"] == 4
    rec = stats["failures"]
    assert (rec["first_call"], rec["followup_call"], rec["other"]) == (1, 2, 1)
    assert rec["first_call"] + rec["followup_call"] + rec["other"] == stats["failed_units"]
    assert rec["steps"] == {"first_call": {"first_call": 1}, "followup_call": {"retry_doubled": 1, "gleaning": 1},
                            "other": {"save": 1}}
    lost = {u["step"]: u.get("output") for u in rec["units"]}
    assert lost["retry_doubled"] == {"entities": 1, "relations": 0}
    assert lost["gleaning"] == {"entities": 2, "relations": 0}
    assert lost["save"]["entities"] == 2


def test_a_gleaning_failure_that_aborts_the_phase_stays_readable(tmp_path, monkeypatch):
    script = {"MARK-GLEAN": {"first": ent("Okay Corp", "Acme Corp") + DONE, "gleaning": DOWN}}
    run, record = build_env(tmp_path, monkeypatch, [ENTITY_DOCS[0], ENTITY_DOCS[3]], entity_transport(script))
    err = run()
    assert isinstance(err, RuntimeError) and "1/2 units" in str(err)
    status, manifest = record()
    rec = manifest["extract"]["failures"]
    assert status == "failed" and manifest["extract"]["aborted"] is True
    assert (rec["first_call"], rec["followup_call"], rec["other"]) == (0, 1, 0)
    assert rec["steps"] == {"followup_call": {"gleaning": 1}}
    assert rec["output_lost"] == {"entities": 2, "relations": 0}


def facts_transport(script):
    """Entities: every unit names Okay Corp. Facts: script {marker: {kind: reply}}, the halves of a split unit carry
    LEFT / RIGHT; other units answer one fact."""
    def chat(spec, messages, max_tokens=None, meta=None, **_):
        first = str(messages[0]["content"])
        last = str(messages[-1]["content"])
        tokens = int(max_tokens or 0)
        if tokens in (EXTRACT_MAX_TOKENS, EXTRACT_MAX_TOKENS * 2, 8):
            kind = "gleaning" if last == prompts.CONTINUE_PROMPT else "question" if last == prompts.LOOP_PROMPT else "first"
            return reply({"first": ent("Okay Corp") + DONE, "gleaning": DONE, "question": "N"}, kind, meta)
        if tokens in (FACTS_MAX_TOKENS, FACTS_MAX_TOKENS * 2):
            for marker, replies in script.items():
                if marker in first:
                    if "LEFT" in first and "RIGHT" not in first:
                        kind = "left"
                    elif "RIGHT" in first and "LEFT" not in first:
                        kind = "right"
                    else:
                        kind = "doubled" if tokens > FACTS_MAX_TOKENS else "first"
                    return reply(replies, kind, meta)
            return reply({"first": facts_json("Okay Corp")}, "first", meta)
        if meta is not None:
            meta.update(finish_reason="stop", truncated=False, cached=False)
        return "1. no\n2. no\n3. no"
    return chat


def test_fact_phase_counts_the_four_kinds_and_keeps_them_when_it_aborts(tmp_path, monkeypatch):
    from kb_pipeline.graph import facts as facts_mod

    long_text = "Okay Corp F-HALF LEFT " + "alpha " * 60 + "\n\nRIGHT F-HALF " + "omega " * 60
    docs = [("ok", "Okay Corp sells 10 units. F-OK", 20), ("first", "Okay Corp revenue 10. F-FIRST", 20),
            ("double", "Okay Corp revenue 10. F-DOUBLE", 20), ("half", long_text, 200),
            ("save", "Okay Corp revenue 10. F-SAVE", 20)]
    script = {"F-FIRST": {"first": DOWN},
              "F-DOUBLE": {"first": (facts_json("Okay Corp", cut=True), True), "doubled": DOWN},
              "F-HALF": {"first": (facts_json("Okay Corp", cut=True), True),
                         "doubled": (facts_json("Okay Corp", "Acme", cut=True), True),
                         "left": facts_json("Okay Corp"), "right": DOWN},
              "F-SAVE": {"first": facts_json("Save Target", "Okay Corp")}}
    real_save = db.save_graph_facts

    def save(con, **kw):
        if any(f.get("subject") == "Save Target" for f in kw.get("facts") or []):
            raise OSError("disk full")
        return real_save(con, **kw)

    monkeypatch.setattr(db, "save_graph_facts", save)
    monkeypatch.setattr(facts_mod, "wants_facts", lambda u, kind=None: True)
    run, record = build_env(tmp_path, monkeypatch, docs, facts_transport(script))
    err = run()
    assert isinstance(err, RuntimeError) and "Structured facts failed for 4 units" in str(err)
    status, manifest = record()
    assert status == "failed"
    assert manifest["extract"]["failed_units"] == 0 and manifest["extract"]["failures"]["first_call"] == 0
    stats = manifest["facts"]
    assert stats["aborted"] is True and stats["failed_units"] == 4
    rec = stats["failures"]
    assert (rec["first_call"], rec["followup_call"], rec["other"]) == (1, 2, 1)
    assert rec["first_call"] + rec["followup_call"] + rec["other"] == stats["failed_units"]
    assert rec["steps"] == {"first_call": {"first_call": 1}, "followup_call": {"retry_doubled": 1, "split_half": 1},
                            "other": {"save": 1}}
    lost = {u["step"]: u.get("output") for u in rec["units"]}
    assert lost == {"first_call": None, "retry_doubled": {"facts": 1},
                    "split_half": {"facts": 2, "facts_in_finished_halves": 1}, "save": {"facts": 2}}


def test_a_phase_the_circuit_breaker_cuts_short_keeps_its_counts(tmp_path, monkeypatch):
    """The breaker stops the phase at once (LLMCircuitOpen), before the phase has any stats: the counts used to be
    lost on exactly the abort most likely to leave many failed units."""
    docs = [(f"down{i}", f"Okay Corp item {i}. MARK-DOWN", 20) for i in range(6)]
    import dataclasses

    one_at_a_time = dataclasses.replace(SPEC, concurrency=1)        # sequential, so the count is exact
    run, record = build_env(tmp_path, monkeypatch, docs, entity_transport({"MARK-DOWN": {"first": DOWN}}), circuit_fails=3,
                            spec=one_at_a_time)
    from kb_pipeline.graph.llm import LLMCircuitOpen

    err = run()
    assert isinstance(err, LLMCircuitOpen)
    status, manifest = record()
    stats = manifest["extract"]
    assert (stats["aborted"], stats["abort"], stats["units"]) == (True, "circuit_open", 6)
    # two units failed on their own calls; the third failure opened the breaker, which refuses the rest
    assert stats["failed_units"] == 2
    assert (stats["failures"]["first_call"], stats["failures"]["followup_call"], stats["failures"]["other"]) == (2, 0, 0)
    cut = stats["cut_off"]
    assert cut["breaker"] >= 1 and cut["breaker"] + cut["running"] + cut["not_started"] == 4
    assert "secret" not in json.dumps(stats) and "service down" not in json.dumps(stats)    # no error text kept


def test_units_stopped_by_the_open_breaker_are_cut_off_not_failed():
    """A unit waiting out a backoff when the breaker opens is woken by its stop and raises LLMInterrupted: it was cut
    off like the ones the breaker refused, it did not fail on its own call."""
    from kb_pipeline.graph.llm import LLMCallError, LLMCircuitOpen, LLMInterrupted

    units = [NS(unit_id=u) for u in ("a", "b", "c", "d", "e", "f")]
    traces = {"a": {"step": "first_call", "error": LLMCallError("down")},
              "b": {"step": "first_call", "error": LLMCircuitOpen("open")},
              "c": {"step": "gleaning", "returned": 1, "error": LLMInterrupted("stop")},
              "d": {"step": "first_call"},                                   # still running
              "e": {"step": "save", "returned": 1, "done": True}}             # finished; f never started
    out = failures.cut_short(units, traces, breaker=(LLMCircuitOpen, LLMInterrupted), rejected=LLMInputRejected)
    assert out["failed_units"] == 1 and out["failures"]["first_call"] == 1
    assert out["cut_off"] == {"breaker": 2, "running": 1, "not_started": 1}
    # both phases pass the stop along with the open breaker (the race is hard to stage, the wiring is not)
    from pathlib import Path
    import kb_pipeline.graph.build as gb
    assert Path(gb.__file__).read_text(encoding="utf-8").count("breaker=(LLMCircuitOpen, LLMInterrupted)") == 2


# ── zero tolerance (user decision 2026-11-26) ──
# No failed, rejected or known-incomplete unit is published any more: the phase fails, the previous graph version
# keeps serving search, and a rerun only asks the units that are not done. KB_GRAPH_FACTS_PARTIAL_OK no longer
# accepts a partial release.

def counting(transport, marker):
    """Wrap a transport and count the model calls whose prompt carries marker."""
    seen = {"calls": 0}

    def chat(spec, messages, **kw):
        if marker in str(messages[0]["content"]):
            seen["calls"] += 1
        return transport(spec, messages, **kw)
    return chat, seen


def live_version(run):
    """The graph version search is served from: the vector aliases and the last successful build record."""
    aliases = {a.alias_name: a.collection_name for a in run.qdrant.get_aliases().aliases}
    with db.connect(run.settings.state_db) as con:
        row = db.latest_successful_graph_build(con, run.source.kb_id)
    versions = {name.rsplit("__", 1)[-1] for name in aliases.values()}
    return (str(row["graph_version"]) if row is not None else None), versions


def test_one_failed_unit_in_thirty_stops_the_build(tmp_path, monkeypatch):
    """1 of 30 is 3.3%: inside the old 5% margin the build published without that unit's entities."""
    docs = [(f"ok{i}", f"Okay Corp item {i}. MARK-OK", 20) for i in range(29)] + [("first", "Okay Corp is late. MARK-FIRST", 20)]
    run, record = build_env(tmp_path, monkeypatch, docs, entity_transport({"MARK-FIRST": {"first": DOWN}}))
    err = run()
    assert isinstance(err, RuntimeError) and "Entity extraction failed for 1/30 units;" in str(err)
    assert "over 5%" not in str(err)
    status, manifest = record()
    assert status == "failed" and manifest["extract"]["failed_units"] == 1


def test_a_rejected_unit_stops_the_phase_at_once(tmp_path, monkeypatch):
    """A provider rejection used to be left out of the failures; the same input gets the same answer, so the phase
    fails without spending its retries on it."""
    from kb_pipeline.graph.build import GraphUnitsRejected

    chat, seen = counting(entity_transport({"MARK-REJ": {"first": LLMInputRejected("Content Exists Risk")}}), "MARK-REJ")
    docs = [("ok", "Okay Corp makes parts. MARK-OK", 20), ("rej", "Okay Corp and Acme. MARK-REJ", 20)]
    run, record = build_env(tmp_path, monkeypatch, docs, chat)
    err = run()
    assert isinstance(err, GraphUnitsRejected) and "rejected 1/2 units" in str(err)
    assert "Choose another model for this knowledge base" in str(err)
    assert seen["calls"] == 1                         # neither the client nor the phase asked again
    status, manifest = record()
    assert status == "failed" and manifest["extract"]["rejected_units"] == 1 and manifest["extract"]["aborted"] is True


def test_an_extraction_still_cut_off_is_not_published_and_is_asked_again(tmp_path, monkeypatch):
    script = {"MARK-CUT": {"first": (ent("Okay Corp"), True), "doubled": (ent("Okay Corp", "Acme Corp"), True)}}
    chat, seen = counting(entity_transport(script), "MARK-CUT")
    ok_chat, ok_seen = counting(chat, "MARK-OK")
    docs = [("ok", "Okay Corp makes parts. MARK-OK", 20), ("cut", "Okay Corp and Acme Corp. MARK-CUT", 20)]
    run, record = build_env(tmp_path, monkeypatch, docs, ok_chat)
    err = run()
    assert isinstance(err, RuntimeError) and "Entity extraction is incomplete for 1/2 units" in str(err)
    status, manifest = record()
    assert status == "failed" and len(manifest["extract"]["incomplete_unit_ids"]) == 1
    asked, ok_asked = seen["calls"], ok_seen["calls"]
    assert asked >= 4                                 # first + doubled, in both attempts of the phase: a cut-off reply is not cached
    # the model now answers in full: the next build asks the cut-off unit again and reuses the complete one
    script["MARK-CUT"] = {"first": ent("Okay Corp", "Acme Corp") + DONE}
    assert run("v2") is None
    assert seen["calls"] > asked and ok_seen["calls"] == ok_asked
    status, manifest = record()
    assert status == "done" and manifest["extract"]["incomplete_unit_ids"] == []


def test_partial_facts_stop_the_build_even_with_the_old_switch_set(tmp_path, monkeypatch):
    """Codex's check on 2026-11-26: with KB_GRAPH_FACTS_PARTIAL_OK=1 the same failing unit used to pass."""
    from kb_pipeline.graph import facts as facts_mod

    monkeypatch.setenv("KB_GRAPH_FACTS_PARTIAL_OK", "1")
    long_text = "Okay Corp F-HALF LEFT " + "alpha " * 60 + "\n\nRIGHT F-HALF " + "omega " * 60
    script = {"F-HALF": {"first": (facts_json("Okay Corp", cut=True), True),
                         "doubled": (facts_json("Okay Corp", "Acme", cut=True), True),
                         "left": facts_json("Okay Corp"), "right": (facts_json("Acme", cut=True), True)}}
    monkeypatch.setattr(facts_mod, "wants_facts", lambda u, kind=None: True)
    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp sells 10 units. F-OK", 20), ("half", long_text, 200)],
                            facts_transport(script))
    err = run()
    assert isinstance(err, RuntimeError) and "Structured facts are incomplete for 1 units" in str(err)
    status, manifest = record()
    assert status == "failed"
    assert manifest["facts"]["partial_ok_ignored"] is True and manifest["facts"]["partial_units_total"] == 1
    # a failed unit is refused the same way with the switch set
    script["F-HALF"] = {"first": DOWN}
    err = run("v2")
    assert isinstance(err, RuntimeError) and "Structured facts failed for 1 units" in str(err)


def test_a_rejected_fact_unit_stops_the_phase_at_once(tmp_path, monkeypatch):
    from kb_pipeline.graph import facts as facts_mod
    from kb_pipeline.graph.build import GraphUnitsRejected

    monkeypatch.setattr(facts_mod, "wants_facts", lambda u, kind=None: True)
    chat, seen = counting(facts_transport({"F-REJ": {"first": LLMInputRejected("Content Exists Risk")}}), "F-REJ")
    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp sells 10 units. F-OK", 20),
                                                    ("rej", "Okay Corp revenue 10. F-REJ", 20)], chat)
    entity_calls = seen["calls"]
    err = run()
    assert isinstance(err, GraphUnitsRejected) and err.args[0].startswith("Structured facts: the model provider rejected 1/")
    status, manifest = record()
    assert status == "failed" and manifest["facts"]["rejected_units"] == 1
    # the unit's entity calls succeed; its fact call was made once, not once per phase attempt
    assert seen["calls"] - entity_calls <= 3


def test_the_previous_version_keeps_serving_after_a_failed_full_build_and_a_failed_append(tmp_path, monkeypatch):
    script: dict = {}
    run, record = build_env(tmp_path, monkeypatch, [("ok", "Okay Corp makes parts. MARK-OK", 20)], entity_transport(script))
    assert run("v1") is None
    assert live_version(run) == ("v1", {"v1"})
    # a full rebuild with one failing unit
    run.add_doc("late", "Okay Corp is late. MARK-LATE", 20)
    script["MARK-LATE"] = {"first": DOWN}
    assert isinstance(run("v2"), RuntimeError)
    assert record()[0] == "failed" and live_version(run) == ("v1", {"v1"})
    # an append whose new document fails
    err = run("v3", incremental=True)
    assert isinstance(err, RuntimeError) and "Entity extraction failed for 1/" in str(err)
    assert record()[0] == "failed" and live_version(run) == ("v1", {"v1"})
    # once the unit answers, the append publishes
    script.pop("MARK-LATE")
    assert run("v4", incremental=True) is None
    assert live_version(run) == ("v4", {"v4"})


def test_the_facts_gate_reads_no_switch():
    from kb_pipeline.graph.build import GraphUnitsRejected, facts_phase_gate
    from kb_pipeline.graph.llm import LLMMalformedResponse

    facts_phase_gate([])
    with pytest.raises(RuntimeError, match="incomplete for 1 units"):
        facts_phase_gate([], incomplete=["u-9"])
    failed = [(NS(unit_id="u-1"), LLMMalformedResponse("x")), (NS(unit_id="u-2"), RuntimeError("boom"))]
    with pytest.raises(RuntimeError, match="failed for 2 units.*u-1, u-2"):
        facts_phase_gate(failed)
    with pytest.raises(GraphUnitsRejected):
        facts_phase_gate(failed + [(NS(unit_id="u-3", rel_path="a.pdf"), LLMInputRejected("risk"))])
    import inspect
    assert "partial_ok" not in inspect.signature(facts_phase_gate).parameters
