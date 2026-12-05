"""A failed picture description is recorded as its kind (status code, timeout, exception type, unreadable or cut-off
answer) in every place it reaches: the worker's output, the block, the job record, the failure record, the job
events and the console. Never the service's own message, which can repeat credentials or the text that was sent."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pytest

from kb_pipeline.models import ParsedBlock
from kb_pipeline.parsers import image_file
from kb_pipeline.parsers.visual_blocks import vlm_failure_reasons, vlm_failure_summary
from kb_pipeline.vision import vlm

SECRET = "sk-FAKE-0123456789abcdef"
SOURCE = "第三季度营收一千二百三十四万元"          # stands for document text a service may echo back


class StatusError(Exception):
    def __init__(self, status: int):
        super().__init__(f"Error code: {status} - {{'error': {{'message': 'Incorrect API key provided: {SECRET} echo {SOURCE}'}}}}")
        self.status_code = status


def leaked(*texts) -> bool:
    return any(SECRET in str(t) or SOURCE in str(t) for t in texts)


@pytest.mark.parametrize("exc,kind", [
    (StatusError(401), "HTTP 401"),
    (StatusError(503), "HTTP 503"),
    (TimeoutError("read timed out"), "timeout"),
    (type("APITimeoutError", (Exception,), {})("x"), "timeout"),
    (ValueError("bad json " + SECRET), "ValueError"),
])
def test_the_kind_of_a_failure_carries_no_message(exc, kind):
    assert vlm.vlm_error_kind(exc) == kind
    assert SECRET not in vlm.vlm_error_kind(exc)


def test_a_failed_request_is_recorded_and_printed_as_its_kind_only(tmp_path):
    picture = tmp_path / "a.png"
    picture.write_bytes(b"\x89PNG fake")
    out = io.StringIO()
    with mock.patch.object(vlm, "caption_image", side_effect=StatusError(401)), contextlib.redirect_stdout(out):
        results = vlm.caption_images_parallel([("b1", picture, "p", None)], base_url="http://x", api_key="", model_id="m")
    assert results["b1"]["error"] == "HTTP 401"
    assert "caption failed" in out.getvalue() and "HTTP 401" in out.getvalue()
    assert not leaked(json.dumps(results, ensure_ascii=False), out.getvalue())


def test_an_unreachable_service_stops_the_run_with_its_kind_only(tmp_path):
    from kb_pipeline.parsers.errors import ServiceUnreachable, service_unreachable

    picture = tmp_path / "a.png"
    picture.write_bytes(b"\x89PNG fake")
    out = io.StringIO()
    with mock.patch.object(vlm, "caption_image", side_effect=httpx.ConnectError(f"refused {SECRET} {SOURCE}")), \
            contextlib.redirect_stdout(out), pytest.raises(ServiceUnreachable) as err:
        vlm.caption_images_parallel([("b1", picture, "p", None)], base_url="http://x", api_key="", model_id="m")
    assert str(err.value) == "picture model unreachable: ConnectError"
    assert service_unreachable(err.value)                     # the worker still defers the job instead of failing it
    assert not leaked(repr(err.value), out.getvalue())


def visual(block_id: str, kind: str | None) -> ParsedBlock:
    block = ParsedBlock(parser="t", parser_profile="t", doc_type="pdf", block_type="image", text="", block_id=block_id,
                        visual_ref="/x.png", metadata={})
    block.metadata["vlm_status"] = "failed" if kind else "success"
    if kind:
        block.metadata["vlm_error"] = kind
    return block


def test_the_job_names_the_kinds_most_frequent_first_and_the_counts_stay_as_they_were():
    blocks = [visual("a", "HTTP 401"), visual("b", "timeout"), visual("c", "HTTP 401"), visual("d", None)]
    assert vlm_failure_summary(blocks) == {"visual_blocks": 4, "vlm_failed": 3}
    assert vlm_failure_reasons(blocks) == "HTTP 401 ×2, timeout ×1"
    many = [visual(str(i), f"HTTP 50{i}") for i in range(5)]
    assert vlm_failure_reasons(many).endswith(", …") and vlm_failure_reasons(many).count("×") == 3
    assert vlm_failure_reasons([visual("x", None)]) == ""


def test_a_standalone_picture_reports_the_kind_not_the_service_message(tmp_path):
    from PIL import Image

    picture = tmp_path / "scan.png"
    Image.new("RGB", (64, 48), "white").save(picture)

    def fail(blocks, **kw):
        for b in blocks:
            b.metadata.update(vlm_status="failed", vlm_error="HTTP 401")
        return blocks

    with mock.patch.object(image_file, "enrich_blocks_with_vlm", fail), pytest.raises(RuntimeError) as err:
        image_file.parse_image_file(path=picture, cache_dir=tmp_path / "cache", vlm_base_url="http://x", vlm_api_key="",
                                    vlm_model_id="m", vlm_concurrency=1)
    assert str(err.value) == "VLM caption failed for image file scan.png: HTTP 401"


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_the_console_translates_the_reasons_also_inside_the_exception_wrapper(lang):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js needed to run the console's translation table")
    script = r"""
const fs = require('fs'), vm = require('vm');
const [file, lang, raw] = process.argv.slice(1);
const c = vm.createContext({localStorage: {getItem: () => lang}, module: {exports: {}}});
vm.runInContext(fs.readFileSync(file, 'utf8'), c);
const t = vm.runInContext(lang === 'zh' ? 'translateZh' : 'translate', c);
console.log(JSON.stringify(JSON.parse(raw).map(s => t(s))));
"""
    tail = "; this parse was not stored so that no document is left without image descriptions"
    texts = [f"RuntimeError('VLM description failed for 2/3 images (HTTP 401 ×1, answer could not be read ×1){tail}')",
             f"VLM description failed for 2/3 images{tail}",
             "RuntimeError('VLM caption failed for image file scan.png: timeout')"]
    i18n = Path(__file__).resolve().parents[1] / "kb_server/static/i18n.js"
    out = json.loads(subprocess.run([node, "-e", script, str(i18n), lang, json.dumps(texts)], check=True,
                                    capture_output=True, text=True).stdout)
    if lang == "en":
        assert out == texts
    else:
        assert out == ["RuntimeError('VLM 描述失败 2/3 张(HTTP 401 ×1、回答无法读取 ×1),本次解析不入库以免留下没有图片描述的文档')",
                       "VLM 描述失败 2/3 张,本次解析不入库以免留下没有图片描述的文档",
                       "RuntimeError('图片文件 scan.png 的 VLM 描述失败:超时')"]


# ── The whole road: a real worker run of a notebook with two pictures and of a standalone picture ─────────────────

def _png(path: Path) -> bytes:
    from PIL import Image

    Image.new("RGB", (64, 48), "white").save(path)
    return path.read_bytes()


def _worker_run(tmp_path: Path, filename: str, caption):
    """Enrol a library with one file, register a picture model, queue the file and let the real worker run it with
    caption_image replaced by `caption`. Returns what the run left behind and printed."""
    import base64

    from kb_pipeline import db, discovery
    from kb_pipeline.localfs.scanner import list_source_files
    from kb_pipeline.pipeline import parse_job as pj, worker as worker_mod
    from kb_pipeline.pipeline.scheduler import schedule_file
    from kb_pipeline.storage import standard
    from kb_pipeline.vector.layout import VectorLayout

    lib = tmp_path / "mirror" / "库A"
    lib.mkdir(parents=True)
    picture = _png(tmp_path / "p.png")
    if filename.endswith(".png"):
        (lib / filename).write_bytes(picture)
    else:
        outs = [{"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(picture).decode()}}] * 2
        (lib / filename).write_text(json.dumps({"cells": [{"cell_type": "code", "execution_count": 1, "metadata": {},
                                                           "source": ["plot()"], "outputs": outs}],
                                                "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
    state = tmp_path / "s.db"
    db.init_db(state)
    with db.connect(state) as con:
        src, _ = discovery.enroll(con, tmp_path / "mirror", "库A")
        db.upsert_llm(con, name="fake-vlm", base_url="http://127.0.0.1:9/v1", api_key="", model_id="fake", multimodal=True)
        cfg = json.loads(con.execute("SELECT config_json FROM kb_sources WHERE kb_id=?", (src.kb_id,)).fetchone()[0] or "{}")
        con.execute("UPDATE kb_sources SET config_json=? WHERE kb_id=?", (json.dumps({**cfg, "vlm_model": "fake-vlm"}), src.kb_id))
        con.commit()
    [file] = list_source_files(discovery.enrolled_sources(state, tmp_path / "mirror")[src.kb_id])
    settings = SimpleNamespace(
        state_db=state, mirror_root=tmp_path / "mirror", cache_dir=tmp_path / "cache", sources={}, max_file_bytes=0,
        vlm_failure_retry_ratio=0.001, vlm_temperature=0.1, vlm_top_p=0.8, vlm_max_tokens=256, vlm_structured_output=True,
        mineru_url="http://127.0.0.1:9", mineru_timeout_seconds=5, embedding_base_url="http://e", embedding_api_key="",
        embedding_model_id="emb", embedding_dim=4, embedding_batch=8, embedding_retry=1, embedding_sleep_seconds=0.0,
        qdrant_url="http://q", qdrant_api_key="", qdrant_upsert_max_bytes=1 << 20, vector_layout=VectorLayout(4, 4),
        opensearch_url="http://o", parse_enabled=True, parse_job_lease_seconds=600, metadata_job_lease_seconds=600,
        job_max_retries=2, job_retry_base_seconds=300, job_retry_max_seconds=3600, visual_embedding_enabled=False,
        image_max_pixels=1_000_000)
    blocks_seen = []
    real = pj._parse_blocks

    def keep(*a, **kw):
        blocks_seen.extend(real(*a, **kw))
        return blocks_seen

    out = io.StringIO()
    with db.connect(state) as con:
        _, job_id = schedule_file(con, ingest_run_id="r1", file=file, current_seen_file_keys=set(), current_checksum_counts={})
        con.commit()
        with mock.patch.object(pj, "_parse_blocks", keep), mock.patch.object(standard, "vector_client", lambda *a, **k: object()), \
                mock.patch.object(vlm, "caption_image", caption), contextlib.redirect_stdout(out):
            result = worker_mod.run_once(con, settings=settings)
        job = con.execute("SELECT status, error FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        failures = [r[0] for r in con.execute("SELECT error_message FROM failures WHERE job_id=?", (job_id,))]
        events = [r[0] for r in con.execute("SELECT text FROM job_events WHERE job_id=?", (job_id,))]
    return SimpleNamespace(result=result, status=job[0], error=job[1] or "", failures=failures, events=events,
                           blocks=[b.metadata for b in blocks_seen], stdout=out.getvalue())


def _unreadable(**kw):
    return {**vlm.EMPTY_RESULT, "error": "answer could not be read"}


@pytest.mark.parametrize("filename", ["notebook.ipynb", "scan.png"])
@pytest.mark.parametrize("caption,kind,outcome", [
    (mock.Mock(side_effect=StatusError(400)), "HTTP 400", "retry"),
    (mock.Mock(side_effect=StatusError(401)), "HTTP 401", "retry"),
    (_unreadable, "answer could not be read", "retry"),
    (mock.Mock(side_effect=httpx.ConnectError(f"refused {SECRET} {SOURCE}")), "ConnectError", "deferred"),
])
def test_no_place_the_failure_reaches_holds_the_service_text(tmp_path, capfd, filename, caption, kind, outcome):
    run = _worker_run(tmp_path, filename, caption)
    captured = capfd.readouterr()
    assert run.result.startswith(outcome + ":"), run.result
    assert kind in run.error
    assert not leaked(run.stdout, captured.out, captured.err, run.result, run.error, *run.failures, *run.events,
                      json.dumps(run.blocks, ensure_ascii=False, default=str))
    if outcome == "retry":
        assert run.failures and all(kind in f for f in run.failures)       # the full failure text, traceback included
