# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training-client API and server-rendered job views."""

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException

from ..config import MAX_SOURCE_BYTES, Settings
from ..proc import ScopeError
from ..runner.pipeline import artifact_file
from ..schema import Outcome
from ..service import Service
from .docs import HELP, render_help

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Jinja2Templates(directory=ROOT / "templates")
ROUTER = APIRouter()
LIMIT = 50
LOGS = {"compile.log", "evaluate.log"}
MAX_MULTIPART_BYTES = MAX_SOURCE_BYTES + 64 * 1024


def _utc(value: float | None) -> str:
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC") if value else "—"


TEMPLATES.env.filters["utc"] = _utc


def _job_row(service: Service, job_id: str, *, include_result: bool = False) -> dict:
    job = service.store.get(job_id, include_result=include_result)
    if job is None:
        raise HTTPException(404, "任务不存在")
    return job


def _limited_request(request: Request) -> Request:
    size = 0

    async def receive():
        nonlocal size
        message = await request.receive()
        size += len(message.get("body", b""))
        if size > MAX_MULTIPART_BYTES:
            # Let the multipart parser close its partially written temporary files.
            raise MultiPartException("上传超过大小限制")
        return message

    length = request.headers.get("content-length")
    if length and length.isdecimal() and int(length) > MAX_MULTIPART_BYTES:
        raise HTTPException(413, "上传超过大小限制")
    return Request(request.scope, receive)


async def _upload(request: Request) -> tuple[str, str, str]:
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(415, "请求必须使用 multipart/form-data")
    request = _limited_request(request)
    async with request.form(max_files=1, max_fields=4, max_part_size=4096) as form:
        files = form.getlist("files")
        if len(files) != 1 or not isinstance(files[0], UploadFile):
            raise HTTPException(422, "files 必须包含一个文本文件")
        upload = files[0]
        filename = _filename(upload.filename or "")
        if form.get("mode", "evaluate") != "evaluate":
            raise HTTPException(422, "仅支持 evaluate")
        alias = form.get("alias", "")
        if not isinstance(alias, str) or len(alias) > 160:
            raise HTTPException(422, "alias 最长 160 字符")
        data = await upload.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise HTTPException(413, "源码文件超过 1 MiB")
        try:
            return filename, alias.strip(), data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(422, "源码文件必须是 UTF-8 文本") from exc


def _filename(name: str) -> str:
    if len(name) > 256 or not name.endswith(".txt") or any(c in name for c in "/\\\r\n\0"):
        raise HTTPException(422, "文件名必须是 .txt 文件名")
    return name


def _download_path(root: Path, rel_path: str) -> Path:
    if rel_path.startswith("reports/") or rel_path in {f"logs/{name}" for name in LOGS}:
        path = artifact_file(root, rel_path)
    else:
        path = None
    if path is None:
        raise HTTPException(404, "产物不存在")
    return path


def _artifact_links(job_id: str, names: list[str]) -> list[dict]:
    return [dict(path=path, url=f"/download/{job_id}/{quote(path)}") for path in names]


def create_app(service: Service | None = None) -> FastAPI:
    if service is None:
        service = Service(Settings.from_env())

    @asynccontextmanager
    async def lifespan(_app):
        service.start()
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="AscendC 评测服务", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    app.state.service = service
    app.include_router(ROUTER)
    return app


def _service(request: Request) -> Service:
    return request.app.state.service


CurrentService = Annotated[Service, Depends(_service)]


@ROUTER.post("/api/v1/submit", status_code=202)
async def submit(request: Request, service: CurrentService):
    job_id, alias = await _submit(request, service)
    return {
        "submission_id": job_id, "alias": alias, "mode": "evaluate", "device_id": -1,
        "jobs": [dict(job_id=job_id, status_url=f"/api/v1/jobs/{job_id}", report_url=f"/report/{job_id}")],
    }


async def _submit(request: Request, service: Service) -> tuple[str, str]:
    filename, alias, source = await _upload(request)
    try:
        job_id = await run_in_threadpool(service.submit, filename, alias, source)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return job_id, alias


@ROUTER.post("/api/v1/precheck")
async def precheck(request: Request, service: CurrentService):
    filename, _, source = await _upload(request)
    checked = await run_in_threadpool(service.harness.precheck, source, filename)
    if isinstance(checked, Outcome):
        details = dict(ok=False, op=checked.op, verdict=checked.verdict,
                       summary=checked.summary, violations=checked.violations)
    else:
        details = dict(ok=True, op=checked.source.op_name, verdict=None, violations=[])
    return {"results": [details], "submittable": int(details["ok"]), "total": 1}


@ROUTER.get("/api/v1/jobs/{job_id}")
def status(job_id: str, service: CurrentService):
    return _job_row(service, job_id)


@ROUTER.get("/api/v1/jobs/{job_id}/result")
def result(job_id: str, service: CurrentService):
    job = _job_row(service, job_id, include_result=True)
    if not job["terminal"]:
        raise HTTPException(409, "任务尚未完成")
    payload = json.loads(job.pop("result"))
    return {"job": job, "result": payload}


@ROUTER.delete("/api/v1/jobs/{job_id}")
def cancel(job_id: str, service: CurrentService):
    try:
        if not service.cancel(job_id):
            raise HTTPException(404, "任务不存在")
    except ScopeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"deleted": job_id}


@ROUTER.get("/api/v1/jobs/{job_id}/harness-report")
def harness_report(job_id: str, service: CurrentService):
    raw = result(job_id, service)["result"]["raw"]
    if raw is None:
        raise HTTPException(404, "本任务没有正式报告")
    return raw


@ROUTER.get("/api/v1/jobs/{job_id}/artifacts")
def job_artifacts(job_id: str, service: CurrentService):
    row = _job_row(service, job_id, include_result=True)
    paths = _published_paths(row, json.loads(row["result"]) if row["terminal"] else None)
    return {"job_id": job_id, "artifacts": _artifact_links(job_id, paths)}


def _published_paths(job: dict, payload: dict | None) -> list[str]:
    if payload is None or job["status"] == "cleanup_failed":
        return []
    return payload.get("artifact_paths", [])


@ROUTER.get("/download/{job_id}/{rel_path:path}")
def download(job_id: str, rel_path: str, service: CurrentService):
    job = _job_row(service, job_id, include_result=True)
    payload = json.loads(job["result"]) if job["terminal"] else None
    if PurePosixPath(rel_path).parts[:1] == ("reports",) and rel_path not in _published_paths(job, payload):
        raise HTTPException(404, "产物不存在")
    path = _download_path(service.job(job_id).root, rel_path)
    if path.name in LOGS and PurePosixPath(rel_path).parts[0] == "logs":
        return FileResponse(path, media_type="text/plain", headers={"X-Content-Type-Options": "nosniff"})
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")




@ROUTER.get("/api/v1/help", response_class=PlainTextResponse)
def markdown():
    return PlainTextResponse(HELP, media_type="text/markdown")


@ROUTER.get("/help", response_class=HTMLResponse)
def help_page(request: Request):
    return TEMPLATES.TemplateResponse(request, "help.html", {"doc": render_help()})


@ROUTER.get("/", response_class=HTMLResponse)
def home(request: Request):
    return upload_page(request)


@ROUTER.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request):
    return TEMPLATES.TemplateResponse(request, "upload.html")


@ROUTER.post("/upload")
async def upload_form(request: Request, service: CurrentService):
    try:
        job_id, _ = await _submit(request, service)
    except HTTPException as exc:
        return TEMPLATES.TemplateResponse(
            request, "upload.html", {"error": exc.detail}, status_code=exc.status_code,
        )
    return RedirectResponse(f"/report/{job_id}", status_code=303)


@ROUTER.get("/jobs", response_class=HTMLResponse)
def history(request: Request, service: CurrentService, page: int = Query(1, ge=1, le=100_000)):
    return _history_page(request, service, page)


@ROUTER.get("/jobs/{job_id}", response_class=HTMLResponse)
@ROUTER.get("/report/{job_id}", response_class=HTMLResponse)
def report(request: Request, job_id: str, service: CurrentService):
    job = _job_row(service, job_id, include_result=True)
    result_payload = json.loads(job.pop("result")) if job["terminal"] else None
    task = service.job(job_id)
    paths = _published_paths(job, result_payload)
    logs = [path for path in sorted(LOGS) if (task.root / "logs" / path).is_file()]
    return TEMPLATES.TemplateResponse(request, "report.html", {
        "job": job, "result": result_payload, "artifacts": _artifact_links(job_id, paths), "logs": logs,
    })


@ROUTER.get("/api/v1/experiments/compare")
def compare_api(service: CurrentService, left: str = Query(max_length=160), right: str = Query(max_length=160)):
    return {"left": left, "right": right, "operators": service.store.compare(left, right)}


@ROUTER.get("/experiments/compare", response_class=HTMLResponse)
def compare(
    request: Request,
    service: CurrentService,
    left: str = Query("", max_length=160),
    right: str = Query("", max_length=160),
):
    pairs = service.store.compare(left, right) if left and right else []
    return TEMPLATES.TemplateResponse(request, "compare.html", {"left": left, "right": right, "pairs": pairs})


def _history_page(request: Request, service: Service, page: int):
    rows = service.store.history((page - 1) * LIMIT, LIMIT + 1)
    return TEMPLATES.TemplateResponse(
        request, "jobs.html", {"rows": rows[:LIMIT], "page": page, "has_more": len(rows) > LIMIT},
    )
