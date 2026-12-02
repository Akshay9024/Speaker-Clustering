"""Stateless HTTP workers backed by a shared host-local analysis queue."""

from __future__ import annotations

import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import Message

from app.infer import ffmpeg_executable
from app.jobs import JobStore, QueueFull
from app.settings import WebSettings

_STATIC = Path(__file__).parent / "static"
_UPLOAD_CHUNK = 1024 * 1024
_BODY_OVERHEAD = 64 * 1024
_SIZE_ERROR = "The upload exceeds the server's file-size limit. Choose a smaller file."


def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    size = 0
    with destination.open("wb") as out:
        while chunk := upload.file.read(_UPLOAD_CHUNK):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(413, _SIZE_ERROR)
            out.write(chunk)
    if not size:
        raise HTTPException(400, "The file is empty. Choose a recording with audio.")


async def diarize(request: Request) -> JSONResponse:
    """Save a bounded upload, then publish it atomically to the shared queue."""
    state = request.app.state
    settings: WebSettings = state.settings
    ready = await run_in_threadpool(state.store.readiness)
    if not ready["ok"]:
        return JSONResponse({"detail": "The analysis service is not ready."}, status_code=503)
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            length = int(content_length)
        except ValueError:
            return JSONResponse({"detail": "Invalid upload length."}, status_code=400)
        if length < 0:
            return JSONResponse({"detail": "Invalid upload length."}, status_code=400)
        if length > settings.max_upload_bytes + _BODY_OVERHEAD:
            return JSONResponse({"detail": _SIZE_ERROR}, status_code=413)

    received = 0

    async def limited_receive() -> Message:
        nonlocal received
        message = await request.receive()
        if message["type"] == "http.request":
            received += len(message.get("body", b""))
            if received > settings.max_upload_bytes + _BODY_OVERHEAD:
                # The multipart parser closes its spool files for this exception.
                raise MultiPartException(_SIZE_ERROR)
        return message

    bounded_request = Request(request.scope, receive=limited_receive)
    directory = None
    job_id = None
    accepted = False
    try:
        async with bounded_request.form(max_files=1, max_fields=0) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile) or not upload.filename:
                raise HTTPException(400, "Choose an audio file or record from your microphone.")
            if upload.size is not None and upload.size > settings.max_upload_bytes:
                raise HTTPException(413, _SIZE_ERROR)
            job_id = uuid.uuid4().hex
            directory = Path(tempfile.mkdtemp(prefix="spk_upload_", dir=state.store.uploads))
            suffix = Path(upload.filename.replace("\\", "/")).suffix[:16]
            destination = directory / f"audio{suffix}"
            await run_in_threadpool(_save_upload, upload, destination, settings.max_upload_bytes)
        await run_in_threadpool(state.store.enqueue, job_id, destination)
        accepted = True
        return JSONResponse(
            {"job_id": job_id, "status": "queued"}, status_code=202,
            headers={"Cache-Control": "no-store"},
        )
    except HTTPException as exc:
        code = 413 if exc.detail == _SIZE_ERROR else exc.status_code
        return JSONResponse({"detail": exc.detail}, status_code=code)
    except QueueFull as exc:
        return JSONResponse({"detail": str(exc)}, status_code=429)
    finally:
        if not accepted and directory is not None:
            # A disconnect after commit must not delete a file the GPU worker owns.
            registered = await run_in_threadpool(state.store.get, job_id) if job_id else None
            if registered is None:
                shutil.rmtree(directory)


async def job_status(request: Request) -> JSONResponse:
    """Return a snapshot of a queued, running or completed job."""
    state = request.app.state
    job_id = request.path_params["job_id"]
    job = await run_in_threadpool(state.store.get, job_id)
    if job is None:
        return JSONResponse({"detail": "This job is unknown or has expired."}, status_code=404)
    return JSONResponse(job.payload(), headers={"Cache-Control": "no-store"})


async def healthz(request: Request) -> JSONResponse:
    """Expose readiness and the actual input limits to the browser."""
    ready = await run_in_threadpool(request.app.state.store.readiness)
    settings: WebSettings = request.app.state.settings
    return JSONResponse(
        {
            **ready,
            "detail": (
                "The analysis service is ready." if ready["ok"] else
                "The analysis service is starting. Please wait a moment."
                if ready["status"] == "loading" else
                "Audio analysis is currently unavailable. Check the server setup and restart the service."
            ),
            "max_upload_bytes": settings.max_upload_bytes,
            "max_duration_sec": settings.max_duration_sec,
            "ffmpeg_available": ffmpeg_executable() is not None,
        },
        status_code=200 if ready["ok"] else 503,
        headers={"Cache-Control": "no-store"},
    )


async def index(request: Request) -> FileResponse:
    """Serve the application shell without caching an outdated UI."""
    return FileResponse(_STATIC / "index.html", headers={"Cache-Control": "no-cache"})


def create_app(settings: WebSettings | None = None) -> Starlette:
    """Create an HTTP worker; models are owned by app.worker in a separate process."""
    settings = settings or WebSettings.from_env()
    store = JobStore(settings)

    @asynccontextmanager
    async def lifespan(application: Starlette) -> AsyncIterator[None]:
        await run_in_threadpool(store.initialize)
        yield

    application = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/", index),
            Route("/diarize", diarize, methods=["POST"]),
            Route("/jobs/{job_id}", job_status),
            Route("/healthz", healthz),
            Mount("/static", app=StaticFiles(directory=_STATIC), name="static"),
        ],
    )
    application.state.settings = settings
    application.state.store = store
    return application


app = create_app()
