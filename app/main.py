from __future__ import annotations

import hmac
import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import Settings
from app.db import Database, now_ms
from app.separator import read_system_resources
from app.stems import (
    JSON_MEDIA_TYPE,
    M4A_MEDIA_TYPE,
    StemManager,
    validate_stem_key,
)

APP_VERSION = "0.1.0"


class RecordIn(BaseModel):
    record_id: str = Field(min_length=1, max_length=128)
    updated_at: int = Field(ge=0)
    song_key: str = Field(default="", max_length=256)
    title: str = Field(default="", max_length=512)
    artist: str = Field(default="", max_length=512)
    album: str = Field(default="", max_length=512)
    total_score: float = Field(default=0.0, ge=0)
    pitch_score: float = Field(default=0.0, ge=0)
    rhythm_score: float = Field(default=0.0, ge=0)
    grade: str = Field(default="", max_length=32)
    duration_ms: int = Field(default=0, ge=0)
    device_name: str = Field(default="", max_length=128)
    device_os: str = Field(default="", max_length=64)
    sung_at: int = Field(default=0, ge=0)


class LatencyProfileIn(BaseModel):
    device_os: str = Field(default="", max_length=64)
    device_name: str = Field(default="", max_length=128)
    transport: str = Field(default="", max_length=64)
    latency_ms: int = Field(ge=0, le=60_000)
    calibrated_by: str = Field(default="", max_length=128)


class StemCheckIn(BaseModel):
    stem_key: str = Field(min_length=1, max_length=128)


class StagingCommitIn(BaseModel):
    song_key: str = Field(default="", max_length=256)
    duration_sec: int = Field(default=0, ge=0)
    model: str = Field(default="client_upload", max_length=64)


class PlaylistItemIn(BaseModel):
    song_key: str = Field(min_length=1, max_length=256)
    stem_key: str = Field(min_length=1, max_length=128)
    title: str = Field(max_length=512)
    artist: str = Field(max_length=512)
    album: str = Field(default="", max_length=512)
    cover_url: str = Field(default="", max_length=1024)
    duration_ms: int = Field(default=0, ge=0)
    track_json: str = Field(default="{}")
    added_at: int | None = Field(default=None, ge=0)
    updated_at: int | None = Field(default=None, ge=0)


def _stem_manager(request: Request) -> StemManager:
    return request.app.state.ai_engine


def _bad_stem_key(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


def require_auth(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    settings: Settings = request.app.state.settings
    scheme, _, token = (authorization or "").partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise _unauthorized()
    if not hmac.compare_digest(token.encode("utf-8"), settings.api_token.encode("utf-8")):
        raise _unauthorized()


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )


router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])


@router.get("/health")
def health(request: Request) -> dict:
    settings: Settings = request.app.state.settings
    stats = request.app.state.db.get_stats()
    resources = read_system_resources()
    return {
        "ok": True,
        "version": APP_VERSION,
        "model": settings.ai_model,
        "cache_used_bytes": stats["cache_used_bytes"],
        "max_cache_bytes": settings.max_cache_bytes,
        "record_count": stats["record_count"],
        "cpu_count": resources["cpu_count"],
        "load_1m": resources["load_1m"],
        "mem_available_mb": resources["mem_available_mb"],
    }


@router.get("/records")
def get_records(
    request: Request,
    since: int = Query(default=0, ge=0),
    song_key: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=1000),
) -> dict:
    records = request.app.state.db.list_records(
        since=since,
        song_key=song_key,
        limit=limit,
    )
    return {"server_time": now_ms(), "records": records}


@router.post("/records")
def post_record(payload: RecordIn, request: Request) -> dict:
    applied, record = request.app.state.db.upsert_record(payload.model_dump())
    return {"ok": True, "applied": applied, "record": record}


@router.delete("/records/{record_id}")
def delete_record(record_id: str, request: Request) -> dict:
    record = request.app.state.db.soft_delete_record(record_id)
    return {"ok": True, "record": record}


@router.get("/playlist")
def get_playlist(request: Request, since: int = Query(default=0, ge=0)) -> dict:
    items = request.app.state.db.list_playlist(since=since)
    return {"items": items, "server_time": now_ms()}


@router.post("/playlist")
def post_playlist_item(payload: PlaylistItemIn, request: Request) -> dict:
    item = request.app.state.db.upsert_playlist_item(payload.model_dump())
    return {"ok": True, "item": item}


@router.delete("/playlist/{song_key}")
def delete_playlist_item(song_key: str, request: Request) -> dict:
    item = request.app.state.db.soft_delete_playlist_item(song_key)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="playlist item not found",
        )
    return {"ok": True, "song_key": song_key}


@router.get("/latency-profiles")
def get_latency_profiles(request: Request) -> dict:
    return {"profiles": request.app.state.db.list_latency_profiles()}


@router.put("/latency-profiles/{profile_key}")
def put_latency_profile(
    profile_key: str,
    payload: LatencyProfileIn,
    request: Request,
) -> dict:
    profile = request.app.state.db.upsert_latency_profile(
        profile_key,
        payload.model_dump(),
    )
    return {"ok": True, "profile": profile}


@router.post("/stems/check")
def check_stem(payload: StemCheckIn, request: Request) -> dict:
    manager = _stem_manager(request)
    try:
        return manager.check_cache(payload.stem_key)
    except ValueError as exc:
        raise _bad_stem_key(exc) from exc


@router.post("/stems/prepare")
async def prepare_stem(
    request: Request,
    file: UploadFile = File(...),
    stem_key: str = Form(...),
    song_key: str = Form(default=""),
    duration_sec: int = Form(default=0, ge=0),
    force: bool = Form(default=False),
) -> JSONResponse:
    settings: Settings = request.app.state.settings
    manager = _stem_manager(request)
    try:
        validate_stem_key(stem_key)
    except ValueError as exc:
        raise _bad_stem_key(exc) from exc

    limit = settings.max_upload_bytes
    chunks: list[bytes] = []
    remaining = limit + 1
    while remaining > 0:
        chunk = await file.read(min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    audio_bytes = b"".join(chunks)
    if len(audio_bytes) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"upload exceeds {settings.max_upload_mb} MB limit",
        )

    code, payload = manager.submit_job(
        stem_key=stem_key,
        song_key=song_key[:256],
        duration_sec=duration_sec,
        audio_bytes=audio_bytes,
        filename=file.filename or "",
        force=force,
    )
    return JSONResponse(status_code=code, content=payload)


@router.get("/stems/jobs/{job_id}")
def get_stem_job(job_id: str, request: Request) -> dict:
    job = _stem_manager(request).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found")
    return job


def _validate_pitch_upload(path: Path) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="pitch asset must be valid JSON",
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("bars"), list):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="pitch asset must contain a bars list",
        )


@router.put("/stems/staging/{stem_key}/{asset}")
async def put_staging_asset(stem_key: str, asset: str, request: Request) -> dict:
    manager = _stem_manager(request)
    settings: Settings = request.app.state.settings
    try:
        target = manager.staging_asset_path(stem_key, asset)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f"{target.name}.{uuid.uuid4().hex}.part")
    limit = settings.max_upload_bytes
    total = 0
    too_large = False
    try:
        with open(part_path, "wb") as handle:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > limit:
                    too_large = True
                    break
                handle.write(chunk)
        if too_large:
            raise HTTPException(
                status_code=413,
                detail=f"upload exceeds {settings.max_upload_mb} MB limit",
            )
        if asset == "pitch":
            _validate_pitch_upload(part_path)
        os.replace(part_path, target)
    finally:
        part_path.unlink(missing_ok=True)
    return {"ok": True, "stem_key": stem_key, "asset": asset, "bytes": total}


@router.post("/stems/staging/{stem_key}/commit")
def commit_staging(stem_key: str, payload: StagingCommitIn, request: Request) -> dict:
    manager = _stem_manager(request)
    try:
        return manager.commit_staging(
            stem_key,
            song_key=payload.song_key,
            duration_sec=payload.duration_sec,
            model=payload.model,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc


@router.get("/stems/{stem_key}/{asset}")
def get_stem_asset(stem_key: str, asset: str, request: Request) -> FileResponse:
    manager = _stem_manager(request)
    try:
        path = manager.resolve_asset(stem_key, asset)
    except ValueError as exc:
        raise _bad_stem_key(exc) from exc
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="stem asset not found")
    if asset == "pitch.json":
        manager.upgrade_pitch_if_needed(stem_key, path)
    media_type = JSON_MEDIA_TYPE if asset.endswith(".json") else M4A_MEDIA_TYPE
    return FileResponse(path, media_type=media_type)


def create_app(
    settings: Settings | None = None,
    stem_manager: StemManager | None = None,
) -> FastAPI:
    resolved = settings or Settings.from_env()
    database = Database(resolved.data_dir / "karaoke.db")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            manager: StemManager | None = getattr(app.state, "ai_engine", None)
            if manager is not None:
                manager.shutdown()

    app = FastAPI(title="LX Pure Karaoke Server", version=APP_VERSION, lifespan=lifespan)
    app.state.settings = resolved
    app.state.db = database
    app.state.ai_engine = stem_manager or StemManager(resolved, database)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    app.include_router(router)
    return app
