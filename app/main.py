from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from app.config import Settings
from app.db import Database, now_ms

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
    return {
        "ok": True,
        "version": APP_VERSION,
        "model": settings.ai_model,
        "cache_used_bytes": stats["cache_used_bytes"],
        "max_cache_bytes": settings.max_cache_bytes,
        "record_count": stats["record_count"],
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


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or Settings.from_env()
    database = Database(resolved.data_dir / "karaoke.db")

    app = FastAPI(title="LX Pure Karaoke Server", version=APP_VERSION)
    app.state.settings = resolved
    app.state.db = database
    # 下一阶段：AI 人声分离 / 音高提取引擎挂载在 app.state.ai_engine，
    # 复用 settings 的模型与资源限制配置，以及 stem_cache 表。
    app.state.ai_engine = None

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    app.include_router(router)
    return app
