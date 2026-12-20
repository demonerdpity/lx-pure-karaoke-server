from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.config import Settings
from app.db import Database, now_ms
from app.pitch import PITCH_VERSION, dumps_pitch, extract_pitch_bars
from app.separator import (
    MdxSeparator,
    ModelUnavailableError,
    as_stereo_f32,
    separate_mid_side,
)

logger = logging.getLogger(__name__)

STEM_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,96}$")
STEM_ASSETS = ("accompaniment.m4a", "vocals.m4a", "pitch.json")
STAGING_ASSETS = ("accompaniment", "vocals", "pitch")
SAMPLE_RATE = 44100
HOP_MS = 20
AAC_BITRATE = "192k"
M4A_MEDIA_TYPE = "audio/mp4"
JSON_MEDIA_TYPE = "application/json"

DecodeFn = Callable[[bytes], np.ndarray]
EncodeFn = Callable[[np.ndarray, Path], None]
TranscodeFn = Callable[[Path, Path], None]
SeparatorFn = Callable[
    [np.ndarray, Callable[[float], None] | None],
    tuple[np.ndarray, np.ndarray],
]


def validate_stem_key(stem_key: str) -> str:
    if not isinstance(stem_key, str) or not STEM_KEY_PATTERN.fullmatch(stem_key):
        raise ValueError("stem_key must match [A-Za-z0-9_-]{4,96}")
    return stem_key


def decode_mono_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """FFmpeg 解码音频文件 -> 指定采样率单声道 float32 一维数组。"""
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(command, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg decode failed: {stderr or proc.returncode}")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def decode_audio(audio_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """FFmpeg 解码任意上传音频 -> 44.1kHz 立体声 float32，形状 (2, N)。"""
    with tempfile.TemporaryDirectory(prefix="stem-decode-") as tmp_dir:
        source = Path(tmp_dir) / "input.bin"
        source.write_bytes(audio_bytes)
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sample_rate),
            "pipe:1",
        ]
        proc = subprocess.run(command, capture_output=True)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(f"ffmpeg decode failed: {stderr or proc.returncode}")
    raw = np.frombuffer(proc.stdout, dtype="<f4")
    usable = (raw.size // 2) * 2
    return raw[:usable].reshape(-1, 2).T.astype(np.float32, copy=True)


def soft_limit_stereo(
    samples_f32: np.ndarray,
    threshold: float = 0.88,
    ceiling: float = 0.95,
) -> np.ndarray:
    """透明下限幅：低于 threshold 保持原样，超过部分用 tanh 软拐点压到 ceiling 以内。"""
    samples = np.nan_to_num(
        np.asarray(samples_f32, dtype=np.float32),
        nan=0.0,
        posinf=ceiling,
        neginf=-ceiling,
    )
    magnitude = np.abs(samples)
    over = magnitude > threshold
    if np.any(over):
        span = ceiling - threshold
        compressed = threshold + span * np.tanh((magnitude[over] - threshold) / span)
        samples = samples.copy()
        samples[over] = np.sign(samples[over]) * compressed
    return samples


def encode_stem_aac(
    samples_f32: np.ndarray,
    out_path: Path,
    bitrate: str = AAC_BITRATE,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """FFmpeg 将立体声 float32 以固定参数编码为 AAC(M4A)。

    accompaniment 与 vocals 使用完全相同的帧数、采样率与编码参数，
    保证两轨时长一致（0 采样漂移）。
    """
    stereo = soft_limit_stereo(as_stereo_f32(samples_f32))
    raw = np.ascontiguousarray(stereo.T, dtype="<f4").tobytes()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", "2", "-i", "pipe:0",
        "-c:a", "aac", "-b:a", bitrate, "-ar", str(sample_rate), "-ac", "2",
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.run(command, input=raw, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg encode failed: {stderr or proc.returncode}")


def transcode_to_m4a(
    src_path: Path,
    out_path: Path,
    bitrate: str = AAC_BITRATE,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """FFmpeg 将任意音频转码为 192kbps 44.1kHz 立体声 AAC(M4A)。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        "-i", str(src_path), "-vn",
        "-c:a", "aac", "-b:a", bitrate, "-ar", str(sample_rate), "-ac", "2",
        "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.run(command, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg transcode failed: {stderr or proc.returncode}")


def _looks_like_m4a(path: Path) -> bool:
    with open(path, "rb") as handle:
        return b"ftyp" in handle.read(64)


def _dir_size(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


@dataclass
class StemJob:
    job_id: str
    stem_key: str
    song_key: str
    duration_sec: int
    filename: str
    status: str = "queued"
    stage: str = "queued"
    progress: int = 0
    error: str | None = None
    urls: dict[str, str] | None = None
    created_at: int = 0
    updated_at: int = 0

    def to_public(self) -> dict:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "stem_key": self.stem_key,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "error": self.error,
        }
        if self.urls is not None:
            payload["urls"] = self.urls
        return payload


class StemManager:
    """异步 Stem Job 队列 + 磁盘 LRU 缓存管理。

    阶段与进度：queued(0) -> decoding(10) -> separating(15..85) -> pitch(90)
    -> encoding(95) -> ready(100)，异常则 failed。
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        separator: SeparatorFn | None = None,
        decode_fn: DecodeFn | None = None,
        encode_fn: EncodeFn | None = None,
        transcode_fn: TranscodeFn | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.stems_dir = settings.data_dir / "stems"
        self.tmp_dir = settings.data_dir / "tmp"
        self.staging_dir = settings.data_dir / "staging"
        self.stems_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._separator = separator
        self._decode_fn = decode_fn or decode_audio
        self._encode_fn = encode_fn or encode_stem_aac
        self._transcode_fn = transcode_fn or transcode_to_m4a
        self._mdx: MdxSeparator | None = None
        if separator is None and settings.ai_model != "off":
            self._mdx = MdxSeparator(settings)
        self._mdx_fallback_warned = False
        self._executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrency,
            thread_name_prefix="stem-worker",
        )
        self._lock = threading.Lock()
        self._prune_lock = threading.Lock()
        self._jobs: dict[str, StemJob] = {}
        self._active_by_key: dict[str, str] = {}
        self._closed = False

    # ------------------------------------------------------------------ 生命周期
    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._mdx is not None:
            self._mdx.close()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ 缓存检查与访问
    @staticmethod
    def urls_for(stem_key: str) -> dict[str, str]:
        return {asset: f"/api/v1/stems/{stem_key}/{asset}" for asset in STEM_ASSETS}

    def _cache_complete(self, stem_key: str) -> bool:
        directory = self.stems_dir / stem_key
        return all((directory / asset).is_file() for asset in STEM_ASSETS)

    def _touch_or_register(self, stem_key: str) -> None:
        validate_stem_key(stem_key)
        if not self.db.touch_stem_cache(stem_key):
            self.db.upsert_stem_cache(
                stem_key=stem_key,
                size_bytes=_dir_size(self.stems_dir / stem_key),
            )

    def check_cache(self, stem_key: str) -> dict:
        validate_stem_key(stem_key)
        if not self._cache_complete(stem_key):
            return {"ready": False}
        self._touch_or_register(stem_key)
        return {"ready": True, "urls": self.urls_for(stem_key)}

    def resolve_asset(self, stem_key: str, asset: str) -> Path | None:
        """返回资产路径并刷新 LRU；非法/不存在返回 None（非法 key 抛 ValueError）。"""
        validate_stem_key(stem_key)
        if asset not in STEM_ASSETS:
            return None
        path = self.stems_dir / stem_key / asset
        if not path.is_file():
            return None
        self._touch_or_register(stem_key)
        return path

    def upgrade_pitch_if_needed(self, stem_key: str, pitch_path: Path) -> None:
        """下载旧版 pitch.json 时用同目录 vocals.m4a 透明升级到最新版本。"""
        try:
            document = json.loads(pitch_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return
        if not isinstance(document, dict):
            return
        version = document.get("version", 0)
        if isinstance(version, bool) or not isinstance(version, (int, float)):
            return
        if version >= PITCH_VERSION:
            return
        vocals_path = pitch_path.with_name("vocals.m4a")
        if not vocals_path.is_file():
            return
        tmp_path = pitch_path.with_name(f"{pitch_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            mono = decode_mono_audio(vocals_path, sample_rate=SAMPLE_RATE)
            acc_path = pitch_path.with_name("accompaniment.m4a")
            backing = decode_mono_audio(acc_path, sample_rate=SAMPLE_RATE) if acc_path.is_file() else None
            bars = extract_pitch_bars(mono, sample_rate=SAMPLE_RATE, hop_ms=HOP_MS, accompaniment=backing)
            pitch_json = dumps_pitch(bars, sample_rate=SAMPLE_RATE, hop_ms=HOP_MS)
            tmp_path.write_text(pitch_json, encoding="utf-8")
            os.replace(tmp_path, pitch_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            logger.warning(
                "pitch.json auto-upgrade failed for %s, serving legacy file: %s",
                stem_key,
                exc,
            )

    # ------------------------------------------------------------------ 客户端成品分片上传
    def staging_asset_path(self, stem_key: str, asset: str) -> Path:
        """返回分片上传落盘路径；非法 key/asset 抛 ValueError。"""
        validate_stem_key(stem_key)
        if asset not in STAGING_ASSETS:
            raise ValueError(f"asset must be one of: {', '.join(STAGING_ASSETS)}")
        return self.staging_dir / stem_key / f"{asset}.upload"

    def commit_staging(
        self,
        stem_key: str,
        *,
        song_key: str = "",
        duration_sec: int = 0,
        model: str = "",
    ) -> dict:
        """校验完整的 staging 三件套，转码/复制后原子发布为正式 stem 缓存。"""
        validate_stem_key(stem_key)
        staging_dir = self.staging_dir / stem_key
        missing = [
            asset
            for asset in STAGING_ASSETS
            if not (staging_dir / f"{asset}.upload").is_file()
        ]
        if missing:
            raise ValueError(f"missing staged assets: {', '.join(missing)}")

        work_dir: Path | None = self.stems_dir / f".commit-{stem_key}-{uuid.uuid4().hex}"
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            for asset in ("accompaniment", "vocals"):
                src = staging_dir / f"{asset}.upload"
                dst = work_dir / f"{asset}.m4a"
                if _looks_like_m4a(src):
                    shutil.copyfile(src, dst)
                else:
                    self._transcode_fn(src, dst)
                if not dst.is_file():
                    raise RuntimeError(f"failed to produce {asset}.m4a")
            shutil.copyfile(staging_dir / "pitch.upload", work_dir / "pitch.json")

            target_dir = self.stems_dir / stem_key
            with self._lock:
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                os.replace(work_dir, target_dir)
            work_dir = None
        finally:
            if work_dir is not None:
                shutil.rmtree(work_dir, ignore_errors=True)

        self.db.upsert_stem_cache(
            stem_key=stem_key,
            song_key=song_key,
            duration_sec=duration_sec,
            model=model,
            size_bytes=_dir_size(target_dir),
        )
        self.prune_lru()
        shutil.rmtree(staging_dir, ignore_errors=True)
        return {
            "ready": True,
            "stem_key": stem_key,
            "urls": self.urls_for(stem_key),
        }

    # ------------------------------------------------------------------ 任务提交与查询
    def submit_job(
        self,
        *,
        stem_key: str,
        song_key: str,
        duration_sec: int,
        audio_bytes: bytes,
        filename: str,
        force: bool = False,
    ) -> tuple[int, dict]:
        validate_stem_key(stem_key)
        if not force:
            cached = self.check_cache(stem_key)
            if cached["ready"]:
                return 200, {
                    "status": "ready",
                    "progress": 100,
                    "stem_key": stem_key,
                    "urls": cached["urls"],
                }

        upload_path = self.tmp_dir / f"{stem_key}-{uuid.uuid4().hex}.upload"
        upload_path.write_bytes(audio_bytes)
        with self._lock:
            # 写临时文件期间可能已有其他请求完成缓存或启动了同一 stem_key 的任务
            if not force and self._cache_complete(stem_key):
                upload_path.unlink(missing_ok=True)
                self._touch_or_register(stem_key)
                return 200, {
                    "status": "ready",
                    "progress": 100,
                    "stem_key": stem_key,
                    "urls": self.urls_for(stem_key),
                }
            active_id = self._active_by_key.get(stem_key)
            if active_id is not None:
                active = self._jobs.get(active_id)
                upload_path.unlink(missing_ok=True)
                if active is not None:
                    return 202, {
                        "job_id": active.job_id,
                        "status": active.status,
                        "stage": active.stage,
                        "progress": active.progress,
                        "stem_key": stem_key,
                    }
                self._active_by_key.pop(stem_key, None)

            job_id = uuid.uuid4().hex
            timestamp = now_ms()
            job = StemJob(
                job_id=job_id,
                stem_key=stem_key,
                song_key=song_key,
                duration_sec=duration_sec,
                filename=filename,
                created_at=timestamp,
                updated_at=timestamp,
            )
            self._jobs[job_id] = job
            self._active_by_key[stem_key] = job_id
            payload = {
                "job_id": job_id,
                "status": "queued",
                "stage": "queued",
                "progress": 0,
                "stem_key": stem_key,
            }
            try:
                self._executor.submit(self._run_job, job_id, upload_path)
            except RuntimeError as exc:
                self._active_by_key.pop(stem_key, None)
                job.status = "failed"
                job.stage = "failed"
                job.error = "executor is shut down"
                upload_path.unlink(missing_ok=True)
                raise RuntimeError("stem manager is shut down") from exc
        return 202, payload

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_public() if job is not None else None

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.status in ("ready", "failed") and fields.get("status") not in ("ready", "failed"):
                return
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = now_ms()

    # ------------------------------------------------------------------ 后台任务
    def _separate(
        self,
        stereo: np.ndarray,
        progress_cb: Callable[[float], None],
        *,
        use_ai_model: bool,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        if not use_ai_model:
            vocals, accompaniment = separate_mid_side(
                stereo, sr=SAMPLE_RATE, progress_cb=progress_cb
            )
            return vocals, accompaniment, "mid_side"
        if self._mdx is not None:
            try:
                vocals, accompaniment = self._mdx.separate(stereo, progress_cb)
                return vocals, accompaniment, self.settings.ai_model
            except ModelUnavailableError as exc:
                if not self._mdx_fallback_warned:
                    logger.warning("AI model unavailable, falling back to mid-side: %s", exc)
                    self._mdx_fallback_warned = True
        vocals, accompaniment = separate_mid_side(
            stereo, sr=SAMPLE_RATE, progress_cb=progress_cb
        )
        return vocals, accompaniment, "mid_side"

    def _run_job(self, job_id: str, upload_path: Path) -> None:
        staging_dir: Path | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                upload_path.unlink(missing_ok=True)
                return
            stem_key = job.stem_key
            song_key = job.song_key
            duration_sec = job.duration_sec
        try:
            self._update_job(job_id, status="processing", stage="decoding", progress=10)
            audio_bytes = upload_path.read_bytes()
            stereo = as_stereo_f32(self._decode_fn(audio_bytes))
            self._update_job(job_id, stage="separating", progress=15)

            def on_progress(fraction: float) -> None:
                clamped = max(0.0, min(1.0, float(fraction)))
                self._update_job(job_id, progress=int(15 + round(70 * clamped)))

            if self._separator is not None:
                vocals, accompaniment = self._separator(stereo, on_progress)
                vocals = as_stereo_f32(vocals)
                accompaniment = as_stereo_f32(accompaniment)
                model_name = "custom"
            else:
                vocals, accompaniment, model_name = self._separate(
                    stereo,
                    on_progress,
                    use_ai_model=self.settings.ai_model != "off",
                )

            self._update_job(job_id, stage="pitch", progress=90)
            pitch_source = vocals.mean(axis=0)
            bars = extract_pitch_bars(
                pitch_source, sample_rate=SAMPLE_RATE, hop_ms=HOP_MS,
                accompaniment=accompaniment.mean(axis=0),
            )
            pitch_json = dumps_pitch(bars, sample_rate=SAMPLE_RATE, hop_ms=HOP_MS)

            self._update_job(job_id, stage="encoding", progress=95)
            staging_dir = self.stems_dir / f".staging-{stem_key}-{job_id}"
            staging_dir.mkdir(parents=True, exist_ok=True)
            self._encode_fn(accompaniment, staging_dir / "accompaniment.m4a")
            self._encode_fn(vocals, staging_dir / "vocals.m4a")
            (staging_dir / "pitch.json").write_text(pitch_json, encoding="utf-8")

            target_dir = self.stems_dir / stem_key
            if target_dir.exists():
                shutil.rmtree(target_dir)
            os.replace(staging_dir, target_dir)
            staging_dir = None

            self.db.upsert_stem_cache(
                stem_key=stem_key,
                song_key=song_key,
                duration_sec=duration_sec,
                model=model_name,
                size_bytes=_dir_size(target_dir),
            )
            self.prune_lru()
            self._update_job(
                job_id,
                status="ready",
                stage="ready",
                progress=100,
                urls=self.urls_for(stem_key),
            )
        except Exception as exc:
            logger.exception("stem job %s failed", job_id)
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)
            self._update_job(job_id, status="failed", stage="failed", error=str(exc))
        finally:
            upload_path.unlink(missing_ok=True)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None and self._active_by_key.get(job.stem_key) == job_id:
                    del self._active_by_key[job.stem_key]

    # ------------------------------------------------------------------ LRU 淘汰
    def prune_lru(self) -> list[str]:
        evicted: list[str] = []
        with self._prune_lock:
            used = self.db.get_stats()["cache_used_bytes"]
            while used > self.settings.max_cache_bytes:
                oldest = self.db.list_oldest_stems(limit=1)
                if not oldest:
                    break
                row = oldest[0]
                key = str(row["stem_key"])
                if STEM_KEY_PATTERN.fullmatch(key):
                    directory = self.stems_dir / key
                    if directory.exists():
                        shutil.rmtree(directory, ignore_errors=True)
                self.db.delete_stem_cache(key)
                used -= int(row["size_bytes"])
                evicted.append(key)
                logger.info("evicted stem cache %s (%s bytes)", key, row["size_bytes"])
        return evicted
