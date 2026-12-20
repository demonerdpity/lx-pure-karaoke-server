from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

AI_MODELS = ("mdx_kara2", "inst_main", "inst_hq3", "off")


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _env_float(name: str, default: float, minimum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")
    return value


@dataclass(frozen=True)
class Settings:
    api_token: str
    data_dir: Path = Path("/data")
    ai_model: str = "inst_main"
    max_concurrency: int = 1
    max_cpu_threads: int = 2
    max_cache_gb: float = 10.0
    idle_unload_sec: int = 120
    max_upload_mb: int = 60

    def __post_init__(self) -> None:
        if not self.api_token.strip():
            raise ValueError("API_TOKEN is required and must not be empty")
        if self.ai_model not in AI_MODELS:
            raise ValueError(f"AI_MODEL must be one of: {', '.join(AI_MODELS)}")
        if self.max_concurrency < 1:
            raise ValueError("MAX_CONCURRENCY must be >= 1")
        if self.max_cpu_threads < 1:
            raise ValueError("MAX_CPU_THREADS must be >= 1")
        if not math.isfinite(self.max_cache_gb) or self.max_cache_gb < 0:
            raise ValueError("MAX_CACHE_GB must be a finite number >= 0")
        if self.idle_unload_sec < 0:
            raise ValueError("IDLE_UNLOAD_SEC must be >= 0")
        if self.max_upload_mb < 1:
            raise ValueError("MAX_UPLOAD_MB must be >= 1")
        object.__setattr__(self, "data_dir", Path(self.data_dir))

    @classmethod
    def from_env(cls) -> "Settings":
        ai_model = os.getenv("AI_MODEL", "inst_main").strip().lower()
        data_dir = os.getenv("DATA_DIR", "/data").strip() or "/data"
        return cls(
            api_token=os.getenv("API_TOKEN", "").strip(),
            data_dir=Path(data_dir),
            ai_model=ai_model,
            max_concurrency=_env_int("MAX_CONCURRENCY", 1, minimum=1),
            max_cpu_threads=_env_int("MAX_CPU_THREADS", 2, minimum=1),
            max_cache_gb=_env_float("MAX_CACHE_GB", 10.0, minimum=0.0),
            idle_unload_sec=_env_int("IDLE_UNLOAD_SEC", 120, minimum=0),
            max_upload_mb=_env_int("MAX_UPLOAD_MB", 60, minimum=1),
        )

    @property
    def max_cache_bytes(self) -> int:
        return int(self.max_cache_gb * 1024 * 1024 * 1024)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
