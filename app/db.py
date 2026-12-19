from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

RECORD_COLUMNS = (
    "record_id",
    "song_key",
    "title",
    "artist",
    "album",
    "total_score",
    "pitch_score",
    "rhythm_score",
    "grade",
    "duration_ms",
    "device_name",
    "device_os",
    "sung_at",
    "updated_at",
    "deleted",
)

PROFILE_COLUMNS = (
    "profile_key",
    "device_os",
    "device_name",
    "transport",
    "latency_ms",
    "calibrated_by",
    "updated_at",
)

STEM_CACHE_COLUMNS = (
    "stem_key",
    "song_key",
    "duration_sec",
    "model",
    "size_bytes",
    "created_at",
    "last_accessed_at",
)

_RECORD_SELECT = f"SELECT {', '.join(RECORD_COLUMNS)} FROM karaoke_records"
_PROFILE_SELECT = f"SELECT {', '.join(PROFILE_COLUMNS)} FROM latency_profiles"
_STEM_CACHE_SELECT = f"SELECT {', '.join(STEM_CACHE_COLUMNS)} FROM stem_cache"

SCHEMA = """
CREATE TABLE IF NOT EXISTS karaoke_records (
    record_id TEXT PRIMARY KEY,
    song_key TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    artist TEXT NOT NULL DEFAULT '',
    album TEXT NOT NULL DEFAULT '',
    total_score REAL NOT NULL DEFAULT 0,
    pitch_score REAL NOT NULL DEFAULT 0,
    rhythm_score REAL NOT NULL DEFAULT 0,
    grade TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    device_name TEXT NOT NULL DEFAULT '',
    device_os TEXT NOT NULL DEFAULT '',
    sung_at INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_karaoke_records_updated_at
    ON karaoke_records(updated_at);
CREATE INDEX IF NOT EXISTS idx_karaoke_records_song_key
    ON karaoke_records(song_key, updated_at);

CREATE TABLE IF NOT EXISTS latency_profiles (
    profile_key TEXT PRIMARY KEY,
    device_os TEXT NOT NULL DEFAULT '',
    device_name TEXT NOT NULL DEFAULT '',
    transport TEXT NOT NULL DEFAULT '',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    calibrated_by TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS stem_cache (
    stem_key TEXT PRIMARY KEY,
    song_key TEXT NOT NULL DEFAULT '',
    duration_sec INTEGER NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL DEFAULT 0,
    last_accessed_at INTEGER NOT NULL DEFAULT 0
);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


def _next_stem_access_ts(conn: sqlite3.Connection) -> int:
    """严格递增的访问时间戳，保证同一毫秒内的 LRU 顺序依然确定。"""
    row = conn.execute(
        "SELECT COALESCE(MAX(last_accessed_at), 0) FROM stem_cache"
    ).fetchone()
    return max(now_ms(), int(row[0]) + 1)


class Database:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            record_count = conn.execute(
                "SELECT COUNT(*) FROM karaoke_records WHERE deleted = 0"
            ).fetchone()[0]
            cache_used_bytes = conn.execute(
                "SELECT COALESCE(SUM(size_bytes), 0) FROM stem_cache"
            ).fetchone()[0]
        return {
            "record_count": int(record_count),
            "cache_used_bytes": int(cache_used_bytes),
        }

    def upsert_record(self, record: dict) -> tuple[bool, dict]:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO karaoke_records (
                    record_id, song_key, title, artist, album,
                    total_score, pitch_score, rhythm_score, grade, duration_ms,
                    device_name, device_os, sung_at, updated_at, deleted
                ) VALUES (
                    :record_id, :song_key, :title, :artist, :album,
                    :total_score, :pitch_score, :rhythm_score, :grade, :duration_ms,
                    :device_name, :device_os, :sung_at, :updated_at, 0
                )
                ON CONFLICT(record_id) DO UPDATE SET
                    song_key = excluded.song_key,
                    title = excluded.title,
                    artist = excluded.artist,
                    album = excluded.album,
                    total_score = excluded.total_score,
                    pitch_score = excluded.pitch_score,
                    rhythm_score = excluded.rhythm_score,
                    grade = excluded.grade,
                    duration_ms = excluded.duration_ms,
                    device_name = excluded.device_name,
                    device_os = excluded.device_os,
                    sung_at = excluded.sung_at,
                    updated_at = excluded.updated_at,
                    deleted = 0
                WHERE excluded.updated_at >= karaoke_records.updated_at
                """,
                record,
            )
            applied = cursor.rowcount > 0
            row = conn.execute(
                f"{_RECORD_SELECT} WHERE record_id = ?",
                (record["record_id"],),
            ).fetchone()
            return applied, dict(row)

    def list_records(
        self,
        since: int,
        song_key: str | None = None,
        limit: int = 500,
    ) -> list[dict]:
        sql = f"{_RECORD_SELECT} WHERE updated_at > ?"
        params: list[object] = [since]
        if song_key is not None:
            sql += " AND song_key = ?"
            params.append(song_key)
        sql += " ORDER BY updated_at ASC, record_id ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def soft_delete_record(self, record_id: str) -> dict:
        deleted_at = now_ms()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE karaoke_records
                SET deleted = 1, updated_at = MAX(?, updated_at + 1)
                WHERE record_id = ?
                """,
                (deleted_at, record_id),
            )
            if cursor.rowcount == 0:
                conn.execute(
                    """
                    INSERT INTO karaoke_records (record_id, deleted, updated_at)
                    VALUES (?, 1, ?)
                    """,
                    (record_id, deleted_at),
                )
            row = conn.execute(
                f"{_RECORD_SELECT} WHERE record_id = ?",
                (record_id,),
            ).fetchone()
            return dict(row)

    def list_latency_profiles(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                f"{_PROFILE_SELECT} ORDER BY updated_at DESC, profile_key ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def upsert_latency_profile(self, profile_key: str, profile: dict) -> dict:
        params = {
            "profile_key": profile_key,
            "device_os": profile["device_os"],
            "device_name": profile["device_name"],
            "transport": profile["transport"],
            "latency_ms": profile["latency_ms"],
            "calibrated_by": profile["calibrated_by"],
            "updated_at": now_ms(),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO latency_profiles (
                    profile_key, device_os, device_name, transport,
                    latency_ms, calibrated_by, updated_at
                ) VALUES (
                    :profile_key, :device_os, :device_name, :transport,
                    :latency_ms, :calibrated_by, :updated_at
                )
                ON CONFLICT(profile_key) DO UPDATE SET
                    device_os = excluded.device_os,
                    device_name = excluded.device_name,
                    transport = excluded.transport,
                    latency_ms = excluded.latency_ms,
                    calibrated_by = excluded.calibrated_by,
                    updated_at = excluded.updated_at
                """,
                params,
            )
            row = conn.execute(
                f"{_PROFILE_SELECT} WHERE profile_key = ?",
                (profile_key,),
            ).fetchone()
            return dict(row)

    def get_stem_cache(self, stem_key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                f"{_STEM_CACHE_SELECT} WHERE stem_key = ?",
                (stem_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_stem_cache(
        self,
        stem_key: str,
        song_key: str = "",
        duration_sec: int = 0,
        model: str = "",
        size_bytes: int = 0,
    ) -> dict:
        with self._connect() as conn:
            accessed_at = _next_stem_access_ts(conn)
            conn.execute(
                """
                INSERT INTO stem_cache (
                    stem_key, song_key, duration_sec, model, size_bytes,
                    created_at, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stem_key) DO UPDATE SET
                    song_key = excluded.song_key,
                    duration_sec = excluded.duration_sec,
                    model = excluded.model,
                    size_bytes = excluded.size_bytes,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    stem_key,
                    song_key,
                    int(duration_sec),
                    model,
                    int(size_bytes),
                    accessed_at,
                    accessed_at,
                ),
            )
            row = conn.execute(
                f"{_STEM_CACHE_SELECT} WHERE stem_key = ?",
                (stem_key,),
            ).fetchone()
            return dict(row)

    def touch_stem_cache(self, stem_key: str) -> bool:
        with self._connect() as conn:
            accessed_at = _next_stem_access_ts(conn)
            cursor = conn.execute(
                "UPDATE stem_cache SET last_accessed_at = ? WHERE stem_key = ?",
                (accessed_at, stem_key),
            )
            return cursor.rowcount > 0

    def list_oldest_stems(self, limit: int = 1) -> list[dict]:
        bounded = max(1, int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"{_STEM_CACHE_SELECT} ORDER BY last_accessed_at ASC, stem_key ASC LIMIT ?",
                (bounded,),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_stem_cache(self, stem_key: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM stem_cache WHERE stem_key = ?",
                (stem_key,),
            )
            return cursor.rowcount > 0
