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
_PLAYLIST_SELECT = (
    "SELECT p.song_key, p.stem_key, p.title, p.artist, p.album, p.cover_url, "
    "p.duration_ms, p.track_json, p.added_at, p.updated_at, p.deleted, "
    "CASE WHEN s.stem_key IS NULL THEN 0 ELSE 1 END AS stem_ready "
    "FROM karaoke_playlist p "
    "LEFT JOIN stem_cache s ON s.stem_key = p.stem_key"
)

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

CREATE TABLE IF NOT EXISTS karaoke_playlist (
    song_key TEXT PRIMARY KEY,
    stem_key TEXT NOT NULL,
    title TEXT NOT NULL,
    artist TEXT NOT NULL,
    album TEXT NOT NULL DEFAULT '',
    cover_url TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0,
    track_json TEXT NOT NULL DEFAULT '{}',
    added_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    deleted INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_karaoke_playlist_updated
    ON karaoke_playlist(updated_at);
"""


def now_ms() -> int:
    return int(time.time() * 1000)


def _playlist_row(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["stem_ready"] = bool(item["stem_ready"])
    return item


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

    def upsert_playlist_item(self, item: dict) -> dict:
        now = now_ms()
        params = {
            "song_key": item["song_key"],
            "stem_key": item["stem_key"],
            "title": item["title"],
            "artist": item["artist"],
            "album": item.get("album", ""),
            "cover_url": item.get("cover_url", ""),
            "duration_ms": int(item.get("duration_ms", 0)),
            "track_json": item.get("track_json", "{}"),
            "added_at": int(item["added_at"]) if item.get("added_at") is not None else now,
            "updated_at": (
                int(item["updated_at"]) if item.get("updated_at") is not None else now
            ),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO karaoke_playlist (
                    song_key, stem_key, title, artist, album, cover_url,
                    duration_ms, track_json, added_at, updated_at, deleted
                ) VALUES (
                    :song_key, :stem_key, :title, :artist, :album, :cover_url,
                    :duration_ms, :track_json, :added_at, :updated_at, 0
                )
                ON CONFLICT(song_key) DO UPDATE SET
                    stem_key = excluded.stem_key,
                    title = excluded.title,
                    artist = excluded.artist,
                    album = excluded.album,
                    cover_url = excluded.cover_url,
                    duration_ms = excluded.duration_ms,
                    track_json = excluded.track_json,
                    added_at = excluded.added_at,
                    updated_at = excluded.updated_at,
                    deleted = 0
                WHERE excluded.updated_at >= karaoke_playlist.updated_at
                """,
                params,
            )
            row = conn.execute(
                f"{_PLAYLIST_SELECT} WHERE p.song_key = ?",
                (params["song_key"],),
            ).fetchone()
            return _playlist_row(row)

    def list_playlist(self, since: int = 0) -> list[dict]:
        with self._connect() as conn:
            if since > 0:
                rows = conn.execute(
                    f"{_PLAYLIST_SELECT} WHERE p.updated_at > ? "
                    "ORDER BY p.updated_at ASC, p.song_key ASC",
                    (since,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"{_PLAYLIST_SELECT} WHERE p.deleted = 0 "
                    "ORDER BY p.added_at DESC, p.song_key ASC"
                ).fetchall()
        return [_playlist_row(row) for row in rows]

    def soft_delete_playlist_item(self, song_key: str) -> dict | None:
        deleted_at = now_ms()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE karaoke_playlist
                SET deleted = 1, updated_at = MAX(?, updated_at + 1)
                WHERE song_key = ?
                """,
                (deleted_at, song_key),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                f"{_PLAYLIST_SELECT} WHERE p.song_key = ?",
                (song_key,),
            ).fetchone()
            return _playlist_row(row)
