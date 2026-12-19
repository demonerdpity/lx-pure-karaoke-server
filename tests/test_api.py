import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

TOKEN = "test-secret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def client(tmp_path):
    app = create_app(
        Settings(
            api_token=TOKEN,
            data_dir=tmp_path,
            ai_model="mdx_kara2",
            max_cache_gb=2.0,
        )
    )
    with TestClient(app) as test_client:
        yield test_client


def make_record(record_id="rec-1", updated_at=1000, **overrides):
    record = {
        "record_id": record_id,
        "song_key": "song-a",
        "title": "晴天",
        "artist": "周杰伦",
        "album": "叶惠美",
        "total_score": 9321.5,
        "pitch_score": 9100.0,
        "rhythm_score": 9543.0,
        "grade": "SS",
        "duration_ms": 269000,
        "device_name": "Pixel 9",
        "device_os": "android",
        "sung_at": 1_700_000_000_000,
        "updated_at": updated_at,
    }
    record.update(overrides)
    return record


def test_healthz_is_public(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_auth_rejects_missing_or_wrong_token(client):
    for path in ("/api/v1/health", "/api/v1/records", "/api/v1/latency-profiles"):
        assert client.get(path).status_code == 401

    assert client.get("/api/v1/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/v1/health", headers={"Authorization": "Basic abc"}).status_code == 401
    assert client.get("/api/v1/health", headers={"Authorization": "Bearer "}).status_code == 401


def test_health_with_valid_token(client):
    response = client.get("/api/v1/health", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body == {
        **body,
        "ok": True,
        "version": "0.1.0",
        "model": "mdx_kara2",
        "cache_used_bytes": 0,
        "max_cache_bytes": 2 * 1024 * 1024 * 1024,
        "record_count": 0,
    }
    assert isinstance(body["cpu_count"], int) and body["cpu_count"] >= 1
    assert isinstance(body["load_1m"], (int, float))
    assert isinstance(body["mem_available_mb"], int)


def test_records_upsert_incremental_sync_and_stale_protection(client):
    response = client.post("/api/v1/records", json=make_record(), headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["applied"] is True
    assert body["record"]["record_id"] == "rec-1"
    assert body["record"]["deleted"] == 0

    # Equal updated_at is allowed and keeps a single row.
    response = client.post(
        "/api/v1/records",
        json=make_record(title="晴天 (Live)", updated_at=1000),
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["applied"] is True
    assert response.json()["record"]["title"] == "晴天 (Live)"

    # Older updated_at must not overwrite newer data.
    response = client.post(
        "/api/v1/records",
        json=make_record(title="旧版本", updated_at=900),
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["applied"] is False
    assert response.json()["record"]["title"] == "晴天 (Live)"

    response = client.post(
        "/api/v1/records",
        json=make_record(record_id="rec-2", song_key="song-b", updated_at=2000),
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["applied"] is True

    health = client.get("/api/v1/health", headers=AUTH).json()
    assert health["record_count"] == 2

    response = client.get("/api/v1/records", params={"since": 1000}, headers=AUTH)
    assert response.status_code == 200
    assert isinstance(response.json()["server_time"], int)
    assert [r["record_id"] for r in response.json()["records"]] == ["rec-2"]

    response = client.get("/api/v1/records", params={"since": 0}, headers=AUTH)
    assert [r["record_id"] for r in response.json()["records"]] == ["rec-1", "rec-2"]

    response = client.get(
        "/api/v1/records",
        params={"since": 0, "song_key": "song-a"},
        headers=AUTH,
    )
    assert [r["record_id"] for r in response.json()["records"]] == ["rec-1"]

    response = client.get(
        "/api/v1/records",
        params={"since": 0, "limit": 1},
        headers=AUTH,
    )
    assert [r["record_id"] for r in response.json()["records"]] == ["rec-1"]


def test_records_soft_delete_tombstone_prevents_resurrection(client):
    client.post("/api/v1/records", json=make_record(updated_at=1000), headers=AUTH)

    response = client.delete("/api/v1/records/rec-1", headers=AUTH)
    assert response.status_code == 200
    tombstone = response.json()["record"]
    assert tombstone["deleted"] == 1
    tombstone_ts = tombstone["updated_at"]
    assert tombstone_ts > 1000

    health = client.get("/api/v1/health", headers=AUTH).json()
    assert health["record_count"] == 0

    response = client.get(
        "/api/v1/records",
        params={"since": 1000},
        headers=AUTH,
    )
    synced = response.json()["records"]
    assert len(synced) == 1
    assert synced[0]["record_id"] == "rec-1"
    assert synced[0]["deleted"] == 1

    # Stale write must not revive or overwrite the tombstone.
    response = client.post(
        "/api/v1/records",
        json=make_record(title="复活尝试", updated_at=1000),
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["applied"] is False
    assert response.json()["record"]["deleted"] == 1
    assert response.json()["record"]["title"] == "晴天"

    response = client.get(
        "/api/v1/records",
        params={"since": 1000},
        headers=AUTH,
    )
    synced = response.json()["records"]
    assert len(synced) == 1
    assert synced[0]["deleted"] == 1
    assert synced[0]["title"] == "晴天"


def test_delete_missing_record_creates_tombstone(client):
    response = client.delete("/api/v1/records/never-synced", headers=AUTH)
    assert response.status_code == 200
    tombstone = response.json()["record"]
    assert tombstone["record_id"] == "never-synced"
    assert tombstone["deleted"] == 1
    assert tombstone["updated_at"] > 0

    response = client.get(
        "/api/v1/records",
        params={"since": 0},
        headers=AUTH,
    )
    assert [r["record_id"] for r in response.json()["records"]] == ["never-synced"]


def test_playlist_sync_stem_ready_and_tombstone(client):
    assert client.get("/api/v1/playlist").status_code == 401

    response = client.get("/api/v1/playlist", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["items"] == []
    assert isinstance(body["server_time"], int)

    item_a = {
        "song_key": "song-a",
        "stem_key": "stem-a",
        "title": "晴天",
        "artist": "周杰伦",
        "album": "叶惠美",
        "cover_url": "https://img/a.jpg",
        "duration_ms": 269000,
        "track_json": '{"bars": []}',
        "added_at": 1000,
        "updated_at": 1000,
    }
    item_b = {
        "song_key": "song-b",
        "stem_key": "stem-b",
        "title": "稻香",
        "artist": "周杰伦",
        "added_at": 2000,
        "updated_at": 2000,
    }
    response = client.post("/api/v1/playlist", json=item_a, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["item"]["song_key"] == "song-a"
    assert body["item"]["track_json"] == '{"bars": []}'
    assert body["item"]["deleted"] == 0
    assert body["item"]["stem_ready"] is False

    response = client.post("/api/v1/playlist", json=item_b, headers=AUTH)
    assert response.status_code == 200
    assert response.json()["item"]["stem_ready"] is False

    # stem_cache entry makes stem_ready True only for the matching song.
    client.app.state.db.upsert_stem_cache(
        "stem-a",
        song_key="song-a",
        duration_sec=269,
        model="mdx_kara2",
        size_bytes=1024,
    )

    response = client.get("/api/v1/playlist", headers=AUTH)
    items = response.json()["items"]
    assert [i["song_key"] for i in items] == ["song-b", "song-a"]
    by_key = {i["song_key"]: i for i in items}
    assert by_key["song-a"]["stem_ready"] is True
    assert by_key["song-b"]["stem_ready"] is False

    # Update existing item (equal/newer updated_at) replaces fields.
    response = client.post(
        "/api/v1/playlist",
        json={**item_a, "title": "晴天 (Live)", "updated_at": 1500},
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["item"]["title"] == "晴天 (Live)"

    # Stale write with older updated_at must not overwrite.
    response = client.post(
        "/api/v1/playlist",
        json={**item_a, "title": "旧版本", "updated_at": 1200},
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["item"]["title"] == "晴天 (Live)"

    # Unknown song_key delete returns 404.
    assert client.delete("/api/v1/playlist/missing", headers=AUTH).status_code == 404

    # Soft delete existing item.
    response = client.delete("/api/v1/playlist/song-a", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {"ok": True, "song_key": "song-a"}

    response = client.get("/api/v1/playlist", headers=AUTH)
    assert [i["song_key"] for i in response.json()["items"]] == ["song-b"]

    # Incremental sync returns tombstones.
    response = client.get("/api/v1/playlist", params={"since": 1500}, headers=AUTH)
    synced = response.json()["items"]
    assert [i["song_key"] for i in synced] == ["song-b", "song-a"]
    tombstone = synced[1]
    assert tombstone["deleted"] == 1
    assert tombstone["updated_at"] > 1500

    # Stale upsert must not revive the tombstone.
    response = client.post(
        "/api/v1/playlist",
        json={**item_a, "title": "复活尝试", "updated_at": 1500},
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["item"]["deleted"] == 1

    # Newer upsert restores the item.
    response = client.post(
        "/api/v1/playlist",
        json={**item_a, "title": "晴天 (Restored)", "updated_at": tombstone["updated_at"] + 1},
        headers=AUTH,
    )
    assert response.status_code == 200
    restored = response.json()["item"]
    assert restored["deleted"] == 0
    assert restored["title"] == "晴天 (Restored)"
    assert restored["stem_ready"] is True


def test_latency_profiles_read_write(client):
    response = client.get("/api/v1/latency-profiles", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {"profiles": []}

    payload = {
        "device_os": "android",
        "device_name": "Pixel 9",
        "transport": "bluetooth",
        "latency_ms": 185,
        "calibrated_by": "user-a",
    }
    response = client.put(
        "/api/v1/latency-profiles/airpods-pro-2",
        json=payload,
        headers=AUTH,
    )
    assert response.status_code == 200
    profile = response.json()["profile"]
    assert profile["profile_key"] == "airpods-pro-2"
    assert profile["latency_ms"] == 185
    assert profile["updated_at"] > 0

    response = client.put(
        "/api/v1/latency-profiles/airpods-pro-2",
        json={**payload, "latency_ms": 210, "calibrated_by": "user-b"},
        headers=AUTH,
    )
    assert response.status_code == 200
    assert response.json()["profile"]["latency_ms"] == 210

    response = client.put(
        "/api/v1/latency-profiles/wired-usb",
        json={**payload, "transport": "wired", "latency_ms": 40},
        headers=AUTH,
    )
    assert response.status_code == 200

    response = client.get("/api/v1/latency-profiles", headers=AUTH)
    assert response.status_code == 200
    profiles = {p["profile_key"]: p for p in response.json()["profiles"]}
    assert set(profiles) == {"airpods-pro-2", "wired-usb"}
    assert profiles["airpods-pro-2"]["latency_ms"] == 210
    assert profiles["airpods-pro-2"]["calibrated_by"] == "user-b"
    assert profiles["wired-usb"]["transport"] == "wired"
    assert profiles["wired-usb"]["latency_ms"] == 40

    assert client.put("/api/v1/latency-profiles/no-auth", json=payload).status_code == 401


def test_settings_from_env_validation(monkeypatch):
    monkeypatch.delenv("API_TOKEN", raising=False)
    with pytest.raises(ValueError):
        Settings.from_env()

    monkeypatch.setenv("API_TOKEN", "env-token")
    monkeypatch.setenv("AI_MODEL", "unknown")
    with pytest.raises(ValueError):
        Settings.from_env()

    monkeypatch.setenv("AI_MODEL", "off")
    monkeypatch.setenv("MAX_CACHE_GB", "4.5")
    settings = Settings.from_env()
    assert settings.api_token == "env-token"
    assert settings.ai_model == "off"
    assert settings.max_cache_bytes == int(4.5 * 1024 * 1024 * 1024)
