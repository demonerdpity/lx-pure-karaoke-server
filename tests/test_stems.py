import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from app.separator import MODEL_SPECS, MdxSeparator, separate_mid_side
from app.stems import StemManager

TOKEN = "test-secret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
SR = 44100


def fake_decode(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<f4").reshape(2, -1).copy()


def fake_encode(samples: np.ndarray, out_path: Path) -> None:
    out_path.write_bytes(np.asarray(samples, dtype="<f4").tobytes())


def make_stereo(seconds: float = 1.0, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    center = 0.4 * np.sin(2.0 * np.pi * freq * t)
    bass = 0.2 * np.sin(2.0 * np.pi * 100.0 * t)
    side = 0.1 * np.sin(2.0 * np.pi * 200.0 * t)
    left = center + bass + side
    right = center + bass - side
    return np.stack([left, right], axis=0).astype(np.float32)


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "api_token": TOKEN,
        "data_dir": tmp_path / "data",
        "ai_model": "off",
        "max_concurrency": 1,
        "max_cpu_threads": 2,
        "max_cache_gb": 2.0,
        "idle_unload_sec": 120,
        "max_upload_mb": 1,
    }
    values.update(overrides)
    return Settings(**values)


def build_app(settings: Settings, *, separator=None):
    database = Database(settings.data_dir / "karaoke.db")
    manager = StemManager(
        settings,
        database,
        separator=separator,
        decode_fn=fake_decode,
        encode_fn=fake_encode,
    )
    app = create_app(settings, stem_manager=manager)
    return manager, app


def upload_prepare(client: TestClient, stem_key: str, payload: bytes, song_key: str = "song-a"):
    return client.post(
        "/api/v1/stems/prepare",
        headers=AUTH,
        files={"file": ("song.bin", payload, "application/octet-stream")},
        data={"stem_key": stem_key, "song_key": song_key, "duration_sec": "1"},
    )


def wait_job(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    last: dict | None = None
    while time.time() < deadline:
        response = client.get(f"/api/v1/stems/jobs/{job_id}", headers=AUTH)
        assert response.status_code == 200
        last = response.json()
        assert 0 <= last["progress"] <= 100
        if last["status"] in ("ready", "failed"):
            return last
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish: {last}")


def test_stem_pipeline_assets_cache_and_auth(tmp_path):
    settings = make_settings(tmp_path)
    manager, app = build_app(settings)
    stereo = make_stereo(1.0)
    payload = stereo.astype("<f4").tobytes()

    with TestClient(app) as client:
        # 鉴权保护
        assert client.post("/api/v1/stems/check", json={"stem_key": "song_001"}).status_code == 401
        assert client.get("/api/v1/stems/jobs/abc").status_code == 401
        assert client.get("/api/v1/stems/song_001/pitch.json").status_code == 401

        # 初始缓存未命中
        response = client.post("/api/v1/stems/check", json={"stem_key": "song_001"}, headers=AUTH)
        assert response.status_code == 200
        assert response.json() == {"ready": False}

        # 提交异步任务 -> 202 queued
        response = upload_prepare(client, "song_001", payload)
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "queued"
        assert body["progress"] == 0
        assert body["stem_key"] == "song_001"
        job_id = body["job_id"]

        # 轮询直到 ready
        job = wait_job(client, job_id)
        assert job["status"] == "ready", job
        assert job["stage"] == "ready"
        assert job["progress"] == 100
        assert job["error"] is None
        urls = job["urls"]
        assert set(urls) == {"accompaniment.m4a", "vocals.m4a", "pitch.json"}
        for url in urls.values():
            assert url.startswith("/api/v1/stems/song_001/")

        # 下载三件套
        raw_acc = client.get(urls["accompaniment.m4a"], headers=AUTH)
        raw_voc = client.get(urls["vocals.m4a"], headers=AUTH)
        raw_pitch = client.get(urls["pitch.json"], headers=AUTH)
        assert raw_acc.status_code == raw_voc.status_code == raw_pitch.status_code == 200
        assert raw_acc.headers["content-type"].startswith("audio/mp4")
        assert raw_voc.headers["content-type"].startswith("audio/mp4")
        assert raw_pitch.headers["content-type"].startswith("application/json")

        accompaniment = np.frombuffer(raw_acc.content, dtype="<f4").reshape(2, -1)
        vocals = np.frombuffer(raw_voc.content, dtype="<f4").reshape(2, -1)
        assert accompaniment.shape == vocals.shape == stereo.shape
        # 相位恒等式：vocals + accompaniment == mix
        assert np.allclose(vocals + accompaniment, stereo, atol=1e-5)
        # 150Hz 以下低频保留在伴奏轨（中心 100Hz 低频不应出现在人声轨）
        assert float(np.max(np.abs(vocals))) < 0.45

        pitch = raw_pitch.json()
        assert pitch["version"] == 1
        assert pitch["sample_rate"] == 44100
        assert pitch["hop_ms"] == 20
        assert len(pitch["bars"]) >= 1
        reference = max(pitch["bars"], key=lambda bar: bar["end_ms"] - bar["start_ms"])
        assert abs(reference["midi"] - 69.0) <= 0.25

        # 缓存命中：check 返回 ready + urls，prepare 返回 200 ready
        check = client.post("/api/v1/stems/check", json={"stem_key": "song_001"}, headers=AUTH)
        assert check.status_code == 200
        assert check.json()["ready"] is True
        assert check.json()["urls"] == urls

        before = manager.db.get_stem_cache("song_001")
        assert before is not None and before["size_bytes"] > 0 and before["model"] == "mid_side"
        assert before["song_key"] == "song-a" and before["duration_sec"] == 1

        again = upload_prepare(client, "song_001", payload)
        assert again.status_code == 200
        assert again.json()["status"] == "ready"
        assert again.json()["urls"] == urls

        after = manager.db.get_stem_cache("song_001")
        assert after["last_accessed_at"] > before["last_accessed_at"]

        # 仅允许三件套资产
        assert client.get("/api/v1/stems/song_001/secret.txt", headers=AUTH).status_code == 404
        assert client.get("/api/v1/stems/song_999/pitch.json", headers=AUTH).status_code == 404
        assert client.get("/api/v1/stems/jobs/no-such-job", headers=AUTH).status_code == 404

        # stem_key 严格校验（防路径穿越）
        assert client.post("/api/v1/stems/check", json={"stem_key": "../evil"}, headers=AUTH).status_code == 400
        assert client.post("/api/v1/stems/check", json={"stem_key": "abc"}, headers=AUTH).status_code == 400
        bad = upload_prepare(client, "a/b", payload)
        assert bad.status_code == 400
        assert not (settings.data_dir / "stems" / "a").exists()

        # health 缓存统计
        health = client.get("/api/v1/health", headers=AUTH).json()
        assert health["cache_used_bytes"] == before["size_bytes"]
        assert health["max_cache_bytes"] == settings.max_cache_bytes


def test_prepare_reuses_inflight_job_for_same_key(tmp_path):
    gate = threading.Event()
    started = threading.Event()

    def gated_separator(stereo, progress_cb):
        started.set()
        assert gate.wait(timeout=5.0)
        return separate_mid_side(stereo, sr=SR, progress_cb=progress_cb)

    settings = make_settings(tmp_path)
    _, app = build_app(settings, separator=gated_separator)
    payload = make_stereo(0.5).astype("<f4").tobytes()

    with TestClient(app) as client:
        first = upload_prepare(client, "dup_key_01", payload)
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        assert started.wait(timeout=5.0)

        second = upload_prepare(client, "dup_key_01", payload)
        assert second.status_code == 202
        assert second.json()["job_id"] == job_id

        gate.set()
        job = wait_job(client, job_id)
        assert job["status"] == "ready", job
        # 临时上传文件均已清理
        leftovers = list((settings.data_dir / "tmp").glob("*.upload"))
        assert leftovers == []


def test_lru_prunes_oldest_stem_when_cache_over_limit(tmp_path):
    one_stem_bytes = 2 * 2 * SR * 4 + 4096  # 1 秒音频两轨 f32 + pitch.json 余量
    limit_bytes = int(one_stem_bytes * 2.4)  # 可容纳 2 个 stem，3 个超限
    settings = make_settings(tmp_path, max_cache_gb=limit_bytes / (1024 ** 3))
    manager, app = build_app(settings)
    payload = make_stereo(1.0).astype("<f4").tobytes()

    with TestClient(app) as client:
        for key in ("lru_one", "lru_two"):
            response = upload_prepare(client, key, payload)
            assert response.status_code == 202
            job = wait_job(client, response.json()["job_id"])
            assert job["status"] == "ready", job

        assert client.post("/api/v1/stems/check", json={"stem_key": "lru_one"}, headers=AUTH).json()["ready"]
        assert client.post("/api/v1/stems/check", json={"stem_key": "lru_two"}, headers=AUTH).json()["ready"]

        # 访问 lru_one 刷新其 last_accessed_at，使其比 lru_two 更新
        assert client.get("/api/v1/stems/lru_one/pitch.json", headers=AUTH).status_code == 200

        response = upload_prepare(client, "lru_three", payload)
        assert response.status_code == 202
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "ready", job

        # 最旧的 lru_two 被淘汰，lru_one 与 lru_three 保留
        assert client.post("/api/v1/stems/check", json={"stem_key": "lru_two"}, headers=AUTH).json()["ready"] is False
        assert not (settings.data_dir / "stems" / "lru_two").exists()
        assert manager.db.get_stem_cache("lru_two") is None

        assert client.post("/api/v1/stems/check", json={"stem_key": "lru_one"}, headers=AUTH).json()["ready"] is True
        assert client.post("/api/v1/stems/check", json={"stem_key": "lru_three"}, headers=AUTH).json()["ready"] is True
        assert (settings.data_dir / "stems" / "lru_one").is_dir()
        assert (settings.data_dir / "stems" / "lru_three").is_dir()

        health = client.get("/api/v1/health", headers=AUTH).json()
        assert 0 < health["cache_used_bytes"] <= settings.max_cache_bytes


def test_prepare_rejects_upload_over_max_upload_mb_with_413(tmp_path):
    settings = make_settings(tmp_path, max_upload_mb=1)
    _, app = build_app(settings)
    oversize = b"\x00" * (settings.max_upload_bytes + 16)

    with TestClient(app) as client:
        response = upload_prepare(client, "too_big_01", oversize)
        assert response.status_code == 413
        assert client.post(
            "/api/v1/stems/check", json={"stem_key": "too_big_01"}, headers=AUTH
        ).json() == {"ready": False}
        assert list((settings.data_dir / "tmp").glob("*.upload")) == []


def test_failed_job_reports_error_and_releases_key(tmp_path):
    def broken_separator(stereo, progress_cb):
        raise RuntimeError("separator exploded")

    settings = make_settings(tmp_path)
    manager, app = build_app(settings, separator=broken_separator)
    payload = make_stereo(0.5).astype("<f4").tobytes()

    with TestClient(app) as client:
        first = upload_prepare(client, "fail_key_01", payload)
        assert first.status_code == 202
        job = wait_job(client, first.json()["job_id"])
        assert job["status"] == "failed"
        assert job["stage"] == "failed"
        assert "separator exploded" in job["error"]
        assert "urls" not in job
        assert not (settings.data_dir / "stems" / "fail_key_01").exists()
        assert list((settings.data_dir / "stems").glob(".staging-*")) == []
        assert list((settings.data_dir / "tmp").glob("*.upload")) == []

        # 失败后同一 stem_key 可重新提交新任务
        second = upload_prepare(client, "fail_key_01", payload)
        assert second.status_code == 202
        assert second.json()["job_id"] != first.json()["job_id"]
        job2 = wait_job(client, second.json()["job_id"])
        assert job2["status"] == "failed"


def test_missing_ai_model_falls_back_to_mid_side(tmp_path, monkeypatch):
    monkeypatch.delenv("MODEL_URL", raising=False)
    settings = make_settings(tmp_path, ai_model="mdx_kara2")
    manager, app = build_app(settings)
    stereo = make_stereo(0.5)
    payload = stereo.astype("<f4").tobytes()

    with TestClient(app) as client:
        response = upload_prepare(client, "fallback_01", payload)
        assert response.status_code == 202
        job = wait_job(client, response.json()["job_id"])
        assert job["status"] == "ready", job
        row = manager.db.get_stem_cache("fallback_01")
        assert row is not None and row["model"] == "mid_side"
        raw = client.get(job["urls"]["accompaniment.m4a"], headers=AUTH)
        accompaniment = np.frombuffer(raw.content, dtype="<f4").reshape(2, -1)
        raw_v = client.get(job["urls"]["vocals.m4a"], headers=AUTH)
        vocals = np.frombuffer(raw_v.content, dtype="<f4").reshape(2, -1)
        assert np.allclose(vocals + accompaniment, stereo, atol=1e-5)


def test_model_specs_and_idle_release(tmp_path):
    assert MODEL_SPECS["mdx_kara2"].filename == "UVR_MDXNET_KARA_2.onnx"
    assert MODEL_SPECS["mdx_kara2"].n_fft == 5120
    assert MODEL_SPECS["mdx_kara2"].compensate == 1.065
    assert MODEL_SPECS["mdx_kara2"].stem_target == "instrumental"
    assert MODEL_SPECS["mdx_kara2"].dim_f == 2048
    assert MODEL_SPECS["inst_hq3"].filename == "UVR-MDX-NET-Inst_HQ_3.onnx"
    assert MODEL_SPECS["inst_hq3"].stem_target == "instrumental"
    assert MODEL_SPECS["inst_hq3"].dim_f == 3072

    settings = make_settings(tmp_path, ai_model="mdx_kara2", idle_unload_sec=0)
    separator = MdxSeparator(settings)
    # 形状与 dim_f / dim_t 不符应报错
    with pytest.raises(RuntimeError):
        separator._validate_input_shape([1, 4, 2048, 64])
    separator._validate_input_shape([1, 4, 2048, 256])

    separator._session = object()
    separator._input_name = "input"
    separator._active = 1
    assert separator.release_if_idle() is False
    separator._active = 0
    assert separator.release_if_idle() is True
    assert separator._session is None
    separator.close()
