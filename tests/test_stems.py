import json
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

from app import separator as separator_module
from app import stems as stems_module
from app.config import Settings
from app.db import Database
from app.main import create_app
from app.separator import (
    MODEL_SPECS,
    MdxSeparator,
    ModelSpec,
    choose_runtime_budget,
    read_system_resources,
    separate_mid_side,
)
from app.stems import StemManager, soft_limit_stereo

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


def build_app(settings: Settings, *, separator=None, transcode_fn=None):
    database = Database(settings.data_dir / "karaoke.db")
    manager = StemManager(
        settings,
        database,
        separator=separator,
        decode_fn=fake_decode,
        encode_fn=fake_encode,
        transcode_fn=transcode_fn,
    )
    app = create_app(settings, stem_manager=manager)
    return manager, app


def upload_prepare(
    client: TestClient,
    stem_key: str,
    payload: bytes,
    song_key: str = "song-a",
    force: bool = False,
):
    return client.post(
        "/api/v1/stems/prepare",
        headers=AUTH,
        files={"file": ("song.bin", payload, "application/octet-stream")},
        data={
            "stem_key": stem_key,
            "song_key": song_key,
            "duration_sec": "1",
            "force": "true" if force else "false",
        },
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


def test_silent_vocal_stem_never_scores_the_full_mix(tmp_path):
    def instrumental(stereo, progress):
        return np.zeros_like(stereo), stereo

    _, app = build_app(make_settings(tmp_path), separator=instrumental)
    with TestClient(app) as client:
        job = upload_prepare(client, "instrumental", make_stereo().tobytes()).json()
        ready = wait_job(client, job["job_id"])
        assert ready["status"] == "ready"
        pitch = client.get(ready["urls"]["pitch.json"], headers=AUTH).json()
        assert pitch["bars"] == []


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
        assert pitch["version"] == 5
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

        # force=true 遇到同一 stem_key 的运行中任务仍复用，不重复计算
        forced = upload_prepare(client, "dup_key_01", payload, force=True)
        assert forced.status_code == 202
        assert forced.json()["job_id"] == job_id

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


def test_prepare_force_regenerates_cached_stem(tmp_path):
    settings = make_settings(tmp_path)
    _, app = build_app(settings)
    stereo = make_stereo(0.5)
    payload = stereo.astype("<f4").tobytes()

    with TestClient(app) as client:
        first = upload_prepare(client, "force_001", payload)
        assert first.status_code == 202
        job = wait_job(client, first.json()["job_id"])
        assert job["status"] == "ready", job

        # 默认 force=false 命中缓存直接 200
        cached = upload_prepare(client, "force_001", payload)
        assert cached.status_code == 200
        assert cached.json()["status"] == "ready"

        # 污染缓存产物后，force=true 应重新入队并覆盖缓存
        stem_dir = settings.data_dir / "stems" / "force_001"
        (stem_dir / "accompaniment.m4a").write_bytes(b"stale")
        legacy_pitch = {"version": 1, "sample_rate": 44100, "hop_ms": 20, "bars": []}
        (stem_dir / "pitch.json").write_text(json.dumps(legacy_pitch), encoding="utf-8")

        forced = upload_prepare(client, "force_001", payload, force=True)
        assert forced.status_code == 202
        body = forced.json()
        assert body["status"] == "queued"
        assert body["stem_key"] == "force_001"
        assert body["job_id"] != first.json()["job_id"]

        updated = wait_job(client, body["job_id"])
        assert updated["status"] == "ready", updated

        accompaniment = client.get(updated["urls"]["accompaniment.m4a"], headers=AUTH)
        assert accompaniment.content != b"stale"
        samples = np.frombuffer(accompaniment.content, dtype="<f4").reshape(2, -1)
        assert samples.shape == stereo.shape
        pitch = client.get(updated["urls"]["pitch.json"], headers=AUTH).json()
        assert pitch["version"] == 5
        assert len(pitch["bars"]) >= 1


def test_get_legacy_pitch_json_upgrades_with_decoded_audio(tmp_path, monkeypatch):
    settings = make_settings(tmp_path)
    _, app = build_app(settings)
    stem_dir = settings.data_dir / "stems" / "legacy_ok"
    stem_dir.mkdir(parents=True)
    legacy = {
        "version": 1,
        "sample_rate": 44100,
        "hop_ms": 20,
        "bars": [{"start_ms": 0, "end_ms": 300, "midi": 69.0}],
    }
    (stem_dir / "accompaniment.m4a").write_bytes(b"acc")
    (stem_dir / "vocals.m4a").write_bytes(b"voc")
    (stem_dir / "pitch.json").write_text(json.dumps(legacy), encoding="utf-8")

    t = np.arange(int(SR * 1.0)) / SR
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    monkeypatch.setattr(
        stems_module,
        "decode_mono_audio",
        lambda path, sample_rate=SR: tone,
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/stems/legacy_ok/pitch.json", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert body["version"] == 5
        assert body["sample_rate"] == 44100
        assert body["hop_ms"] == 20
        assert len(body["bars"]) >= 1
        assert abs(body["bars"][0]["midi"] - 69.0) <= 0.25

        stored = json.loads((stem_dir / "pitch.json").read_text(encoding="utf-8"))
        assert stored["version"] == 5
        assert list(stem_dir.glob("*.tmp")) == []


def test_get_legacy_pitch_json_falls_back_on_dummy_vocals(tmp_path):
    settings = make_settings(tmp_path)
    _, app = build_app(settings)
    stem_dir = settings.data_dir / "stems" / "legacy_bad"
    stem_dir.mkdir(parents=True)
    legacy = {
        "version": 1,
        "sample_rate": 44100,
        "hop_ms": 20,
        "bars": [{"start_ms": 0, "end_ms": 300, "midi": 60.0}],
    }
    (stem_dir / "accompaniment.m4a").write_bytes(b"acc")
    (stem_dir / "vocals.m4a").write_bytes(b"dummy-not-m4a")
    (stem_dir / "pitch.json").write_text(json.dumps(legacy), encoding="utf-8")

    with TestClient(app) as client:
        response = client.get("/api/v1/stems/legacy_bad/pitch.json", headers=AUTH)
        assert response.status_code == 200
        assert response.json() == legacy
        stored = json.loads((stem_dir / "pitch.json").read_text(encoding="utf-8"))
        assert stored == legacy
        assert list(stem_dir.glob("*.tmp")) == []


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
    assert MODEL_SPECS["inst_hq3"].n_fft == 6144
    assert MODEL_SPECS["inst_hq3"].dim_t == 256
    assert MODEL_SPECS["inst_hq3"].hop == 1024
    assert MODEL_SPECS["inst_hq3"].compensate == 1.035
    assert stems_module.AAC_BITRATE == "192k"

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


def test_default_ai_model_is_inst_main(tmp_path, monkeypatch):
    monkeypatch.delenv("AI_MODEL", raising=False)
    monkeypatch.setenv("API_TOKEN", "env-token")
    assert Settings.from_env().ai_model == "inst_main"
    assert Settings(api_token="env-token").ai_model == "inst_main"
    separator = MdxSeparator(Settings(api_token="env-token", data_dir=tmp_path))
    assert separator.model_name == "inst_main"

    monkeypatch.setenv("AI_MODEL", "mdx_kara2")
    assert Settings.from_env().ai_model == "mdx_kara2"


def test_soft_limit_stereo_transparent_and_limits_peaks():
    safe = np.array([[-0.88, 0.0, 0.5, 0.88], [-0.3, 0.1, -0.5, 0.88]], dtype=np.float32)
    limited_safe = soft_limit_stereo(safe)
    assert limited_safe.dtype == np.float32
    assert limited_safe.tobytes() == safe.tobytes()

    peaks = np.array([[1.5, -1.5, 10.0, -0.9]], dtype=np.float32)
    limited = soft_limit_stereo(peaks)
    assert np.all(np.abs(limited) <= 0.95)
    assert np.all(np.sign(limited) == np.sign(peaks))
    assert np.all(np.abs(limited) > 0.88)
    # 峰值越大压缩后绝对值单调增大，且始终不超过 ceiling
    assert 0.88 < float(np.abs(limited[0, 3])) < float(limited[0, 0]) <= float(limited[0, 2]) <= 0.95

    weird = np.array([[np.nan, np.inf, -np.inf]], dtype=np.float32)
    clean = soft_limit_stereo(weird)
    assert np.all(np.isfinite(clean))
    assert np.all(np.abs(clean) <= 0.95)
    assert float(clean[0, 0]) == 0.0


def test_run_inference_multichunk_sine_has_no_seam_spikes(tmp_path):
    class IdentitySession:
        def run(self, _outputs, feeds):
            return [feeds["input"]]

    settings = make_settings(tmp_path, ai_model="inst_hq3", idle_unload_sec=0)
    separator = MdxSeparator(settings)
    separator.spec = ModelSpec(
        filename="identity.onnx",
        n_fft=5120,
        dim_f=256,
        dim_t=48,
        hop=1024,
        compensate=1.0,
        stem_target="instrumental",
    )
    t = np.arange(int(SR * 1.5)) / SR
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([sine, sine], axis=0)

    output = separator._run_inference(IdentitySession(), "input", stereo, None)

    assert output.shape == stereo.shape
    assert np.all(np.isfinite(output))
    assert float(np.max(np.abs(output))) <= 0.6
    region = slice(int(SR * 0.2), int(SR * 1.2))
    assert float(np.max(np.abs(output[:, region] - stereo[:, region]))) < 0.02
    # 440Hz 0.5 幅度正弦相邻采样差约 0.031；接缝爆音会远超此上限
    assert float(np.max(np.abs(np.diff(output[:, region], axis=1)))) < 0.1
    separator.close()


class _IdentitySession:
    def run(self, _outputs, feeds):
        return [feeds["input"]]


def _oracle_total_frames(total_samples: int, n_fft: int, hop: int) -> int:
    """独立枚举：统计所有从 k=0 开始、窗支撑与 [0, total_samples) 相交的帧。"""
    if total_samples <= 0:
        return 0
    pad = n_fft // 2
    count = 0
    k = 0
    while k * hop - pad < total_samples:
        if k * hop + pad > 0:
            count += 1
        k += 1
    return count


def _bandlimited_identity_signal(total_samples: int, n_fft: int) -> np.ndarray:
    """落在模型保留频带内、首尾平滑为零的确定性立体声测试信号。"""
    if total_samples <= 0:
        return np.zeros((2, 0), dtype=np.float32)
    n = np.arange(total_samples, dtype=np.float64)
    left = 0.30 * np.cos(2.0 * np.pi * 30.0 * n / n_fft) + 0.20 * np.sin(
        2.0 * np.pi * 100.0 * n / n_fft + 0.4
    )
    right = 0.25 * np.cos(2.0 * np.pi * 30.0 * n / n_fft + 0.5) + 0.15 * np.sin(
        2.0 * np.pi * 100.0 * n / n_fft + 1.1
    )
    taper = min(1024, total_samples // 4)
    if taper >= 2:
        u = np.arange(taper, dtype=np.float64) / taper
        smooth = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
        envelope = np.ones(total_samples, dtype=np.float64)
        envelope[:taper] = smooth
        envelope[-taper:] = smooth[::-1]
        left *= envelope
        right *= envelope
    else:
        left[:] = 0.0
        right[:] = 0.0
    return np.stack([left, right], axis=0).astype(np.float32)


def test_total_frames_matches_independent_window_oracle(monkeypatch):
    hop = 1024
    for n_fft in (6144, 5120, 4096):
        pad = n_fft // 2
        lengths = {
            0,
            1,
            2,
            17,
            hop - 1,
            hop,
            hop + 1,
            pad - 1,
            pad,
            pad + 1,
            2 * hop - 1,
            2 * hop,
            2 * hop + 1,
        }
        # 覆盖 N%hop == 0/1/hop-1、最后 fc 很短（K=481 -> fc=33）及 step 边界
        for K in (4, 5, 33, 256, 257, 448, 449, 480, 481, 482, 673, 674):
            for n_candidate in (K * hop - pad - 1, K * hop - pad, K * hop - pad + 1):
                if n_candidate > 0:
                    lengths.add(n_candidate)
        for q in (1, 2, 3):
            base = q * 224 * hop
            for n_candidate in (base - 1, base, base + 1):
                if n_candidate > 0:
                    lengths.add(n_candidate)
        for total_samples in sorted(lengths):
            expected = _oracle_total_frames(total_samples, n_fft, hop)
            actual = separator_module._total_frames(total_samples, n_fft, hop)
            assert actual == expected, (n_fft, total_samples, actual, expected)

        # 尾部样本应被所有非负帧完整覆盖，OLA norm 达到稳态
        window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
        for total_samples in (hop - 1, hop, pad + 123, 44100, 44101, 489472):
            total_frames = separator_module._total_frames(total_samples, n_fft, hop)
            x = total_samples - 1
            if x < pad:
                continue
            selected_norm = 0.0
            for k in range(total_frames):
                offset = x - (k * hop - pad)
                if 0 <= offset < n_fft:
                    selected_norm += window[offset] ** 2
            # 所有会覆盖尾部样本的整数帧（含负下标，但尾部不应有负帧）必须包含在 [0, total_frames) 内
            expected_norm = 0.0
            for k in range(-n_fft, total_frames + n_fft):
                offset = x - (k * hop - pad)
                if 0 <= offset < n_fft:
                    expected_norm += window[offset] ** 2
                    if k >= 0:
                        assert k < total_frames, (n_fft, total_samples, k, total_frames)
                    else:
                        raise AssertionError((n_fft, total_samples, "tail covered by negative frame", k))
            assert abs(selected_norm - expected_norm) < 1e-9, (
                n_fft,
                total_samples,
                selected_norm,
                expected_norm,
            )


def test_run_inference_identity_fullband_short_audio_whole_signal(tmp_path):
    for n_fft in (6144, 4096):
        settings = make_settings(tmp_path, ai_model="inst_hq3", idle_unload_sec=0)
        separator = MdxSeparator(settings)
        separator.spec = ModelSpec(
            filename="identity.onnx",
            n_fft=n_fft,
            dim_f=n_fft // 2 + 1,
            dim_t=48,
            hop=1024,
            compensate=1.0,
            stem_target="instrumental",
        )
        for total_samples in (0, 1, 2, 17, 1023, 1024, 1025, 2047, 2048, 2049):
            n = np.arange(total_samples, dtype=np.float64)
            left = (0.2 * np.sin(0.013 * n) + 0.05).astype(np.float32)
            right = (0.15 * np.cos(0.021 * n) - 0.03).astype(np.float32)
            stereo = np.stack([left, right], axis=0) if total_samples else np.zeros((2, 0), np.float32)
            output = separator._run_inference(_IdentitySession(), "input", stereo, None)
            assert output.shape == stereo.shape
            assert np.all(np.isfinite(output))
            if total_samples:
                assert float(np.max(np.abs(output - stereo))) < 2e-5, (n_fft, total_samples)
        separator.close()


def test_run_inference_identity_bandlimited_real_specs_whole_signal(tmp_path):
    hop = 1024
    dim_t = 256
    overlap = min(32, dim_t // 4)
    step = dim_t - overlap
    specs = [
        ("inst_main", 5120, 2048, 2e-4),
        ("inst_hq3", 6144, 3072, 2e-4),
        ("mdx_kara2", 5120, 2048, 2e-4),
        ("mdx_synthetic_4096", 4096, 2048, 2e-4),
    ]
    for name, n_fft, dim_f, tolerance in specs:
        pad = n_fft // 2
        settings = make_settings(tmp_path, ai_model="inst_hq3", idle_unload_sec=0)
        separator = MdxSeparator(settings)
        separator.spec = ModelSpec(
            filename=f"{name}.onnx",
            n_fft=n_fft,
            dim_f=dim_f,
            dim_t=dim_t,
            hop=hop,
            compensate=1.0,
            stem_target="instrumental",
        )
        lengths = {
            pad - 1,
            pad,
            pad + 1,
            hop - 1,
            hop,
            hop + 1,
            2 * hop - 1,
            2 * hop,
            2 * hop + 1,
        }
        # N%step 临近边界与 step 帧块边界
        for K in (1, 2, 3, 448, 449, 480, 481, 482):
            for n_candidate in (K * hop - pad - 1, K * hop - pad, K * hop - pad + 1):
                if n_candidate > 0:
                    lengths.add(n_candidate)
        for q in (1, 2):
            base = q * step * hop
            for n_candidate in (base - 1, base, base + 1, base + hop - 1):
                if n_candidate > 0:
                    lengths.add(n_candidate)
        # 控制总耗时：长样本只保留关键的 fc 很短 / step 临界点
        step_base = 2 * step * hop
        selected_lengths = sorted(
            n
            for n in lengths
            if n <= 20000
            or n
            in (
                480 * hop - pad + 1,
                481 * hop - pad,
                481 * hop - pad + 1,
                482 * hop - pad,
                step_base - 1,
                step_base,
                step_base + 1,
            )
        )
        for total_samples in selected_lengths:
            stereo = _bandlimited_identity_signal(total_samples, n_fft)
            output = separator._run_inference(_IdentitySession(), "input", stereo, None)
            assert output.shape == stereo.shape
            assert np.all(np.isfinite(output))
            error = np.abs(output - stereo)
            max_error = float(np.max(error))
            tail_error = float(np.max(error[:, max(0, total_samples - 4096):]))
            assert max_error < tolerance, (name, total_samples, max_error)
            assert tail_error < tolerance, (name, total_samples, tail_error)
        separator.close()


def test_read_system_resources_returns_expected_fields():
    resources = read_system_resources()
    assert set(resources) == {"cpu_count", "mem_available_mb", "load_1m"}
    assert isinstance(resources["cpu_count"], int) and resources["cpu_count"] >= 1
    assert isinstance(resources["mem_available_mb"], int) and resources["mem_available_mb"] >= 0
    assert isinstance(resources["load_1m"], float)


def test_choose_runtime_budget_adapts_to_load_and_memory(monkeypatch):
    def fake_resources(cpu_count, load_1m, mem_available_mb):
        monkeypatch.setattr(
            separator_module,
            "read_system_resources",
            lambda: {
                "cpu_count": cpu_count,
                "load_1m": load_1m,
                "mem_available_mb": mem_available_mb,
            },
        )

    # 高负载（>= 核数 * 0.85）：降档 1 线程，内存充裕仍开启 mem_pattern
    fake_resources(4, 3.5, 4096)
    assert choose_runtime_budget(2) == (1, True, False)

    # 低内存（< 900MB）：1 线程 + 关闭 mem_pattern + 推理完立即释放
    fake_resources(4, 0.1, 800)
    assert choose_runtime_budget(2) == (1, False, True)

    # 内存偏紧但 >= 900MB：线程不降档，关闭 mem_pattern，不立即释放
    fake_resources(4, 0.1, 1000)
    assert choose_runtime_budget(2) == (2, False, False)

    # 内存充裕：按上限线程运行并开启 mem_pattern
    fake_resources(4, 0.2, 4096)
    assert choose_runtime_budget(2) == (2, True, False)

    # max_threads <= 0 自动取满核；超过核数时封顶
    assert choose_runtime_budget(0) == (4, True, False)
    assert choose_runtime_budget(-1) == (4, True, False)
    assert choose_runtime_budget(99) == (4, True, False)


def test_staging_upload_commit_and_download_flow(tmp_path):
    transcoded: list[tuple[str, str]] = []

    def fake_transcode(src: Path, dst: Path) -> None:
        transcoded.append((src.name, dst.name))
        dst.write_bytes(b"transcoded:" + src.read_bytes())

    settings = make_settings(tmp_path)
    manager, app = build_app(settings, transcode_fn=fake_transcode)

    m4a_bytes = b"\x00\x00\x00\x18ftypM4A " + b"fake-aac-accompaniment"
    raw_vocals = b"raw-non-m4a-vocals-bytes"
    pitch = {
        "version": 1,
        "sample_rate": 44100,
        "hop_ms": 20,
        "bars": [{"start_ms": 0, "end_ms": 500, "midi": 69.0}],
    }

    with TestClient(app) as client:
        # 鉴权
        assert client.put(
            "/api/v1/stems/staging/pc_stem_01/accompaniment", content=b"x"
        ).status_code == 401
        assert client.post(
            "/api/v1/stems/staging/pc_stem_01/commit", json={}
        ).status_code == 401

        # 非法 stem_key / asset / 未就绪提交 / 非法 pitch
        assert client.put(
            "/api/v1/stems/staging/ab/accompaniment", content=b"x", headers=AUTH
        ).status_code == 400
        assert client.put(
            "/api/v1/stems/staging/pc_stem_01/secret", content=b"x", headers=AUTH
        ).status_code == 400
        assert client.post(
            "/api/v1/stems/staging/pc_stem_01/commit", json={}, headers=AUTH
        ).status_code == 400
        assert client.put(
            "/api/v1/stems/staging/pc_stem_01/pitch",
            content=b'{"no_bars": []}',
            headers=AUTH,
        ).status_code == 400
        assert client.put(
            "/api/v1/stems/staging/pc_stem_01/pitch",
            content=b"not-json",
            headers=AUTH,
        ).status_code == 400

        # 超过单资产大小上限 -> 413（不留下残缺文件）
        oversize = b"\x00" * (settings.max_upload_bytes + 1)
        assert client.put(
            "/api/v1/stems/staging/pc_stem_01/vocals",
            content=oversize,
            headers=AUTH,
        ).status_code == 413

        acc = client.put(
            "/api/v1/stems/staging/pc_stem_01/accompaniment",
            content=m4a_bytes,
            headers=AUTH,
        )
        assert acc.status_code == 200
        assert acc.json() == {
            "ok": True,
            "stem_key": "pc_stem_01",
            "asset": "accompaniment",
            "bytes": len(m4a_bytes),
        }

        voc = client.put(
            "/api/v1/stems/staging/pc_stem_01/vocals",
            content=raw_vocals,
            headers=AUTH,
        )
        assert voc.status_code == 200
        assert voc.json()["bytes"] == len(raw_vocals)

        pit = client.put(
            "/api/v1/stems/staging/pc_stem_01/pitch",
            content=json.dumps(pitch).encode("utf-8"),
            headers=AUTH,
        )
        assert pit.status_code == 200
        assert pit.json()["bytes"] > 0

        commit = client.post(
            "/api/v1/stems/staging/pc_stem_01/commit",
            json={"song_key": "song-pc", "duration_sec": 240, "model": "pc_mdx_kara2"},
            headers=AUTH,
        )
        assert commit.status_code == 200
        body = commit.json()
        assert body["ready"] is True
        assert body["stem_key"] == "pc_stem_01"
        assert set(body["urls"]) == {"accompaniment.m4a", "vocals.m4a", "pitch.json"}

        check = client.post(
            "/api/v1/stems/check", json={"stem_key": "pc_stem_01"}, headers=AUTH
        )
        assert check.status_code == 200
        assert check.json() == {"ready": True, "urls": body["urls"]}

        acc_dl = client.get(body["urls"]["accompaniment.m4a"], headers=AUTH)
        voc_dl = client.get(body["urls"]["vocals.m4a"], headers=AUTH)
        pit_dl = client.get(body["urls"]["pitch.json"], headers=AUTH)
        assert acc_dl.status_code == voc_dl.status_code == pit_dl.status_code == 200
        assert acc_dl.headers["content-type"].startswith("audio/mp4")
        assert voc_dl.headers["content-type"].startswith("audio/mp4")
        assert pit_dl.headers["content-type"].startswith("application/json")
        # ftyp 文件直接复制，非 M4A 走转码
        assert acc_dl.content == m4a_bytes
        assert voc_dl.content == b"transcoded:" + raw_vocals
        assert pit_dl.json() == pitch
        assert transcoded == [("vocals.upload", "vocals.m4a")]

        row = manager.db.get_stem_cache("pc_stem_01")
        assert row is not None
        assert row["model"] == "pc_mdx_kara2"
        assert row["song_key"] == "song-pc"
        assert row["duration_sec"] == 240

        # staging 临时目录与 commit 临时目录均已清理
        assert not (settings.data_dir / "staging" / "pc_stem_01").exists()
        assert list((settings.data_dir / "stems").glob(".commit-*")) == []
