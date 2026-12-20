import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from app.pitch import (
    CREPE_MODEL_PATH,
    MIN_BAR_MS,
    PITCH_VERSION,
    build_pitch_document,
    dumps_pitch,
    extract_pitch_bars,
)

SR = 44100


def make_tone(freq_hz: float, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def make_silence(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.float32)


def test_extract_pitch_bars_tracks_a4_and_c4_and_ignores_silence():
    first_end_ms = 1500
    silence_ms = 800
    second_start_ms = first_end_ms + silence_ms
    signal = np.concatenate(
        [make_tone(440.0, 1.5), make_silence(0.8), make_tone(261.63, 1.5)]
    )

    bars = extract_pitch_bars(signal, sample_rate=SR, hop_ms=20)

    assert len(bars) == 2
    a4, c4 = bars

    # A4 = 440Hz -> MIDI 69；C4 ≈ 261.63Hz -> MIDI 60
    assert abs(a4["midi"] - 69.0) <= 0.25
    assert abs(c4["midi"] - 60.0) <= 0.25

    # 时间分段与静音段（中部 800ms 不应出现音条）
    assert a4["start_ms"] <= 80
    assert 1400 <= a4["end_ms"] <= 1600
    assert 2200 <= c4["start_ms"] <= 2400
    assert 3700 <= c4["end_ms"] <= 3900
    assert a4["end_ms"] <= second_start_ms <= c4["start_ms"]

    for bar in bars:
        assert bar["end_ms"] - bar["start_ms"] >= MIN_BAR_MS
        assert isinstance(bar["start_ms"], int) and isinstance(bar["end_ms"], int)
        assert isinstance(bar["midi"], float)


def test_extract_pitch_bars_returns_empty_for_silence():
    assert extract_pitch_bars(make_silence(1.0), sample_rate=SR) == []
    assert extract_pitch_bars(np.zeros(0, dtype=np.float32), sample_rate=SR) == []


def test_pitch_json_document_is_compact_and_versioned():
    bars = extract_pitch_bars(make_tone(440.0, 1.0), sample_rate=SR, hop_ms=20)
    assert bars
    text = dumps_pitch(bars, sample_rate=SR, hop_ms=20)
    assert ", " not in text and ": " not in text
    assert json.loads(text) == build_pitch_document(bars, sample_rate=SR, hop_ms=20)
    assert json.loads(text)["version"] == PITCH_VERSION == 5
    assert json.loads(text)["sample_rate"] == SR
    assert json.loads(text)["hop_ms"] == 20


def make_vibrato_tone(freq_hz: float, seconds: float, depth_semitones: float = 0.4, rate_hz: float = 5.5, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    phase = 2.0 * np.pi * freq_hz * np.cumsum(2.0 ** (depth_semitones * np.sin(2.0 * np.pi * rate_hz * t) / 12.0)) / SR
    return (amplitude * np.sin(phase)).astype(np.float32)


def test_vibrato_a4_produces_single_smooth_bar():
    bars = extract_pitch_bars(make_vibrato_tone(440.0, 2.0), sample_rate=SR, hop_ms=20)
    assert len(bars) == 1
    assert bars[0]["midi"] == 69.0
    assert bars[0]["end_ms"] - bars[0]["start_ms"] >= 1700


def test_short_noise_burst_is_filtered_out():
    tone = make_tone(440.0, 1.0)
    rng = np.random.default_rng(0)
    start = int(SR * 0.4)
    length = int(SR * 0.06)
    tone[start:start + length] = (0.5 * rng.uniform(-1.0, 1.0, length)).astype(np.float32)
    bars = extract_pitch_bars(tone, sample_rate=SR, hop_ms=20)
    assert len(bars) == 1
    assert abs(bars[0]["midi"] - 69.0) <= 0.01
    assert bars[0]["end_ms"] - bars[0]["start_ms"] >= 800


def test_short_silent_gap_between_same_notes_is_bridged():
    signal = np.concatenate([
        make_tone(440.0, 0.3),
        make_silence(0.06),
        make_tone(440.0, 0.3),
    ])
    bars = extract_pitch_bars(signal, sample_rate=SR, hop_ms=20)
    assert len(bars) == 1
    assert abs(bars[0]["midi"] - 69.0) <= 0.01
    assert bars[0]["end_ms"] - bars[0]["start_ms"] >= 550


def test_quiet_breath_segment_is_gated_out():
    # 0.04 ≈ 主段 0.5 的 8%，位于 CREPE 自适应门限（中位 RMS 的 10%）之下
    signal = np.concatenate([
        make_tone(440.0, 1.0, amplitude=0.5),
        make_tone(660.0, 0.5, amplitude=0.04),
    ])
    bars = extract_pitch_bars(signal, sample_rate=SR, hop_ms=20)
    assert len(bars) == 1
    assert abs(bars[0]["midi"] - 69.0) <= 0.01
    assert bars[0]["end_ms"] <= 1100


def _crepe_available() -> bool:
    if not CREPE_MODEL_PATH.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


requires_crepe = pytest.mark.skipif(
    not _crepe_available(), reason="onnxruntime or crepe_small.onnx unavailable"
)


def test_pitch_version_is_5():
    assert PITCH_VERSION == 5


def test_rejects_shared_instrument_but_keeps_quiet_independent_melody():
    backing = make_tone(440.0, 1.0)
    leak = backing * 0.18
    melody = make_tone(330.0, 1.0) * 0.18
    bars = extract_pitch_bars(np.concatenate([leak, melody]), sample_rate=SR,
                              accompaniment=np.tile(backing, 2))
    assert bars and all(bar["start_ms"] >= 900 for bar in bars)
    assert any(abs(bar["midi"] - 64) < 0.5 for bar in bars)
    assert extract_pitch_bars(backing, sample_rate=SR, accompaniment=backing)


def make_harmonic_tone(fundamental_hz: float, seconds: float = 1.5) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    signal = (
        0.15 * np.sin(2.0 * np.pi * fundamental_hz * t)
        + 1.0 * np.sin(2.0 * np.pi * 2.0 * fundamental_hz * t)
        + 0.6 * np.sin(2.0 * np.pi * 3.0 * fundamental_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * 4.0 * fundamental_hz * t)
    )
    return (0.25 * signal).astype(np.float32)


@requires_crepe
@pytest.mark.parametrize(
    ("freq_hz", "midi"),
    [(82.41, 40.0), (110.0, 45.0), (196.0, 55.0), (261.63, 60.0)],
)
def test_crepe_tracks_weak_fundamental_harmonic_tones_without_octave_error(freq_hz, midi):
    bars = extract_pitch_bars(make_harmonic_tone(freq_hz), sample_rate=SR, hop_ms=20)
    assert bars
    dominant = max(bars, key=lambda bar: bar["end_ms"] - bar["start_ms"])
    assert abs(dominant["midi"] - midi) <= 0.5, (freq_hz, dominant)
    assert all(abs(bar["midi"] - midi) <= 0.5 for bar in bars), bars


@requires_crepe
def test_crepe_returns_no_bars_for_silence_and_low_level_noise():
    rng = np.random.default_rng(7)
    noise = (0.004 * rng.standard_normal(int(SR * 1.0))).astype(np.float32)
    assert extract_pitch_bars(make_silence(1.0), sample_rate=SR) == []
    assert extract_pitch_bars(noise, sample_rate=SR) == []


def test_yin_fallback_when_crepe_model_missing(tmp_path):
    bars = extract_pitch_bars(
        make_tone(440.0, 1.0),
        sample_rate=SR,
        hop_ms=20,
        model_path=tmp_path / "missing.onnx",
    )
    assert bars
    dominant = max(bars, key=lambda bar: bar["end_ms"] - bar["start_ms"])
    assert abs(dominant["midi"] - 69.0) <= 0.25


def test_legacy_pitch_json_v2_upgrades_to_v5(tmp_path, monkeypatch):
    from app import stems as stems_module
    from app.config import Settings
    from app.db import Database

    settings = Settings(api_token="test-token", data_dir=tmp_path / "data", ai_model="off")
    db = Database(settings.data_dir / "karaoke.db")
    manager = stems_module.StemManager(settings, db)
    try:
        stem_dir = settings.data_dir / "stems" / "legacy_v2"
        stem_dir.mkdir(parents=True)
        pitch_path = stem_dir / "pitch.json"
        legacy = {
            "version": 2,
            "sample_rate": SR,
            "hop_ms": 20,
            "bars": [{"start_ms": 0, "end_ms": 300, "midi": 60.0}],
        }
        pitch_path.write_text(json.dumps(legacy), encoding="utf-8")
        (stem_dir / "vocals.m4a").write_bytes(b"voc")
        tone = make_tone(440.0, 1.0)
        monkeypatch.setattr(
            stems_module, "decode_mono_audio", lambda path, sample_rate=SR: tone
        )

        manager.upgrade_pitch_if_needed("legacy_v2", pitch_path)

        upgraded = json.loads(pitch_path.read_text(encoding="utf-8"))
        assert upgraded["version"] == 5
        assert len(upgraded["bars"]) >= 1
        assert abs(upgraded["bars"][0]["midi"] - 69.0) <= 0.5
    finally:
        manager.shutdown()
