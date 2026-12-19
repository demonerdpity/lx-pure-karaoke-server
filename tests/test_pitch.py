import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from app.pitch import (
    MIN_BAR_MS,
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
    assert json.loads(text)["version"] == 2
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
    signal = np.concatenate([
        make_tone(440.0, 1.0, amplitude=0.5),
        make_tone(660.0, 0.5, amplitude=0.05),
    ])
    bars = extract_pitch_bars(signal, sample_rate=SR, hop_ms=20)
    assert len(bars) == 1
    assert abs(bars[0]["midi"] - 69.0) <= 0.01
    assert bars[0]["end_ms"] <= 1100
