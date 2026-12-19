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
    assert json.loads(text)["version"] == 1
    assert json.loads(text)["sample_rate"] == SR
    assert json.loads(text)["hop_ms"] == 20
