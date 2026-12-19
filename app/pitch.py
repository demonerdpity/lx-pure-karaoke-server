from __future__ import annotations

import json

import numpy as np

PITCH_VERSION = 1
MIN_FREQ_HZ = 75.0
MAX_FREQ_HZ = 1050.0
YIN_THRESHOLD = 0.15
SILENCE_RMS = 0.01
MEDIAN_WINDOW = 5
MERGE_SEMITONES = 0.6
MIN_BAR_MS = 80


def _frame_midi(
    frame: np.ndarray,
    sample_rate: int,
    tau_min: int,
    tau_max: int,
) -> float | None:
    """对单帧做 YIN 基频估计，返回 MIDI 浮点值；静音或非周期帧返回 None。"""
    window_len = frame.size - tau_max
    if window_len <= 0:
        return None
    rms = float(np.sqrt(np.mean(frame[:window_len] ** 2)))
    if rms < SILENCE_RMS:
        return None

    # 差分函数 d(tau) = sum_{j=0}^{W-1} (x[j] - x[j + tau])^2, tau = 1..tau_max
    base = frame[:window_len]
    windows = np.lib.stride_tricks.sliding_window_view(frame, window_len)
    diff = np.sum((windows[1:tau_max + 1] - base) ** 2, axis=1)

    # CMNDF: d'(tau) = d(tau) * tau / sum_{j=1..tau} d(j)
    cumulative = np.cumsum(diff)
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    cmndf = diff * taus / np.maximum(cumulative, 1e-12)

    search = cmndf[tau_min - 1:tau_max]
    below = np.flatnonzero(search < YIN_THRESHOLD)
    if below.size == 0:
        return None

    idx = int(below[0]) + tau_min - 1  # cmndf 下标（对应 tau = idx + 1）
    while idx + 1 < tau_max and cmndf[idx + 1] < cmndf[idx]:
        idx += 1

    tau = float(idx + 1)
    # 抛物线插值细化周期
    if 0 < idx < tau_max - 1:
        s0 = float(cmndf[idx - 1])
        s1 = float(cmndf[idx])
        s2 = float(cmndf[idx + 1])
        denom = s0 - 2.0 * s1 + s2
        if abs(denom) > 1e-12:
            shift = 0.5 * (s0 - s2) / denom
            if abs(shift) <= 1.0:
                tau += shift

    freq = sample_rate / tau
    if not (MIN_FREQ_HZ <= freq <= MAX_FREQ_HZ):
        return None
    return 69.0 + 12.0 * float(np.log2(freq / 440.0))


def _median_filter(values: list[float | None], window: int = MEDIAN_WINDOW) -> list[float | None]:
    """5 帧中值滤波去毛刺；窗口内多数帧无声时保持 None，避免向静音段扩散。"""
    half = window // 2
    size = len(values)
    smoothed: list[float | None] = []
    for i in range(size):
        lo = max(0, i - half)
        hi = min(size, i + half + 1)
        voiced = [v for v in values[lo:hi] if v is not None]
        if voiced and len(voiced) > (hi - lo) // 2:
            smoothed.append(float(np.median(voiced)))
        else:
            smoothed.append(None)
    return smoothed


def _frame_to_ms(frame_index: int, hop_samples: int, sample_rate: int) -> int:
    return int(round(frame_index * hop_samples * 1000.0 / sample_rate))


def extract_pitch_bars(
    mono_f32: np.ndarray,
    sample_rate: int = 44100,
    hop_ms: int = 20,
) -> list[dict]:
    """YIN 基频提取并将连续同音高帧合并为横向音条。

    返回 `[{ "start_ms": int, "end_ms": int, "midi": float }, ...]`。
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if hop_ms <= 0:
        raise ValueError("hop_ms must be positive")

    signal = np.asarray(mono_f32, dtype=np.float64)
    if signal.ndim == 2:
        signal = signal.mean(axis=0)
    signal = signal.reshape(-1)

    hop_samples = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    tau_min = max(1, int(np.ceil(sample_rate / MAX_FREQ_HZ)))
    tau_max = int(np.floor(sample_rate / MIN_FREQ_HZ))
    frame_len = tau_max * 2
    if tau_max <= tau_min or signal.size < frame_len:
        return []

    frame_count = 1 + (signal.size - frame_len) // hop_samples
    frame_midis: list[float | None] = []
    for index in range(frame_count):
        start = index * hop_samples
        frame = signal[start:start + frame_len]
        frame_midis.append(_frame_midi(frame, sample_rate, tau_min, tau_max))

    smoothed = _median_filter(frame_midis)

    bars: list[dict] = []

    def flush(start_index: int, values: list[float], end_index: int) -> None:
        start_ms = _frame_to_ms(start_index, hop_samples, sample_rate)
        end_ms = _frame_to_ms(end_index + 1, hop_samples, sample_rate)
        if end_ms - start_ms < MIN_BAR_MS:
            return
        bars.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "midi": round(float(np.median(values)), 3),
            }
        )

    bar_start: int | None = None
    bar_values: list[float] = []
    for index, midi in enumerate(smoothed):
        if midi is None:
            if bar_start is not None:
                flush(bar_start, bar_values, index - 1)
                bar_start = None
                bar_values = []
            continue
        if bar_start is None:
            bar_start = index
            bar_values = [midi]
            continue
        if abs(midi - float(np.median(bar_values))) <= MERGE_SEMITONES:
            bar_values.append(midi)
        else:
            flush(bar_start, bar_values, index - 1)
            bar_start = index
            bar_values = [midi]

    if bar_start is not None:
        flush(bar_start, bar_values, len(smoothed) - 1)

    return bars


def build_pitch_document(
    bars: list[dict],
    sample_rate: int = 44100,
    hop_ms: int = 20,
) -> dict:
    return {
        "version": PITCH_VERSION,
        "sample_rate": int(sample_rate),
        "hop_ms": int(hop_ms),
        "bars": bars,
    }


def dumps_pitch(
    bars: list[dict],
    sample_rate: int = 44100,
    hop_ms: int = 20,
) -> str:
    """输出紧凑 JSON 字符串（pitch.json 落盘格式）。"""
    document = build_pitch_document(bars, sample_rate=sample_rate, hop_ms=hop_ms)
    return json.dumps(document, separators=(",", ":"), ensure_ascii=False)
