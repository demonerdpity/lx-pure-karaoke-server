from __future__ import annotations

import json

import numpy as np

PITCH_VERSION = 2
MIN_FREQ_HZ = 80.0
MAX_FREQ_HZ = 1000.0
YIN_THRESHOLD = 0.12
SILENCE_RMS = 0.015
ADAPTIVE_RMS_RATIO = 0.22
OCTAVE_WINDOW = 4
OCTAVE_MIN_NEIGHBORS = 3
MEDIAN_WINDOW = 7
NOTE_BAND = 0.65
NOTE_SWITCH_FRAMES = 3
MAX_BRIDGE_GAP_MS = 100
MIN_BAR_MS = 140


def _frame_midi(
    frame: np.ndarray,
    sample_rate: int,
    tau_min: int,
    tau_max: int,
) -> tuple[float | None, float]:
    """对单帧做 YIN 基频估计，返回 (MIDI 浮点值或 None, RMS)。"""
    window_len = frame.size - tau_max
    if window_len <= 0:
        return None, 0.0
    rms = float(np.sqrt(np.mean(frame[:window_len] ** 2)))
    if rms < SILENCE_RMS:
        return None, rms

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
        return None, rms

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
        return None, rms
    return 69.0 + 12.0 * float(np.log2(freq / 440.0)), rms


def _gate_by_energy(midis: list[float | None], rms_values: list[float]) -> list[float | None]:
    """自适应能量门限：剔除气声、辅音与伴奏串音。"""
    voiced_rms = [rms for midi, rms in zip(midis, rms_values) if midi is not None]
    if not voiced_rms:
        return list(midis)
    adaptive_rms = max(SILENCE_RMS, float(np.median(voiced_rms)) * ADAPTIVE_RMS_RATIO)
    return [
        midi if midi is not None and rms >= adaptive_rms else None
        for midi, rms in zip(midis, rms_values)
    ]


def _fix_octaves(midis: list[float | None]) -> list[float | None]:
    """八度跳变纠正：偏离局部中位数约 ±12 半音时折回。"""
    corrected: list[float | None] = []
    size = len(midis)
    for i, midi in enumerate(midis):
        if midi is None:
            corrected.append(None)
            continue
        lo = max(0, i - OCTAVE_WINDOW)
        hi = min(size, i + OCTAVE_WINDOW + 1)
        neighbors = [
            v for j, v in enumerate(midis[lo:hi], start=lo)
            if j != i and v is not None
        ]
        if len(neighbors) >= OCTAVE_MIN_NEIGHBORS:
            local_med = float(np.median(neighbors))
            diff = midi - local_med
            if 10.5 <= abs(diff) <= 13.5:
                midi += -12.0 if diff > 0 else 12.0
        corrected.append(midi)
    return corrected


def _median_filter(values: list[float | None], window: int = MEDIAN_WINDOW) -> list[float | None]:
    """7 帧中值滤波去毛刺；窗口内多数帧无声时保持 None，避免向静音段扩散。"""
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


def _segment_notes(smoothed: list[float | None]) -> list[tuple[int, int, int]]:
    """带迟滞的半音量化：返回 [(start_frame, end_frame, locked_midi_note), ...]。"""
    bars: list[tuple[int, int, int]] = []
    bar_start: int | None = None
    bar_end = -1
    locked_note = 0
    candidates: list[float] = []

    def flush_bar() -> None:
        nonlocal bar_start, bar_end, locked_note, candidates
        if bar_start is not None:
            bars.append((bar_start, bar_end, locked_note))
        bar_start = None
        bar_end = -1
        candidates = []

    for i, midi in enumerate(smoothed):
        if midi is None:
            flush_bar()
            continue
        if bar_start is None:
            bar_start = i
            bar_end = i
            locked_note = int(round(midi))
            continue
        if abs(midi - locked_note) <= NOTE_BAND:
            # 回到锁定音高带内：吸收短暂偏离，清空切换候选
            bar_end = i
            candidates = []
            continue
        candidates.append(midi)
        if len(candidates) >= NOTE_SWITCH_FRAMES:
            new_start = i - len(candidates) + 1
            if new_start > bar_start:
                bars.append((bar_start, new_start - 1, locked_note))
            bar_start = new_start
            bar_end = i
            locked_note = int(round(float(np.median(candidates))))
            candidates = []
        # 未达切换帧数时保持当前音条，暂不扩展 bar_end（短暂偏离被吸收时再扩展）

    flush_bar()
    return bars


def _bridge_gaps(bars: list[dict]) -> list[dict]:
    """桥接相同音高、间隔 <= MAX_BRIDGE_GAP_MS 的相邻音条。"""
    bridged: list[dict] = []
    for bar in bars:
        if (
            bridged
            and abs(bar["midi"] - bridged[-1]["midi"]) <= 0.01
            and bar["start_ms"] - bridged[-1]["end_ms"] <= MAX_BRIDGE_GAP_MS
        ):
            bridged[-1] = {
                "start_ms": bridged[-1]["start_ms"],
                "end_ms": bar["end_ms"],
                "midi": bridged[-1]["midi"],
            }
        else:
            bridged.append(bar)
    return bridged


def extract_pitch_bars(
    mono_f32: np.ndarray,
    sample_rate: int = 44100,
    hop_ms: int = 20,
) -> list[dict]:
    """YIN 基频提取 + MIR 音符切分，输出平滑稳定的半音音条。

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
    frame_rms: list[float] = []
    for index in range(frame_count):
        start = index * hop_samples
        frame = signal[start:start + frame_len]
        midi, rms = _frame_midi(frame, sample_rate, tau_min, tau_max)
        frame_midis.append(midi)
        frame_rms.append(rms)

    gated = _gate_by_energy(frame_midis, frame_rms)
    octave_fixed = _fix_octaves(gated)
    smoothed = _median_filter(octave_fixed, MEDIAN_WINDOW)
    segments = _segment_notes(smoothed)

    bars: list[dict] = []
    for start_index, end_index, note in segments:
        start_ms = _frame_to_ms(start_index, hop_samples, sample_rate)
        end_ms = _frame_to_ms(end_index + 1, hop_samples, sample_rate)
        bars.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "midi": float(note),
            }
        )

    bridged = _bridge_gaps(bars)
    return [bar for bar in bridged if bar["end_ms"] - bar["start_ms"] >= MIN_BAR_MS]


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
