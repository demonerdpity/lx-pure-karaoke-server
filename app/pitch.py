from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

PITCH_VERSION = 5
MIN_FREQ_HZ = 80.0
MAX_FREQ_HZ = 1000.0
YIN_THRESHOLD = 0.12
SILENCE_RMS = 0.015
ADAPTIVE_RMS_RATIO = 0.22
OCTAVE_WINDOW = 4
OCTAVE_MIN_NEIGHBORS = 3
MEDIAN_WINDOW = 7
CREPE_MEDIAN_WINDOW = 5
NOTE_BAND = 0.65
NOTE_SWITCH_FRAMES = 3
MAX_BRIDGE_GAP_MS = 100
MIN_BAR_MS = 120

CREPE_MODEL_PATH = Path(__file__).resolve().parent / "models" / "crepe_small.onnx"
CREPE_SAMPLE_RATE = 16000
CREPE_FRAME_SIZE = 1024
CREPE_BINS = 360
CREPE_BATCH_SIZE = 256
CREPE_MIN_RMS = 0.012
CREPE_VOICING_THRESHOLD = 0.52
CREPE_ADAPTIVE_RMS_RATIO = 0.10
CREPE_MIN_FREQ_HZ = 65.0
CREPE_MAX_FREQ_HZ = 1100.0
CREPE_CENTS_OFFSET = 1997.3794084376191
CREPE_BIN_CENTS = 20.0 * np.arange(CREPE_BINS, dtype=np.float64) + CREPE_CENTS_OFFSET
CREPE_BIN_HZ = 10.0 * (2.0 ** (CREPE_BIN_CENTS / 1200.0))
CREPE_BIN_MASK = (CREPE_BIN_HZ >= CREPE_MIN_FREQ_HZ) & (CREPE_BIN_HZ <= CREPE_MAX_FREQ_HZ)
CREPE_VITERBI_JUMP_BINS = 12
CREPE_VITERBI_JUMP_PENALTY = 4.0

_CREPE_SESSIONS: dict[Path, object | None] = {}


def _get_crepe_session(model_path: Path | None = None):
    """延迟加载并缓存 CREPE ONNX 会话；onnxruntime 或模型缺失时返回 None。"""
    path = Path(model_path) if model_path is not None else CREPE_MODEL_PATH
    path = path.resolve()
    if path in _CREPE_SESSIONS:
        return _CREPE_SESSIONS[path]
    session = None
    if path.is_file():
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        if ort is not None:
            try:
                options = ort.SessionOptions()
                options.intra_op_num_threads = min(2, os.cpu_count() or 1)
                options.inter_op_num_threads = 1
                options.enable_cpu_mem_arena = False
                options.enable_mem_pattern = False
                session = ort.InferenceSession(
                    str(path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                session = None
    _CREPE_SESSIONS[path] = session
    return session


def _downsample_to_16k(mono_f32: np.ndarray, sr: int) -> np.ndarray:
    """纯 NumPy 抗混叠降采样到 16kHz：Hann 窗 sinc 低通 + 线性插值。"""
    signal = np.asarray(mono_f32, dtype=np.float32).reshape(-1)
    if sr == CREPE_SAMPLE_RATE:
        return signal.astype(np.float32, copy=False)
    if signal.size == 0:
        return np.zeros(0, dtype=np.float32)
    cutoff = 0.45 * CREPE_SAMPLE_RATE / float(sr)
    taps = np.arange(31, dtype=np.float64) - 15.0
    kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * taps) * np.hanning(31)
    kernel /= np.sum(kernel)
    filtered = np.convolve(signal.astype(np.float64), kernel, mode="same")
    out_len = int(round(len(signal) * CREPE_SAMPLE_RATE / float(sr)))
    if out_len <= 0:
        return np.zeros(0, dtype=np.float32)
    positions = np.arange(out_len, dtype=np.float64) * (float(sr) / CREPE_SAMPLE_RATE)
    positions = np.minimum(positions, len(signal) - 1)
    source = np.arange(len(signal), dtype=np.float64)
    return np.interp(positions, source, filtered).astype(np.float32)


def _decode_contiguous_run(salience: np.ndarray) -> np.ndarray:
    """对连续浊音帧做 Viterbi 平滑，返回每帧解码后的频点索引。"""
    log_emission = np.log(np.clip(salience, 0.0, None).astype(np.float64) + 1e-6)
    frames, bins = log_emission.shape
    radius = CREPE_VITERBI_JUMP_BINS
    back = np.zeros((frames, bins), dtype=np.int32)
    score = log_emission[0].copy()
    padded = np.empty(bins + 2 * radius, dtype=np.float64)
    bin_index = np.arange(bins)
    for t in range(1, frames):
        padded[:radius] = -np.inf
        padded[radius:radius + bins] = score
        padded[radius + bins:] = -np.inf
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
        local_offsets = np.argmax(windows, axis=1)
        local_idx = np.clip(bin_index + local_offsets - radius, 0, bins - 1)
        local_score = score[local_idx]
        global_idx = int(np.argmax(score))
        jump_score = score[global_idx] - CREPE_VITERBI_JUMP_PENALTY
        prev = np.where(jump_score > local_score, global_idx, local_idx)
        back[t] = prev
        score = np.maximum(jump_score, local_score) + log_emission[t]
    path = np.empty(frames, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for t in range(frames - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _bin_to_midi(salience_row: np.ndarray, center_bin: int) -> float:
    """解码频点 ±4 邻域显著性加权质心 -> 连续 MIDI。"""
    lo = max(0, center_bin - 4)
    hi = min(salience_row.size, center_bin + 5)
    weights = np.clip(salience_row[lo:hi].astype(np.float64), 0.0, None)
    total = float(np.sum(weights))
    if total <= 1e-12:
        weighted_bin = float(center_bin)
    else:
        bins = np.arange(lo, hi, dtype=np.float64)
        weighted_bin = float(np.sum(bins * weights) / total)
    cents = CREPE_CENTS_OFFSET + 20.0 * weighted_bin
    hz = 10.0 * (2.0 ** (cents / 1200.0))
    return 69.0 + 12.0 * float(np.log2(hz / 440.0))


def _extract_frames_crepe(
    mono_f32: np.ndarray,
    sr: int,
    hop_ms: int,
    model_path: Path | None = None,
) -> tuple[list[float | None], list[float]] | None:
    """CREPE Small 逐帧基频估计；会话不可用时返回 None 交由 YIN 兜底。"""
    session = _get_crepe_session(model_path)
    if session is None:
        return None
    audio = _downsample_to_16k(mono_f32, sr)
    hop_samples = max(1, int(round(CREPE_SAMPLE_RATE * hop_ms / 1000.0)))
    frame_count = max(1, (audio.size + hop_samples - 1) // hop_samples)
    padded = np.pad(audio, CREPE_FRAME_SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, CREPE_FRAME_SIZE)[
        np.arange(frame_count) * hop_samples
    ]

    rms = np.empty(frame_count, dtype=np.float64)
    for start in range(0, frame_count, CREPE_BATCH_SIZE):
        chunk = frames[start:start + CREPE_BATCH_SIZE].astype(np.float64)
        rms[start:start + chunk.shape[0]] = np.sqrt(np.mean(chunk ** 2, axis=1))

    midis: list[float | None] = [None] * frame_count
    candidates = np.flatnonzero(rms >= CREPE_MIN_RMS)
    if candidates.size == 0:
        return midis, rms.tolist()

    salience = np.empty((candidates.size, CREPE_BINS), dtype=np.float32)
    for start in range(0, candidates.size, CREPE_BATCH_SIZE):
        batch_idx = candidates[start:start + CREPE_BATCH_SIZE]
        batch = frames[batch_idx].astype(np.float32)
        batch = batch - batch.mean(axis=1, keepdims=True)
        batch = batch / np.maximum(batch.std(axis=1, keepdims=True), 1e-8)
        result = session.run(["salience"], {"frames": batch.astype(np.float32)})
        salience[start:start + batch.shape[0]] = result[0]
    salience[:, ~CREPE_BIN_MASK] = 0.0

    peak_mask = salience.max(axis=1) >= CREPE_VOICING_THRESHOLD
    if not np.any(peak_mask):
        return midis, rms.tolist()
    median_candidate_rms = float(np.median(rms[candidates[peak_mask]]))
    rms_floor = max(CREPE_MIN_RMS, median_candidate_rms * CREPE_ADAPTIVE_RMS_RATIO)
    voiced = peak_mask & (rms[candidates] >= rms_floor)

    def decode_run(lo: int, hi: int) -> None:
        run_salience = salience[lo:hi]
        path = _decode_contiguous_run(run_salience)
        for offset, center_bin in enumerate(path):
            frame = int(candidates[lo + offset])
            midis[frame] = _bin_to_midi(run_salience[offset], int(center_bin))

    run_start = -1
    for i in range(candidates.size):
        if not voiced[i]:
            if run_start >= 0:
                decode_run(run_start, i)
                run_start = -1
            continue
        if run_start >= 0 and candidates[i] != candidates[i - 1] + 1:
            decode_run(run_start, i)
            run_start = i
        elif run_start < 0:
            run_start = i
    if run_start >= 0:
        decode_run(run_start, candidates.size)
    return midis, rms.tolist()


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


def _reject_bleed(midis, signal, backing, sample_rate, hop_samples, center_offset):
    """Compare the same candidate's first three harmonics, not overall mix volume."""
    if backing is None:
        return
    backing = np.asarray(backing).reshape(-1)
    radius = round(sample_rate * 0.032)
    offsets = np.arange(-radius, radius)
    window = np.hanning(len(offsets))
    limit = min(signal.size, backing.size)
    indices = [i for i, note in enumerate(midis) if note is not None
               and radius <= i * hop_samples + center_offset <= limit - radius]
    for start in range(0, len(indices), 64):
        batch = np.asarray(indices[start:start + 64])
        samples = batch[:, None] * hop_samples + center_offset + offsets
        v = signal[samples] * window
        a = backing[samples] * window
        hz = 440 * np.exp2((np.array([midis[i] for i in batch]) - 69) / 12)
        phase = hz[:, None] * (2 * np.pi / sample_rate) * offsets
        vp = np.zeros(len(batch))
        ap = np.zeros(len(batch))
        for harmonic in (1, 2, 3):
            for basis in (np.cos(harmonic * phase), np.sin(harmonic * phase)):
                vp += np.sum(v * basis, axis=1) ** 2
                ap += np.sum(a * basis, axis=1) ** 2
        # Require a clear (> 10 dB) backing advantage; keep ambiguous unisons.
        for i in batch[ap > 10 * vp]:
            midis[i] = None


def extract_pitch_bars(
    mono_f32: np.ndarray,
    sample_rate: int = 44100,
    hop_ms: int = 20,
    model_path: Path | None = None,
    accompaniment: np.ndarray | None = None,
) -> list[dict]:
    """CREPE Small（不可用时回退 YIN）基频提取 + MIR 音符切分，输出平滑半音音条。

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
    crepe_result = _extract_frames_crepe(signal, sample_rate, hop_ms, model_path)
    if crepe_result is not None:
        # CREPE 已完成显著性 + 自适应 RMS 双重门限，跳过 _gate_by_energy
        frame_midis, _ = crepe_result
        _reject_bleed(frame_midis, signal, accompaniment, sample_rate, hop_samples, 0)
        octave_fixed = _fix_octaves(frame_midis)
        smoothed = _median_filter(octave_fixed, CREPE_MEDIAN_WINDOW)
    else:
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
        _reject_bleed(gated, signal, accompaniment, sample_rate, hop_samples, frame_len // 2)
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
