from __future__ import annotations

import ctypes
import hashlib
import gc
import logging
import os
import shutil
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import butter, sosfiltfilt

from app.config import Settings

logger = logging.getLogger(__name__)

ProgressCb = Callable[[float], None]


def _trim_process_memory() -> None:
    """触发 Python GC 并在 Linux 下归还 glibc 空闲堆给内核，防止小内存 VPS 长期上涨。"""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def read_system_resources() -> dict[str, float | int]:
    """读取 CPU 核数 / 可用内存(MB) / 1 分钟负载；非 Linux 环境回退到保守默认值。"""
    cpu_count = max(1, os.cpu_count() or 1)
    mem_available_mb: int = 2048
    load_1m: float = 0.0
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as handle:
                for line in handle:
                    if line.startswith("MemAvailable:"):
                        mem_available_mb = int(line.split()[1]) // 1024
                        break
        except (OSError, ValueError, IndexError):
            pass
        try:
            load_1m = float(os.getloadavg()[0])
        except OSError:
            pass
    return {
        "cpu_count": cpu_count,
        "mem_available_mb": mem_available_mb,
        "load_1m": load_1m,
    }


def choose_runtime_budget(max_threads: int) -> tuple[int, bool, bool]:
    """按当前负载与可用内存选择 (threads, enable_mem_pattern, unload_immediately)。"""
    resources = read_system_resources()
    cpu_count = max(1, int(resources["cpu_count"]))
    mem_available_mb = float(resources["mem_available_mb"])
    load_1m = float(resources["load_1m"])

    ceiling = cpu_count if max_threads <= 0 else min(max_threads, cpu_count)
    if load_1m >= cpu_count * 0.85 or mem_available_mb < 900:
        threads = 1
    else:
        threads = max(1, ceiling)
    # Inst_HQ_3 开启 mem_pattern 会多占约 550MB 激活内存，仅在大内存主机启用。
    enable_mem_pattern = mem_available_mb >= 3500
    unload_immediately = mem_available_mb < 900
    return threads, enable_mem_pattern, unload_immediately


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    n_fft: int
    dim_f: int
    dim_t: int
    hop: int
    compensate: float
    stem_target: str  # "vocals"：模型输出人声；"instrumental"：模型输出伴奏


# 模型注册表。ONNX 文件默认放置路径：<DATA_DIR>/models/<filename>，例如
# /data/models/UVR_MDXNET_KARA_2.onnx 与 /data/models/UVR-MDX-NET-Inst_HQ_3.onnx。
# 若文件不存在且设置了环境变量 MODEL_URL，首次分离时会自动下载到该路径。
MODEL_SPECS: dict[str, ModelSpec] = {
    "mdx_kara2": ModelSpec(
        filename="UVR_MDXNET_KARA_2.onnx",
        n_fft=5120,
        dim_f=2048,
        dim_t=256,
        hop=1024,
        compensate=1.065,
        stem_target="instrumental",
    ),
    "inst_main": ModelSpec(
        filename="UVR-MDX-NET-Inst_Main.onnx",
        n_fft=5120,
        dim_f=2048,
        dim_t=256,
        hop=1024,
        compensate=1.025,
        stem_target="instrumental",
    ),
    "inst_hq3": ModelSpec(
        filename="UVR-MDX-NET-Inst_HQ_3.onnx",
        n_fft=6144,
        dim_f=3072,
        dim_t=256,
        hop=1024,
        compensate=1.035,
        stem_target="instrumental",
    ),
}


class ModelUnavailableError(RuntimeError):
    """ONNX 模型文件或 onnxruntime 不可用，可回退到 Mid-Side。"""


def as_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """统一转为 (2, N) float32 立体声布局。"""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return np.stack([array, array], axis=0)
    if array.ndim == 2 and array.shape[0] == 2:
        return array
    if array.ndim == 2 and array.shape[1] == 2:
        return array.T
    raise ValueError(f"expected stereo audio shaped (2, N), got {array.shape}")


def _hann(n_fft: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / n_fft)


def _total_frames(total_samples: int, n_fft: int, hop: int) -> int:
    """返回覆盖 [0, total_samples) 全部 OLA 重叠窗所需的最大帧下标 + 1。

    帧 k 的窗支撑为 [k*hop - pad, k*hop + pad]，k 从 0 开始。要覆盖每个采样点，
    最后一个与 [0, total_samples) 相交的帧满足 k*hop - pad < total_samples，
    因此 k_max = ceil((total_samples + pad) / hop) - 1（尾部补齐未来帧），
    帧数 = k_max + 1 = ceil((total_samples + pad) / hop)。
    """
    if total_samples <= 0:
        return 0
    pad = n_fft // 2
    return (total_samples + pad + hop - 1) // hop


def separate_mid_side(
    stereo_f32: np.ndarray,
    sr: int = 44100,
    progress_cb: ProgressCb | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """纯 numpy/scipy 离线 Mid-Side 分离，返回 (vocals, accompaniment)。

    - 150Hz 以下中心低频保留在伴奏轨；
    - 150Hz 以上的中心声道作为人声；
    - accompaniment = mix - vocals，因此 vocals + accompaniment == mix。
    """
    stereo = as_stereo_f32(stereo_f32)
    samples = stereo.shape[1]
    if samples == 0:
        empty = np.zeros((2, 0), dtype=np.float32)
        if progress_cb is not None:
            progress_cb(1.0)
        return empty.copy(), empty.copy()

    mid = 0.5 * (stereo[0].astype(np.float64) + stereo[1].astype(np.float64))
    cutoff = min(150.0, sr * 0.45)
    if samples > 64:
        sos = butter(4, cutoff / (sr / 2.0), btype="lowpass", output="sos")
        low_mid = sosfiltfilt(sos, mid)
    else:
        low_mid = mid.copy()

    vocals_mono = (mid - low_mid).astype(np.float32)
    vocals = np.stack([vocals_mono, vocals_mono], axis=0)
    accompaniment = (stereo - vocals).astype(np.float32)
    if progress_cb is not None:
        progress_cb(1.0)
    return vocals, accompaniment


class MdxSeparator:
    """ONNX UVR-MDX-Net 人声/伴奏分离器（懒加载 + 空闲看门狗自动卸载）。"""

    def __init__(
        self,
        settings: Settings,
        model_name: str | None = None,
        model_path: Path | None = None,
    ) -> None:
        name = model_name or settings.ai_model
        if name not in MODEL_SPECS:
            raise ValueError(f"unknown AI model: {name!r}")
        self.settings = settings
        self.model_name = name
        self.spec = MODEL_SPECS[name]
        self.model_path = Path(model_path) if model_path else settings.data_dir / "models" / self.spec.filename
        self._session: object | None = None
        self._input_name: str | None = None
        self._runtime_threads: int | None = None
        self._runtime_mem_pattern: bool = True
        self._unload_immediately = False
        self._last_used = 0.0
        self._active = 0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._watchdog: threading.Thread | None = None

    # ------------------------------------------------------------------ 模型加载/卸载
    def _verify_model(self, path: Path) -> None:
        if self.model_name != "inst_main":
            return
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != "8ab401dfe4a548b87deb64f975294bd56ff946aa32903f53b4b24bb13b2cce1e":
            raise ModelUnavailableError("Inst_Main SHA-256 mismatch")

    def _ensure_model_file(self) -> Path:
        if self.model_path.is_file():
            self._verify_model(self.model_path)
            return self.model_path
        url = os.getenv("MODEL_URL", "").strip()
        if not url and self.model_name == "inst_main":
            url = "https://huggingface.co/seanghay/uvr_models/resolve/main/UVR-MDX-NET-Inst_Main.onnx"
        if not url:
            raise ModelUnavailableError(
                f"model file missing: {self.model_path}; place {self.spec.filename} there "
                f"or set MODEL_URL to download it automatically"
            )
        self._download_model(url)
        return self.model_path

    def _download_model(self, url: str) -> None:
        with self._lock:
            if self.model_path.is_file():
                return
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.model_path.with_name(self.model_path.name + ".part")
            logger.info("downloading %s model from MODEL_URL to %s", self.model_name, self.model_path)
            try:
                with urllib.request.urlopen(url, timeout=60) as response, open(tmp_path, "wb") as handle:
                    shutil.copyfileobj(response, handle)
                self._verify_model(tmp_path)
                os.replace(tmp_path, self.model_path)
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                raise ModelUnavailableError(f"failed to download model from MODEL_URL: {exc}") from exc

    def _validate_input_shape(self, shape: list[object]) -> None:
        if len(shape) != 4:
            raise RuntimeError(f"unexpected model input shape {shape}, expected [1, 4, dim_f, dim_t]")
        batch, channels, dim_f, dim_t = shape
        if isinstance(batch, int) and batch != 1:
            raise RuntimeError(f"unexpected model batch dimension {batch}, expected 1")
        if channels != 4:
            raise RuntimeError(f"unexpected model channel dimension {channels}, expected 4")
        if dim_f != self.spec.dim_f or dim_t != self.spec.dim_t:
            raise RuntimeError(
                f"model input shape {shape} does not match {self.model_name} "
                f"spec dim_f={self.spec.dim_f}, dim_t={self.spec.dim_t}"
            )

    def _ensure_session(self) -> tuple[object, str]:
        threads, enable_mem_pattern, unload_immediately = choose_runtime_budget(
            self.settings.max_cpu_threads
        )
        with self._lock:
            self._unload_immediately = unload_immediately
            if self._session is not None and self._input_name is not None:
                budget_changed = (
                    threads != self._runtime_threads
                    or enable_mem_pattern != self._runtime_mem_pattern
                )
                if not budget_changed or self._active > 0:
                    self._last_used = time.monotonic()
                    return self._session, self._input_name
                # 无活动推理时按新预算重建 session
                self._session = None
                self._input_name = None
                _trim_process_memory()
        path = self._ensure_model_file()
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ModelUnavailableError("onnxruntime is not installed") from exc
        with self._lock:
            if self._session is not None and self._input_name is not None:
                self._last_used = time.monotonic()
                return self._session, self._input_name
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = enable_mem_pattern
            session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            input_meta = session.get_inputs()[0]
            self._validate_input_shape(list(input_meta.shape))
            self._session = session
            self._input_name = input_meta.name
            self._runtime_threads = threads
            self._runtime_mem_pattern = enable_mem_pattern
            self._last_used = time.monotonic()
            self._start_watchdog()
            logger.info(
                "loaded %s model (threads=%d, mem_pattern=%s)",
                self.model_name,
                threads,
                enable_mem_pattern,
            )
            return session, input_meta.name

    def _start_watchdog(self) -> None:
        if self._watchdog is not None and self._watchdog.is_alive():
            return
        self._stop_event.clear()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            name=f"mdx-watchdog-{self.model_name}",
            daemon=True,
        )
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        idle = self.settings.idle_unload_sec
        interval = max(0.2, min(5.0, idle / 2.0)) if idle > 0 else 0.2
        while not self._stop_event.wait(interval):
            self.release_if_idle()

    def release_if_idle(self, *, force: bool = False) -> bool:
        """空闲达到 idle_unload_sec（force=True 时立即）则释放 session 并 gc；返回是否释放。"""
        idle = self.settings.idle_unload_sec
        with self._lock:
            if self._session is None or self._active > 0:
                return False
            if not force and idle > 0 and (time.monotonic() - self._last_used) < idle:
                return False
            self._session = None
            self._input_name = None
            self._runtime_threads = None
            self._runtime_mem_pattern = True
        _trim_process_memory()
        logger.info("released idle %s model session", self.model_name)
        return True

    def close(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._session = None
            self._input_name = None
            self._runtime_threads = None
            self._runtime_mem_pattern = True
        watchdog = self._watchdog
        if watchdog is not None and watchdog.is_alive():
            watchdog.join(timeout=1.0)
        self._watchdog = None
        _trim_process_memory()

    # ------------------------------------------------------------------ 推理
    def _infer_chunk(
        self,
        session: object,
        input_name: str,
        stereo: np.ndarray,
        f0: int,
        fc: int,
        window: np.ndarray,
    ) -> np.ndarray:
        spec = self.spec
        n_fft = spec.n_fft
        hop = spec.hop
        pad = n_fft // 2
        total_samples = stereo.shape[1]

        # 提取本块覆盖的原始采样（越界补零）
        span_len = (fc - 1) * hop + n_fft
        buf = np.zeros((2, span_len), dtype=np.float64)
        orig_start = f0 * hop - pad
        src_lo = max(0, orig_start)
        src_hi = min(total_samples, orig_start + span_len)
        if src_hi > src_lo:
            buf[:, src_lo - orig_start:src_hi - orig_start] = stereo[:, src_lo:src_hi]

        views = np.lib.stride_tricks.sliding_window_view(buf, n_fft, axis=1)[:, ::hop]
        frames = np.asarray(views[:, :fc, :]) * window
        chunk_spec = np.fft.rfft(frames, axis=-1)  # (2, fc, F)
        freq_bins = chunk_spec.shape[-1]
        fcopy = min(freq_bins, spec.dim_f)

        model_spec = np.zeros((2, spec.dim_f, spec.dim_t), dtype=np.complex64)
        model_spec[:, :fcopy, :fc] = chunk_spec[:, :fc, :fcopy].transpose(0, 2, 1)

        tensor = np.zeros((1, 4, spec.dim_f, spec.dim_t), dtype=np.float32)
        tensor[0, 0] = model_spec[0].real
        tensor[0, 1] = model_spec[0].imag
        tensor[0, 2] = model_spec[1].real
        tensor[0, 3] = model_spec[1].imag

        raw = session.run(None, {input_name: tensor})[0]
        output = np.asarray(raw, dtype=np.float32).reshape(4, spec.dim_f, spec.dim_t)

        predicted = np.zeros((2, fcopy, fc), dtype=np.complex64)
        predicted[0] = (output[0, :fcopy, :fc] + 1j * output[1, :fcopy, :fc]) * spec.compensate
        predicted[1] = (output[2, :fcopy, :fc] + 1j * output[3, :fcopy, :fc]) * spec.compensate

        full_spec = np.zeros((2, freq_bins, fc), dtype=np.complex64)
        full_spec[:, :fcopy, :] = predicted
        time_frames = np.fft.irfft(full_spec.transpose(0, 2, 1), n=n_fft, axis=-1) * window

        local = np.zeros((2, span_len), dtype=np.float64)
        norm = np.zeros(span_len, dtype=np.float64)
        window_sq = window * window
        for t in range(fc):
            start = t * hop
            local[:, start:start + n_fft] += time_frames[:, t, :]
            norm[start:start + n_fft] += window_sq
        # 稳态区域按 norm 归一化；两端窗函数渐隐区按稳态值归一化，
        # 避免除以接近 0 的 norm 放大 FFT 边界泄漏导致爆音。
        steady = max(float(np.max(norm)), 1e-8)
        denom = np.where(norm >= steady * 0.5, norm, steady)
        local /= denom
        return local

    def _run_inference(
        self,
        session: object,
        input_name: str,
        stereo: np.ndarray,
        progress_cb: ProgressCb | None,
    ) -> np.ndarray:
        spec = self.spec
        n_fft = spec.n_fft
        hop = spec.hop
        pad = n_fft // 2
        dim_t = spec.dim_t
        total_samples = stereo.shape[1]
        if total_samples == 0:
            return np.zeros((2, 0), dtype=np.float32)
        total_frames = _total_frames(total_samples, n_fft, hop)
        window = _hann(n_fft)

        overlap_frames = min(32, dim_t // 4) if dim_t > 1 else 0
        step = max(1, dim_t - overlap_frames)
        # 丢弃每块内部边界处的窗函数渐隐样本，只保留稳态区域做交叉淡化。
        if overlap_frames > 0:
            edge_trim = min(n_fft - hop, max(0, ((overlap_frames - 1) * hop + n_fft) // 4))
            fade_len = max(1, (overlap_frames - 1) * hop + n_fft - 2 * edge_trim)
        else:
            edge_trim = 0
            fade_len = 0

        acc = np.zeros((2, total_samples), dtype=np.float64)
        weights = np.zeros(total_samples, dtype=np.float64)

        f0 = 0
        first = True
        while True:
            fc = min(dim_t, total_frames - f0)
            last = f0 + fc >= total_frames
            local = self._infer_chunk(session, input_name, stereo, f0, fc, window)
            local_len = local.shape[1]
            orig_lo = f0 * hop - pad
            valid_lo = max(0, -orig_lo)
            valid_hi = min(local_len, total_samples - orig_lo)
            if not first:
                valid_lo = max(valid_lo, edge_trim)
            if not last:
                valid_hi = min(valid_hi, local_len - edge_trim)
            if valid_hi > valid_lo:
                blend = np.ones(local_len, dtype=np.float64)
                if not first and fade_len > 0:
                    r = min(fade_len, max(0, local_len - edge_trim))
                    if r > 0:
                        blend[edge_trim:edge_trim + r] = (
                            0.5 - 0.5 * np.cos(np.pi * (np.arange(r, dtype=np.float64) + 0.5) / r)
                        )
                if not last and fade_len > 0:
                    r = min(fade_len, max(0, local_len - edge_trim))
                    if r > 0:
                        end = local_len - edge_trim
                        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r, dtype=np.float64) + 0.5) / r)
                        blend[end - r:end] = 1.0 - ramp
                segment_weight = blend[valid_lo:valid_hi]
                acc[:, orig_lo + valid_lo:orig_lo + valid_hi] += local[:, valid_lo:valid_hi] * segment_weight
                weights[orig_lo + valid_lo:orig_lo + valid_hi] += segment_weight
            if progress_cb is not None:
                fraction = 1.0 if last else min(1.0, (f0 + fc) / float(total_frames))
                progress_cb(fraction)
            first = False
            if last:
                break
            f0 += step

        predicted = np.zeros((2, total_samples), dtype=np.float32)
        mask = weights > 1e-8
        predicted[:, mask] = (acc[:, mask] / weights[mask]).astype(np.float32)
        return predicted

    def separate(
        self,
        stereo_f32: np.ndarray,
        progress_cb: ProgressCb | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """ONNX 分块 STFT + OLA 推理，返回 (vocals, accompaniment)。"""
        stereo = as_stereo_f32(stereo_f32)
        if stereo.shape[1] == 0:
            empty = np.zeros((2, 0), dtype=np.float32)
            if progress_cb is not None:
                progress_cb(1.0)
            return empty.copy(), empty.copy()

        session, input_name = self._ensure_session()
        with self._lock:
            self._active += 1
            self._last_used = time.monotonic()
            unload_immediately = self._unload_immediately
        try:
            target = self._run_inference(session, input_name, stereo, progress_cb)
        finally:
            with self._lock:
                self._active -= 1
                self._last_used = time.monotonic()
            if unload_immediately or self.settings.idle_unload_sec <= 0:
                released = self.release_if_idle(force=True)
            else:
                released = False
            if not released:
                _trim_process_memory()

        if self.spec.stem_target == "vocals":
            vocals = target
            accompaniment = (stereo - vocals).astype(np.float32, copy=False)
        else:
            accompaniment = target
            vocals = (stereo - accompaniment).astype(np.float32, copy=False)
        return vocals, accompaniment
