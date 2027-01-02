"""Lọc nhiễu giọng nói bằng DeepFilterNet3 (C/ONNX runtime từ `deepfilternet-slim`).

Tách riêng khỏi `src/audio.py` để có thể bật/tắt hoặc thay bằng bộ lọc khác bất kỳ lúc nào.
"""

from __future__ import annotations

import ctypes
import math

import deepfilternet_slim
import numpy as np

from .audio import SAMPLE_RATE, resample

DF_SR = 48000


class DeepFilterDenoiser:
    """Wrapper gọn nhẹ quanh C API của DeepFilterNet3 (~8.5 MB, chạy CPU rất nhanh)."""

    def __init__(self, atten_lim_db: float = 100.0, post_filter_beta: float = 0.0) -> None:
        assets = deepfilternet_slim.runtime_assets()
        lib = ctypes.CDLL(str(assets.library_path))
        lib.df_create.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.c_char_p]
        lib.df_create.restype = ctypes.c_void_p
        lib.df_get_frame_length.argtypes = [ctypes.c_void_p]
        lib.df_get_frame_length.restype = ctypes.c_size_t
        lib.df_set_post_filter_beta.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.df_set_post_filter_beta.restype = None
        lib.df_process_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.df_process_frame.restype = ctypes.c_float
        lib.df_free.argtypes = [ctypes.c_void_p]
        lib.df_free.restype = None

        self._lib = lib
        self._state = lib.df_create(str(assets.model_path).encode("utf-8"), ctypes.c_float(atten_lim_db), None)
        if not self._state:
            raise RuntimeError("Không khởi tạo được DeepFilterNet3.")
        if post_filter_beta > 0.0:
            lib.df_set_post_filter_beta(self._state, ctypes.c_float(post_filter_beta))
        self.hop = int(lib.df_get_frame_length(self._state))

    def enhance(self, wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
        """Lọc nhiễu 1D float32 mono ở tần số `sr` và trả về cùng độ dài ban đầu."""
        if self._state is None:
            raise RuntimeError("DeepFilterDenoiser đã đóng.")
        if wav.size == 0:
            return wav.astype(np.float32, copy=False)

        wav_48k = resample(wav, sr, DF_SR)
        n_48k = wav_48k.size
        n_frames = int(math.ceil(n_48k / self.hop))
        padded = np.zeros(n_frames * self.hop, dtype=np.float32)
        padded[:n_48k] = wav_48k

        out_48k = np.zeros_like(padded)
        f_ptr = ctypes.POINTER(ctypes.c_float)
        for i in range(n_frames):
            s = i * self.hop
            e = s + self.hop
            self._lib.df_process_frame(
                self._state,
                padded[s:e].ctypes.data_as(f_ptr),
                out_48k[s:e].ctypes.data_as(f_ptr),
            )

        out = resample(out_48k[:n_48k], DF_SR, sr)
        if out.size < wav.size:
            out = np.pad(out, (0, wav.size - out.size))
        return out[: wav.size].astype(np.float32, copy=False)

    def close(self) -> None:
        if getattr(self, "_state", None):
            self._lib.df_free(self._state)
            self._state = None

    def __enter__(self) -> "DeepFilterDenoiser":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
