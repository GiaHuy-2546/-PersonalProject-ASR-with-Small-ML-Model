"""Tiền xử lý âm thanh gọn nhẹ cho MiniASR: đọc/resample, chia chunk và trích Log-Mel (T, F)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as TAF
import torchaudio.transforms as TAT

SAMPLE_RATE = 16000


def resample(wav: np.ndarray, in_sr: int, out_sr: int) -> np.ndarray:
    """Resample 1D float32 có lọc anti-aliasing (tránh méo aliasing như np.interp)."""
    if in_sr == out_sr or wav.size <= 1:
        return wav.astype(np.float32, copy=False)
    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    return TAF.resample(t, orig_freq=in_sr, new_freq=out_sr).numpy().astype(np.float32)


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Đọc mọi định dạng soundfile hỗ trợ -> mono float32, bỏ DC offset, resample về target_sr."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size > 0:
        wav = wav - float(np.mean(wav))
    return resample(wav, int(sr), target_sr)


def split_chunks(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    chunk_sec: float = 18.0,
    search_sec: float = 2.0,
) -> List[Tuple[float, np.ndarray]]:
    """Chia audio dài thành các chunk ~chunk_sec, cắt tại điểm năng lượng thấp quanh ranh giới."""
    total = wav.size
    chunk_len = int(chunk_sec * sr)
    if total <= chunk_len:
        return [(0.0, wav)]

    chunks: List[Tuple[float, np.ndarray]] = []
    pos = 0
    search_win = int(search_sec * sr)
    frame_len = max(1, int(0.05 * sr))

    while pos < total:
        if pos + chunk_len >= total:
            chunks.append((pos / float(sr), wav[pos:]))
            break
        target = pos + chunk_len
        lo = max(pos + int(5.0 * sr), target - search_win)
        hi = min(total - frame_len, target + search_win)
        best_idx = target
        best_e = float("inf")
        for k in range(lo, hi, frame_len):
            e = float(np.mean(wav[k : k + frame_len] ** 2))
            if e < best_e:
                best_e = e
                best_idx = k + frame_len // 2
        chunks.append((pos / float(sr), wav[pos:best_idx]))
        pos = best_idx
    return chunks


class LogMel:
    """Biến sóng âm 1D (N,) -> ma trận Log-Mel 2D (T, n_mels)."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        n_mels: int = 80,
        win_ms: float = 25.0,
        hop_ms: float = 10.0,
        f_min: float = 20.0,
        f_max: float | None = None,
        cmvn: str = "utterance",
    ) -> None:
        win_len = int(round(sr * win_ms / 1000.0))
        hop_len = int(round(sr * hop_ms / 1000.0))
        n_fft = 1
        while n_fft < win_len:
            n_fft *= 2
        self.cmvn = cmvn
        self.n_fft = n_fft
        self.mel = TAT.MelSpectrogram(
            sample_rate=sr,
            n_fft=n_fft,
            win_length=win_len,
            hop_length=hop_len,
            f_min=f_min,
            f_max=f_max if f_max is not None else sr / 2.0,
            n_mels=n_mels,
            power=2.0,
            center=True,
        )

    def __call__(self, wav: np.ndarray | torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(wav, dtype=torch.float32)
        if x.numel() < self.n_fft:
            x = torch.nn.functional.pad(x, (0, self.n_fft - x.numel()))
        mel = self.mel(x)  # (n_mels, T)
        log_mel = torch.log(mel.clamp(min=1e-6))
        if self.cmvn == "utterance":
            log_mel = (log_mel - log_mel.mean()) / log_mel.std().clamp(min=1e-4)
        return log_mel.transpose(0, 1).contiguous()  # (T, n_mels)
