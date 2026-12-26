"""Đọc/ghi WAV mono 16kHz, trích xuất log-Mel spectrogram và đổi frame <-> giây."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


def load_wav_mono(path: str | Path, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Đọc file WAV PCM 16-bit/32-bit thành float32 mono trong khoảng [-1, 1].
    Dùng module chuẩn `wave` (không phụ thuộc ffmpeg hay backend ngoài).
    """
    p = Path(path)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} bytes in {p}")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr:
        # Linear resampling đơn giản để giữ code độc lập và dễ hiểu
        new_len = max(1, int(round(len(audio) * target_sr / sr)))
        old_idx = np.linspace(0, len(audio) - 1, num=len(audio))
        new_idx = np.linspace(0, len(audio) - 1, num=new_len)
        audio = np.interp(new_idx, old_idx, audio).astype(np.float32)
        sr = target_sr

    return audio, sr


def save_wav_mono(path: str | Path, audio: np.ndarray, sample_rate: int = 16000) -> None:
    """Lưu mảng float32 [-1, 1] thành WAV PCM 16-bit mono."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def frame_to_time(frame_idx: float, hop_length_ms: float = 10.0) -> float:
    """Đổi chỉ số frame sang thời gian (giây)."""
    return float(frame_idx) * (hop_length_ms / 1000.0)


def time_to_frame(time_sec: float, hop_length_ms: float = 10.0) -> int:
    """Đổi thời gian (giây) sang chỉ số frame gần nhất."""
    return int(round(time_sec / (hop_length_ms / 1000.0)))


def crop_audio(
    audio: np.ndarray,
    start_sec: float,
    end_sec: float,
    sample_rate: int = 16000,
    pad_ms: float = 30.0,
) -> np.ndarray:
    """Cắt đoạn âm thanh [start_sec - pad_ms, end_sec + pad_ms], có chặn biên an toàn."""
    pad_sec = pad_ms / 1000.0
    s_idx = max(0, int(round((start_sec - pad_sec) * sample_rate)))
    e_idx = min(len(audio), int(round((end_sec + pad_sec) * sample_rate)))
    if e_idx <= s_idx:
        # Fallback tối thiểu 1 frame nhỏ để tránh tensor rỗng
        e_idx = min(len(audio), s_idx + max(1, int(0.02 * sample_rate)))
    return audio[s_idx:e_idx]


def trim_silence_bounds(
    audio: np.ndarray,
    sample_rate: int = 16000,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    rel_threshold: float = 0.08,
    abs_min_rms: float = 0.005,
    pad_ms: float = 30.0,
) -> Tuple[float, float]:
    """Tìm vùng có tiếng nói [speech_start_sec, speech_end_sec] bằng năng lượng RMS (VAD đơn giản).

    Mục đích: loại bỏ khoảng lặng dài ở đầu/cuối câu hoặc trong từng segment trước khi
    tính log-Mel + CMVN (tránh lệch mean/std làm hỏng nhận dạng từ đầu/cuối câu).
    """
    duration = len(audio) / float(sample_rate)
    if len(audio) == 0:
        return 0.0, 0.0

    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if len(audio) < frame_len:
        return 0.0, duration

    rms_vals = []
    for start in range(0, len(audio) - frame_len + 1, hop_len):
        chunk = audio[start : start + frame_len]
        rms_vals.append(float(np.sqrt(np.mean(chunk * chunk) + 1e-12)))

    rms = np.asarray(rms_vals, dtype=np.float32)
    peak_rms = float(np.percentile(rms, 95))
    thr = max(abs_min_rms, peak_rms * rel_threshold)
    active = np.where(rms >= thr)[0]
    if len(active) == 0:
        return 0.0, duration

    pad_sec = pad_ms / 1000.0
    s_sec = max(0.0, (int(active[0]) * hop_len) / float(sample_rate) - pad_sec)
    e_sec = min(duration, (int(active[-1]) * hop_len + frame_len) / float(sample_rate) + pad_sec)
    if e_sec <= s_sec:
        return 0.0, duration
    return s_sec, e_sec


def trim_segment_silence(
    seg_wav: np.ndarray,
    sample_rate: int = 16000,
    rel_threshold: float = 0.08,
    abs_min_rms: float = 0.005,
    pad_ms: float = 30.0,
) -> np.ndarray:
    """Cắt bỏ khoảng lặng thừa hai đầu của 1 segment từ trước khi đưa vào WordRecognizer."""
    s_sec, e_sec = trim_silence_bounds(
        seg_wav,
        sample_rate=sample_rate,
        rel_threshold=rel_threshold,
        abs_min_rms=abs_min_rms,
        pad_ms=pad_ms,
    )
    s_idx = max(0, int(round(s_sec * sample_rate)))
    e_idx = min(len(seg_wav), int(round(e_sec * sample_rate)))
    if e_idx <= s_idx:
        return seg_wav
    return seg_wav[s_idx:e_idx]


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 40,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Tạo ma trận lọc Mel tam giác (n_mels, n_fft // 2 + 1) để học trực quan."""
    if f_max is None:
        f_max = sample_rate / 2.0

    mel_points = np.linspace(_hz_to_mel(np.array(f_min)), _hz_to_mel(np.array(f_max)), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, n_freqs)):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, n_freqs)):
            fb[m - 1, k] = (right - k) / max(1, right - center)
    return torch.from_numpy(fb)


class LogMelExtractor:
    """Chuyển sóng âm 1D -> log-Mel spectrogram shape (T, n_mels).

    Tự cài bằng STFT + Mel filterbank của PyTorch để dễ đọc và không dính lỗi
    backend torchaudio/torchcodec.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 40,
        win_length_ms: float = 25.0,
        hop_length_ms: float = 10.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.win_length_ms = win_length_ms
        self.hop_length_ms = hop_length_ms
        self.win_length = int(round(sample_rate * win_length_ms / 1000.0))
        self.hop_length = int(round(sample_rate * hop_length_ms / 1000.0))
        self.n_fft = 1
        while self.n_fft < self.win_length:
            self.n_fft *= 2
        self.window = torch.hann_window(self.win_length)
        self.mel_fb = build_mel_filterbank(
            sample_rate=sample_rate, n_fft=self.n_fft, n_mels=n_mels
        )

    def __call__(self, audio: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(audio, np.ndarray):
            wav = torch.from_numpy(audio.astype(np.float32))
        else:
            wav = audio.float()

        if wav.numel() < self.n_fft:
            wav = torch.nn.functional.pad(wav, (0, self.n_fft - wav.numel()))

        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spec.abs().pow(2)  # (n_freqs, T)
        mel = torch.matmul(self.mel_fb, power)  # (n_mels, T)
        log_mel = torch.log(mel.clamp(min=1e-6))
        # Chuẩn hoá per-utterance (CMVN đơn giản) giúp ổn định khi khác độ lớn âm lượng
        mean = log_mel.mean()
        std = log_mel.std().clamp(min=1e-4)
        log_mel = (log_mel - mean) / std
        return log_mel.transpose(0, 1).contiguous()  # (T, n_mels)
