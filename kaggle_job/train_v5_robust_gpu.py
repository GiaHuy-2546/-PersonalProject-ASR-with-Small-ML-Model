"""Kaggle GPU Script (v5 — Đa vùng miền THẬT + Nhiễu tự nhiên + Nhạc nền + Tốc độ nói rộng):

Giải quyết trực tiếp 3 điểm yếu thật đã phát hiện ở v4:
1. Đa vùng miền THẬT (log rõ số câu North / Central / South!):
   - `VIVOS` train (~10,441 câu, từ Stage 1 dataset)
   - `doof-ferb/fpt_fosd` (tối đa 12,000 câu)
   - `nguyendv02/ViMD_Dataset` (FIXED! Nới `dur <= 40.0s` — trước đó v4 loại mất >92%
     vì file ViMD toàn 15-30s! Lấy đều 24 shards trải khắp Bắc / Trung / Nam!)
   - `google/fleurs` `vi_vn/train` (tối đa 2,500 câu — GIỮ RIÊNG `vi_vn/validation` làm OOD test!)

2. Nhiễu tự nhiên & Nhạc nền & Vang phòng (hướng Noise Augmentation):
   - Tải nhanh **nhiễu thật & nhạc nền thật** từ `FluidInference/musan` (noise + music, SNR 5-20 dB)
     (kèm fallback tự động sang `ashraq/esc50` nếu cần).
   - Mô phỏng **vang phòng (RIR)** nhẹ + **EQ/tilt (micro laptop)** + **tốc độ rộng (0.75x - 1.25x)**
     để bắt tốt cả giọng nói **chậm** lẫn **nhanh**!
   - Áp dụng augmentation cho **CẢ Model 1 (`BoundaryDetectorV5`) LẪN Model 2 (`WordRecognizerV5`)**!

3. Chặn `max_segment_sec = 0.85s` trong `decode_3class_to_segments()` để không bao giờ
   nuốt 7-8s tiếng nền/nói chậm thành 1 âm tiết duy nhất.
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio.functional as TAF
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import fftconvolve
from torch.utils.data import DataLoader, Dataset
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# ======================
# 0. CONFIG
# ======================
SEED = 42
SAMPLE_RATE = 16000
N_MELS = 64
WIN_LENGTH_MS = 25.0
HOP_LENGTH_MS = 10.0
VOCAB_MIN_FREQ = 5
ALIGN_MIN_CONF = 0.15

MAX_FPT_UTTS = 12000
MAX_VIMD_SHARDS = 24
MAX_VIMD_UTTS = 3500
MAX_FLEURS_TRAIN = 2500
MAX_FLEURS_OOD = 250
MAX_MUSAN_NOISE = 120
MAX_MUSAN_MUSIC = 80

# Model sizes (tương thích hoàn toàn src/model_v4.py local!)
CNN_CHANNELS = 128
GRU_HIDDEN = 192
GRU_LAYERS = 3
EMBED_DIM = 256
DROPOUT = 0.25
CTC_WEIGHT = 0.20
JITTER_MS = 15.0

BOUNDARY_EPOCHS = 12
BOUNDARY_BATCH = 32
BOUNDARY_LR = 2e-3
MAX_BOUNDARY_UTTS = 16000

WORD_EPOCHS = 24
WORD_BATCH = 128
WORD_LR = 1.5e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/miniasr_v5")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WAV_DIR = Path("/tmp/miniasr_v5_wavs")
WAV_DIR.mkdir(parents=True, exist_ok=True)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_stage1_dir() -> Path | None:
    root = Path("/kaggle/input")
    if root.exists():
        for p in root.rglob("vivos_train.jsonl"):
            return p.parent
    return None


# ======================
# 1. TEXT & AUDIO UTILS
# ======================
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_vietnamese(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    n, m = len(ref), len(hyp)
    if n == 0: return m
    if m == 0: return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r = ref[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if r == hyp[j - 1] else 1))
        prev, curr = curr, prev
    return prev[m]


def compute_wer_cer(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    we = wt = ce = ct = 0
    for r, h in zip(refs, hyps):
        rw, hw = normalize_vietnamese(r).split(), normalize_vietnamese(h).split()
        we += levenshtein(rw, hw); wt += len(rw)
        rc, hc = list(normalize_vietnamese(r).replace(" ", "")), list(normalize_vietnamese(h).replace(" ", ""))
        ce += levenshtein(rc, hc); ct += len(rc)
    return {
        "wer": round(we / max(1, wt), 4),
        "wer_edits": we,
        "wer_total_words": wt,
        "cer": round(ce / max(1, ct), 4),
        "cer_edits": ce,
        "cer_total_chars": ct,
    }


def resample_linear(wav: np.ndarray, in_sr: int, target_sr: int = 16000) -> np.ndarray:
    if in_sr == target_sr or len(wav) <= 1:
        return wav.astype(np.float32)
    nl = max(1, int(round(len(wav) * target_sr / in_sr)))
    return np.interp(np.linspace(0, len(wav) - 1, nl), np.linspace(0, len(wav) - 1, len(wav)), wav).astype(np.float32)


def build_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 64) -> torch.Tensor:
    def hz2mel(hz): return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = np.linspace(hz2mel(20.0), hz2mel(sr / 2.0), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(pts) / sr).astype(int)
    nf = n_fft // 2 + 1
    fb = np.zeros((n_mels, nf), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        c = max(c, l + 1); r = max(r, c + 1)
        for k in range(l, min(c, nf)): fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, min(r, nf)): fb[m - 1, k] = (r - k) / max(1, r - c)
    return torch.from_numpy(fb)


class LogMelExtractor:
    def __init__(self, sr: int = 16000, n_mels: int = 64, win_ms: float = 25.0, hop_ms: float = 10.0):
        self.win_len = int(round(sr * win_ms / 1000.0))
        self.hop_len = int(round(sr * hop_ms / 1000.0))
        self.n_fft = 1
        while self.n_fft < self.win_len: self.n_fft *= 2
        self.window = torch.hann_window(self.win_len)
        self.mel_fb = build_mel_filterbank(sr, self.n_fft, n_mels)

    def __call__(self, audio: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(audio.astype(np.float32))
        if wav.numel() < self.n_fft:
            wav = torch.nn.functional.pad(wav, (0, self.n_fft - wav.numel()))
        spec = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop_len, win_length=self.win_len, window=self.window, center=True, return_complex=True)
        mel = torch.matmul(self.mel_fb, spec.abs().pow(2))
        lm = torch.log(mel.clamp(min=1e-6))
        lm = (lm - lm.mean()) / lm.std().clamp(min=1e-4)
        return lm.transpose(0, 1).contiguous()


def crop_audio(audio: np.ndarray, s_sec: float, e_sec: float, sr: int = 16000) -> np.ndarray:
    s = max(0, int(round(s_sec * sr)))
    e = min(len(audio), int(round(e_sec * sr)))
    if e <= s:
        e = min(len(audio), s + max(1, int(0.02 * sr)))
    return audio[s:e]


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ======================
# 2. REAL NOISE & MUSIC BANK (MUSAN -> ESC-50 fallback)
# ======================
def load_noise_banks() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    noise_clips: List[np.ndarray] = []
    music_clips: List[np.ndarray] = []
    api = HfApi()
    rng = random.Random(SEED)

    try:
        files = api.list_repo_files("FluidInference/musan", repo_type="dataset")
        n_files = [f for f in files if f.startswith("noise/") and f.endswith(".wav")]
        m_files = [f for f in files if f.startswith("music/") and f.endswith(".wav")]
        rng.shuffle(n_files); rng.shuffle(m_files)
        print(f"[MUSAN] Found {len(n_files)} noise wavs, {len(m_files)} music wavs. Downloading subset...")

        for fn in n_files[:MAX_MUSAN_NOISE]:
            try:
                p = hf_hub_download("FluidInference/musan", fn, repo_type="dataset")
                w, sr = sf.read(p, dtype="float32")
                if w.ndim > 1: w = w.mean(axis=1)
                w = resample_linear(w, sr, SAMPLE_RATE)
                if len(w) >= SAMPLE_RATE:
                    noise_clips.append(w[: SAMPLE_RATE * 15])
            except Exception:
                continue
        for fn in m_files[:MAX_MUSAN_MUSIC]:
            try:
                p = hf_hub_download("FluidInference/musan", fn, repo_type="dataset")
                w, sr = sf.read(p, dtype="float32")
                if w.ndim > 1: w = w.mean(axis=1)
                w = resample_linear(w, sr, SAMPLE_RATE)
                if len(w) >= SAMPLE_RATE:
                    music_clips.append(w[: SAMPLE_RATE * 20])
            except Exception:
                continue
    except Exception as exc:
        print(f"[warn] MUSAN fetch failed: {exc}")

    if len(noise_clips) < 20:
        print("[ESC-50] Falling back to ashraq/esc50 noise clips...")
        try:
            p = hf_hub_download("ashraq/esc50", "data/train-00000-of-00002-2f1ab7b824ec751f.parquet", repo_type="dataset")
            tbl = pq.read_table(p)
            for i in range(min(300, tbl.num_rows)):
                raw = tbl["audio"][i].as_py().get("bytes")
                w, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if w.ndim > 1: w = w.mean(axis=1)
                w = resample_linear(w, sr, SAMPLE_RATE)
                if len(w) >= SAMPLE_RATE:
                    noise_clips.append(w)
        except Exception as exc:
            print(f"[warn] ESC-50 fallback failed: {exc}")

    print(f"[NOISE BANK] Loaded real noise={len(noise_clips)} clips, real music={len(music_clips)} clips")
    return noise_clips, music_clips


def mix_at_snr(sig: np.ndarray, bg: np.ndarray, snr_db: float) -> np.ndarray:
    n = len(sig)
    if len(bg) < n:
        reps = int(math.ceil(n / max(1, len(bg))))
        bg = np.tile(bg, reps)
    start = random.randint(0, max(0, len(bg) - n))
    chunk = bg[start : start + n]
    sig_rms = float(np.sqrt(np.mean(sig * sig) + 1e-10))
    bg_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-10))
    if sig_rms < 1e-5 or bg_rms < 1e-5:
        return sig
    scale = (sig_rms / bg_rms) * (10.0 ** (-snr_db / 20.0))
    return (sig + chunk * scale).astype(np.float32)


def apply_light_reverb(sig: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Mô phỏng tiếng vang phòng nhẹ bằng RIR suy giảm mũ."""
    rt60 = random.uniform(0.10, 0.35)
    rir_len = int(sr * rt60)
    t = np.linspace(0.0, rt60, rir_len, dtype=np.float32)
    rir = np.random.normal(0.0, 1.0, rir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    rir /= (np.sqrt(np.sum(rir * rir)) + 1e-8)
    wet = fftconvolve(sig, rir, mode="full")[: len(sig)].astype(np.float32)
    alpha = random.uniform(0.15, 0.45)
    return ((1.0 - alpha) * sig + alpha * wet).astype(np.float32)


def augment_waveform(sig: np.ndarray, noise_clips: List[np.ndarray], music_clips: List[np.ndarray], allow_speed: bool = True) -> np.ndarray:
    out = sig
    if allow_speed and random.random() < 0.55:
        spd = random.uniform(0.75, 1.25)  # Bao phủ cả nói CHẬM lẫn nói nhanh!
        nl = max(160, int(round(len(out) / spd)))
        out = np.interp(np.linspace(0, len(out) - 1, nl), np.linspace(0, len(out) - 1, len(out)), out).astype(np.float32)
    if random.random() < 0.25 and len(out) > 400:
        out = apply_light_reverb(out)
    r = random.random()
    if r < 0.35 and noise_clips:
        out = mix_at_snr(out, random.choice(noise_clips), snr_db=random.uniform(5.0, 20.0))
    elif r < 0.55 and music_clips:
        out = mix_at_snr(out, random.choice(music_clips), snr_db=random.uniform(8.0, 22.0))
    elif r < 0.70:
        out = out + np.random.normal(0.0, random.uniform(0.002, 0.015), size=len(out)).astype(np.float32)
    return np.clip(out, -1.0, 1.0)


# ======================
# 3. MODELS (compatible with src/model_v4.py!)
# ======================
class ResConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(channels), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.SiLU()

    def forward(self, x): return self.act(x + self.block(x))


class BoundaryDetectorV4(nn.Module):
    def __init__(self, n_mels: int = 64, cnn_channels: int = 64, gru_hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, cnn_channels, kernel_size=5, padding=2), nn.BatchNorm1d(cnn_channels), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2), nn.BatchNorm1d(cnn_channels), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1), nn.BatchNorm1d(cnn_channels), nn.ReLU(),
        )
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(gru_hidden * 2, 3)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        h = self.net(feats.transpose(1, 2)).transpose(1, 2)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=feats.size(1))
        else:
            out, _ = self.gru(h)
        return self.head(out)


class AttentivePool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x, mask):
        lg = self.score(x).squeeze(-1).masked_fill(~mask, -1e4)
        return torch.sum(x * torch.softmax(lg, dim=1).unsqueeze(-1), dim=1)


class WordRecognizerV4(nn.Module):
    def __init__(self, vocab_size: int, char_vocab_size: int, n_mels: int = 64, cnn_channels: int = 128, gru_hidden: int = 192, gru_layers: int = 3, embed_dim: int = 256, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(n_mels, cnn_channels, kernel_size=5, padding=2), nn.BatchNorm1d(cnn_channels), nn.SiLU())
        self.res1 = ResConvBlock(cnn_channels, kernel_size=5, dropout=dropout)
        self.res2 = ResConvBlock(cnn_channels, kernel_size=5, dropout=dropout)
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=gru_layers, batch_first=True, bidirectional=True, dropout=dropout if gru_layers > 1 else 0.0)
        feat_dim = gru_hidden * 2
        self.pool = AttentivePool(feat_dim)
        self.proj = nn.Sequential(nn.Linear(feat_dim, embed_dim), nn.LayerNorm(embed_dim), nn.SiLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(embed_dim, vocab_size)
        self.char_ctc = nn.Linear(feat_dim, char_vocab_size)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        bsz, ml, _ = feats.shape
        mask = (torch.arange(ml, device=feats.device).unsqueeze(0) < lengths.to(feats.device).unsqueeze(1)) if lengths is not None else torch.ones((bsz, ml), dtype=torch.bool, device=feats.device)
        x = self.res2(self.res1(self.stem(feats.transpose(1, 2)))).transpose(1, 2)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=ml)
        else:
            out, _ = self.gru(x)
        emb = self.proj(self.pool(out, mask))
        return self.classifier(emb), self.char_ctc(out), emb


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class SimpleNgramLM:
    def __init__(self, l1=0.1, l2=0.3, l3=0.6):
        self.l1, self.l2, self.l3 = l1, l2, l3
        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.tot = 0; self.V = 1

    def fit(self, sents: Sequence[str]):
        for s in sents:
            toks = s.strip().split()
            if not toks: continue
            seq = [BOS_TOKEN, BOS_TOKEN] + toks + [EOS_TOKEN]
            for i in range(2, len(seq)):
                w2, w1, w0 = seq[i - 2], seq[i - 1], seq[i]
                self.uni[w0] += 1; self.bi[(w1, w0)] += 1; self.tri[(w2, w1, w0)] += 1; self.tot += 1
        self.V = max(1, len(self.uni))

    def log_prob(self, w2, w1, w0):
        p1 = (self.uni[w0] + 1.0) / (self.tot + self.V)
        bd = self.uni[w1] if w1 != BOS_TOKEN else len(self.bi)
        p2 = (self.bi[(w1, w0)] / bd) if bd > 0 else p1
        td = self.bi[(w2, w1)]
        p3 = (self.tri[(w2, w1, w0)] / td) if td > 0 else p2
        return math.log(max(self.l1 * p1 + self.l2 * p2 + self.l3 * p3, 1e-12))

    def decode(self, c_words, c_lps, lm_w: float = 0.5, beam_size: int = 8) -> List[str]:
        if not c_words: return []
        beam = [(0.0, BOS_TOKEN, BOS_TOKEN, [])]
        for ws, lps in zip(c_words, c_lps):
            nb = []
            for sc, w2, w1, path in beam:
                for w, ac in zip(ws, lps):
                    nb.append((sc + ac + lm_w * self.log_prob(w2, w1, w), w1, w, path + [w]))
            nb.sort(key=lambda x: -x[0])
            beam = nb[:beam_size]
        return max(beam, key=lambda x: x[0] + lm_w * self.log_prob(x[1], x[2], EOS_TOKEN))[3]


# ======================
# 4. 3-CLASS TARGETS & DECODER (with max_segment_sec=0.85s!)
# ======================
def make_3class_targets(num_frames: int, units: List[dict], hop_ms: float = 10.0) -> np.ndarray:
    y = np.zeros(num_frames, dtype=np.int64)
    hop_s = hop_ms / 1000.0
    for u in units:
        y[max(0, int(round(u["start"] / hop_s))) : min(num_frames, int(round(u["end"] / hop_s)) + 1)] = 1
    for i in range(len(units) - 1):
        bi = int(round((0.5 * (units[i]["end"] + units[i + 1]["start"])) / hop_s))
        y[max(0, bi - 1) : min(num_frames, bi + 2)] = 2
    return y


def decode_3class_to_segments(probs: np.ndarray, dur: float, hop_ms: float = 10.0, min_sp_ms: float = 110.0, bound_thr: float = 0.35, sil_thr: float = 0.55, max_segment_sec: float = 0.85) -> List[Tuple[float, float]]:
    T = probs.shape[0]
    if T == 0: return []
    p_sil, p_b = probs[:, 0], probs[:, 2]
    active = np.where(p_sil < sil_thr)[0]
    if len(active) == 0: return [(0.0, dur)]
    hop_s = hop_ms / 1000.0
    s_sp, e_sp = max(0.0, int(active[0]) * hop_s), min(dur, (int(active[-1]) + 1) * hop_s)
    sm = np.convolve(np.pad(p_b, (1, 1), mode="edge"), np.ones(3, dtype=np.float32) / 3.0, mode="valid")[:T]
    min_sp = max(1, int(round(min_sp_ms / hop_ms)))
    cands = sorted([(i, float(sm[i])) for i in range(1, T - 1) if sm[i] >= bound_thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]], key=lambda x: -x[1])
    sel: List[int] = []
    for i, _ in cands:
        t = i * hop_s
        if s_sp + 0.05 < t < e_sp - 0.05 and all(abs(i - s) >= min_sp for s in sel):
            sel.append(i)
    sel.sort()
    pts = [s_sp] + [i * hop_s for i in sel] + [e_sp]
    segs: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if (b - a) < 0.07 and segs:
            segs[-1] = (segs[-1][0], b); continue
        fa, fb = max(0, int(round(a / hop_s))), min(T, int(round(b / hop_s)))
        act_sub = np.where(p_sil[fa:fb] < sil_thr)[0]
        if len(act_sub) >= 2:
            a2, b2 = max(a, (fa + int(act_sub[0])) * hop_s), min(b, (fa + int(act_sub[-1]) + 1) * hop_s)
            if (b2 - a2) >= 0.05: a, b = a2, b2
        while (b - a) > max_segment_sec:
            fa = max(0, int(round((a + 0.15) / hop_s)))
            fb = min(T, int(round((a + max_segment_sec) / hop_s)))
            if fb <= fa + 1: break
            split_t = (fa + int(np.argmax(p_sil[fa:fb] + sm[fa:fb]))) * hop_s
            segs.append((a, split_t)); a = split_t
        if (b - a) >= 0.05: segs.append((a, b))
    return segs


def ctc_greedy_decode(char_logits: torch.Tensor, i2c: Dict[int, str]) -> str:
    ids = char_logits.argmax(dim=-1).cpu().tolist()
    out, prev = [], 0
    for i in ids:
        if i != 0 and i != prev: out.append(i2c.get(i, ""))
        prev = i
    return "".join(out)


# ======================
# 5. OFFLINE ALIGNER (allows up to 40s for ViMD!)
# ======================
def align_audio_row(audio: np.ndarray, text: str, align_model, avocab, blank_id, delim, max_dur_sec: float = 40.0) -> Tuple[List[dict] | None, float]:
    words = text.split()
    if len(words) < 2: return None, 0.0
    dur = len(audio) / float(SAMPLE_RATE)
    if dur < 0.8 or dur > max_dur_sec: return None, 0.0
    t_ids, c2w = [], []
    for wi, w in enumerate(words):
        if wi > 0 and delim in avocab:
            t_ids.append(avocab[delim]); c2w.append(-1)
        for ch in w:
            if ch not in avocab:
                continue  # Bỏ ký tự lạ hiếm thay vì hủy cả câu dài ViMD!
            t_ids.append(avocab[ch]); c2w.append(wi)
    if not t_ids: return None, 0.0
    wav = torch.from_numpy(audio).to(DEVICE)
    wav = (wav - wav.mean()) / wav.std().clamp(min=1e-5)
    with torch.no_grad():
        lp = torch.log_softmax(align_model(wav.unsqueeze(0)).logits, dim=-1)
    if lp.size(1) < len(t_ids): return None, 0.0
    try:
        al, sc = TAF.forced_align(lp.cpu(), torch.tensor([t_ids], dtype=torch.int32), blank=blank_id)
        merged = TAF.merge_tokens(al[0], sc[0].exp(), blank=blank_id)
    except Exception:
        return None, 0.0
    if len(merged) != len(t_ids): return None, 0.0
    spf = dur / float(lp.size(1))
    ws, we, scores = {}, {}, []
    for sp, wi in zip(merged, c2w):
        scores.append(float(sp.score))
        if wi < 0: continue
        s_s = sp.start * spf; e_s = max((sp.end + 1) * spf, s_s + 0.02)
        if wi not in ws: ws[wi] = s_s
        we[wi] = e_s
    if len(ws) != len(words): return None, 0.0
    conf = float(np.mean(scores))
    if conf < ALIGN_MIN_CONF: return None, 0.0
    units, prev = [], 0.0
    for wi, w in enumerate(words):
        s = max(prev, ws[wi]); e = min(dur, max(we[wi], s + 0.02))
        if e <= s: return None, 0.0
        units.append({"text": w, "start": round(s, 4), "end": round(e, 4)}); prev = e
    return units, conf


def extract_text_col(tbl) -> str:
    for c in ["transcription", "sentence", "text", "raw_text", "transcript"]:
        if c in tbl.column_names: return c
    raise KeyError(f"No text column found in {tbl.column_names}")


def load_and_align_hf(repo_id: str, shards: List[str], max_utts: int, tag: str, align_model, avocab, blank_id, delim, revision: str = "main", max_dur_sec: float = 40.0, region_counter: Counter | None = None) -> List[dict]:
    recs: List[dict] = []
    t0 = time.time(); kept = skipped = 0
    for sh in shards:
        if kept >= max_utts: break
        print(f"[{tag}] Downloading {sh} ...")
        try:
            pq_path = hf_hub_download(repo_id=repo_id, filename=sh, repo_type="dataset", revision=revision)
            tbl = pq.read_table(pq_path)
        except Exception as exc:
            print(f"  [warn] failed {sh}: {exc}"); continue
        tcol = extract_text_col(tbl)
        has_reg = "region" in tbl.column_names
        for i in range(tbl.num_rows):
            if kept >= max_utts: break
            txt = normalize_vietnamese(str(tbl[tcol][i].as_py() or ""))
            if not txt: skipped += 1; continue
            ainfo = tbl["audio"][i].as_py()
            raw = ainfo.get("bytes") if isinstance(ainfo, dict) else None
            if raw is None: skipped += 1; continue
            try:
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
            except Exception:
                skipped += 1; continue
            if wav.ndim > 1: wav = wav.mean(axis=1)
            wav = resample_linear(wav, sr, SAMPLE_RATE)
            units, conf = align_audio_row(wav, txt, align_model, avocab, blank_id, delim, max_dur_sec=max_dur_sec)
            if units is None: skipped += 1; continue
            reg = str(tbl["region"][i].as_py()) if has_reg else "unknown"
            if region_counter is not None: region_counter[reg] += 1
            wpath = WAV_DIR / f"{tag}_{kept:06d}.wav"
            sf.write(str(wpath), wav, SAMPLE_RATE, subtype="PCM_16")
            recs.append({"id": f"{tag}_{kept:06d}", "wav_path": str(wpath), "text": txt, "source": tag, "region": reg, "units": units, "conf": round(conf, 4)})
            kept += 1
            if kept % 1000 == 0:
                print(f"  [{tag}] kept={kept} skipped={skipped} ({time.time()-t0:.1f}s)")
    print(f"[{tag}] DONE: kept={kept}, skipped={skipped} ({time.time()-t0:.1f}s)")
    return recs


# ======================
# 6. NOISE-AUGMENTED DATASETS
# ======================
class RobustBoundaryDataset(Dataset):
    def __init__(self, recs: List[dict], wav_store: Dict[str, np.ndarray], ext: LogMelExtractor, noise_clips, music_clips, train: bool = False):
        self.recs = recs; self.wav_store = wav_store; self.ext = ext
        self.noise_clips = noise_clips; self.music_clips = music_clips; self.train = train

    def __len__(self): return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        wav = self.wav_store[r["id"]]
        units = r["units"]
        # Cắt tối đa 12s với câu ViMD dài để giữ batch RAM gọn
        if self.train and len(wav) > 12 * SAMPLE_RATE:
            max_start = len(wav) - 12 * SAMPLE_RATE
            s_idx = random.randint(0, max_start)
            s_sec = s_idx / float(SAMPLE_RATE); e_sec = s_sec + 12.0
            wav = wav[s_idx : s_idx + 12 * SAMPLE_RATE]
            units = [{"text": u["text"], "start": u["start"] - s_sec, "end": u["end"] - s_sec} for u in units if u["start"] >= s_sec and u["end"] <= e_sec]
        if self.train:
            wav = augment_waveform(wav, self.noise_clips, self.music_clips, allow_speed=False)
        feats = self.ext(wav)
        y = torch.from_numpy(make_3class_targets(feats.size(0), units))
        return feats, y


class RobustWordDataset(Dataset):
    def __init__(self, entries, wav_store, ext, noise_clips, music_clips, train: bool = False):
        self.entries = entries; self.wav_store = wav_store; self.ext = ext
        self.noise_clips = noise_clips; self.music_clips = music_clips; self.train = train

    def __len__(self): return len(self.entries)

    def __getitem__(self, idx: int):
        key, s, e, wid, char_ids = self.entries[idx]
        wav = self.wav_store[key]
        if self.train:
            js = random.uniform(-JITTER_MS, JITTER_MS) / 1000.0
            je = random.uniform(-JITTER_MS, JITTER_MS) / 1000.0
            s2, e2 = max(0.0, s + js), min(len(wav) / float(SAMPLE_RATE), e + je)
            if e2 - s2 < 0.05: s2, e2 = s, e
            seg = augment_waveform(crop_audio(wav, s2, e2, SAMPLE_RATE), self.noise_clips, self.music_clips, allow_speed=True)
        else:
            seg = crop_audio(wav, s, e, SAMPLE_RATE)

        feats = self.ext(seg)
        if self.train:
            if random.random() < 0.5:
                slope = random.uniform(-0.6, 0.6)
                feats = feats + torch.linspace(-slope, slope, feats.size(1), dtype=feats.dtype).unsqueeze(0)
            if random.random() < 0.6:
                fw = random.randint(1, 8); f0 = random.randint(0, max(0, feats.size(1) - fw))
                feats[:, f0 : f0 + fw] = 0.0
            if random.random() < 0.6 and feats.size(0) > 8:
                tw = random.randint(1, min(6, feats.size(0) // 4)); t0 = random.randint(0, feats.size(0) - tw)
                feats[t0 : t0 + tw, :] = 0.0
        return feats, wid, torch.tensor(char_ids, dtype=torch.long)


def collate_b(batch):
    fs, ys = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max().item())
    fp = torch.zeros(len(batch), ml, N_MELS); yp = torch.full((len(batch), ml), -100, dtype=torch.long)
    for i, (f, y) in enumerate(zip(fs, ys)): fp[i, :f.size(0)] = f; yp[i, :y.size(0)] = y
    return fp, yp, lens


def collate_w(batch):
    fs, ws, cs = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max().item())
    pad = torch.zeros(len(batch), ml, N_MELS)
    for i, x in enumerate(fs): pad[i, :x.size(0)] = x
    c_lens = torch.tensor([c.numel() for c in cs], dtype=torch.long)
    return pad, lens, torch.tensor(ws, dtype=torch.long), torch.cat(cs, dim=0), c_lens


def main() -> None:
    set_seed(SEED)
    s1_dir = find_stage1_dir()
    print(f"=== MiniASR v5 (TRUE Multi-Dialect + MUSAN Noise/Music + Slow/Fast Speed) | device={DEVICE} ===")

    # 1. Noise & Music bank
    noise_clips, music_clips = load_noise_banks()

    # 2. Load offline aligner on GPU (used for FPT/ViMD/FLEURS, and also VIVOS if no pre-aligned dataset attached)
    align_name = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
    proc = Wav2Vec2Processor.from_pretrained(align_name)
    amodel = Wav2Vec2ForCTC.from_pretrained(align_name).to(DEVICE); amodel.eval()
    avocab = proc.tokenizer.get_vocab(); blank_id = int(proc.tokenizer.pad_token_id); delim = proc.tokenizer.word_delimiter_token or "|"

    # 3. VIVOS train / dev / test (self-contained fallback if Stage 1 dataset is not attached)
    wav_store: Dict[str, np.ndarray] = {}
    if s1_dir is not None:
        print(f"[VIVOS] Reusing pre-aligned manifests from {s1_dir}")
        v_train = load_jsonl(s1_dir / "vivos_train.jsonl")
        v_dev = load_jsonl(s1_dir / "vivos_dev.jsonl")
        v_test = load_jsonl(s1_dir / "vivos_test.jsonl")

        vivos_lookup: Dict[Tuple[str, str], np.ndarray] = {}
        for sh in [f"default/train/000{i}.parquet" for i in range(4)] + ["default/test/0000.parquet"]:
            pq_path = hf_hub_download("AILAB-VNUHCM/vivos", sh, repo_type="dataset", revision="refs/convert/parquet")
            tbl = pq.read_table(pq_path)
            for i in range(tbl.num_rows):
                spk = str(tbl["speaker_id"][i].as_py()).strip()
                txt = normalize_vietnamese(str(tbl["sentence"][i].as_py() or ""))
                raw = tbl["audio"][i].as_py().get("bytes")
                try:
                    wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                except Exception:
                    continue
                if wav.ndim > 1: wav = wav.mean(axis=1)
                vivos_lookup[(spk, txt)] = resample_linear(wav, sr, SAMPLE_RATE)

        def ingest_vivos(recs, prefix):
            out = []
            for r in recs:
                w = vivos_lookup.get((r["speaker"], r["text"]))
                if w is None: continue
                key = f"{prefix}_{r['id']}"
                wav_store[key] = w
                out.append({"id": key, "text": r["text"], "source": "vivos", "units": r["units"]})
            return out

        all_train = ingest_vivos(v_train, "vt")
        vivos_dev_recs = ingest_vivos(v_dev, "vd")
        vivos_test_recs = ingest_vivos(v_test, "ve")
        del vivos_lookup
    else:
        print("[VIVOS] No pre-aligned Stage 1 dataset found -> downloading & aligning VIVOS directly on GPU...")
        v_tr_all = load_and_align_hf(
            "AILAB-VNUHCM/vivos", [f"default/train/000{i}.parquet" for i in range(4)],
            12000, "vivos_tr", amodel, avocab, blank_id, delim, revision="refs/convert/parquet", max_dur_sec=16.0,
        )
        v_te_all = load_and_align_hf(
            "AILAB-VNUHCM/vivos", ["default/test/0000.parquet"],
            1000, "vivos_te", amodel, avocab, blank_id, delim, revision="refs/convert/parquet", max_dur_sec=16.0,
        )
        # Hold out ~10% deterministic split as dev
        rng_v = random.Random(SEED)
        idx_all = list(range(len(v_tr_all)))
        rng_v.shuffle(idx_all)
        n_dev = max(200, int(0.08 * len(v_tr_all)))
        dev_set = set(idx_all[:n_dev])
        v_train, v_dev, v_test = [], [], v_te_all
        for i, r in enumerate(v_tr_all):
            wav, _ = sf.read(r["wav_path"], dtype="float32")
            wav_store[r["id"]] = wav
            item = {"id": r["id"], "text": r["text"], "source": "vivos", "units": r["units"]}
            if i in dev_set:
                v_dev.append(item)
            else:
                v_train.append(item)
        all_train = list(v_train)
        vivos_dev_recs = list(v_dev)
        vivos_test_recs = []
        for r in v_te_all:
            wav, _ = sf.read(r["wav_path"], dtype="float32")
            wav_store[r["id"]] = wav
            vivos_test_recs.append({"id": r["id"], "text": r["text"], "source": "vivos", "units": r["units"]})
        print(f"[VIVOS] Self-aligned: train={len(v_train)} dev={len(v_dev)} test={len(vivos_test_recs)}")

    # 4. Align FPT-FOSD + ViMD (24 shards, dur<=40s!) + FLEURS vi_vn/train

    fpt_recs = load_and_align_hf("doof-ferb/fpt_fosd", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"], MAX_FPT_UTTS, "fpt", amodel, avocab, blank_id, delim, max_dur_sec=20.0)

    api = HfApi()
    vimd_all = sorted([f for f in api.list_repo_files("nguyendv02/ViMD_Dataset", repo_type="dataset") if "train-" in f and f.endswith(".parquet")])
    step = max(1, len(vimd_all) // MAX_VIMD_SHARDS)
    vimd_shards = [vimd_all[i] for i in range(0, len(vimd_all), step)][:MAX_VIMD_SHARDS]
    vimd_regions: Counter = Counter()
    vimd_recs = load_and_align_hf("nguyendv02/ViMD_Dataset", vimd_shards, MAX_VIMD_UTTS, "vimd", amodel, avocab, blank_id, delim, max_dur_sec=40.0, region_counter=vimd_regions)
    print(f"[ViMD Regions] {dict(vimd_regions)}")

    fleurs_tr_recs = load_and_align_hf("google/fleurs", ["vi_vn/train/0000.parquet"], MAX_FLEURS_TRAIN, "fleurs_tr", amodel, avocab, blank_id, delim, revision="refs/convert/parquet", max_dur_sec=25.0)

    del amodel, proc
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    for r in fpt_recs + vimd_recs + fleurs_tr_recs:
        wav, _ = sf.read(r["wav_path"], dtype="float32")
        wav_store[r["id"]] = wav
        all_train.append({"id": r["id"], "text": r["text"], "source": r["source"], "units": r["units"]})

    # Strictly HELD-OUT OOD benchmark: google/fleurs vi_vn/validation
    fleurs_pq = hf_hub_download("google/fleurs", "vi_vn/validation/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    ftbl = pq.read_table(fleurs_pq)
    fleurs_ood = []
    for i in range(ftbl.num_rows):
        if len(fleurs_ood) >= MAX_FLEURS_OOD: break
        txt = normalize_vietnamese(str(ftbl["transcription"][i].as_py() or ""))
        if not txt or len(txt.split()) < 3: continue
        wav, sr = sf.read(io.BytesIO(ftbl["audio"][i].as_py().get("bytes")), dtype="float32")
        if wav.ndim > 1: wav = wav.mean(axis=1)
        wav = resample_linear(wav, sr, SAMPLE_RATE)
        dur = len(wav) / float(SAMPLE_RATE)
        if 1.0 <= dur <= 20.0: fleurs_ood.append((txt, wav))

    print(f"\nTOTAL v5 TRAIN: {len(all_train)} utts | vivos={len(v_train)} fpt={len(fpt_recs)} vimd={len(vimd_recs)} fleurs_tr={len(fleurs_tr_recs)}")

    # 4. Vocab & LM
    wcounts = Counter(u["text"] for r in all_train for u in r["units"])
    w2i = {PAD_TOKEN: 0, UNK_TOKEN: 1, BOS_TOKEN: 2, EOS_TOKEN: 3}
    for w, c in sorted(wcounts.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= VOCAB_MIN_FREQ and w not in w2i: w2i[w] = len(w2i)
    i2w = {v: k for k, v in w2i.items()}
    unk_id = w2i[UNK_TOKEN]

    chars = sorted({ch for r in all_train for u in r["units"] for ch in u["text"]})
    c2i = {ch: i + 1 for i, ch in enumerate(chars)}
    i2c = {i + 1: ch for i, ch in enumerate(chars)}
    (OUT_DIR / "v5_vocab.json").write_text(json.dumps(w2i, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "v5_chars.json").write_text(json.dumps(c2i, ensure_ascii=False, indent=2), encoding="utf-8")

    lm = SimpleNgramLM(0.1, 0.3, 0.6)
    lm.fit([r["text"] for r in all_train])
    with open(OUT_DIR / "v5_train_texts.txt", "w", encoding="utf-8") as f:
        for r in all_train: f.write(r["text"] + "\n")

    ext = LogMelExtractor(SAMPLE_RATE, N_MELS, WIN_LENGTH_MS, HOP_LENGTH_MS)

    # 5. Train noise-robust BoundaryDetectorV4 (64-Mel, 3-class)
    print("\n--- [A] Training Noise-Robust BoundaryDetector (v5) ---")
    b_sub = list(all_train); random.Random(SEED).shuffle(b_sub); b_sub = b_sub[:MAX_BOUNDARY_UTTS]
    b_args = {"n_mels": N_MELS, "cnn_channels": 64, "gru_hidden": 64, "dropout": 0.15}
    bm = BoundaryDetectorV4(**b_args).to(DEVICE)
    b_opt = torch.optim.AdamW(bm.parameters(), lr=BOUNDARY_LR, weight_decay=1e-4)
    b_crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 4.0], device=DEVICE), ignore_index=-100)
    b_tl = DataLoader(RobustBoundaryDataset(b_sub, wav_store, ext, noise_clips, music_clips, train=True), batch_size=BOUNDARY_BATCH, shuffle=True, collate_fn=collate_b, num_workers=2)
    b_dl = DataLoader(RobustBoundaryDataset(vivos_dev_recs, wav_store, ext, [], [], train=False), batch_size=BOUNDARY_BATCH, shuffle=False, collate_fn=collate_b)

    best_b = -1.0
    for ep in range(1, BOUNDARY_EPOCHS + 1):
        bm.train()
        for fp, yp, lens in b_tl:
            b_opt.zero_grad(set_to_none=True)
            loss = b_crit(bm(fp.to(DEVICE), lens).view(-1, 3), yp.to(DEVICE).view(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0); b_opt.step()
        bm.eval()
        ok = tot = 0
        with torch.no_grad():
            for fp, yp, lens in b_dl:
                pr = bm(fp.to(DEVICE), lens).argmax(dim=-1).cpu()
                m = yp != -100; ok += int((pr[m] == yp[m]).sum()); tot += int(m.sum())
        acc = ok / max(1, tot)
        print(f"[BoundaryV5] Ep {ep:02d}/{BOUNDARY_EPOCHS} | dev_frame_acc={acc:.4f}")
        if acc > best_b:
            best_b = acc
            torch.save({"state_dict": bm.state_dict(), "model_args": b_args}, OUT_DIR / "boundary_v5_best.pt")
    bm.load_state_dict(torch.load(OUT_DIR / "boundary_v5_best.pt", map_location=DEVICE, weights_only=True)["state_dict"]); bm.eval()

    # 6. Train noise/music/speed/dialect-robust WordRecognizerV4 (v5)
    print("\n--- [B] Training Robust WordRecognizer (v5) ---")
    def build_entries(recs, keep_unk: bool):
        out = []
        for r in recs:
            us = r["units"]
            for i, u in enumerate(us):
                wid = w2i.get(u["text"], unk_id)
                if wid == unk_id and not keep_unk: continue
                cids = [c2i[ch] for ch in u["text"] if ch in c2i]
                if not cids: continue
                s = 0.5 * (us[i - 1]["end"] + u["start"]) if i > 0 else u["start"]
                e = 0.5 * (u["end"] + us[i + 1]["start"]) if i < len(us) - 1 else u["end"]
                out.append((r["id"], s, e, wid, cids))
        return out

    tr_ent = build_entries(all_train, keep_unk=False)
    dv_ent = build_entries(vivos_dev_recs, keep_unk=True)
    print(f"Word entries: train={len(tr_ent):,} | dev={len(dv_ent):,}")

    tr_loader = DataLoader(RobustWordDataset(tr_ent, wav_store, ext, noise_clips, music_clips, train=True), batch_size=WORD_BATCH, shuffle=True, collate_fn=collate_w, num_workers=2, pin_memory=True)
    dv_loader = DataLoader(RobustWordDataset(dv_ent, wav_store, ext, [], [], train=False), batch_size=WORD_BATCH, shuffle=False, collate_fn=collate_w, num_workers=2)

    w_args = {"vocab_size": len(w2i), "char_vocab_size": len(c2i) + 1, "n_mels": N_MELS, "cnn_channels": CNN_CHANNELS, "gru_hidden": GRU_HIDDEN, "gru_layers": GRU_LAYERS, "embed_dim": EMBED_DIM, "dropout": DROPOUT}
    wm = WordRecognizerV4(**w_args).to(DEVICE)
    print(f"[WordRecognizerV5] params={count_params(wm):,}")

    ce_crit = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=unk_id)
    ctc_crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(wm.parameters(), lr=WORD_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=WORD_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_iv = -1.0
    for ep in range(1, WORD_EPOCHS + 1):
        wm.train(); ls = ns = 0.0
        for fp, lens, ws, c_cat, c_lens in tr_loader:
            fp, ws = fp.to(DEVICE, non_blocking=True), ws.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                w_lg, c_lg, _ = wm(fp, lens)
                loss_ce = ce_crit(w_lg, ws)
            loss_ctc = ctc_crit(torch.log_softmax(c_lg.float(), dim=-1).transpose(0, 1), c_cat.to(DEVICE), lens, c_lens)
            loss = loss_ce + CTC_WEIGHT * loss_ctc
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            ls += float(loss.item()) * ws.size(0); ns += ws.size(0)
        sched.step()
        wm.eval(); iv_n = iv_1 = iv_5 = 0
        with torch.no_grad():
            for fp, lens, ws, _cc, _cl in dv_loader:
                w_lg, _, _ = wm(fp.to(DEVICE), lens); w_lg[:, unk_id] = -1e9
                tk = w_lg.topk(5, dim=-1).indices.cpu()
                m = ws != unk_id; iv_n += int(m.sum())
                iv_1 += int((tk[:, 0] == ws)[m].sum())
                iv_5 += int(((tk == ws.unsqueeze(1)).any(dim=1))[m].sum())
        iv1, iv5 = iv_1 / max(1, iv_n), iv_5 / max(1, iv_n)
        print(f"[WordV5] Ep {ep:02d}/{WORD_EPOCHS} | loss={ls/max(1,ns):.4f} | dev_IV_top1={iv1:.4f} | dev_IV_top5={iv5:.4f}")
        if iv1 > best_iv:
            best_iv = iv1
            torch.save({"state_dict": wm.state_dict(), "model_args": w_args, "epoch": ep, "dev_iv_top1": iv1}, OUT_DIR / "word_v5_best.pt")

    wm.load_state_dict(torch.load(OUT_DIR / "word_v5_best.pt", map_location=DEVICE, weights_only=True)["state_dict"]); wm.eval()

    # 7. Evaluate CLEAN VIVOS + CLEAN FLEURS OOD + NOISY FLEURS OOD (SNR 10dB!)
    def eval_clips(clips, add_noise: bool = False):
        refs, b1_h, b2_h = [], [], []
        seg_ratios = []
        rng_e = random.Random(123)
        with torch.no_grad():
            for txt, wav in clips:
                if add_noise and noise_clips:
                    wav = mix_at_snr(wav, rng_e.choice(noise_clips), snr_db=10.0)
                dur = len(wav) / float(SAMPLE_RATE)
                pr = torch.softmax(bm(ext(wav).unsqueeze(0).to(DEVICE))[0], dim=-1).cpu().numpy()
                segs = decode_3class_to_segments(pr, dur)
                if not segs: continue
                fs = [ext(crop_audio(wav, s, e, SAMPLE_RATE)) for s, e in segs]
                lens = torch.tensor([f.size(0) for f in fs], dtype=torch.long)
                b = torch.zeros(len(fs), int(lens.max()), N_MELS)
                for i, f in enumerate(fs): b[i, :f.size(0)] = f
                pl, _, _ = wm(b.to(DEVICE), lens); pl[:, unk_id] = -1e9
                lps = torch.log_softmax(pl, dim=-1)
                vals, idxs = torch.topk(lps, k=5, dim=-1)
                refs.append(txt)
                b1_h.append(" ".join(i2w[int(r[0])] for r in idxs.cpu()))
                cw = [[i2w[int(j)] for j in r] for r in idxs.cpu()]
                b2_h.append(" ".join(lm.decode(cw, vals.cpu().tolist(), lm_w=0.45)))
                seg_ratios.append(len(segs) / max(1, len(txt.split())))
        return {
            "n_utts": len(refs),
            "avg_seg_ratio": round(float(np.mean(seg_ratios)), 4),
            "B1": compute_wer_cer(refs, b1_h),
            "B2_lm": compute_wer_cer(refs, b2_h),
            "samples": [{"ref": refs[i], "B2": b2_h[i]} for i in range(min(5, len(refs)))],
        }

    res_vivos = eval_clips([(r["text"], wav_store[r["id"]]) for r in vivos_test_recs])
    res_fleurs = eval_clips(fleurs_ood, add_noise=False)
    res_fleurs_noisy = eval_clips(fleurs_ood, add_noise=True)

    summary = {
        "train_counts": {"vivos": len(v_train), "fpt_fosd": len(fpt_recs), "vimd": len(vimd_recs), "fleurs_train": len(fleurs_tr_recs), "total": len(all_train)},
        "vimd_regions": dict(vimd_regions),
        "noise_bank": {"real_noise_clips": len(noise_clips), "real_music_clips": len(music_clips)},
        "vocab_size": len(w2i),
        "parameters": {"boundary_v5": count_params(bm), "word_v5": count_params(wm), "total_neural": count_params(bm) + count_params(wm)},
        "vivos_test_in_domain": res_vivos,
        "fleurs_val_CLEAN_OOD": res_fleurs,
        "fleurs_val_NOISY_10dB_OOD": res_fleurs_noisy,
    }
    (OUT_DIR / "v5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== VIVOS TEST ===", res_vivos["B2_lm"])
    print("=== FLEURS CLEAN OOD ===", res_fleurs["B2_lm"])
    print("=== FLEURS NOISY 10dB OOD ===", res_fleurs_noisy["B2_lm"])
    print(f"[DONE] Saved all v5 outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
