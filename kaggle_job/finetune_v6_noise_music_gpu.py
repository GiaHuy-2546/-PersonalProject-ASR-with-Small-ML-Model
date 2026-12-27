"""Kaggle GPU Script (v6 — Finetune v5 cho NHIỄU THẬT + NHẠC NỀN THẬT + BABBLE):

Sửa 3 nguyên nhân gốc khiến v5 chưa chịu nhạc và cắt thừa khi có nhiễu:
1. Ở v5, `FluidInference/musan` đã lược bỏ toàn bộ `music/*.wav` -> `real_music_clips = 0`!
   v6 chuyển sang dữ liệu parquet có thật & TÁCH BIỆT train/eval (không leakage):
   - Nhạc nền THẬT (train): `livekit/musan-music` (`data/other-00000.parquet`, `other-00001.parquet`)
   - Nhạc nền THẬT (eval):  `livekit/musan-music` (`data/test-00000.parquet`)
   - Nhiễu THẬT (train):    `corypaik/musan` (`noise/train-00000-of-00002.parquet`)
   - Nhiễu THẬT (eval):     `corypaik/musan` (`noise/train-00001-of-00002.parquet`)
   - Babble / tiếng nói xen lẫn (train): `corypaik/musan` (`speech/train-00000-of-00014.parquet`)
2. Sửa lỗi cắt cửa sổ 12s ở `RobustBoundaryDataset` (câu ViMD dài):
   - Trước đó nếu một từ bị cắt ngang ở mép cửa sổ, nó bị bỏ đi và nhãn frame biến thành `silence (0)`.
   - Giờ ta mask các frame mép bằng `ignore_index = -100`.
3. Finetune thẳng từ checkpoint **v5** (giữ nguyên `v5_vocab.json` & `v5_chars.json`):
   - LR nhỏ (`3e-4`) + replay dữ liệu sạch + chọn checkpoint theo **điểm tổng hợp (clean + noise + music)**.
   - Đánh giá **cả baseline v5 lẫn v6** trên đúng 6 điều kiện (VIVOS clean, FLEURS clean,
     FLEURS noise 10dB/5dB, FLEURS music 10dB/5dB) để so sánh trung thực trước/sau!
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
ALIGN_MIN_CONF = 0.15

# Replay subset (đủ đa dạng vùng miền + nhanh để finetune trên 1 phiên Kaggle GPU)
MAX_VIVOS_TRAIN = 6000
MAX_VIVOS_DEV = 600
MAX_VIVOS_TEST = 760
MAX_FPT_UTTS = 6000
MAX_VIMD_SHARDS = 16
MAX_VIMD_UTTS = 2500
MAX_FLEURS_TRAIN = 1800
MAX_FLEURS_EVAL = 250

# Audio background clip limits (cắt thành đoạn tối đa 15-20s để nhẹ RAM)
MAX_NOISE_TRAIN = 250
MAX_NOISE_EVAL = 80
MAX_MUSIC_TRAIN = 160
MAX_MUSIC_EVAL = 60
MAX_BABBLE_TRAIN = 80

# Finetune hyperparameters (LR nhỏ hơn lúc train từ đầu!)
JITTER_MS = 15.0
CTC_WEIGHT = 0.20

BOUNDARY_EPOCHS = 8
BOUNDARY_BATCH = 32
BOUNDARY_LR = 3e-4
MAX_BOUNDARY_UTTS = 12000

WORD_EPOCHS = 12
WORD_BATCH = 128
WORD_LR = 3e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/miniasr_v6") if Path("/kaggle/working").exists() else Path("artifacts/kaggle_v6/miniasr_v6")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WAV_DIR = Path("/tmp/miniasr_v6_wavs")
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


def find_v5_dir() -> Path:
    root = Path("/kaggle/input")
    if root.exists():
        for p in root.rglob("word_v5_best.pt"):
            return p.parent
    local = Path("artifacts/kaggle_v5/miniasr_v5")
    if (local / "word_v5_best.pt").exists():
        return local
    raise FileNotFoundError("Không tìm thấy checkpoint v5 (`word_v5_best.pt`). Hãy attach dataset `miniasr-v5-checkpoint`.")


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
    if n == 0:
        return m
    if m == 0:
        return n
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
        we += levenshtein(rw, hw)
        wt += len(rw)
        rc = list(normalize_vietnamese(r).replace(" ", ""))
        hc = list(normalize_vietnamese(h).replace(" ", ""))
        ce += levenshtein(rc, hc)
        ct += len(rc)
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


def decode_audio_cell(ainfo) -> np.ndarray | None:
    if not isinstance(ainfo, dict):
        return None
    raw = ainfo.get("bytes")
    if raw is not None:
        try:
            w, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            return resample_linear(w, sr, SAMPLE_RATE)
        except Exception:
            return None
    arr = ainfo.get("array")
    sr = ainfo.get("sampling_rate", SAMPLE_RATE)
    if arr is not None:
        w = np.asarray(arr, dtype=np.float32)
        if w.ndim > 1:
            w = w.mean(axis=1)
        return resample_linear(w, int(sr), SAMPLE_RATE)
    return None


def build_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 64) -> torch.Tensor:
    def hz2mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    pts = np.linspace(hz2mel(20.0), hz2mel(sr / 2.0), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(pts) / sr).astype(int)
    nf = n_fft // 2 + 1
    fb = np.zeros((n_mels, nf), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        c = max(c, l + 1)
        r = max(r, c + 1)
        for k in range(l, min(c, nf)):
            fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, min(r, nf)):
            fb[m - 1, k] = (r - k) / max(1, r - c)
    return torch.from_numpy(fb)


class LogMelExtractor:
    def __init__(self, sr: int = 16000, n_mels: int = 64, win_ms: float = 25.0, hop_ms: float = 10.0):
        self.win_len = int(round(sr * win_ms / 1000.0))
        self.hop_len = int(round(sr * hop_ms / 1000.0))
        self.n_fft = 1
        while self.n_fft < self.win_len:
            self.n_fft *= 2
        self.window = torch.hann_window(self.win_len)
        self.mel_fb = build_mel_filterbank(sr, self.n_fft, n_mels)

    def __call__(self, audio: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(audio.astype(np.float32))
        if wav.numel() < self.n_fft:
            wav = torch.nn.functional.pad(wav, (0, self.n_fft - wav.numel()))
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_len,
            win_length=self.win_len,
            window=self.window,
            center=True,
            return_complex=True,
        )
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


# ======================
# 2. DISJOINT REAL NOISE, REAL MUSIC & BABBLE BANKS
# ======================
def load_clips_from_parquet(
    repo_id: str,
    shards: List[str],
    max_clips: int,
    max_sec: float = 20.0,
    tag: str = "bg",
    clips_per_track: int = 1,
) -> List[np.ndarray]:
    """Tải parquet và cắt thành các đoạn audio 16kHz đều nhau (không lấy toàn file 5 phút vào RAM)."""
    out: List[np.ndarray] = []
    rng = random.Random(SEED)
    for sh in shards:
        if len(out) >= max_clips:
            break
        print(f"[{tag}] Downloading {repo_id} :: {sh} ...")
        try:
            p = hf_hub_download(repo_id=repo_id, filename=sh, repo_type="dataset")
            tbl = pq.read_table(p, columns=["audio"])
        except Exception as exc:
            print(f"  [warn] failed {repo_id}/{sh}: {exc}")
            continue
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        for i in idxs:
            if len(out) >= max_clips:
                break
            w = decode_audio_cell(tbl["audio"][i].as_py())
            if w is None or len(w) < SAMPLE_RATE:
                continue
            seg_len = int(max_sec * SAMPLE_RATE)
            if len(w) <= seg_len:
                out.append(w)
            else:
                for _ in range(clips_per_track):
                    if len(out) >= max_clips:
                        break
                    s0 = rng.randint(0, len(w) - seg_len)
                    out.append(w[s0 : s0 + seg_len].copy())
    print(f"[{tag}] Loaded {len(out)} clips")
    return out


def load_all_bg_banks() -> Dict[str, List[np.ndarray]]:
    noise_tr = load_clips_from_parquet(
        "corypaik/musan", ["noise/train-00000-of-00002.parquet"],
        MAX_NOISE_TRAIN, max_sec=15.0, tag="NOISE_TR", clips_per_track=1,
    )
    noise_ev = load_clips_from_parquet(
        "corypaik/musan", ["noise/train-00001-of-00002.parquet"],
        MAX_NOISE_EVAL, max_sec=15.0, tag="NOISE_EV", clips_per_track=1,
    )
    # Tách bạch `other-*` (train) vs `test-*` (eval) từ livekit/musan-music!
    music_tr = load_clips_from_parquet(
        "livekit/musan-music", ["data/other-00000.parquet", "data/other-00001.parquet"],
        MAX_MUSIC_TRAIN, max_sec=20.0, tag="MUSIC_TR", clips_per_track=2,
    )
    music_ev = load_clips_from_parquet(
        "livekit/musan-music", ["data/test-00000.parquet"],
        MAX_MUSIC_EVAL, max_sec=20.0, tag="MUSIC_EV", clips_per_track=2,
    )
    babble_tr = load_clips_from_parquet(
        "corypaik/musan", ["speech/train-00000-of-00014.parquet"],
        MAX_BABBLE_TRAIN, max_sec=15.0, tag="BABBLE_TR", clips_per_track=2,
    )

    if len(noise_tr) < 20:
        print("[warn] Fallback ESC-50 for noise_tr...")
        fb = load_clips_from_parquet(
            "ashraq/esc50", ["data/train-00000-of-00002-2f1ab7b824ec751f.parquet"],
            120, max_sec=10.0, tag="ESC50_NOISE",
        )
        noise_tr.extend(fb)
        if not noise_ev:
            noise_ev = fb[-30:]

    if len(music_tr) < 10:
        raise RuntimeError("Không tải được nhạc nền thật (`livekit/musan-music`)! Dừng để tránh train lại như v5.")

    return {
        "noise_tr": noise_tr,
        "noise_ev": noise_ev,
        "music_tr": music_tr,
        "music_ev": music_ev,
        "babble_tr": babble_tr,
    }


def mix_at_snr(sig: np.ndarray, bg: np.ndarray, snr_db: float, rng: random.Random | None = None) -> np.ndarray:
    r = rng if rng is not None else random
    n = len(sig)
    if len(bg) < n:
        bg = np.tile(bg, int(math.ceil(n / max(1, len(bg)))))
    start = r.randint(0, max(0, len(bg) - n))
    chunk = bg[start : start + n]
    sig_rms = float(np.sqrt(np.mean(sig * sig) + 1e-10))
    bg_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-10))
    if sig_rms < 1e-5 or bg_rms < 1e-5:
        return sig
    scale = (sig_rms / bg_rms) * (10.0 ** (-snr_db / 20.0))
    return np.clip(sig + chunk * scale, -1.0, 1.0).astype(np.float32)


def make_babble(babble_clips: List[np.ndarray], length: int) -> np.ndarray:
    """Trộn 2-3 giọng nền để giả lập quán cà phê / đám đông."""
    k = random.randint(2, min(3, len(babble_clips)))
    acc = np.zeros(length, dtype=np.float32)
    for bg in random.sample(babble_clips, k):
        if len(bg) < length:
            bg = np.tile(bg, int(math.ceil(length / max(1, len(bg)))))
        s0 = random.randint(0, max(0, len(bg) - length))
        acc += bg[s0 : s0 + length]
    return acc / float(k)


def apply_light_reverb(sig: np.ndarray, sr: int = 16000) -> np.ndarray:
    rt60 = random.uniform(0.10, 0.35)
    rir_len = int(sr * rt60)
    t = np.linspace(0.0, rt60, rir_len, dtype=np.float32)
    rir = np.random.normal(0.0, 1.0, rir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    rir /= (np.sqrt(np.sum(rir * rir)) + 1e-8)
    wet = fftconvolve(sig, rir, mode="full")[: len(sig)].astype(np.float32)
    alpha = random.uniform(0.15, 0.45)
    return ((1.0 - alpha) * sig + alpha * wet).astype(np.float32)


def augment_waveform(sig: np.ndarray, bg: Dict[str, List[np.ndarray]], allow_speed: bool = True) -> np.ndarray:
    """Augmentation mục tiêu cho v6: 30% nhiễu thật, 30% nhạc thật, 10% babble, 5% nhiễu trắng, 25% sạch."""
    out = sig
    if allow_speed and random.random() < 0.50:
        spd = random.uniform(0.75, 1.25)
        nl = max(160, int(round(len(out) / spd)))
        out = np.interp(np.linspace(0, len(out) - 1, nl), np.linspace(0, len(out) - 1, len(out)), out).astype(np.float32)
    if random.random() < 0.25 and len(out) > 400:
        out = apply_light_reverb(out)

    p = random.random()
    if p < 0.30 and bg["noise_tr"]:
        out = mix_at_snr(out, random.choice(bg["noise_tr"]), snr_db=random.uniform(0.0, 20.0))
    elif p < 0.60 and bg["music_tr"]:
        out = mix_at_snr(out, random.choice(bg["music_tr"]), snr_db=random.uniform(3.0, 20.0))
    elif p < 0.70 and bg["babble_tr"]:
        out = mix_at_snr(out, make_babble(bg["babble_tr"], len(out)), snr_db=random.uniform(8.0, 22.0))
    elif p < 0.75:
        out = out + np.random.normal(0.0, random.uniform(0.002, 0.015), size=len(out)).astype(np.float32)
    return np.clip(out, -1.0, 1.0)


# ======================
# 3. MODELS (tương thích 100% src/model_v4.py & checkpoint v5!)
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

    def forward(self, x):
        return self.act(x + self.block(x))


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
        self.tot = 0
        self.V = 1

    def fit(self, sents: Sequence[str]):
        for s in sents:
            toks = s.strip().split()
            if not toks:
                continue
            seq = [BOS_TOKEN, BOS_TOKEN] + toks + [EOS_TOKEN]
            for i in range(2, len(seq)):
                w2, w1, w0 = seq[i - 2], seq[i - 1], seq[i]
                self.uni[w0] += 1
                self.bi[(w1, w0)] += 1
                self.tri[(w2, w1, w0)] += 1
                self.tot += 1
        self.V = max(1, len(self.uni))

    def log_prob(self, w2, w1, w0):
        p1 = (self.uni[w0] + 1.0) / (self.tot + self.V)
        bd = self.uni[w1] if w1 != BOS_TOKEN else len(self.bi)
        p2 = (self.bi[(w1, w0)] / bd) if bd > 0 else p1
        td = self.bi[(w2, w1)]
        p3 = (self.tri[(w2, w1, w0)] / td) if td > 0 else p2
        return math.log(max(self.l1 * p1 + self.l2 * p2 + self.l3 * p3, 1e-12))

    def decode(self, c_words, c_lps, lm_w: float = 0.45, beam_size: int = 8) -> List[str]:
        if not c_words:
            return []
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
# 4. 3-CLASS TARGETS & DECODER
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
    if T == 0:
        return []
    p_sil, p_b = probs[:, 0], probs[:, 2]
    active = np.where(p_sil < sil_thr)[0]
    if len(active) == 0:
        return [(0.0, dur)]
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
            segs[-1] = (segs[-1][0], b)
            continue
        fa, fb = max(0, int(round(a / hop_s))), min(T, int(round(b / hop_s)))
        act_sub = np.where(p_sil[fa:fb] < sil_thr)[0]
        if len(act_sub) >= 2:
            a2, b2 = max(a, (fa + int(act_sub[0])) * hop_s), min(b, (fa + int(act_sub[-1]) + 1) * hop_s)
            if (b2 - a2) >= 0.05:
                a, b = a2, b2
        while (b - a) > max_segment_sec:
            fa = max(0, int(round((a + 0.15) / hop_s)))
            fb = min(T, int(round((a + max_segment_sec) / hop_s)))
            if fb <= fa + 1:
                break
            split_t = (fa + int(np.argmax(p_sil[fa:fb] + sm[fa:fb]))) * hop_s
            segs.append((a, split_t))
            a = split_t
        if (b - a) >= 0.05:
            segs.append((a, b))
    return segs


# ======================
# 5. OFFLINE ALIGNER
# ======================
def align_audio_row(audio: np.ndarray, text: str, align_model, avocab, blank_id, delim, max_dur_sec: float = 40.0) -> Tuple[List[dict] | None, float]:
    words = text.split()
    if len(words) < 2:
        return None, 0.0
    dur = len(audio) / float(SAMPLE_RATE)
    if dur < 0.8 or dur > max_dur_sec:
        return None, 0.0
    t_ids, c2w = [], []
    for wi, w in enumerate(words):
        if wi > 0 and delim in avocab:
            t_ids.append(avocab[delim])
            c2w.append(-1)
        for ch in w:
            if ch not in avocab:
                continue
            t_ids.append(avocab[ch])
            c2w.append(wi)
    if not t_ids:
        return None, 0.0
    wav = torch.from_numpy(audio).to(DEVICE)
    wav = (wav - wav.mean()) / wav.std().clamp(min=1e-5)
    with torch.no_grad():
        lp = torch.log_softmax(align_model(wav.unsqueeze(0)).logits, dim=-1)
    if lp.size(1) < len(t_ids):
        return None, 0.0
    try:
        al, sc = TAF.forced_align(lp.cpu(), torch.tensor([t_ids], dtype=torch.int32), blank=blank_id)
        merged = TAF.merge_tokens(al[0], sc[0].exp(), blank=blank_id)
    except Exception:
        return None, 0.0
    if len(merged) != len(t_ids):
        return None, 0.0
    spf = dur / float(lp.size(1))
    ws, we, scores = {}, {}, []
    for sp, wi in zip(merged, c2w):
        scores.append(float(sp.score))
        if wi < 0:
            continue
        s_s = sp.start * spf
        e_s = max((sp.end + 1) * spf, s_s + 0.02)
        if wi not in ws:
            ws[wi] = s_s
        we[wi] = e_s
    if len(ws) != len(words):
        return None, 0.0
    conf = float(np.mean(scores))
    if conf < ALIGN_MIN_CONF:
        return None, 0.0
    units, prev = [], 0.0
    for wi, w in enumerate(words):
        s = max(prev, ws[wi])
        e = min(dur, max(we[wi], s + 0.02))
        if e <= s:
            return None, 0.0
        units.append({"text": w, "start": round(s, 4), "end": round(e, 4)})
        prev = e
    return units, conf


def extract_text_col(tbl) -> str:
    for c in ["transcription", "sentence", "text", "raw_text", "transcript"]:
        if c in tbl.column_names:
            return c
    raise KeyError(f"No text column found in {tbl.column_names}")


def load_and_align_hf(repo_id: str, shards: List[str], max_utts: int, tag: str, align_model, avocab, blank_id, delim, revision: str = "main", max_dur_sec: float = 40.0, region_counter: Counter | None = None) -> List[dict]:
    recs: List[dict] = []
    t0 = time.time()
    kept = skipped = 0
    for sh in shards:
        if kept >= max_utts:
            break
        print(f"[{tag}] Downloading {sh} ...")
        try:
            pq_path = hf_hub_download(repo_id=repo_id, filename=sh, repo_type="dataset", revision=revision)
            tbl = pq.read_table(pq_path)
        except Exception as exc:
            print(f"  [warn] failed {sh}: {exc}")
            continue
        tcol = extract_text_col(tbl)
        has_reg = "region" in tbl.column_names
        for i in range(tbl.num_rows):
            if kept >= max_utts:
                break
            txt = normalize_vietnamese(str(tbl[tcol][i].as_py() or ""))
            if not txt:
                skipped += 1
                continue
            wav = decode_audio_cell(tbl["audio"][i].as_py())
            if wav is None:
                skipped += 1
                continue
            units, conf = align_audio_row(wav, txt, align_model, avocab, blank_id, delim, max_dur_sec=max_dur_sec)
            if units is None:
                skipped += 1
                continue
            reg = str(tbl["region"][i].as_py()) if has_reg else "unknown"
            if region_counter is not None:
                region_counter[reg] += 1
            wpath = WAV_DIR / f"{tag}_{kept:06d}.wav"
            sf.write(str(wpath), wav, SAMPLE_RATE, subtype="PCM_16")
            recs.append({"id": f"{tag}_{kept:06d}", "wav_path": str(wpath), "text": txt, "source": tag, "region": reg, "units": units, "conf": round(conf, 4)})
            kept += 1
            if kept % 1000 == 0:
                print(f"  [{tag}] kept={kept} skipped={skipped} ({time.time()-t0:.1f}s)")
    print(f"[{tag}] DONE: kept={kept}, skipped={skipped} ({time.time()-t0:.1f}s)")
    return recs


# ======================
# 6. ROBUST DATASETS (fixed partial-word masking on 12s crop!)
# ======================
class RobustBoundaryDataset(Dataset):
    def __init__(self, recs: List[dict], wav_store: Dict[str, np.ndarray], ext: LogMelExtractor, bg: Dict[str, List[np.ndarray]] | None, mode: str = "train"):
        """mode: 'train' | 'clean_eval' | 'noise_eval' | 'music_eval'"""
        self.recs = recs
        self.wav_store = wav_store
        self.ext = ext
        self.bg = bg
        self.mode = mode

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        wav = self.wav_store[r["id"]]
        units = r["units"]
        masked_ranges: List[Tuple[float, float]] = []

        # Cắt cửa sổ 12s cho file ViMD dài; nếu từ bị cắt ngang mép -> mask=-100 thay vì gán nhầm silence!
        if self.mode == "train" and len(wav) > 12 * SAMPLE_RATE:
            s_idx = random.randint(0, len(wav) - 12 * SAMPLE_RATE)
            s_sec = s_idx / float(SAMPLE_RATE)
            e_sec = s_sec + 12.0
            wav = wav[s_idx : s_idx + 12 * SAMPLE_RATE]
            kept = []
            for u in units:
                if u["end"] <= s_sec or u["start"] >= e_sec:
                    continue
                if u["start"] < s_sec or u["end"] > e_sec:
                    masked_ranges.append((max(0.0, u["start"] - s_sec), min(12.0, u["end"] - s_sec)))
                else:
                    kept.append({"text": u["text"], "start": u["start"] - s_sec, "end": u["end"] - s_sec})
            units = kept

        if self.mode == "train" and self.bg is not None:
            wav = augment_waveform(wav, self.bg, allow_speed=False)
        elif self.mode == "noise_eval" and self.bg and self.bg["noise_ev"]:
            rr = random.Random(10000 + idx)
            wav = mix_at_snr(wav, self.bg["noise_ev"][idx % len(self.bg["noise_ev"])], snr_db=rr.choice([5.0, 10.0]), rng=rr)
        elif self.mode == "music_eval" and self.bg and self.bg["music_ev"]:
            rr = random.Random(20000 + idx)
            wav = mix_at_snr(wav, self.bg["music_ev"][idx % len(self.bg["music_ev"])], snr_db=rr.choice([5.0, 10.0]), rng=rr)

        feats = self.ext(wav)
        if self.mode == "train" and random.random() < 0.4:
            fw = random.randint(1, 6)
            f0 = random.randint(0, max(0, feats.size(1) - fw))
            feats[:, f0 : f0 + fw] = 0.0

        y = make_3class_targets(feats.size(0), units)
        hop_s = HOP_LENGTH_MS / 1000.0
        for a, b in masked_ranges:
            y[max(0, int(round(a / hop_s))) : min(len(y), int(round(b / hop_s)) + 1)] = -100
        return feats, torch.from_numpy(y)


class RobustWordDataset(Dataset):
    def __init__(self, entries, wav_store, ext, bg: Dict[str, List[np.ndarray]] | None, mode: str = "train"):
        self.entries = entries
        self.wav_store = wav_store
        self.ext = ext
        self.bg = bg
        self.mode = mode

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx: int):
        key, s, e, wid, char_ids = self.entries[idx]
        wav = self.wav_store[key]
        if self.mode == "train" and self.bg is not None:
            js = random.uniform(-JITTER_MS, JITTER_MS) / 1000.0
            je = random.uniform(-JITTER_MS, JITTER_MS) / 1000.0
            s2, e2 = max(0.0, s + js), min(len(wav) / float(SAMPLE_RATE), e + je)
            if e2 - s2 < 0.05:
                s2, e2 = s, e
            seg = augment_waveform(crop_audio(wav, s2, e2, SAMPLE_RATE), self.bg, allow_speed=True)
        else:
            seg = crop_audio(wav, s, e, SAMPLE_RATE)
            if self.mode == "noise_eval" and self.bg and self.bg["noise_ev"]:
                rr = random.Random(30000 + idx)
                seg = mix_at_snr(seg, self.bg["noise_ev"][idx % len(self.bg["noise_ev"])], snr_db=rr.choice([5.0, 10.0]), rng=rr)
            elif self.mode == "music_eval" and self.bg and self.bg["music_ev"]:
                rr = random.Random(40000 + idx)
                seg = mix_at_snr(seg, self.bg["music_ev"][idx % len(self.bg["music_ev"])], snr_db=rr.choice([5.0, 10.0]), rng=rr)

        feats = self.ext(seg)
        if self.mode == "train":
            if random.random() < 0.5:
                slope = random.uniform(-0.6, 0.6)
                feats = feats + torch.linspace(-slope, slope, feats.size(1), dtype=feats.dtype).unsqueeze(0)
            if random.random() < 0.6:
                fw = random.randint(1, 8)
                f0 = random.randint(0, max(0, feats.size(1) - fw))
                feats[:, f0 : f0 + fw] = 0.0
            if random.random() < 0.6 and feats.size(0) > 8:
                tw = random.randint(1, min(6, feats.size(0) // 4))
                t0 = random.randint(0, feats.size(0) - tw)
                feats[t0 : t0 + tw, :] = 0.0
        return feats, wid, torch.tensor(char_ids, dtype=torch.long)


def collate_b(batch):
    fs, ys = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max().item())
    fp = torch.zeros(len(batch), ml, N_MELS)
    yp = torch.full((len(batch), ml), -100, dtype=torch.long)
    for i, (f, y) in enumerate(zip(fs, ys)):
        fp[i, : f.size(0)] = f
        yp[i, : y.size(0)] = y
    return fp, yp, lens


def collate_w(batch):
    fs, ws, cs = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max().item())
    pad = torch.zeros(len(batch), ml, N_MELS)
    for i, x in enumerate(fs):
        pad[i, : x.size(0)] = x
    c_lens = torch.tensor([c.numel() for c in cs], dtype=torch.long)
    return pad, lens, torch.tensor(ws, dtype=torch.long), torch.cat(cs, dim=0), c_lens


def eval_boundary(bm, loader) -> float:
    bm.eval()
    ok = tot = 0
    with torch.no_grad():
        for fp, yp, lens in loader:
            pr = bm(fp.to(DEVICE), lens).argmax(dim=-1).cpu()
            m = yp != -100
            ok += int((pr[m] == yp[m]).sum())
            tot += int(m.sum())
    return ok / max(1, tot)


def eval_word(wm, loader, unk_id: int) -> Tuple[float, float]:
    wm.eval()
    iv_n = iv_1 = iv_5 = 0
    with torch.no_grad():
        for fp, lens, ws, _cc, _cl in loader:
            w_lg, _, _ = wm(fp.to(DEVICE), lens)
            w_lg[:, unk_id] = -1e9
            tk = w_lg.topk(5, dim=-1).indices.cpu()
            m = ws != unk_id
            iv_n += int(m.sum())
            iv_1 += int((tk[:, 0] == ws)[m].sum())
            iv_5 += int(((tk == ws.unsqueeze(1)).any(dim=1))[m].sum())
    return iv_1 / max(1, iv_n), iv_5 / max(1, iv_n)


def eval_end_to_end(bm, wm, ext, lm, i2w, unk_id, clips, bg_list: List[np.ndarray] | None = None, snr_db: float | None = None):
    refs, b1_h, b2_h, seg_ratios = [], [], [], []
    rng_e = random.Random(123)
    bm.eval()
    wm.eval()
    with torch.no_grad():
        for txt, wav in clips:
            w = wav
            if bg_list and snr_db is not None:
                w = mix_at_snr(w, rng_e.choice(bg_list), snr_db=snr_db, rng=rng_e)
            dur = len(w) / float(SAMPLE_RATE)
            pr = torch.softmax(bm(ext(w).unsqueeze(0).to(DEVICE))[0], dim=-1).cpu().numpy()
            segs = decode_3class_to_segments(pr, dur)
            if not segs:
                continue
            fs = [ext(crop_audio(w, s, e, SAMPLE_RATE)) for s, e in segs]
            lens = torch.tensor([f.size(0) for f in fs], dtype=torch.long)
            b = torch.zeros(len(fs), int(lens.max()), N_MELS)
            for i, f in enumerate(fs):
                b[i, : f.size(0)] = f
            pl, _, _ = wm(b.to(DEVICE), lens)
            pl[:, unk_id] = -1e9
            vals, idxs = torch.topk(torch.log_softmax(pl, dim=-1), k=5, dim=-1)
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
        "samples": [{"ref": refs[i], "B2": b2_h[i]} for i in range(min(4, len(refs)))],
    }


def main() -> None:
    set_seed(SEED)
    v5_dir = find_v5_dir()
    print(f"=== MiniASR v6 (Finetune v5 -> REAL Noise + REAL Music + Babble) | device={DEVICE} ===")
    print(f"[v5 base] {v5_dir}")

    # 1. Load v5 vocab, chars, LM corpus, and checkpoints
    w2i = json.loads((v5_dir / "v5_vocab.json").read_text(encoding="utf-8"))
    c2i = json.loads((v5_dir / "v5_chars.json").read_text(encoding="utf-8"))
    i2w = {int(v): k for k, v in w2i.items()}
    unk_id = w2i[UNK_TOKEN]

    b_ck = torch.load(v5_dir / "boundary_v5_best.pt", map_location=DEVICE, weights_only=True)
    w_ck = torch.load(v5_dir / "word_v5_best.pt", map_location=DEVICE, weights_only=True)
    b_args = b_ck["model_args"]
    w_args = w_ck["model_args"]

    # Reuse exact v5 LM texts so before/after comparison isolates acoustic finetuning!
    v5_texts = [ln.strip() for ln in (v5_dir / "v5_train_texts.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    lm = SimpleNgramLM(0.1, 0.3, 0.6)
    lm.fit(v5_texts)

    # Copy static vocab/chars/texts to OUT_DIR
    (OUT_DIR / "v6_vocab.json").write_text(json.dumps(w2i, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "v6_chars.json").write_text(json.dumps(c2i, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "v6_train_texts.txt").write_text("\n".join(v5_texts) + "\n", encoding="utf-8")

    # 2. Disjoint REAL noise / music / babble banks
    bg = load_all_bg_banks()
    print("[BG BANK]", {k: len(v) for k, v in bg.items()})

    # 3. Align replay datasets on GPU
    align_name = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
    proc = Wav2Vec2Processor.from_pretrained(align_name)
    amodel = Wav2Vec2ForCTC.from_pretrained(align_name).to(DEVICE)
    amodel.eval()
    avocab = proc.tokenizer.get_vocab()
    blank_id = int(proc.tokenizer.pad_token_id)
    delim = proc.tokenizer.word_delimiter_token or "|"

    v_tr_all = load_and_align_hf(
        "AILAB-VNUHCM/vivos", [f"default/train/000{i}.parquet" for i in range(4)],
        MAX_VIVOS_TRAIN + MAX_VIVOS_DEV, "vivos_tr", amodel, avocab, blank_id, delim,
        revision="refs/convert/parquet", max_dur_sec=16.0,
    )
    v_te_all = load_and_align_hf(
        "AILAB-VNUHCM/vivos", ["default/test/0000.parquet"],
        MAX_VIVOS_TEST, "vivos_te", amodel, avocab, blank_id, delim,
        revision="refs/convert/parquet", max_dur_sec=16.0,
    )
    fpt_recs = load_and_align_hf(
        "doof-ferb/fpt_fosd", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"],
        MAX_FPT_UTTS, "fpt", amodel, avocab, blank_id, delim, max_dur_sec=20.0,
    )
    api = HfApi()
    vimd_all = sorted([f for f in api.list_repo_files("nguyendv02/ViMD_Dataset", repo_type="dataset") if "train-" in f and f.endswith(".parquet")])
    step = max(1, len(vimd_all) // MAX_VIMD_SHARDS)
    vimd_shards = [vimd_all[i] for i in range(0, len(vimd_all), step)][:MAX_VIMD_SHARDS]
    vimd_regions: Counter = Counter()
    vimd_recs = load_and_align_hf(
        "nguyendv02/ViMD_Dataset", vimd_shards, MAX_VIMD_UTTS, "vimd",
        amodel, avocab, blank_id, delim, max_dur_sec=40.0, region_counter=vimd_regions,
    )
    fleurs_tr_recs = load_and_align_hf(
        "google/fleurs", ["vi_vn/train/0000.parquet"], MAX_FLEURS_TRAIN, "fleurs_tr",
        amodel, avocab, blank_id, delim, revision="refs/convert/parquet", max_dur_sec=25.0,
    )

    del amodel, proc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    wav_store: Dict[str, np.ndarray] = {}
    rng_v = random.Random(SEED)
    idx_all = list(range(len(v_tr_all)))
    rng_v.shuffle(idx_all)
    dev_set = set(idx_all[: min(MAX_VIVOS_DEV, len(v_tr_all) // 10)])
    v_train, dev_recs = [], []
    for i, r in enumerate(v_tr_all):
        w, _ = sf.read(r["wav_path"], dtype="float32")
        wav_store[r["id"]] = w
        item = {"id": r["id"], "text": r["text"], "source": "vivos", "units": r["units"]}
        if i in dev_set:
            dev_recs.append(item)
        else:
            v_train.append(item)

    all_train = list(v_train)
    for r in fpt_recs + vimd_recs + fleurs_tr_recs:
        w, _ = sf.read(r["wav_path"], dtype="float32")
        wav_store[r["id"]] = w
        all_train.append({"id": r["id"], "text": r["text"], "source": r["source"], "units": r["units"]})

    vivos_test_clips = []
    for r in v_te_all:
        w, _ = sf.read(r["wav_path"], dtype="float32")
        vivos_test_clips.append((r["text"], w))

    # Held-out FLEURS val (250 clips)
    fleurs_pq = hf_hub_download("google/fleurs", "vi_vn/validation/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    ftbl = pq.read_table(fleurs_pq)
    fleurs_eval = []
    for i in range(ftbl.num_rows):
        if len(fleurs_eval) >= MAX_FLEURS_EVAL:
            break
        txt = normalize_vietnamese(str(ftbl["transcription"][i].as_py() or ""))
        if not txt or len(txt.split()) < 3:
            continue
        wav = decode_audio_cell(ftbl["audio"][i].as_py())
        if wav is None:
            continue
        dur = len(wav) / float(SAMPLE_RATE)
        if 1.0 <= dur <= 20.0:
            fleurs_eval.append((txt, wav))

    print(f"REPLAY TRAIN: total={len(all_train)} | vivos={len(v_train)} fpt={len(fpt_recs)} vimd={len(vimd_recs)} {dict(vimd_regions)} fleurs_tr={len(fleurs_tr_recs)} | dev={len(dev_recs)}")

    ext = LogMelExtractor(SAMPLE_RATE, N_MELS, WIN_LENGTH_MS, HOP_LENGTH_MS)

    # 4. Evaluate BASELINE v5 on ALL 6 conditions (using strictly UNSEEN eval noise/music!)
    bm_base = BoundaryDetectorV4(**b_args).to(DEVICE)
    bm_base.load_state_dict(b_ck["state_dict"])
    wm_base = WordRecognizerV4(**w_args).to(DEVICE)
    wm_base.load_state_dict(w_ck["state_dict"])

    print("\n--- [0] Evaluating BASELINE v5 on 6 conditions (unseen noise/music!) ---")
    def run_suite(bm_m, wm_m):
        return {
            "vivos_clean": eval_end_to_end(bm_m, wm_m, ext, lm, i2w, unk_id, vivos_test_clips),
            "fleurs_clean": eval_end_to_end(bm_m, wm_m, ext, lm, i2w, unk_id, fleurs_eval),
            "fleurs_noise_10dB": eval_end_to_end(bm_m, wm_m, ext, lm, i2w, unk_id, fleurs_eval, bg["noise_ev"], 10.0),
            "fleurs_noise_5dB": eval_end_to_end(bm_m, wm_m, ext, lm, i2w, unk_id, fleurs_eval, bg["noise_ev"], 5.0),
            "fleurs_music_10dB": eval_end_to_end(bm_m, wm_m, ext, lm, i2w, unk_id, fleurs_eval, bg["music_ev"], 10.0),
            "fleurs_music_5dB": eval_end_to_end(bm_m, wm_m, ext, lm, i2w, unk_id, fleurs_eval, bg["music_ev"], 5.0),
        }

    base_res = run_suite(bm_base, wm_base)
    for k, v in base_res.items():
        print(f"  [v5 base] {k:20s} seg={v['avg_seg_ratio']:.3f} | B1={v['B1']['wer']:.4f} | B2+LM={v['B2_lm']['wer']:.4f}")

    # 5. Finetune BoundaryDetectorV4 (from v5 weights!)
    print("\n--- [A] Finetuning BoundaryDetector (v5 -> v6) ---")
    bm = BoundaryDetectorV4(**b_args).to(DEVICE)
    bm.load_state_dict(b_ck["state_dict"])
    b_sub = list(all_train)
    random.Random(SEED).shuffle(b_sub)
    b_sub = b_sub[:MAX_BOUNDARY_UTTS]
    b_tl = DataLoader(RobustBoundaryDataset(b_sub, wav_store, ext, bg, mode="train"), batch_size=BOUNDARY_BATCH, shuffle=True, collate_fn=collate_b, num_workers=2)
    b_dl_c = DataLoader(RobustBoundaryDataset(dev_recs, wav_store, ext, bg, mode="clean_eval"), batch_size=BOUNDARY_BATCH, shuffle=False, collate_fn=collate_b)
    b_dl_n = DataLoader(RobustBoundaryDataset(dev_recs, wav_store, ext, bg, mode="noise_eval"), batch_size=BOUNDARY_BATCH, shuffle=False, collate_fn=collate_b)
    b_dl_m = DataLoader(RobustBoundaryDataset(dev_recs, wav_store, ext, bg, mode="music_eval"), batch_size=BOUNDARY_BATCH, shuffle=False, collate_fn=collate_b)

    b_opt = torch.optim.AdamW(bm.parameters(), lr=BOUNDARY_LR, weight_decay=1e-4)
    b_sched = torch.optim.lr_scheduler.CosineAnnealingLR(b_opt, T_max=BOUNDARY_EPOCHS)
    b_crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 4.0], device=DEVICE), ignore_index=-100)

    c0, n0, m0 = eval_boundary(bm, b_dl_c), eval_boundary(bm, b_dl_n), eval_boundary(bm, b_dl_m)
    best_b = 0.4 * c0 + 0.3 * n0 + 0.3 * m0
    print(f"[BoundaryV6] Base    | clean={c0:.4f} noise={n0:.4f} music={m0:.4f} | score={best_b:.4f}")
    torch.save({"state_dict": bm.state_dict(), "model_args": b_args, "epoch": 0, "dev_score": best_b}, OUT_DIR / "boundary_v6_best.pt")

    for ep in range(1, BOUNDARY_EPOCHS + 1):
        bm.train()
        for fp, yp, lens in b_tl:
            b_opt.zero_grad(set_to_none=True)
            loss = b_crit(bm(fp.to(DEVICE), lens).view(-1, 3), yp.to(DEVICE).view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0)
            b_opt.step()
        b_sched.step()
        ac, an, am = eval_boundary(bm, b_dl_c), eval_boundary(bm, b_dl_n), eval_boundary(bm, b_dl_m)
        sc = 0.4 * ac + 0.3 * an + 0.3 * am
        print(f"[BoundaryV6] Ep {ep:02d}/{BOUNDARY_EPOCHS} | clean={ac:.4f} noise={an:.4f} music={am:.4f} | score={sc:.4f}")
        if sc > best_b:
            best_b = sc
            torch.save({"state_dict": bm.state_dict(), "model_args": b_args, "epoch": ep, "dev_score": sc}, OUT_DIR / "boundary_v6_best.pt")

    bm.load_state_dict(torch.load(OUT_DIR / "boundary_v6_best.pt", map_location=DEVICE, weights_only=True)["state_dict"])
    bm.eval()

    # 6. Finetune WordRecognizerV4 (from v5 weights!)
    print("\n--- [B] Finetuning WordRecognizer (v5 -> v6) ---")
    def build_entries(recs, keep_unk: bool):
        out = []
        for r in recs:
            us = r["units"]
            for i, u in enumerate(us):
                wid = w2i.get(u["text"], unk_id)
                if wid == unk_id and not keep_unk:
                    continue
                cids = [c2i[ch] for ch in u["text"] if ch in c2i]
                if not cids:
                    continue
                s = 0.5 * (us[i - 1]["end"] + u["start"]) if i > 0 else u["start"]
                e = 0.5 * (u["end"] + us[i + 1]["start"]) if i < len(us) - 1 else u["end"]
                out.append((r["id"], s, e, wid, cids))
        return out

    tr_ent = build_entries(all_train, keep_unk=False)
    dv_ent = build_entries(dev_recs, keep_unk=True)
    print(f"Word entries: train={len(tr_ent):,} | dev={len(dv_ent):,}")

    tr_loader = DataLoader(RobustWordDataset(tr_ent, wav_store, ext, bg, mode="train"), batch_size=WORD_BATCH, shuffle=True, collate_fn=collate_w, num_workers=2, pin_memory=True)
    dv_c = DataLoader(RobustWordDataset(dv_ent, wav_store, ext, bg, mode="clean_eval"), batch_size=WORD_BATCH, shuffle=False, collate_fn=collate_w, num_workers=2)
    dv_n = DataLoader(RobustWordDataset(dv_ent, wav_store, ext, bg, mode="noise_eval"), batch_size=WORD_BATCH, shuffle=False, collate_fn=collate_w, num_workers=2)
    dv_m = DataLoader(RobustWordDataset(dv_ent, wav_store, ext, bg, mode="music_eval"), batch_size=WORD_BATCH, shuffle=False, collate_fn=collate_w, num_workers=2)

    wm = WordRecognizerV4(**w_args).to(DEVICE)
    wm.load_state_dict(w_ck["state_dict"])
    ce_crit = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=unk_id)
    ctc_crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(wm.parameters(), lr=WORD_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=WORD_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    (c1, _), (n1, _), (m1, _) = eval_word(wm, dv_c, unk_id), eval_word(wm, dv_n, unk_id), eval_word(wm, dv_m, unk_id)
    best_w = 0.4 * c1 + 0.3 * n1 + 0.3 * m1
    print(f"[WordV6] Base    | clean={c1:.4f} noise={n1:.4f} music={m1:.4f} | score={best_w:.4f}")
    torch.save({"state_dict": wm.state_dict(), "model_args": w_args, "epoch": 0, "dev_score": best_w, "dev_iv_top1_clean": c1, "dev_iv_top1_noise": n1, "dev_iv_top1_music": m1}, OUT_DIR / "word_v6_best.pt")

    for ep in range(1, WORD_EPOCHS + 1):
        wm.train()
        ls = ns = 0.0
        for fp, lens, ws, c_cat, c_lens in tr_loader:
            fp, ws = fp.to(DEVICE, non_blocking=True), ws.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                w_lg, c_lg, _ = wm(fp, lens)
                loss_ce = ce_crit(w_lg, ws)
            loss_ctc = ctc_crit(torch.log_softmax(c_lg.float(), dim=-1).transpose(0, 1), c_cat.to(DEVICE), lens, c_lens)
            loss = loss_ce + CTC_WEIGHT * loss_ctc
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ls += float(loss.item()) * ws.size(0)
            ns += ws.size(0)
        sched.step()
        (c1, _), (n1, _), (m1, _) = eval_word(wm, dv_c, unk_id), eval_word(wm, dv_n, unk_id), eval_word(wm, dv_m, unk_id)
        sc = 0.4 * c1 + 0.3 * n1 + 0.3 * m1
        print(f"[WordV6] Ep {ep:02d}/{WORD_EPOCHS} | loss={ls/max(1,ns):.4f} | clean={c1:.4f} noise={n1:.4f} music={m1:.4f} | score={sc:.4f}")
        if sc > best_w:
            best_w = sc
            torch.save({"state_dict": wm.state_dict(), "model_args": w_args, "epoch": ep, "dev_score": sc, "dev_iv_top1_clean": c1, "dev_iv_top1_noise": n1, "dev_iv_top1_music": m1}, OUT_DIR / "word_v6_best.pt")

    wm.load_state_dict(torch.load(OUT_DIR / "word_v6_best.pt", map_location=DEVICE, weights_only=True)["state_dict"])
    wm.eval()

    # 7. Final 6-condition comparison (v5 base vs v6 finetuned)
    print("\n--- [C] Evaluating FINETUNED v6 on 6 conditions (same unseen noise/music!) ---")
    v6_res = run_suite(bm, wm)
    for k, v in v6_res.items():
        b_wer = base_res[k]["B2_lm"]["wer"]
        n_wer = v["B2_lm"]["wer"]
        print(f"  [v6 new ] {k:20s} seg={v['avg_seg_ratio']:.3f} | B1={v['B1']['wer']:.4f} | B2+LM={n_wer:.4f} (Δ={n_wer - b_wer:+.4f})")

    summary = {
        "base_checkpoint": str(v5_dir),
        "replay_counts": {"vivos": len(v_train), "fpt_fosd": len(fpt_recs), "vimd": len(vimd_recs), "fleurs_train": len(fleurs_tr_recs), "total": len(all_train)},
        "vimd_regions": dict(vimd_regions),
        "bg_bank": {k: len(v) for k, v in bg.items()},
        "vocab_size": len(w2i),
        "parameters": {"boundary_v6": count_params(bm), "word_v6": count_params(wm), "total_neural": count_params(bm) + count_params(wm)},
        "v5_baseline": base_res,
        "v6_finetuned": v6_res,
    }
    (OUT_DIR / "v6_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved all v6 outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
