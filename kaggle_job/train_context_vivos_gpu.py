"""Kaggle GPU Script (Stage 2):
1. Load `boundary_best.pt`, `word_best.pt`, `vivos_vocab.json`, và `vivos_{train,dev,test}.jsonl`
   từ Kaggle Dataset `miniasr-vivos-stage1-artifacts`.
2. Đọc WAV từ các shard parquet VIVOS (`AILAB-VNUHCM/vivos`, refs/convert/parquet).
3. Sinh top-K (K=5) ứng viên THỰC TẾ bằng `word_best.pt` đã đóng băng.
4. Train Model 3 (`ContextRefiner`) trên các cửa sổ 1, 2, 3-5 âm tiết và cả câu (`[1,2,3,4,5,0]`).
5. Đánh giá end-to-end B0 / B1 / B2 trên tập TEST VIVOS chính thức (760 câu):
   - B0: oracle boundaries + word model (no context)
   - B1: predicted boundaries + word model (no context)
   - B2: predicted boundaries + word model + ContextRefiner
   - Đo WER, CER, fixed, broken, oracle top-5, params, và ví dụ thực tế.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset

# ======================
# 0. CONFIG
# ======================
SEED = 42
SAMPLE_RATE = 16000
N_MELS = 40
WIN_LENGTH_MS = 25.0
HOP_LENGTH_MS = 10.0
CROP_PAD_MS = 30.0
TOP_K = 5
WINDOW_LENGTHS = [1, 2, 3, 4, 5, 0]  # 0 = full utterance

D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
FF_DIM = 256
DROPOUT = 0.15

CTX_EPOCHS = 20
CTX_BATCH_SIZE = 128
CTX_LR = 1.5e-3
NOISE_SWAP_PROB = 0.20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/miniasr_stage2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_stage1_dir() -> Path:
    """Tìm thư mục chứa boundary_best.pt & word_best.pt trong /kaggle/input."""
    for p in Path("/kaggle/input").rglob("word_best.pt"):
        return p.parent
    raise FileNotFoundError("Could not find word_best.pt under /kaggle/input")


# ======================
# 1. AUDIO / TEXT / BOUNDARY UTILS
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
            cost = 0 if r == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_wer_cer(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    w_ed = w_tot = c_ed = c_tot = 0
    for r, h in zip(refs, hyps):
        rw = normalize_vietnamese(r).split()
        hw = normalize_vietnamese(h).split()
        w_ed += levenshtein(rw, hw)
        w_tot += len(rw)
        rc = list(normalize_vietnamese(r).replace(" ", ""))
        hc = list(normalize_vietnamese(h).replace(" ", ""))
        c_ed += levenshtein(rc, hc)
        c_tot += len(rc)
    return {
        "wer": round(w_ed / max(1, w_tot), 4),
        "wer_edits": w_ed,
        "wer_total_words": w_tot,
        "cer": round(c_ed / max(1, c_tot), 4),
        "cer_edits": c_ed,
        "cer_total_chars": c_tot,
    }


def build_mel_filterbank(sample_rate: int = 16000, n_fft: int = 512, n_mels: int = 40) -> torch.Tensor:
    def hz_to_mel(hz): return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(mel): return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mel_pts = np.linspace(hz_to_mel(20.0), hz_to_mel(sample_rate / 2.0), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        c = max(c, l + 1)
        r = max(r, c + 1)
        for k in range(l, min(c, n_freqs)):
            fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, min(r, n_freqs)):
            fb[m - 1, k] = (r - k) / max(1, r - c)
    return torch.from_numpy(fb)


class LogMelExtractor:
    def __init__(self, sr: int = 16000, n_mels: int = 40, win_ms: float = 25.0, hop_ms: float = 10.0):
        self.sr = sr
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
            wav, n_fft=self.n_fft, hop_length=self.hop_len, win_length=self.win_len,
            window=self.window, center=True, return_complex=True
        )
        mel = torch.matmul(self.mel_fb, spec.abs().pow(2))
        log_mel = torch.log(mel.clamp(min=1e-6))
        log_mel = (log_mel - log_mel.mean()) / log_mel.std().clamp(min=1e-4)
        return log_mel.transpose(0, 1).contiguous()


def crop_audio(audio: np.ndarray, s_sec: float, e_sec: float, sr: int = 16000, pad_ms: float = 30.0) -> np.ndarray:
    pad = pad_ms / 1000.0
    s = max(0, int(round((s_sec - pad) * sr)))
    e = min(len(audio), int(round((e_sec + pad) * sr)))
    if e <= s:
        e = min(len(audio), s + max(1, int(0.02 * sr)))
    return audio[s:e]


def pick_peaks(probs: np.ndarray, hop_ms: float = 10.0, thr: float = 0.45, min_sp_ms: float = 110.0) -> List[float]:
    k = np.ones(3, dtype=np.float32) / 3.0
    sm = np.convolve(np.pad(probs, (1, 1), mode="edge"), k, mode="valid")[: len(probs)]
    min_sp = max(1, int(round(min_sp_ms / hop_ms)))
    cands = [(i, float(sm[i])) for i in range(1, len(sm) - 1) if sm[i] >= thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]]
    cands.sort(key=lambda x: -x[1])
    sel = []
    for i, _ in cands:
        if all(abs(i - s) >= min_sp for s in sel):
            sel.append(i)
    sel.sort()
    return [i * (hop_ms / 1000.0) for i in sel]


def bounds_to_segs(bounds: List[float], dur: float, min_ms: float = 80.0, max_ms: float = 1500.0) -> List[Tuple[float, float]]:
    inner = sorted(t for t in bounds if 0.0 < t < dur)
    pts = [0.0] + inner + [dur]
    segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    min_s = min_ms / 1000.0
    merged: List[Tuple[float, float]] = []
    for s, e in segs:
        if merged and (e - s) < min_s:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < min_s:
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)
    max_s = max_ms / 1000.0
    out: List[Tuple[float, float]] = []
    for s, e in merged:
        if (e - s) > max_s:
            n = int(math.ceil((e - s) / max_s))
            step = (e - s) / n
            for j in range(n):
                out.append((s + j * step, s + (j + 1) * step))
        else:
            out.append((s, e))
    return out


# ======================
# 2. MODELS
# ======================
class SmallConvFrontend(nn.Module):
    def __init__(self, in_dim: int = 40, channels: int = 96, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class AttentivePool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(x).squeeze(-1).masked_fill(~mask, -1e4)
        attn = torch.softmax(logits, dim=1)
        return torch.sum(x * attn.unsqueeze(-1), dim=1)


class BoundaryDetector(nn.Module):
    def __init__(self, n_mels: int = 40, cnn_channels: int = 64, gru_hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(gru_hidden * 2, 1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(self.gru(self.frontend(feats))[0]).squeeze(-1)


class WordRecognizer(nn.Module):
    def __init__(self, vocab_size: int, n_mels: int = 40, cnn_channels: int = 96, gru_hidden: int = 128, gru_layers: int = 2, embed_dim: int = 160, dropout: float = 0.2):
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=gru_layers, batch_first=True, bidirectional=True, dropout=dropout if gru_layers > 1 else 0.0)
        feat_dim = gru_hidden * 2
        self.pool = AttentivePool(feat_dim)
        self.proj = nn.Sequential(nn.Linear(feat_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(embed_dim, vocab_size)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        bsz, ml, _ = feats.shape
        mask = (torch.arange(ml, device=feats.device).unsqueeze(0) < lengths.to(feats.device).unsqueeze(1)) if lengths is not None else torch.ones((bsz, ml), dtype=torch.bool, device=feats.device)
        h = self.frontend(feats)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=ml)
        else:
            out, _ = self.gru(h)
        emb = self.proj(self.pool(out, mask))
        return self.classifier(emb), emb


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ContextRefiner(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, ff_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.in_proj = nn.Linear(d_model + 3, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim, dropout=dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.acoustic_weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, cand_ids: torch.Tensor, cand_lps: torch.Tensor, seq_mask: torch.Tensor, cand_mask: torch.Tensor | None = None):
        if cand_mask is None:
            cand_mask = torch.ones_like(cand_ids, dtype=torch.bool)
        probs = torch.softmax(cand_lps.masked_fill(~cand_mask, -1e9), dim=-1) * cand_mask.float()
        emb = self.word_emb(cand_ids)
        w_emb = torch.sum(emb * probs.unsqueeze(-1), dim=2)
        top1_p = probs[:, :, 0:1]
        margin = top1_p - probs[:, :, 1:2] if cand_ids.size(-1) >= 2 else top1_p
        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1, keepdim=True)
        h = self.pos_enc(self.in_proj(torch.cat([w_emb, top1_p, margin, ent], dim=-1)))
        ctx = self.encoder(h, src_key_padding_mask=~seq_mask)
        q = self.out_proj(ctx)
        scores = torch.sum(q.unsqueeze(2) * emb, dim=-1) / math.sqrt(emb.size(-1))
        return (scores + self.acoustic_weight * cand_lps).masked_fill(~cand_mask, -1e9)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ======================
# 3. LOAD VIVOS AUDIO MAP BY (speaker, normalized_text)
# ======================
def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_audio_lookup(shards: List[str]) -> Dict[Tuple[str, str], np.ndarray]:
    lookup: Dict[Tuple[str, str], np.ndarray] = {}
    for shard in shards:
        print(f"Downloading {shard} ...")
        pq_path = hf_hub_download(repo_id="AILAB-VNUHCM/vivos", filename=shard, repo_type="dataset", revision="refs/convert/parquet")
        table = pq.read_table(pq_path)
        for i in range(table.num_rows):
            spk = str(table["speaker_id"][i].as_py()).strip()
            txt = normalize_vietnamese(str(table["sentence"][i].as_py() or ""))
            if not txt:
                continue
            raw_bytes = table["audio"][i].as_py().get("bytes")
            try:
                wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            except Exception:
                continue
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE:
                nl = max(1, int(round(len(wav) * SAMPLE_RATE / sr)))
                wav = np.interp(np.linspace(0, len(wav) - 1, nl), np.linspace(0, len(wav) - 1, len(wav)), wav).astype(np.float32)
            lookup[(spk, txt)] = wav
    print(f"Built audio lookup with {len(lookup)} utterances.")
    return lookup


@torch.no_grad()
def recognize_segs_batched(wm: WordRecognizer, ext: LogMelExtractor, audio: np.ndarray, segs: Sequence[Tuple[float, float]], unk_id: int) -> Tuple[List[List[int]], List[List[float]]]:
    if not segs:
        return [], []
    feats_list = [ext(crop_audio(audio, s, e, SAMPLE_RATE, CROP_PAD_MS)) for s, e in segs]
    lens = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
    ml = int(lens.max().item())
    batch = torch.zeros(len(feats_list), ml, N_MELS, dtype=torch.float32)
    for i, f in enumerate(feats_list):
        batch[i, : f.size(0)] = f
    logits, _ = wm(batch.to(DEVICE), lens)
    logits[:, unk_id] = -1e9
    lps = torch.log_softmax(logits, dim=-1)
    vals, idxs = torch.topk(lps, k=min(TOP_K, lps.size(-1)), dim=-1)
    return idxs.cpu().tolist(), vals.cpu().tolist()


def make_candidates(records: List[dict], lookup, wm, ext, w2i, tag: str) -> Tuple[List[dict], dict]:
    unk_id = w2i[UNK_TOKEN]
    out = []
    tot = ok1 = okk = iv_tot = iv_ok1 = iv_okk = 0
    for r in records:
        wav = lookup.get((r["speaker"], r["text"]))
        if wav is None:
            continue
        segs = [(u["start"], u["end"]) for u in r["units"]]
        c_ids, c_lps = recognize_segs_batched(wm, ext, wav, segs, unk_id)
        positions = []
        for u, ids, lps in zip(r["units"], c_ids, c_lps):
            tid = w2i.get(u["text"], unk_id)
            tot += 1
            if ids[0] == tid: ok1 += 1
            if tid in ids: okk += 1
            if tid != unk_id:
                iv_tot += 1
                if ids[0] == tid: iv_ok1 += 1
                if tid in ids: iv_okk += 1
            positions.append({"target_id": tid, "cand_ids": ids, "cand_lps": [round(x, 4) for x in lps]})
        out.append({"id": r["id"], "text": r["text"], "positions": positions})
    st = {
        "utts": len(out),
        "words": tot,
        "in_vocab_top1": round(iv_ok1 / max(1, iv_tot), 4),
        "in_vocab_top5": round(iv_okk / max(1, iv_tot), 4),
        "overall_top1": round(ok1 / max(1, tot), 4),
        "overall_top5": round(okk / max(1, tot), 4),
    }
    print(f"[candidates:{tag}] {st}")
    return out, st


def build_windows(cand_recs: List[dict], window_lengths: List[int]) -> List[List[dict]]:
    wins = []
    seen = set()
    for r in cand_recs:
        pos = r["positions"]
        n = len(pos)
        for wl in window_lengths:
            if wl == 0 or wl >= n:
                k = (r["id"], 0, n)
                if k not in seen:
                    seen.add(k)
                    wins.append(pos)
            else:
                for s in range(0, n - wl + 1):
                    k = (r["id"], s, s + wl)
                    if k not in seen:
                        seen.add(k)
                        wins.append(pos[s : s + wl])
    return wins


class CtxDS(Dataset):
    def __init__(self, wins, swap_prob: float = 0.0, seed: int = 42):
        self.wins = wins
        self.swap_prob = swap_prob
        self.rng = random.Random(seed)

    def __len__(self): return len(self.wins)

    def __getitem__(self, i):
        c_ids, c_lps, tgt = [], [], []
        for p in self.wins[i]:
            ids = list(p["cand_ids"])
            lps = list(p["cand_lps"])
            tid = int(p["target_id"])
            if self.swap_prob > 0 and len(ids) >= 2 and self.rng.random() < self.swap_prob:
                sk = self.rng.randint(1, len(ids) - 1)
                ids[0], ids[sk] = ids[sk], ids[0]
                lps[0] = max(lps[0] - 0.5, lps[sk])
                lps[sk] = lps[0] - 0.2
            c_ids.append(ids)
            c_lps.append(lps)
            tgt.append(ids.index(tid) if tid in ids else -100)
        return torch.tensor(c_ids, dtype=torch.long), torch.tensor(c_lps, dtype=torch.float32), torch.tensor(tgt, dtype=torch.long)


def collate_ctx(batch):
    ids_l, lps_l, tgt_l = zip(*batch)
    bsz = len(batch)
    ml = max(x.size(0) for x in ids_l)
    k = ids_l[0].size(1)
    ip = torch.zeros(bsz, ml, k, dtype=torch.long)
    lp = torch.full((bsz, ml, k), -10.0, dtype=torch.float32)
    tp = torch.full((bsz, ml), -100, dtype=torch.long)
    sm = torch.zeros(bsz, ml, dtype=torch.bool)
    cm = torch.zeros(bsz, ml, k, dtype=torch.bool)
    for i, (a, b, c) in enumerate(zip(ids_l, lps_l, tgt_l)):
        L = a.size(0)
        ip[i, :L] = a; lp[i, :L] = b; tp[i, :L] = c; sm[i, :L] = True; cm[i, :L] = True
    return ip, lp, tp, sm, cm


@torch.no_grad()
def eval_ctx(cm: ContextRefiner, loader: DataLoader) -> dict:
    cm.eval()
    tot = raw_ok = ref_ok = fixed = broken = 0
    for ids, lps, tgt, sm, cmask in loader:
        sc = cm(ids.to(DEVICE), lps.to(DEVICE), sm.to(DEVICE), cmask.to(DEVICE))
        flat_sc = sc.view(-1, sc.size(-1))
        flat_t = tgt.to(DEVICE).view(-1)
        valid = flat_t != -100
        if valid.any():
            pred = flat_sc[valid].argmax(dim=-1)
            gt = flat_t[valid]
            r0 = torch.zeros_like(gt)
            rh = r0 == gt
            fh = pred == gt
            tot += int(gt.numel())
            raw_ok += int(rh.sum().item())
            ref_ok += int(fh.sum().item())
            fixed += int((~rh & fh).sum().item())
            broken += int((rh & ~fh).sum().item())
    return {
        "tokens_in_top5": tot,
        "raw_acc": round(raw_ok / max(1, tot), 4),
        "refined_acc": round(ref_ok / max(1, tot), 4),
        "fixed": fixed,
        "broken": broken,
        "net_gain": fixed - broken,
    }


def main() -> None:
    set_seed(SEED)
    s1_dir = find_stage1_dir()
    print(f"=== MiniASR Stage 2: ContextRefiner + End-to-End B0/B1/B2 | device={DEVICE} ===")
    print(f"Stage 1 artifacts dir: {s1_dir}")

    w2i = json.loads((s1_dir / "vivos_vocab.json").read_text(encoding="utf-8"))
    i2w = {int(v): k for k, v in w2i.items()}
    unk_id = w2i[UNK_TOKEN]

    train_recs = load_jsonl(s1_dir / "vivos_train.jsonl")
    dev_recs = load_jsonl(s1_dir / "vivos_dev.jsonl")
    test_recs = load_jsonl(s1_dir / "vivos_test.jsonl")

    ext = LogMelExtractor(SAMPLE_RATE, N_MELS, WIN_LENGTH_MS, HOP_LENGTH_MS)

    bc = torch.load(s1_dir / "boundary_best.pt", map_location=DEVICE, weights_only=True)
    bm = BoundaryDetector(**bc["model_args"]).to(DEVICE)
    bm.load_state_dict(bc["state_dict"]); bm.eval()

    wc = torch.load(s1_dir / "word_best.pt", map_location=DEVICE, weights_only=True)
    wm = WordRecognizer(**wc["model_args"]).to(DEVICE)
    wm.load_state_dict(wc["state_dict"]); wm.eval()

    # Load audio from VIVOS parquet shards
    lookup = build_audio_lookup([f"default/train/000{i}.parquet" for i in range(4)] + ["default/test/0000.parquet"])

    # Generate top-5 candidates from frozen WordRecognizer
    t_c = time.time()
    tr_cand, tr_st = make_candidates(train_recs, lookup, wm, ext, w2i, "train")
    dv_cand, dv_st = make_candidates(dev_recs, lookup, wm, ext, w2i, "dev")
    te_cand, te_st = make_candidates(test_recs, lookup, wm, ext, w2i, "test")
    print(f"Candidate generation done in {time.time()-t_c:.1f}s")

    # Build multi-length context windows (1, 2, 3, 4, 5, full utterance)
    tr_wins = build_windows(tr_cand, WINDOW_LENGTHS)
    dv_wins = build_windows(dv_cand, [0])
    te_wins = build_windows(te_cand, [0])
    print(f"Context windows: train={len(tr_wins)} (lengths={WINDOW_LENGTHS}), dev={len(dv_wins)}, test={len(te_wins)}")

    tr_loader = DataLoader(CtxDS(tr_wins, swap_prob=NOISE_SWAP_PROB, seed=SEED), batch_size=CTX_BATCH_SIZE, shuffle=True, collate_fn=collate_ctx)
    dv_loader = DataLoader(CtxDS(dv_wins, swap_prob=0.0), batch_size=CTX_BATCH_SIZE, shuffle=False, collate_fn=collate_ctx)
    te_loader = DataLoader(CtxDS(te_wins, swap_prob=0.0), batch_size=CTX_BATCH_SIZE, shuffle=False, collate_fn=collate_ctx)

    c_args = {"vocab_size": len(w2i), "d_model": D_MODEL, "n_heads": N_HEADS, "n_layers": N_LAYERS, "ff_dim": FF_DIM, "dropout": DROPOUT}
    cm = ContextRefiner(**c_args).to(DEVICE)
    print(f"[ContextRefiner] params={count_params(cm):,}")

    crit = nn.CrossEntropyLoss(ignore_index=-100)
    opt = torch.optim.AdamW(cm.parameters(), lr=CTX_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CTX_EPOCHS)

    best_acc = -1.0
    hist = []
    t_tr = time.time()
    for ep in range(1, CTX_EPOCHS + 1):
        cm.train()
        ls = ns = 0.0
        for ids, lps, tgt, sm, cmask in tr_loader:
            ids, lps, tgt = ids.to(DEVICE), lps.to(DEVICE), tgt.to(DEVICE)
            sm, cmask = sm.to(DEVICE), cmask.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            sc = cm(ids, lps, sm, cmask)
            fs = sc.view(-1, sc.size(-1))
            ft = tgt.view(-1)
            valid = ft != -100
            if not valid.any():
                continue
            loss = crit(fs[valid], ft[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cm.parameters(), 5.0)
            opt.step()
            ls += float(loss.item()) * int(valid.sum().item())
            ns += int(valid.sum().item())
        sched.step()
        dm = eval_ctx(cm, dv_loader)
        hist.append({"epoch": ep, "train_loss": round(ls / max(1, ns), 4), **dm})
        print(f"[Context] Ep {ep:02d}/{CTX_EPOCHS} | loss={ls/max(1,ns):.4f} | dev raw={dm['raw_acc']:.4f} -> refined={dm['refined_acc']:.4f} (fixed={dm['fixed']}, broken={dm['broken']})")
        if dm["refined_acc"] > best_acc:
            best_acc = dm["refined_acc"]
            torch.save({"state_dict": cm.state_dict(), "model_args": c_args, "epoch": ep, "dev_metrics": dm}, OUT_DIR / "context_best.pt")

    cm.load_state_dict(torch.load(OUT_DIR / "context_best.pt", map_location=DEVICE, weights_only=True)["state_dict"])
    cm.eval()
    test_ctx_oracle_bounds = eval_ctx(cm, te_loader)
    print(f"\n[Context TEST (oracle bounds)] {test_ctx_oracle_bounds} (train_time={time.time()-t_tr:.1f}s)")

    # ======================
    # 4. END-TO-END B0 / B1 / B2 ON OFFICIAL VIVOS TEST (760 utts)
    # ======================
    refs, b0_hyps, b0c_hyps, b1_hyps, b2_hyps = [], [], [], [], []
    with torch.no_grad():
        for r in test_recs:
            wav = lookup.get((r["speaker"], r["text"]))
            if wav is None:
                continue
            refs.append(r["text"])
            dur = len(wav) / float(SAMPLE_RATE)

            # B0: Oracle bounds
            o_segs = [(u["start"], u["end"]) for u in r["units"]]
            o_ids, o_lps = recognize_segs_batched(wm, ext, wav, o_segs, unk_id)
            b0_hyps.append(" ".join(i2w.get(x[0], UNK_TOKEN) for x in o_ids))
            if o_ids:
                sc = cm(torch.tensor([o_ids], device=DEVICE), torch.tensor([o_lps], device=DEVICE), torch.ones((1, len(o_ids)), dtype=torch.bool, device=DEVICE))[0]
                bk = sc.argmax(dim=-1).cpu().tolist()
                b0c_hyps.append(" ".join(i2w.get(o_ids[p][k], UNK_TOKEN) for p, k in enumerate(bk)))
            else:
                b0c_hyps.append("")

            # B1 & B2: Predicted boundaries (100% NO ground truth!)
            feats = ext(wav).unsqueeze(0).to(DEVICE)
            probs = torch.sigmoid(bm(feats))[0].cpu().numpy()
            p_bounds = pick_peaks(probs)
            p_segs = bounds_to_segs(p_bounds, dur)
            p_ids, p_lps = recognize_segs_batched(wm, ext, wav, p_segs, unk_id)
            b1_hyps.append(" ".join(i2w.get(x[0], UNK_TOKEN) for x in p_ids))
            if p_ids:
                sc = cm(torch.tensor([p_ids], device=DEVICE), torch.tensor([p_lps], device=DEVICE), torch.ones((1, len(p_ids)), dtype=torch.bool, device=DEVICE))[0]
                bk = sc.argmax(dim=-1).cpu().tolist()
                b2_hyps.append(" ".join(i2w.get(p_ids[p][k], UNK_TOKEN) for p, k in enumerate(bk)))
            else:
                b2_hyps.append("")

    results = {
        "device": str(DEVICE),
        "n_test_utts": len(refs),
        "window_lengths": WINDOW_LENGTHS,
        "noise_swap_prob": NOISE_SWAP_PROB,
        "parameters": {
            "boundary": count_params(bm),
            "word": count_params(wm),
            "context": count_params(cm),
            "total": count_params(bm) + count_params(wm) + count_params(cm),
        },
        "candidate_stats": {"train": tr_st, "dev": dv_st, "test": te_st},
        "context_test_oracle_bounds": test_ctx_oracle_bounds,
        "end_to_end_vivos_test": {
            "B0_oracle_bounds_word_only": compute_wer_cer(refs, b0_hyps),
            "B0c_oracle_bounds_plus_context": compute_wer_cer(refs, b0c_hyps),
            "B1_pred_bounds_word_only": compute_wer_cer(refs, b1_hyps),
            "B2_pred_bounds_plus_context": compute_wer_cer(refs, b2_hyps),
        },
        "sample_outputs": [
            {"ref": refs[i], "B1": b1_hyps[i], "B2": b2_hyps[i]} for i in range(min(10, len(refs)))
        ],
        "context_history": hist,
    }
    with open(OUT_DIR / "stage2_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n=== END-TO-END VIVOS TEST RESULTS ===")
    for k, v in results["end_to_end_vivos_test"].items():
        print(f"  {k:34s}: WER={v['wer']:.4f} ({v['wer_edits']}/{v['wer_total_words']}) | CER={v['cer']:.4f}")
    print(f"Total params (M1+M2+M3): {results['parameters']['total']:,}")
    print(f"[DONE] Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
