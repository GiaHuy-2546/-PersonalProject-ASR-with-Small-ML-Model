"""Kaggle GPU Script: Tải toàn bộ VIVOS, căn chỉnh offline trên GPU T4,
và train Model 2 (WordRecognizer) cải tiến + Model 1 (BoundaryDetector).

Mục tiêu:
1. Dùng toàn bộ VIVOS train (4 shards, ~11,660 câu) + test (~760 câu).
2. Offline forced alignment trên GPU bằng `nguyenvulebinh/wav2vec2-base-vietnamese-250h`.
3. Cải thiện Model 2:
   - Bỏ lớp <UNK> khỏi loss (ignore_index=unk_id) để model không bị thiên lệch đoán <UNK>.
   - SpecAugment nhẹ + Cosine LR + AdamW + AMP trên GPU T4.
   - Giữ kiến trúc gọn nhẹ (<1.2M params) để vẫn suy luận nhanh trên CPU local.
4. Báo cáo trung thực cả `in_vocab_top1/top5`, `unk_rate`, `overall_top1/top5`, và `Boundary F1`.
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
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio.functional as TAF
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# ======================
# 0. CONFIG
# ======================
SEED = 42
SAMPLE_RATE = 16000
N_MELS = 40
WIN_LENGTH_MS = 25.0
HOP_LENGTH_MS = 10.0
CROP_PAD_MS = 30.0
ALIGN_MIN_CONF = 0.20
VOCAB_MIN_FREQ = 5
MAX_ALIGN_PER_SPLIT_DEV_SPKS = 4

WORD_EPOCHS = 28
WORD_BATCH_SIZE = 128
WORD_LR = 2e-3
CNN_CHANNELS = 96
GRU_HIDDEN = 128
GRU_LAYERS = 2
EMBED_DIM = 160

BOUNDARY_EPOCHS = 12
BOUNDARY_BATCH_SIZE = 32
BOUNDARY_LR = 2e-3

OUT_DIR = Path("/kaggle/working/miniasr_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WAV_CACHE = Path("/tmp/vivos_wavs")
WAV_CACHE.mkdir(parents=True, exist_ok=True)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================
# 1. TEXT & AUDIO UTILS
# ======================
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_vietnamese(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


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
        return log_mel.transpose(0, 1).contiguous()  # (T, n_mels)


def crop_audio(audio: np.ndarray, s_sec: float, e_sec: float, sr: int = 16000, pad_ms: float = 30.0) -> np.ndarray:
    pad = pad_ms / 1000.0
    s = max(0, int(round((s_sec - pad) * sr)))
    e = min(len(audio), int(round((e_sec + pad) * sr)))
    if e <= s:
        e = min(len(audio), s + max(1, int(0.02 * sr)))
    return audio[s:e]


# ======================
# 2. MODELS (tương thích kiến trúc MiniASR local)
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
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        logits = self.score(x).squeeze(-1).masked_fill(~mask, -1e4)
        attn = torch.softmax(logits, dim=1)
        return torch.sum(x * attn.unsqueeze(-1), dim=1)


class WordRecognizer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 40,
        cnn_channels: int = 96,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        embed_dim: int = 160,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        feat_dim = gru_hidden * 2
        self.pool = AttentivePool(feat_dim)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embed_dim, vocab_size)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        bsz, max_len, _ = feats.shape
        if lengths is not None:
            mask = torch.arange(max_len, device=feats.device).unsqueeze(0) < lengths.to(feats.device).unsqueeze(1)
        else:
            mask = torch.ones((bsz, max_len), dtype=torch.bool, device=feats.device)

        h = self.frontend(feats)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=max_len)
        else:
            out, _ = self.gru(h)
        emb = self.proj(self.pool(out, mask))
        return self.classifier(emb), emb


class BoundaryDetector(nn.Module):
    def __init__(self, n_mels: int = 40, cnn_channels: int = 64, gru_hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(gru_hidden * 2, 1)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.frontend(feats)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=feats.size(1))
        else:
            out, _ = self.gru(h)
        return self.head(out).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ======================
# 3. DOWNLOAD & ALIGN VIVOS ON GPU
# ======================
def load_and_align_shards(shards: List[str], model, vocab, blank_id, delim, tag: str) -> List[dict]:
    records: List[dict] = []
    rejected = 0
    confs: List[float] = []
    t0 = time.time()

    for shard in shards:
        print(f"[{tag}] Downloading {shard}...")
        pq_path = hf_hub_download(
            repo_id="AILAB-VNUHCM/vivos",
            filename=shard,
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        table = pq.read_table(pq_path)
        print(f"[{tag}] Aligning {table.num_rows} rows from {shard} on {DEVICE}...")

        for idx in range(table.num_rows):
            spk = str(table["speaker_id"][idx].as_py()).strip()
            raw_text = str(table["sentence"][idx].as_py() or "").strip()
            text = normalize_vietnamese(raw_text)
            words = text.split()
            if len(words) < 2:
                rejected += 1
                continue

            audio_info = table["audio"][idx].as_py()
            raw_bytes = audio_info.get("bytes")
            try:
                audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            except Exception:
                rejected += 1
                continue
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                new_len = max(1, int(round(len(audio) * SAMPLE_RATE / sr)))
                audio = np.interp(np.linspace(0, len(audio) - 1, new_len), np.linspace(0, len(audio) - 1, len(audio)), audio).astype(np.float32)
            dur = len(audio) / float(SAMPLE_RATE)
            if dur < 0.8 or dur > 12.0:
                rejected += 1
                continue

            target_ids: List[int] = []
            char_to_word: List[int] = []
            ok = True
            for w_idx, word in enumerate(words):
                if w_idx > 0 and delim in vocab:
                    target_ids.append(vocab[delim])
                    char_to_word.append(-1)
                for ch in word:
                    if ch in vocab:
                        target_ids.append(vocab[ch])
                        char_to_word.append(w_idx)
                    else:
                        ok = False
                        break
                if not ok:
                    break
            if not ok or not target_ids:
                rejected += 1
                continue

            wav = torch.from_numpy(audio).to(DEVICE)
            wav = (wav - wav.mean()) / wav.std().clamp(min=1e-5)
            with torch.no_grad():
                logits = model(wav.unsqueeze(0)).logits
                log_probs = torch.log_softmax(logits, dim=-1)
            if log_probs.size(1) < len(target_ids):
                rejected += 1
                continue
            try:
                aligned_tokens, token_scores = TAF.forced_align(
                    log_probs.cpu(), torch.tensor([target_ids], dtype=torch.int32), blank=blank_id
                )
                merged = TAF.merge_tokens(aligned_tokens[0], token_scores[0].exp(), blank=blank_id)
            except Exception:
                rejected += 1
                continue
            if len(merged) != len(target_ids):
                rejected += 1
                continue

            sec_per_frame = dur / float(log_probs.size(1))
            w_starts: Dict[int, float] = {}
            w_ends: Dict[int, float] = {}
            scores = []
            for span, w_idx in zip(merged, char_to_word):
                scores.append(float(span.score))
                if w_idx < 0:
                    continue
                s_s = span.start * sec_per_frame
                e_s = max((span.end + 1) * sec_per_frame, s_s + 0.02)
                if w_idx not in w_starts:
                    w_starts[w_idx] = s_s
                w_ends[w_idx] = e_s
            if len(w_starts) != len(words):
                rejected += 1
                continue

            conf = float(np.mean(scores))
            if conf < ALIGN_MIN_CONF:
                rejected += 1
                continue

            units = []
            prev_e = 0.0
            valid_span = True
            for w_idx, w in enumerate(words):
                s = max(prev_e, w_starts[w_idx])
                e = min(dur, max(w_ends[w_idx], s + 0.02))
                if e <= s:
                    valid_span = False
                    break
                units.append({"text": w, "start": round(s, 4), "end": round(e, 4)})
                prev_e = e
            if not valid_span:
                rejected += 1
                continue

            utt_id = f"{tag}_{len(records):05d}"
            wav_path = WAV_CACHE / f"{utt_id}.wav"
            sf.write(str(wav_path), audio, SAMPLE_RATE, subtype="PCM_16")
            confs.append(conf)
            records.append({
                "id": utt_id,
                "wav_path": str(wav_path),
                "text": text,
                "speaker": spk,
                "duration": round(dur, 4),
                "align_confidence": round(conf, 4),
                "units": units,
            })

            if len(records) % 1000 == 0:
                print(f"  [{tag}] kept={len(records)} rejected={rejected} mean_conf={np.mean(confs):.4f} ({time.time()-t0:.1f}s)")

    print(f"[{tag}] DONE: kept={len(records)} rejected={rejected} mean_conf={np.mean(confs) if confs else 0:.4f} ({time.time()-t0:.1f}s)")
    return records


def save_manifest_jsonl(recs: List[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            item = {k: v for k, v in r.items() if k != "wav_path"}
            item["audio"] = f"{r['id']}.wav"
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ======================
# 4. DATASETS & TRAINING
# ======================
class WordCacheDataset(Dataset):
    def __init__(self, items: List[Tuple[torch.Tensor, int]], train: bool = False):
        self.items = items
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        f, y = self.items[idx]
        if self.train:
            f = f.clone()
            # Light SpecAugment (frequency & time masking) + noise
            if random.random() < 0.7:
                f_w = random.randint(1, 6)
                f0 = random.randint(0, max(0, f.size(1) - f_w))
                f[:, f0 : f0 + f_w] = 0.0
            if random.random() < 0.7 and f.size(0) > 8:
                t_w = random.randint(1, min(6, f.size(0) // 4))
                t0 = random.randint(0, f.size(0) - t_w)
                f[t0 : t0 + t_w, :] = 0.0
            if random.random() < 0.5:
                f = f + torch.randn_like(f) * 0.05
        return f, y


def collate_word(batch):
    feats, labels = zip(*batch)
    lengths = torch.tensor([x.size(0) for x in feats], dtype=torch.long)
    max_len = int(lengths.max().item())
    n_mels = feats[0].size(1)
    pad = torch.zeros(len(batch), max_len, n_mels, dtype=torch.float32)
    for i, x in enumerate(feats):
        pad[i, : x.size(0)] = x
    return pad, lengths, torch.tensor(labels, dtype=torch.long)


def extract_word_items(records: List[dict], ext: LogMelExtractor, w2i: Dict[str, int], keep_unk: bool) -> Tuple[List[Tuple[torch.Tensor, int]], int]:
    unk_id = w2i[UNK_TOKEN]
    items: List[Tuple[torch.Tensor, int]] = []
    unk_count = 0
    for rec in records:
        audio, _ = sf.read(rec["wav_path"], dtype="float32")
        for u in rec["units"]:
            wid = w2i.get(u["text"], unk_id)
            if wid == unk_id:
                unk_count += 1
                if not keep_unk:
                    continue
            seg = crop_audio(audio, u["start"], u["end"], SAMPLE_RATE, CROP_PAD_MS)
            feats = ext(seg).half()  # fp16 cache in RAM to stay compact
            items.append((feats, wid))
    return items, unk_count


@torch.no_grad()
def eval_word(model: WordRecognizer, loader: DataLoader, unk_id: int) -> dict:
    model.eval()
    tot = unk_n = iv_n = ok1_all = ok5_all = ok1_iv = ok5_iv = 0
    for feats, lengths, labels in loader:
        feats = feats.float().to(DEVICE)
        labels = labels.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits, _ = model(feats, lengths)
        # Do NOT let model spam <UNK> when scoring in-vocab predictions
        logits_no_unk = logits.clone()
        logits_no_unk[:, unk_id] = -1e4
        tk = logits_no_unk.topk(5, dim=-1).indices

        is_unk = labels == unk_id
        tot += labels.size(0)
        unk_n += int(is_unk.sum().item())
        hit1 = tk[:, 0] == labels
        hit5 = (tk == labels.unsqueeze(1)).any(dim=1)
        ok1_all += int(hit1.sum().item())
        ok5_all += int(hit5.sum().item())
        iv_mask = ~is_unk
        iv_n += int(iv_mask.sum().item())
        ok1_iv += int(hit1[iv_mask].sum().item())
        ok5_iv += int(hit5[iv_mask].sum().item())

    return {
        "total_words": tot,
        "unk_words": unk_n,
        "unk_rate": round(unk_n / max(1, tot), 4),
        "in_vocab_words": iv_n,
        "in_vocab_top1": round(ok1_iv / max(1, iv_n), 4),
        "in_vocab_top5": round(ok5_iv / max(1, iv_n), 4),
        "overall_top1_no_unk": round(ok1_all / max(1, tot), 4),
        "overall_top5_no_unk": round(ok5_all / max(1, tot), 4),
    }


def make_boundary_targets(num_frames: int, units: List[dict], hop_ms: float = 10.0, tol_ms: float = 40.0) -> np.ndarray:
    t_arr = np.zeros(num_frames, dtype=np.float32)
    if len(units) <= 1:
        return t_arr
    tol_s = tol_ms / 1000.0
    sig = tol_s / 2.0
    times = np.arange(num_frames, dtype=np.float32) * (hop_ms / 1000.0)
    for i in range(len(units) - 1):
        b = 0.5 * (units[i]["end"] + units[i + 1]["start"])
        d = np.abs(times - b)
        v = np.exp(-0.5 * (d / sig) ** 2)
        v[d > tol_s * 2.0] = 0.0
        t_arr = np.maximum(t_arr, v.astype(np.float32))
    return t_arr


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


def match_bounds(preds: List[float], refs: List[float], tol_ms: float = 50.0):
    tol = tol_ms / 1000.0
    used = set()
    tp = 0
    errs = []
    for p in sorted(preds):
        bj, be = -1, tol + 1e-9
        for j, r in enumerate(sorted(refs)):
            if j in used:
                continue
            e = abs(p - r)
            if e <= tol and e < be:
                bj, be = j, e
        if bj >= 0:
            used.add(bj)
            tp += 1
            errs.append(be)
    return tp, len(preds) - tp, len(refs) - tp, errs


def main() -> None:
    set_seed(SEED)
    print(f"=== MiniASR VIVOS GPU Training | device={DEVICE} ===")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # 1. Load offline forced aligner on GPU
    align_model_name = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
    print(f"Loading aligner {align_model_name} on {DEVICE}...")
    processor = Wav2Vec2Processor.from_pretrained(align_model_name)
    align_model = Wav2Vec2ForCTC.from_pretrained(align_model_name).to(DEVICE)
    align_model.eval()
    avocab = processor.tokenizer.get_vocab()
    blank_id = int(processor.tokenizer.pad_token_id)
    delim = processor.tokenizer.word_delimiter_token or "|"

    train_shards = [f"default/train/000{i}.parquet" for i in range(4)]
    test_shards = ["default/test/0000.parquet"]
    all_train_recs = load_and_align_shards(train_shards, align_model, avocab, blank_id, delim, "train")
    test_recs = load_and_align_shards(test_shards, align_model, avocab, blank_id, delim, "test")

    # Giải phóng VRAM aligner ngay
    del align_model, processor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Chia dev speaker-disjoint từ train
    all_spks = sorted({r["speaker"] for r in all_train_recs})
    rng = random.Random(SEED)
    rng.shuffle(all_spks)
    dev_spks = set(all_spks[:MAX_ALIGN_PER_SPLIT_DEV_SPKS])
    train_recs = [r for r in all_train_recs if r["speaker"] not in dev_spks]
    dev_recs = [r for r in all_train_recs if r["speaker"] in dev_spks]
    print(f"Splits: train={len(train_recs)} ({len(all_spks)-len(dev_spks)} spks), dev={len(dev_recs)} ({len(dev_spks)} spks), test={len(test_recs)} ({len({r['speaker'] for r in test_recs})} spks)")

    # Xây vocab CHỈ từ train
    counts: Dict[str, int] = {}
    for r in train_recs:
        for u in r["units"]:
            counts[u["text"]] = counts.get(u["text"], 0) + 1
    w2i = {PAD_TOKEN: 0, UNK_TOKEN: 1, BOS_TOKEN: 2, EOS_TOKEN: 3}
    for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= VOCAB_MIN_FREQ and w not in w2i:
            w2i[w] = len(w2i)
    unk_id = w2i[UNK_TOKEN]
    with open(OUT_DIR / "vivos_vocab.json", "w", encoding="utf-8") as f:
        json.dump(w2i, f, ensure_ascii=False, indent=2)
    print(f"Vocab (min_freq={VOCAB_MIN_FREQ}): {len(w2i)} items (unique train syllables={len(counts)})")

    # Save aligned manifests (no wav binary) for later Context Refiner experiments
    save_manifest_jsonl(train_recs, OUT_DIR / "vivos_train.jsonl")
    save_manifest_jsonl(dev_recs, OUT_DIR / "vivos_dev.jsonl")
    save_manifest_jsonl(test_recs, OUT_DIR / "vivos_test.jsonl")

    # 2. Extract log-Mel word segments
    ext = LogMelExtractor(SAMPLE_RATE, N_MELS, WIN_LENGTH_MS, HOP_LENGTH_MS)
    print("Extracting word segment log-Mel caches...")
    t_ext = time.time()
    tr_items, tr_unk = extract_word_items(train_recs, ext, w2i, keep_unk=False)
    dv_items, dv_unk = extract_word_items(dev_recs, ext, w2i, keep_unk=True)
    te_items, te_unk = extract_word_items(test_recs, ext, w2i, keep_unk=True)
    print(f"Extracted in {time.time()-t_ext:.1f}s | train={len(tr_items)} (dropped {tr_unk} UNK), dev={len(dv_items)} (unk={dv_unk}), test={len(te_items)} (unk={te_unk})")

    tr_loader = DataLoader(WordCacheDataset(tr_items, train=True), batch_size=WORD_BATCH_SIZE, shuffle=True, collate_fn=collate_word, num_workers=2, pin_memory=True)
    dv_loader = DataLoader(WordCacheDataset(dv_items, train=False), batch_size=WORD_BATCH_SIZE, shuffle=False, collate_fn=collate_word, num_workers=2)
    te_loader = DataLoader(WordCacheDataset(te_items, train=False), batch_size=WORD_BATCH_SIZE, shuffle=False, collate_fn=collate_word, num_workers=2)

    # 3. Train Model 2 (WordRecognizer)
    model_args = {
        "vocab_size": len(w2i),
        "n_mels": N_MELS,
        "cnn_channels": CNN_CHANNELS,
        "gru_hidden": GRU_HIDDEN,
        "gru_layers": GRU_LAYERS,
        "embed_dim": EMBED_DIM,
        "dropout": 0.2,
    }
    wm = WordRecognizer(**model_args).to(DEVICE)
    print(f"\n[WordRecognizer] params={count_params(wm):,} vocab={len(w2i)} device={DEVICE}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=unk_id)
    optimizer = torch.optim.AdamW(wm.parameters(), lr=WORD_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=WORD_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_iv_top1 = -1.0
    word_history = []
    t_w = time.time()
    for ep in range(1, WORD_EPOCHS + 1):
        wm.train()
        loss_sum = n_sum = 0.0
        for feats, lengths, labels in tr_loader:
            feats = feats.float().to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits, _ = wm(feats, lengths)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * labels.size(0)
            n_sum += labels.size(0)
        scheduler.step()

        dm = eval_word(wm, dv_loader, unk_id)
        tr_loss = loss_sum / max(1, n_sum)
        word_history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "lr": round(optimizer.param_groups[0]["lr"], 6), **dm})
        print(
            f"[Word] Ep {ep:02d}/{WORD_EPOCHS} | loss={tr_loss:.4f} | "
            f"dev_IV_top1={dm['in_vocab_top1']:.4f} | dev_IV_top5={dm['in_vocab_top5']:.4f} | "
            f"unk_rate={dm['unk_rate']:.3f} | lr={optimizer.param_groups[0]['lr']:.5f}"
        )
        if dm["in_vocab_top1"] > best_iv_top1:
            best_iv_top1 = dm["in_vocab_top1"]
            torch.save({"state_dict": wm.state_dict(), "model_args": model_args, "epoch": ep, "dev_metrics": dm}, OUT_DIR / "word_best.pt")

    # Reload best & evaluate on official VIVOS TEST
    best_w = torch.load(OUT_DIR / "word_best.pt", map_location=DEVICE, weights_only=True)
    wm.load_state_dict(best_w["state_dict"])
    test_word_metrics = eval_word(wm, te_loader, unk_id)
    word_train_sec = time.time() - t_w
    print(f"\n[Word TEST] {test_word_metrics} (train_time={word_train_sec:.1f}s)")

    # 4. Train scaled Model 1 (BoundaryDetector) on same full VIVOS data (fast on GPU!)
    print("\nTraining scaled BoundaryDetector on GPU...")
    b_args = {"n_mels": N_MELS, "cnn_channels": 64, "gru_hidden": 64, "dropout": 0.15}
    bm = BoundaryDetector(**b_args).to(DEVICE)
    b_opt = torch.optim.AdamW(bm.parameters(), lr=BOUNDARY_LR, weight_decay=1e-4)
    b_crit = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([3.0], device=DEVICE))

    def build_b_cache(recs):
        out = []
        for r in recs:
            wav, _ = sf.read(r["wav_path"], dtype="float32")
            f = ext(wav).half()
            t = torch.from_numpy(make_boundary_targets(f.size(0), r["units"]))
            out.append((f, t, r["units"]))
        return out

    b_tr_cache = build_b_cache(train_recs)
    b_dv_cache = build_b_cache(dev_recs)
    b_te_cache = build_b_cache(test_recs)

    def collate_b(batch):
        fs, ts, us = zip(*batch)
        lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
        ml = int(lens.max().item())
        fp = torch.zeros(len(batch), ml, N_MELS)
        tp = torch.zeros(len(batch), ml)
        mk = torch.zeros(len(batch), ml, dtype=torch.bool)
        for i, (f, t) in enumerate(zip(fs, ts)):
            L = f.size(0)
            fp[i, :L] = f.float()
            tp[i, :L] = t
            mk[i, :L] = True
        return fp, tp, lens, mk, list(us)

    b_tr_loader = DataLoader(b_tr_cache, batch_size=BOUNDARY_BATCH_SIZE, shuffle=True, collate_fn=collate_b)
    b_dv_loader = DataLoader(b_dv_cache, batch_size=BOUNDARY_BATCH_SIZE, shuffle=False, collate_fn=collate_b)
    b_te_loader = DataLoader(b_te_cache, batch_size=BOUNDARY_BATCH_SIZE, shuffle=False, collate_fn=collate_b)

    @torch.no_grad()
    def eval_b(loader):
        bm.eval()
        tp = fp = fn = 0
        errs = []
        for f, _t, lens, _mk, us in loader:
            probs = torch.sigmoid(bm(f.to(DEVICE), lens)).cpu().numpy()
            for i, units in enumerate(us):
                L = int(lens[i].item())
                preds = pick_peaks(probs[i, :L])
                refs = [0.5 * (units[j]["end"] + units[j + 1]["start"]) for j in range(len(units) - 1)]
                a, b, c, d = match_bounds(preds, refs, 50.0)
                tp += a; fp += b; fn += c; errs.extend(d)
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-8, p + r)
        return {"precision": round(p, 4), "recall": round(r, 4), "f1@50ms": round(f1, 4), "mae_ms": round(float(np.mean(errs)) * 1000 if errs else 0.0, 2)}

    best_f1 = -1.0
    t_b = time.time()
    for ep in range(1, BOUNDARY_EPOCHS + 1):
        bm.train()
        ls = ns = 0.0
        for f, t, lens, mk, _u in b_tr_loader:
            f, t, mk = f.to(DEVICE), t.to(DEVICE), mk.to(DEVICE)
            b_opt.zero_grad(set_to_none=True)
            logits = bm(f, lens)
            loss = (b_crit(logits, t) * mk.float()).sum() / mk.float().sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0)
            b_opt.step()
            ls += float(loss.item()) * float(mk.sum().item())
            ns += float(mk.sum().item())
        dm = eval_b(b_dv_loader)
        print(f"[Boundary] Ep {ep:02d}/{BOUNDARY_EPOCHS} | loss={ls/max(1,ns):.4f} | dev={dm}")
        if dm["f1@50ms"] > best_f1:
            best_f1 = dm["f1@50ms"]
            torch.save({"state_dict": bm.state_dict(), "model_args": b_args, "epoch": ep, "dev_metrics": dm}, OUT_DIR / "boundary_best.pt")

    bm.load_state_dict(torch.load(OUT_DIR / "boundary_best.pt", map_location=DEVICE, weights_only=True)["state_dict"])
    test_bound_metrics = eval_b(b_te_loader)
    bound_train_sec = time.time() - t_b
    print(f"[Boundary TEST] {test_bound_metrics} (train_time={bound_train_sec:.1f}s)")

    # Save summary
    summary = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dataset": "AILAB-VNUHCM/vivos (full 4 train shards + test shard)",
        "aligner": align_model_name,
        "splits": {"train_utts": len(train_recs), "dev_utts": len(dev_recs), "test_utts": len(test_recs)},
        "vocab": {"size": len(w2i), "min_freq": VOCAB_MIN_FREQ, "unique_train_syllables": len(counts)},
        "word_model": {
            "params": count_params(wm),
            "model_args": model_args,
            "train_time_sec": round(word_train_sec, 1),
            "best_dev_in_vocab_top1": best_iv_top1,
            "test_metrics": test_word_metrics,
        },
        "boundary_model": {
            "params": count_params(bm),
            "model_args": b_args,
            "train_time_sec": round(bound_train_sec, 1),
            "best_dev_f1_50ms": best_f1,
            "test_metrics": test_bound_metrics,
        },
        "word_history": word_history,
    }
    with open(OUT_DIR / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Saved all outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
