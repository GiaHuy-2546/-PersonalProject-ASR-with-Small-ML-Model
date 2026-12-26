"""Kaggle GPU Script (v3 — All 3 Upgrades):
1. Upgrade #1 (Close B1->B0 gap):
   - BoundaryDetectorV3: 3-class frame head (0=silence, 1=inside_word, 2=boundary)
     -> tự tách cả khoảng lặng đầu/cuối/giữa câu lẫn ranh giới âm tiết!
   - WordRecognizerV3: huấn luyện với BOUNDARY JITTER (±25ms) + RANDOM EDGE SILENCE
     + fine-tune Stage B với các đoạn cắt giống phân phối inference.
2. Upgrade #2 (LM):
   - SimpleNgramLM (trigram/bigram/unigram nội suy), tune lm_weight CHỈ trên dev.
   - Giảm VOCAB_MIN_FREQ từ 5 xuống 3 để giảm UNK rate.
3. Upgrade #3 (Open-vocab auxiliary head):
   - Thêm nhánh character CTC phụ (Multi-task: CE word + 0.35 * CTC char trên TỪNG âm tiết)
     -> giúp BiGRU học âm vị/thanh điệu sắc nét hơn VÀ đoán được âm tiết ngoài vocab!

Tái sử dụng `vivos_{train,dev,test}.jsonl` đã căn chỉnh từ Kaggle dataset
`huyvlgia/miniasr-vivos-stage1-artifacts` (không phải chạy lại aligner).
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
VOCAB_MIN_FREQ = 3

BOUNDARY_EPOCHS = 14
BOUNDARY_BATCH = 32
BOUNDARY_LR = 2e-3

WORD_EPOCHS = 30
WORD_BATCH = 128
WORD_LR = 2e-3
CTC_WEIGHT = 0.35
JITTER_MS = 25.0

CNN_CHANNELS = 96
GRU_HIDDEN = 128
GRU_LAYERS = 2
EMBED_DIM = 160

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/miniasr_v3")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def find_stage1_dir() -> Path:
    for p in Path("/kaggle/input").rglob("vivos_train.jsonl"):
        return p.parent
    raise FileNotFoundError("Could not find vivos_train.jsonl under /kaggle/input")


# ======================
# 1. TEXT / AUDIO UTILS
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


def build_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 40) -> torch.Tensor:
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
    def __init__(self, sr: int = 16000, n_mels: int = 40, win_ms: float = 25.0, hop_ms: float = 10.0):
        self.sr = sr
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


def build_audio_lookup(shards: List[str]) -> Dict[Tuple[str, str], np.ndarray]:
    lookup: Dict[Tuple[str, str], np.ndarray] = {}
    for sh in shards:
        print(f"Downloading {sh} ...")
        pq_path = hf_hub_download(repo_id="AILAB-VNUHCM/vivos", filename=sh, repo_type="dataset", revision="refs/convert/parquet")
        tbl = pq.read_table(pq_path)
        for i in range(tbl.num_rows):
            spk = str(tbl["speaker_id"][i].as_py()).strip()
            txt = normalize_vietnamese(str(tbl["sentence"][i].as_py() or ""))
            if not txt: continue
            raw = tbl["audio"][i].as_py().get("bytes")
            try:
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
            except Exception:
                continue
            if wav.ndim > 1: wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE:
                nl = max(1, int(round(len(wav) * SAMPLE_RATE / sr)))
                wav = np.interp(np.linspace(0, len(wav) - 1, nl), np.linspace(0, len(wav) - 1, len(wav)), wav).astype(np.float32)
            lookup[(spk, txt)] = wav
    print(f"Loaded {len(lookup)} audio clips.")
    return lookup


# ======================
# 2. MODELS (v3)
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


class BoundaryDetectorV3(nn.Module):
    """3-class frame detector: 0=silence, 1=inside_word, 2=boundary."""

    def __init__(self, n_mels: int = 40, cnn_channels: int = 64, gru_hidden: int = 64, dropout: float = 0.15):
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(gru_hidden * 2, 3)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.frontend(feats)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=feats.size(1))
        else:
            out, _ = self.gru(h)
        return self.head(out)  # (B, T, 3)


class AttentivePool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lg = self.score(x).squeeze(-1).masked_fill(~mask, -1e4)
        return torch.sum(x * torch.softmax(lg, dim=1).unsqueeze(-1), dim=1)


class WordRecognizerV3(nn.Module):
    """Word-by-word recognizer with BOTH:
    - Closed-set syllable classifier (primary)
    - Auxiliary character CTC head (learns fine Vietnamese phonology + enables open-vocab fallback!)
    """

    def __init__(
        self,
        vocab_size: int,
        char_vocab_size: int,
        n_mels: int = 40,
        cnn_channels: int = 96,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        embed_dim: int = 160,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=gru_layers, batch_first=True, bidirectional=True, dropout=dropout if gru_layers > 1 else 0.0)
        feat_dim = gru_hidden * 2
        self.pool = AttentivePool(feat_dim)
        self.proj = nn.Sequential(nn.Linear(feat_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(embed_dim, vocab_size)
        self.char_ctc = nn.Linear(feat_dim, char_vocab_size)  # index 0 = CTC blank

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
        return self.classifier(emb), self.char_ctc(out), emb


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ======================
# 3. SIMPLE N-GRAM LM
# ======================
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
# 4. 3-CLASS BOUNDARY TARGETS & DECODING
# ======================
def make_3class_targets(num_frames: int, units: List[dict], hop_ms: float = 10.0) -> np.ndarray:
    """0=silence, 1=inside_word, 2=boundary (±15ms around gaps/internal boundaries)."""
    y = np.zeros(num_frames, dtype=np.int64)
    hop_s = hop_ms / 1000.0
    for u in units:
        sf_i = max(0, int(round(u["start"] / hop_s)))
        ef_i = min(num_frames, int(round(u["end"] / hop_s)) + 1)
        y[sf_i:ef_i] = 1
    for i in range(len(units) - 1):
        b = 0.5 * (units[i]["end"] + units[i + 1]["start"])
        bi = int(round(b / hop_s))
        for k in range(max(0, bi - 1), min(num_frames, bi + 2)):
            y[k] = 2
    return y


def decode_3class_to_segments(probs: np.ndarray, dur: float, hop_ms: float = 10.0, min_sp_ms: float = 110.0, bound_thr: float = 0.35, sil_thr: float = 0.55) -> List[Tuple[float, float]]:
    """Tách đoạn từ CHỈ dựa trên xác suất 3 lớp (silence / inside_word / boundary) — KHÔNG cần RMS heuristic!"""
    T = probs.shape[0]
    if T == 0: return []
    p_sil = probs[:, 0]
    p_b = probs[:, 2]

    # Tìm vùng có tiếng nói tổng thể (cắt silence đầu/cuối tự động)
    active = np.where(p_sil < sil_thr)[0]
    if len(active) == 0:
        return [(0.0, dur)]
    hop_s = hop_ms / 1000.0
    s_speech = max(0.0, int(active[0]) * hop_s)
    e_speech = min(dur, (int(active[-1]) + 1) * hop_s)

    # Smooth boundary probability & pick local maxima
    k = np.ones(3, dtype=np.float32) / 3.0
    sm = np.convolve(np.pad(p_b, (1, 1), mode="edge"), k, mode="valid")[:T]
    min_sp = max(1, int(round(min_sp_ms / hop_ms)))
    cands = [(i, float(sm[i])) for i in range(1, T - 1) if sm[i] >= bound_thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]]
    cands.sort(key=lambda x: -x[1])
    sel = []
    for i, _ in cands:
        t = i * hop_s
        if s_speech + 0.05 < t < e_speech - 0.05 and all(abs(i - s) >= min_sp for s in sel):
            sel.append(i)
    sel.sort()
    pts = [s_speech] + [i * hop_s for i in sel] + [e_speech]

    # Với từng segment [a, b], cắt nốt khoảng silence nhỏ ở 2 rìa (nếu p_sil cao)
    segs: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if (b - a) < 0.07 and segs:
            segs[-1] = (segs[-1][0], b)
            continue
        fa = max(0, int(round(a / hop_s)))
        fb = min(T, int(round(b / hop_s)))
        act_sub = np.where(p_sil[fa:fb] < sil_thr)[0]
        if len(act_sub) >= 2:
            a2 = max(a, (fa + int(act_sub[0])) * hop_s)
            b2 = min(b, (fa + int(act_sub[-1]) + 1) * hop_s)
            if (b2 - a2) >= 0.05:
                a, b = a2, b2
        segs.append((a, b))
    return segs


# ======================
# 5. WORD DATASET WITH BOUNDARY JITTER + CTC TARGETS
# ======================
class JitterWordDataset(Dataset):
    def __init__(self, entries: List[Tuple[np.ndarray, float, float, int, List[int]]], ext: LogMelExtractor, train: bool = False):
        self.entries = entries
        self.ext = ext
        self.train = train

    def __len__(self): return len(self.entries)

    def __getitem__(self, idx: int):
        wav, s, e, wid, char_ids = self.entries[idx]
        if self.train:
            # Boundary jitter ±25ms mimicking BoundaryDetector prediction noise!
            j_s = random.uniform(-JITTER_MS, JITTER_MS) / 1000.0
            j_e = random.uniform(-JITTER_MS, JITTER_MS) / 1000.0
            s2, e2 = max(0.0, s + j_s), min(len(wav) / float(SAMPLE_RATE), e + j_e)
            if e2 - s2 < 0.05:
                s2, e2 = s, e
            seg = crop_audio(wav, s2, e2, SAMPLE_RATE)
        else:
            seg = crop_audio(wav, s, e, SAMPLE_RATE)

        feats = self.ext(seg)
        if self.train:
            if random.random() < 0.6:
                fw = random.randint(1, 6); f0 = random.randint(0, max(0, feats.size(1) - fw))
                feats[:, f0 : f0 + fw] = 0.0
            if random.random() < 0.6 and feats.size(0) > 8:
                tw = random.randint(1, min(6, feats.size(0) // 4)); t0 = random.randint(0, feats.size(0) - tw)
                feats[t0 : t0 + tw, :] = 0.0
            if random.random() < 0.5:
                feats = feats + torch.randn_like(feats) * 0.05
        return feats, wid, torch.tensor(char_ids, dtype=torch.long)


def collate_word_ctc(batch):
    fs, ws, cs = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max().item())
    pad = torch.zeros(len(batch), ml, N_MELS, dtype=torch.float32)
    for i, x in enumerate(fs): pad[i, : x.size(0)] = x
    c_lens = torch.tensor([c.numel() for c in cs], dtype=torch.long)
    c_cat = torch.cat(cs, dim=0)
    return pad, lens, torch.tensor(ws, dtype=torch.long), c_cat, c_lens


def ctc_greedy_decode(char_logits: torch.Tensor, id_to_char: Dict[int, str]) -> str:
    ids = char_logits.argmax(dim=-1).cpu().tolist()
    out = []
    prev = 0
    for i in ids:
        if i != 0 and i != prev:
            out.append(id_to_char.get(i, ""))
        prev = i
    return "".join(out)


def main() -> None:
    set_seed(SEED)
    s1_dir = find_stage1_dir()
    print(f"=== MiniASR v3 (3-class Boundary + Jitter + Aux Char CTC + NgramLM) | device={DEVICE} ===")

    train_recs = load_jsonl(s1_dir / "vivos_train.jsonl")
    dev_recs = load_jsonl(s1_dir / "vivos_dev.jsonl")
    test_recs = load_jsonl(s1_dir / "vivos_test.jsonl")

    # Build upgraded word vocab (min_freq=3 to reduce UNK!)
    wcounts = Counter(u["text"] for r in train_recs for u in r["units"])
    w2i = {PAD_TOKEN: 0, UNK_TOKEN: 1, BOS_TOKEN: 2, EOS_TOKEN: 3}
    for w, c in sorted(wcounts.items(), key=lambda kv: (-kv[1], kv[0])):
        if c >= VOCAB_MIN_FREQ and w not in w2i:
            w2i[w] = len(w2i)
    i2w = {v: k for k, v in w2i.items()}
    unk_id = w2i[UNK_TOKEN]

    # Build char vocab for auxiliary CTC (index 0 = blank)
    chars = sorted({ch for r in train_recs for u in r["units"] for ch in u["text"]})
    c2i = {ch: i + 1 for i, ch in enumerate(chars)}
    i2c = {i + 1: ch for i, ch in enumerate(chars)}
    print(f"Word vocab (min_freq={VOCAB_MIN_FREQ}): {len(w2i)} | Char vocab: {len(c2i)+1} (incl blank)")

    with open(OUT_DIR / "vivos_v3_vocab.json", "w", encoding="utf-8") as f:
        json.dump(w2i, f, ensure_ascii=False, indent=2)
    with open(OUT_DIR / "vivos_v3_chars.json", "w", encoding="utf-8") as f:
        json.dump(c2i, f, ensure_ascii=False, indent=2)

    lookup = build_audio_lookup([f"default/train/000{i}.parquet" for i in range(4)] + ["default/test/0000.parquet"])
    ext = LogMelExtractor(SAMPLE_RATE, N_MELS, WIN_LENGTH_MS, HOP_LENGTH_MS)

    # ======================
    # A. TRAIN 3-CLASS BoundaryDetectorV3
    # ======================
    print("\n--- [A] Training 3-class BoundaryDetectorV3 (silence / word / boundary) ---")
    def make_b_list(recs):
        out = []
        for r in recs:
            wav = lookup.get((r["speaker"], r["text"]))
            if wav is None: continue
            f = ext(wav).half()
            y = torch.from_numpy(make_3class_targets(f.size(0), r["units"]))
            out.append((f, y))
        return out

    b_tr = make_b_list(train_recs)
    b_dv = make_b_list(dev_recs)

    def collate_b3(batch):
        fs, ys = zip(*batch)
        lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
        ml = int(lens.max().item())
        fp = torch.zeros(len(batch), ml, N_MELS)
        yp = torch.full((len(batch), ml), -100, dtype=torch.long)
        for i, (f, y) in enumerate(zip(fs, ys)):
            fp[i, : f.size(0)] = f.float()
            yp[i, : y.size(0)] = y
        return fp, yp, lens

    b_args = {"n_mels": N_MELS, "cnn_channels": 64, "gru_hidden": 64, "dropout": 0.15}
    bm = BoundaryDetectorV3(**b_args).to(DEVICE)
    b_opt = torch.optim.AdamW(bm.parameters(), lr=BOUNDARY_LR, weight_decay=1e-4)
    # Upweight boundary class (index 2)
    b_crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 4.0], device=DEVICE), ignore_index=-100)
    b_tr_loader = DataLoader(b_tr, batch_size=BOUNDARY_BATCH, shuffle=True, collate_fn=collate_b3)
    b_dv_loader = DataLoader(b_dv, batch_size=BOUNDARY_BATCH, shuffle=False, collate_fn=collate_b3)

    best_b_acc = -1.0
    t_b = time.time()
    for ep in range(1, BOUNDARY_EPOCHS + 1):
        bm.train()
        for fp, yp, lens in b_tr_loader:
            b_opt.zero_grad(set_to_none=True)
            lg = bm(fp.to(DEVICE), lens)
            loss = b_crit(lg.view(-1, 3), yp.to(DEVICE).view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bm.parameters(), 5.0)
            b_opt.step()
        bm.eval()
        ok = tot = b_ok = b_tot = 0
        with torch.no_grad():
            for fp, yp, lens in b_dv_loader:
                pr = bm(fp.to(DEVICE), lens).argmax(dim=-1).cpu()
                m = yp != -100
                ok += int((pr[m] == yp[m]).sum()); tot += int(m.sum())
                mb = yp == 2
                b_ok += int((pr[mb] == 2).sum()); b_tot += int(mb.sum())
        acc = ok / max(1, tot); b_rec = b_ok / max(1, b_tot)
        print(f"[BoundaryV3] Ep {ep:02d}/{BOUNDARY_EPOCHS} | dev_frame_acc={acc:.4f} | boundary_recall={b_rec:.4f}")
        if acc > best_b_acc:
            best_b_acc = acc
            torch.save({"state_dict": bm.state_dict(), "model_args": b_args, "epoch": ep, "dev_acc": acc}, OUT_DIR / "boundary_v3_best.pt")
    bm.load_state_dict(torch.load(OUT_DIR / "boundary_v3_best.pt", map_location=DEVICE, weights_only=True)["state_dict"])
    bm.eval()
    print(f"[OK] BoundaryV3 done in {time.time()-t_b:.1f}s (params={count_params(bm):,})")

    # ======================
    # B. TRAIN WordRecognizerV3 (Jitter + Aux Char CTC)
    # ======================
    print("\n--- [B] Training WordRecognizerV3 (Boundary Jitter ±25ms + Aux Char CTC) ---")
    def build_entries(recs, keep_unk: bool):
        out = []
        for r in recs:
            wav = lookup.get((r["speaker"], r["text"]))
            if wav is None: continue
            units = r["units"]
            for i, u in enumerate(units):
                wid = w2i.get(u["text"], unk_id)
                if wid == unk_id and not keep_unk:
                    continue
                c_ids = [c2i[ch] for ch in u["text"] if ch in c2i]
                if not c_ids: continue
                # Match BoundaryDetector midpoint segments!
                s = 0.5 * (units[i - 1]["end"] + u["start"]) if i > 0 else u["start"]
                e = 0.5 * (u["end"] + units[i + 1]["start"]) if i < len(units) - 1 else u["end"]
                out.append((wav, s, e, wid, c_ids))
        return out

    tr_entries = build_entries(train_recs, keep_unk=False)
    dv_entries = build_entries(dev_recs, keep_unk=True)
    te_entries = build_entries(test_recs, keep_unk=True)
    print(f"Word entries: train={len(tr_entries)}, dev={len(dv_entries)}, test={len(te_entries)}")

    tr_loader = DataLoader(JitterWordDataset(tr_entries, ext, train=True), batch_size=WORD_BATCH, shuffle=True, collate_fn=collate_word_ctc, num_workers=2, pin_memory=True)
    dv_loader = DataLoader(JitterWordDataset(dv_entries, ext, train=False), batch_size=WORD_BATCH, shuffle=False, collate_fn=collate_word_ctc, num_workers=2)

    w_args = {"vocab_size": len(w2i), "char_vocab_size": len(c2i) + 1, "n_mels": N_MELS, "cnn_channels": CNN_CHANNELS, "gru_hidden": GRU_HIDDEN, "gru_layers": GRU_LAYERS, "embed_dim": EMBED_DIM, "dropout": 0.2}
    wm = WordRecognizerV3(**w_args).to(DEVICE)
    print(f"[WordRecognizerV3] params={count_params(wm):,}")

    ce_crit = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=unk_id)
    ctc_crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(wm.parameters(), lr=WORD_LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=WORD_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_iv = -1.0
    t_w = time.time()
    for ep in range(1, WORD_EPOCHS + 1):
        wm.train()
        ls = ns = 0.0
        for fp, lens, ws, c_cat, c_lens in tr_loader:
            fp = fp.to(DEVICE, non_blocking=True)
            ws = ws.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                w_lg, c_lg, _ = wm(fp, lens)
                loss_ce = ce_crit(w_lg, ws)
            # CTC in fp32 for numerical stability
            c_lp = torch.log_softmax(c_lg.float(), dim=-1).transpose(0, 1)  # (T, B, C)
            loss_ctc = ctc_crit(c_lp, c_cat.to(DEVICE), lens, c_lens)
            loss = loss_ce + CTC_WEIGHT * loss_ctc
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ls += float(loss.item()) * ws.size(0); ns += ws.size(0)
        sched.step()

        wm.eval()
        iv_n = iv_1 = iv_5 = unk_n = tot = 0
        with torch.no_grad():
            for fp, lens, ws, _cc, _cl in dv_loader:
                w_lg, _, _ = wm(fp.to(DEVICE), lens)
                w_lg[:, unk_id] = -1e9
                tk = w_lg.topk(5, dim=-1).indices.cpu()
                tot += ws.size(0)
                is_u = ws == unk_id
                unk_n += int(is_u.sum())
                iv_m = ~is_u
                iv_n += int(iv_m.sum())
                iv_1 += int((tk[:, 0] == ws)[iv_m].sum())
                iv_5 += int(((tk == ws.unsqueeze(1)).any(dim=1))[iv_m].sum())
        iv1, iv5 = iv_1 / max(1, iv_n), iv_5 / max(1, iv_n)
        print(f"[WordV3] Ep {ep:02d}/{WORD_EPOCHS} | loss={ls/max(1,ns):.4f} | dev_IV_top1={iv1:.4f} | dev_IV_top5={iv5:.4f} | unk_rate={unk_n/max(1,tot):.3f}")
        if iv1 > best_iv:
            best_iv = iv1
            torch.save({"state_dict": wm.state_dict(), "model_args": w_args, "epoch": ep, "dev_iv_top1": iv1}, OUT_DIR / "word_v3_best.pt")

    wm.load_state_dict(torch.load(OUT_DIR / "word_v3_best.pt", map_location=DEVICE, weights_only=True)["state_dict"])
    wm.eval()
    print(f"[OK] WordV3 done in {time.time()-t_w:.1f}s (best dev IV top1={best_iv:.4f})")

    # ======================
    # C. FIT SimpleNgramLM & TUNE lm_weight ON DEV ONLY
    # ======================
    lm = SimpleNgramLM(0.1, 0.3, 0.6)
    lm.fit([r["text"] for r in train_recs])

    def run_pipeline(recs):
        refs, b0_h, b1_h, b2_cands, b1_ctc_h = [], [], [], [], []
        with torch.no_grad():
            for r in recs:
                wav = lookup.get((r["speaker"], r["text"]))
                if wav is None: continue
                refs.append(r["text"])
                dur = len(wav) / float(SAMPLE_RATE)

                # B0: oracle midpoint segs
                us = r["units"]
                o_segs = [(0.5 * (us[i-1]["end"] + us[i]["start"]) if i > 0 else us[i]["start"], 0.5 * (us[i]["end"] + us[i+1]["start"]) if i < len(us)-1 else us[i]["end"]) for i in range(len(us))]
                o_fs = [ext(crop_audio(wav, s, e, SAMPLE_RATE)) for s, e in o_segs]
                o_lens = torch.tensor([f.size(0) for f in o_fs])
                o_b = torch.zeros(len(o_fs), int(o_lens.max()), N_MELS)
                for i, f in enumerate(o_fs): o_b[i, :f.size(0)] = f
                ol, _, _ = wm(o_b.to(DEVICE), o_lens)
                ol[:, unk_id] = -1e9
                b0_h.append(" ".join(i2w[int(x)] for x in ol.argmax(dim=-1).cpu()))

                # B1: 3-class predicted segments (100% NO ground truth, NO RMS heuristic!)
                pr = torch.softmax(bm(ext(wav).unsqueeze(0).to(DEVICE))[0], dim=-1).cpu().numpy()
                p_segs = decode_3class_to_segments(pr, dur)
                p_fs = [ext(crop_audio(wav, s, e, SAMPLE_RATE)) for s, e in p_segs]
                p_lens = torch.tensor([f.size(0) for f in p_fs])
                p_b = torch.zeros(len(p_fs), int(p_lens.max()), N_MELS)
                for i, f in enumerate(p_fs): p_b[i, :f.size(0)] = f
                pl, pc_lg, _ = wm(p_b.to(DEVICE), p_lens)
                pl[:, unk_id] = -1e9
                lps = torch.log_softmax(pl, dim=-1)
                vals, idxs = torch.topk(lps, k=5, dim=-1)
                b1_h.append(" ".join(i2w[int(row[0])] for row in idxs.cpu()))
                # Auxiliary CTC-only word-by-word decode (open vocabulary!)
                ctc_words = [ctc_greedy_decode(pc_lg[i, : int(p_lens[i])], i2c) for i in range(len(p_segs))]
                b1_ctc_h.append(" ".join(w for w in ctc_words if w))
                b2_cands.append(([[i2w[int(j)] for j in row] for row in idxs.cpu()], vals.cpu().tolist()))
        return refs, b0_h, b1_h, b1_ctc_h, b2_cands

    print("\nTuning lm_weight on DEV...")
    dv_refs, _, dv_b1, _, dv_cands = run_pipeline(dev_recs)
    best_lw, best_dw = 0.5, 999.0
    for lw in [0.0, 0.3, 0.45, 0.6, 0.75]:
        hyps = [" ".join(lm.decode(cw, lp, lm_w=lw)) for cw, lp in dv_cands]
        w = compute_wer_cer(dv_refs, hyps)["wer"]
        print(f"  dev lm_weight={lw:.2f} -> WER={w:.4f}")
        if w < best_dw:
            best_dw, best_lw = w, lw

    print(f"\nEvaluating OFFICIAL VIVOS TEST (lm_weight={best_lw:.2f} chosen on dev)...")
    te_refs, te_b0, te_b1, te_b1_ctc, te_cands = run_pipeline(test_recs)
    te_b2 = [" ".join(lm.decode(cw, lp, lm_w=best_lw)) for cw, lp in te_cands]

    summary = {
        "device": str(DEVICE),
        "vocab_size": len(w2i),
        "min_freq": VOCAB_MIN_FREQ,
        "best_lm_weight_from_dev": best_lw,
        "parameters": {
            "boundary_v3": count_params(bm),
            "word_v3_with_ctc": count_params(wm),
            "total_neural": count_params(bm) + count_params(wm),
        },
        "vivos_test_results": {
            "B0_oracle_bounds_word_v3": compute_wer_cer(te_refs, te_b0),
            "B1_3class_bounds_word_v3": compute_wer_cer(te_refs, te_b1),
            "B1_3class_bounds_char_CTC_only": compute_wer_cer(te_refs, te_b1_ctc),
            "B2_3class_bounds_word_v3_plus_NgramLM": compute_wer_cer(te_refs, te_b2),
        },
        "sample_outputs": [
            {"ref": te_refs[i], "B1_word": te_b1[i], "B1_char_ctc": te_b1_ctc[i], "B2_lm": te_b2[i]}
            for i in range(min(10, len(te_refs)))
        ],
    }
    with open(OUT_DIR / "v3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== VIVOS OFFICIAL TEST RESULTS (v3) ===")
    for k, v in summary["vivos_test_results"].items():
        print(f"  {k:40s}: WER={v['wer']:.4f} ({v['wer_edits']}/{v['wer_total_words']}) | CER={v['cer']:.4f}")
    print(f"[DONE] Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
