"""Chuẩn hóa văn bản tiếng Việt, quản lý vocab (từ + ký tự CTC) và tính WER/CER."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

PAD = "<PAD>"
UNK = "<UNK>"
BOS = "<BOS>"
EOS = "<EOS>"
SPECIAL_TOKENS = (PAD, UNK, BOS, EOS)
CTC_BLANK = 0

_PUNCT_RE = re.compile(r"[^\w\s]|_", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Unicode NFC -> chữ thường -> bỏ dấu câu/gạch dưới -> gom khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


class Vocab:
    """Lưu chung từ điển âm tiết (closed-set) và từ điển ký tự (char CTC, 0=blank)."""

    def __init__(self, word_to_id: Dict[str, int], char_to_id: Dict[str, int]) -> None:
        self.w2i = dict(word_to_id)
        self.i2w = {int(v): k for k, v in self.w2i.items()}
        self.c2i = dict(char_to_id)
        self.i2c = {int(v): k for k, v in self.c2i.items()}
        self.pad_id = self.w2i[PAD]
        self.unk_id = self.w2i[UNK]
        self.bos_id = self.w2i[BOS]
        self.eos_id = self.w2i[EOS]

    @property
    def num_words(self) -> int:
        return len(self.w2i)

    @property
    def num_chars(self) -> int:
        # +1 vì index 0 dành cho CTC blank
        return len(self.c2i) + 1

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 5) -> "Vocab":
        normed = [normalize_text(t) for t in texts]
        word_counts = Counter(w for t in normed for w in t.split())
        w2i = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        for w, c in sorted(word_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if c >= min_freq and w not in w2i:
                w2i[w] = len(w2i)
        chars = sorted({ch for t in normed for w in t.split() for ch in w})
        c2i = {ch: i + 1 for i, ch in enumerate(chars)}
        return cls(w2i, c2i)

    def encode_words(self, text: str) -> List[int]:
        return [self.w2i.get(w, self.unk_id) for w in normalize_text(text).split()]

    def encode_chars(self, word: str) -> List[int]:
        return [self.c2i[ch] for ch in normalize_text(word).replace(" ", "") if ch in self.c2i]

    def decode_word(self, idx: int) -> str:
        return self.i2w.get(int(idx), UNK)

    def decode_ctc(self, ids: Sequence[int]) -> str:
        """Greedy CTC decode: gộp ký tự lặp liền kề và bỏ blank (0)."""
        out: List[str] = []
        prev = CTC_BLANK
        for i in ids:
            i = int(i)
            if i != CTC_BLANK and i != prev:
                out.append(self.i2c.get(i, ""))
            prev = i
        return "".join(out)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"word_to_id": self.w2i, "char_to_id": self.c2i}
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["word_to_id"], data["char_to_id"])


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


def wer_cer(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    """Tính WER (theo âm tiết) và CER (theo ký tự không tính khoảng trắng)."""
    we = wt = ce = ct = 0
    for r, h in zip(refs, hyps):
        rn, hn = normalize_text(r), normalize_text(h)
        rw, hw = rn.split(), hn.split()
        we += levenshtein(rw, hw)
        wt += len(rw)
        rc, hc = list(rn.replace(" ", "")), list(hn.replace(" ", ""))
        ce += levenshtein(rc, hc)
        ct += len(rc)
    return {
        "wer": round(we / max(1, wt), 4),
        "wer_edits": we,
        "wer_total": wt,
        "cer": round(ce / max(1, ct), 4),
        "cer_edits": ce,
        "cer_total": ct,
    }
