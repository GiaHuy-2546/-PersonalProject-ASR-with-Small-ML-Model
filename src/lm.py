"""Mô hình ngôn ngữ n-gram nội suy (unigram/bigram/trigram) + beam search ngắn."""

from __future__ import annotations

import math
from collections import Counter
from typing import List, Sequence, Tuple

from .text import BOS, EOS, normalize_text


class SimpleNgramLM:
    """LM thống kê gọn nhẹ: P = l1*P1 + l2*P2 + l3*P3, chạy siêu nhanh trên CPU."""

    def __init__(self, l1: float = 0.1, l2: float = 0.3, l3: float = 0.6) -> None:
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.uni: Counter[str] = Counter()
        self.bi: Counter[Tuple[str, str]] = Counter()
        self.tri: Counter[Tuple[str, str, str]] = Counter()
        self.total = 0
        self.vocab_size = 1

    def fit(self, sentences: Sequence[str]) -> None:
        for sent in sentences:
            toks = normalize_text(sent).split()
            if not toks:
                continue
            seq = [BOS, BOS] + toks + [EOS]
            for i in range(2, len(seq)):
                w2, w1, w0 = seq[i - 2], seq[i - 1], seq[i]
                self.uni[w0] += 1
                self.bi[(w1, w0)] += 1
                self.tri[(w2, w1, w0)] += 1
                self.total += 1
        self.vocab_size = max(1, len(self.uni))

    def log_prob(self, w2: str, w1: str, w0: str) -> float:
        p1 = (self.uni[w0] + 1.0) / (self.total + self.vocab_size)
        bi_denom = self.uni[w1] if w1 != BOS else len(self.bi)
        p2 = (self.bi[(w1, w0)] / bi_denom) if bi_denom > 0 else p1
        tri_denom = self.bi[(w2, w1)]
        p3 = (self.tri[(w2, w1, w0)] / tri_denom) if tri_denom > 0 else p2
        p = self.l1 * p1 + self.l2 * p2 + self.l3 * p3
        return math.log(max(p, 1e-12))

    def decode_top_k(
        self,
        cand_words: Sequence[Sequence[str]],
        cand_log_probs: Sequence[Sequence[float]],
        lm_weight: float = 0.45,
        beam_size: int = 8,
    ) -> List[str]:
        """Beam search trên top-K ứng viên từng vị trí: score = acoustic + lm_weight * lm."""
        if not cand_words:
            return []

        beam: List[Tuple[float, str, str, List[str]]] = [(0.0, BOS, BOS, [])]
        for words, lps in zip(cand_words, cand_log_probs):
            next_beam: List[Tuple[float, str, str, List[str]]] = []
            for score, w2, w1, path in beam:
                for w, ac_lp in zip(words, lps):
                    next_beam.append((score + ac_lp + lm_weight * self.log_prob(w2, w1, w), w1, w, path + [w]))
            next_beam.sort(key=lambda x: -x[0])
            beam = next_beam[:beam_size]

        best = max(beam, key=lambda x: x[0] + lm_weight * self.log_prob(x[1], x[2], EOS))
        return best[3]
