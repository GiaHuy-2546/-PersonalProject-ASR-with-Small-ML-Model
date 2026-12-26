"""Kiến trúc MiniASR v3 (dùng chung cho train, eval và demo local):
- BoundaryDetectorV3: 3-class frame head (0=silence, 1=inside_word, 2=boundary)
- WordRecognizerV3: CNN + 2-layer BiGRU + AttentivePool + closed-set head + aux char CTC head
- decode_3class_to_segments: tách từng âm tiết sạch (bỏ silence đầu/cuối/rìa không cần RMS)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .model_boundary import SmallConvFrontend
from .model_word import AttentivePool


class BoundaryDetectorV3(nn.Module):
    """Dự đoán 3 lớp mỗi frame: 0=silence, 1=inside_word, 2=boundary."""

    def __init__(
        self,
        n_mels: int = 40,
        cnn_channels: int = 64,
        gru_hidden: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(
            cnn_channels, gru_hidden, num_layers=1, batch_first=True, bidirectional=True
        )
        self.head = nn.Linear(gru_hidden * 2, 3)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.frontend(feats)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = nn.utils.rnn.pad_packed_sequence(
                self.gru(pk)[0], batch_first=True, total_length=feats.size(1)
            )
        else:
            out, _ = self.gru(h)
        return self.head(out)  # (B, T, 3)


class WordRecognizerV3(nn.Module):
    """Nhận dạng từng âm tiết với 2 đầu ra:
    - classifier: phân loại đóng (closed-set vocab)
    - char_ctc:   đánh vần ký tự tiếng Việt (open-vocab fallback, index 0 = CTC blank)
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
    ) -> None:
        super().__init__()
        self.frontend = SmallConvFrontend(n_mels, cnn_channels, dropout)
        self.gru = nn.GRU(
            cnn_channels,
            gru_hidden,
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
        self.char_ctc = nn.Linear(feat_dim, char_vocab_size)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        bsz, ml, _ = feats.shape
        if lengths is not None:
            mask = (
                torch.arange(ml, device=feats.device).unsqueeze(0)
                < lengths.to(feats.device).unsqueeze(1)
            )
        else:
            mask = torch.ones((bsz, ml), dtype=torch.bool, device=feats.device)

        h = self.frontend(feats)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = nn.utils.rnn.pad_packed_sequence(
                self.gru(pk)[0], batch_first=True, total_length=ml
            )
        else:
            out, _ = self.gru(h)
        emb = self.proj(self.pool(out, mask))
        return self.classifier(emb), self.char_ctc(out), emb


def decode_3class_to_segments(
    probs: np.ndarray,
    duration_sec: float,
    hop_ms: float = 10.0,
    min_sp_ms: float = 110.0,
    bound_thr: float = 0.35,
    sil_thr: float = 0.55,
    max_segment_sec: float = 0.85,
) -> List[Tuple[float, float]]:
    """Tách đoạn từ chỉ dựa trên xác suất 3 lớp (silence / inside_word / boundary).
    Có chặn `max_segment_sec` để tránh nuốt 5-8s tiếng nền/nói chậm thành 1 âm tiết duy nhất.
    """
    num_frames = probs.shape[0]
    if num_frames == 0:
        return []
    p_sil = probs[:, 0]
    p_b = probs[:, 2]

    active = np.where(p_sil < sil_thr)[0]
    if len(active) == 0:
        return [(0.0, duration_sec)]
    hop_s = hop_ms / 1000.0
    s_speech = max(0.0, int(active[0]) * hop_s)
    e_speech = min(duration_sec, (int(active[-1]) + 1) * hop_s)

    kernel = np.ones(3, dtype=np.float32) / 3.0
    sm = np.convolve(np.pad(p_b, (1, 1), mode="edge"), kernel, mode="valid")[:num_frames]
    min_sp = max(1, int(round(min_sp_ms / hop_ms)))
    cands = [
        (i, float(sm[i]))
        for i in range(1, num_frames - 1)
        if sm[i] >= bound_thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]
    ]
    cands.sort(key=lambda x: -x[1])
    sel: List[int] = []
    for i, _ in cands:
        t = i * hop_s
        if s_speech + 0.05 < t < e_speech - 0.05 and all(abs(i - s) >= min_sp for s in sel):
            sel.append(i)
    sel.sort()
    pts = [s_speech] + [i * hop_s for i in sel] + [e_speech]

    segs: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if (b - a) < 0.07 and segs:
            segs[-1] = (segs[-1][0], b)
            continue
        fa = max(0, int(round(a / hop_s)))
        fb = min(num_frames, int(round(b / hop_s)))
        act_sub = np.where(p_sil[fa:fb] < sil_thr)[0]
        if len(act_sub) >= 2:
            a2 = max(a, (fa + int(act_sub[0])) * hop_s)
            b2 = min(b, (fa + int(act_sub[-1]) + 1) * hop_s)
            if (b2 - a2) >= 0.05:
                a, b = a2, b2
        # Nếu 1 đoạn vẫn quá dài (nói chậm + tiếng nền), tách tại frame p_sil hoặc p_b cao nhất
        while (b - a) > max_segment_sec:
            fa = max(0, int(round((a + 0.15) / hop_s)))
            fb = min(num_frames, int(round((a + max_segment_sec) / hop_s)))
            if fb <= fa + 1:
                break
            score = p_sil[fa:fb] + sm[fa:fb]
            split_i = fa + int(np.argmax(score))
            split_t = split_i * hop_s
            segs.append((a, split_t))
            a = split_t
        if (b - a) >= 0.05:
            segs.append((a, b))
    return segs


def ctc_greedy_decode(char_logits: torch.Tensor, id_to_char: Dict[int, str]) -> str:
    ids = char_logits.argmax(dim=-1).cpu().tolist()
    out: List[str] = []
    prev = 0
    for i in ids:
        if i != 0 and i != prev:
            out.append(id_to_char.get(i, ""))
        prev = i
    return "".join(out)
