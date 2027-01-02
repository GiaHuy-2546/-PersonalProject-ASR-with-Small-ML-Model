"""Kiến trúc lõi MiniASR (Shared Encoder + Segment Pooling):
- Audio 16kHz -> Log-Mel (B, T, 80) -> SharedEncoder (B, T, D)
  ├── Boundary Head: dự đoán 3 lớp mỗi frame (0=silence, 1=inside_word, 2=boundary)
  └── Segment Pool (AttentivePool) trên từng đoạn h[f0:f1]
        ├── Word Head: phân loại âm tiết (closed-set vocab)
        └── Char CTC Head: đánh vần ký tự (open-vocab, index 0=blank)
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn


class ResConvBlock(nn.Module):
    """Khối Residual Conv1d học mẫu âm thanh cục bộ theo thời gian."""

    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class AttentivePool(nn.Module):
    """Gộp 1 đoạn (L, D) -> 1 vector (D,) bằng trọng số học được (softmax)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (L, D)
        weights = torch.softmax(self.score(x).squeeze(-1), dim=0)  # (L,)
        return torch.sum(x * weights.unsqueeze(-1), dim=0)  # (D,)


class SharedEncoder(nn.Module):
    """Biến Log-Mel (B, T, n_mels) -> đặc trưng có ngữ cảnh (B, T, gru_hidden*2)."""

    def __init__(
        self,
        n_mels: int = 80,
        cnn_channels: int = 128,
        gru_hidden: int = 192,
        gru_layers: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, cnn_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels),
            nn.SiLU(),
        )
        self.res1 = ResConvBlock(cnn_channels, kernel_size=5, dropout=dropout)
        self.res2 = ResConvBlock(cnn_channels, kernel_size=5, dropout=dropout)
        self.gru = nn.GRU(
            cnn_channels,
            gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.out_dim = gru_hidden * 2

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        # feats: (B, T, n_mels)
        x = self.stem(feats.transpose(1, 2))      # (B, C, T)
        x = self.res2(self.res1(x)).transpose(1, 2)  # (B, T, C)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = nn.utils.rnn.pad_packed_sequence(
                self.gru(packed)[0], batch_first=True, total_length=feats.size(1)
            )
        else:
            out, _ = self.gru(x)
        return out  # (B, T, out_dim)


class MiniASR(nn.Module):
    """Mô hình thống nhất word-centric: 1 Encoder + Boundary Head + Word/CTC Heads."""

    def __init__(
        self,
        num_words: int,
        num_chars: int,
        n_mels: int = 80,
        cnn_channels: int = 128,
        gru_hidden: int = 192,
        gru_layers: int = 3,
        embed_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = SharedEncoder(
            n_mels=n_mels,
            cnn_channels=cnn_channels,
            gru_hidden=gru_hidden,
            gru_layers=gru_layers,
            dropout=dropout,
        )
        d = self.encoder.out_dim
        self.boundary_head = nn.Linear(d, 3)  # 0=silence, 1=inside_word, 2=boundary
        self.pool = AttentivePool(d)
        self.proj = nn.Sequential(
            nn.Linear(d, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.word_head = nn.Linear(embed_dim, num_words)
        self.char_ctc_head = nn.Linear(d, num_chars)

    def encode(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Chạy 1 lần cho cả câu: trả về hidden (B, T, D) và boundary_logits (B, T, 3)."""
        h = self.encoder(feats, lengths)
        b_logits = self.boundary_head(h)
        return h, b_logits

    def classify_segments(
        self,
        hidden: torch.Tensor,
        batch_segments: Sequence[Sequence[Tuple[int, int]]],
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Pool từng đoạn frame [f0, f1) trên `hidden` (B, T, D).

        Trả về:
        - word_logits: (total_segs, num_words)
        - ctc_logits_list: list dài `total_segs`, mỗi phần tử shape (seg_len, num_chars)
        """
        t_max = hidden.size(1)
        pooled: List[torch.Tensor] = []
        ctc_list: List[torch.Tensor] = []

        for b_idx, segs in enumerate(batch_segments):
            for f0, f1 in segs:
                s = max(0, min(int(f0), t_max - 1))
                e = max(s + 1, min(int(f1), t_max))
                seg_h = hidden[b_idx, s:e]  # (L, D)
                pooled.append(self.pool(seg_h))
                ctc_list.append(self.char_ctc_head(seg_h))

        if not pooled:
            empty = hidden.new_zeros((0, self.word_head.out_features))
            return empty, []

        emb = self.proj(torch.stack(pooled, dim=0))  # (N_segs, embed_dim)
        return self.word_head(emb), ctc_list

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
