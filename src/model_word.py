"""Mô hình 2: Word Recognizer (nhận dạng 1 đoạn âm thanh thành từ / âm tiết).

Kiến trúc:
  log-Mel của 1 đoạn từ (B, T, n_mels)
    -> SmallConvFrontend (3 khối Conv1d)
    -> 1 lớp BiGRU
    -> Masked Mean Pooling hoặc Attentive Pooling -> vector nhúng (B, 2*H)
    -> Linear projection -> embedding (B, embed_dim)
    -> Classifier -> logits (B, vocab_size)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .model_boundary import SmallConvFrontend


class MaskedMeanPool(nn.Module):
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), mask: (B, T) bool (True = frame hợp lệ)
        weights = mask.unsqueeze(-1).float()
        summed = (x * weights).sum(dim=1)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return summed / denom


class AttentivePool(nn.Module):
    """Tự học frame nào trong đoạn từ chứa thông tin quan trọng nhất (bỏ qua lặng ở rìa)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), mask: (B, T) bool
        logits = self.score(x).squeeze(-1)  # (B, T)
        logits = logits.masked_fill(~mask, -1e9)
        attn = torch.softmax(logits, dim=1)  # (B, T)
        return torch.sum(x * attn.unsqueeze(-1), dim=1)


class WordRecognizer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 40,
        cnn_channels: int = 32,
        gru_hidden: int = 48,
        gru_layers: int = 1,
        embed_dim: int = 64,
        pooling: str = "attentive",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.frontend = SmallConvFrontend(in_dim=n_mels, channels=cnn_channels, dropout=dropout)
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        feat_dim = gru_hidden * 2
        if pooling == "mean":
            self.pool: nn.Module = MaskedMeanPool()
        elif pooling == "attentive":
            self.pool = AttentivePool(feat_dim)
        else:
            raise ValueError(f"Unsupported pooling: {pooling!r}")

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embed_dim, vocab_size)

    def forward(
        self, feats: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trả về (logits (B, vocab_size), embeddings (B, embed_dim))."""
        bsz, max_len, _ = feats.shape
        if lengths is not None:
            mask = torch.arange(max_len, device=feats.device).unsqueeze(0) < lengths.unsqueeze(1)
        else:
            mask = torch.ones((bsz, max_len), dtype=torch.bool, device=feats.device)

        h = self.frontend(feats)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=max_len
            )
        else:
            out, _ = self.gru(h)

        pooled = self.pool(out, mask)
        emb = self.proj(pooled)
        logits = self.classifier(emb)
        return logits, emb
