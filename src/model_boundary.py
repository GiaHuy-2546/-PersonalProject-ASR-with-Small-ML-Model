"""Mô hình 1: Boundary Detector (phát hiện xác suất ranh giới từ theo từng frame).

Kiến trúc đơn giản, dễ đọc (mỗi khối rõ ràng):
  log-Mel (B, T, n_mels)
    -> 3 khối Conv1d + BatchNorm + ReLU (bắt biến đổi phổ cục bộ giữa 2 âm tiết)
    -> 1 lớp BiGRU (nhìn ngữ cảnh trái & phải offline)
    -> Linear -> 1 logit mỗi frame (B, T)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallConvFrontend(nn.Module):
    """Frontend CNN 1D dùng chung về ý tưởng cho Boundary & Word model."""

    def __init__(self, in_dim: int = 40, channels: int = 32, dropout: float = 0.1) -> None:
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
        # x: (B, T, F) -> Conv1d cần (B, F, T)
        h = self.net(x.transpose(1, 2))
        return h.transpose(1, 2)  # (B, T, C)


class BoundaryDetector(nn.Module):
    """Dự đoán logit ranh giới (chưa qua sigmoid) cho từng frame."""

    def __init__(
        self,
        n_mels: int = 40,
        cnn_channels: int = 32,
        gru_hidden: int = 48,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.frontend = SmallConvFrontend(in_dim=n_mels, channels=cnn_channels, dropout=dropout)
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(gru_hidden * 2, 1)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """
        feats: (B, T, n_mels)
        lengths: (B,) độ dài thực tế mỗi mẫu (để pack_padded_sequence nếu có).
        Trả về: logits (B, T)
        """
        h = self.frontend(feats)  # (B, T, C)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True, total_length=feats.size(1)
            )
        else:
            out, _ = self.gru(h)
        logits = self.head(out).squeeze(-1)  # (B, T)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
