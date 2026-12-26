"""Kiến trúc MiniASR v4 (64-Mel, Residual Conv1d + 3-layer BiGRU, ~3.15M params)."""

from __future__ import annotations

import torch
import torch.nn as nn

from .model_v3 import AttentivePool


class ResConvBlock(nn.Module):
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


class BoundaryDetectorV4(nn.Module):
    """3-class frame detector (0=silence, 1=inside_word, 2=boundary) trên 64-Mel."""

    def __init__(
        self,
        n_mels: int = 64,
        cnn_channels: int = 64,
        gru_hidden: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_mels, cnn_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
        )
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Linear(gru_hidden * 2, 3)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        h = self.net(feats.transpose(1, 2)).transpose(1, 2)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=feats.size(1))
        else:
            out, _ = self.gru(h)
        return self.head(out)


class WordRecognizerV4(nn.Module):
    """Word-by-word recognizer đa dataset (ResConv + 3×BiGRU + AttentivePool + Aux Char CTC)."""

    def __init__(
        self,
        vocab_size: int,
        char_vocab_size: int,
        n_mels: int = 64,
        cnn_channels: int = 128,
        gru_hidden: int = 192,
        gru_layers: int = 3,
        embed_dim: int = 256,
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
        feat_dim = gru_hidden * 2
        self.pool = AttentivePool(feat_dim)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(embed_dim, vocab_size)
        self.char_ctc = nn.Linear(feat_dim, char_vocab_size)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor | None = None):
        bsz, ml, _ = feats.shape
        if lengths is not None:
            mask = torch.arange(ml, device=feats.device).unsqueeze(0) < lengths.to(feats.device).unsqueeze(1)
        else:
            mask = torch.ones((bsz, ml), dtype=torch.bool, device=feats.device)

        x = self.stem(feats.transpose(1, 2))
        x = self.res2(self.res1(x)).transpose(1, 2)
        if lengths is not None:
            pk = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=ml)
        else:
            out, _ = self.gru(x)
        emb = self.proj(self.pool(out, mask))
        return self.classifier(emb), self.char_ctc(out), emb
