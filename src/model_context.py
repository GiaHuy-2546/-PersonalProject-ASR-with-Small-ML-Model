"""Mô hình 3: Context Refiner (Transformer Encoder nhỏ chấm lại điểm top-K ứng viên).

Ý tưởng cực kỳ trực quan (dễ tự code tay lại):
- Với mỗi vị trí từ t trong chuỗi (độ dài L):
    * Word Recognizer đưa ra top-K ứng viên: cand_ids[t, 0..K-1] và log_probs[t, 0..K-1]
    * Ngoài ra ta tính entropy của phân phối top-K để báo mức độ "tự tin / phân vân"
- Ta tạo 1 vector đặc trưng đại diện cho vị trí t:
    * weighted_emb[t] = sum_k softmax(log_probs[t, k]) * word_emb(cand_ids[t, k])
    * cộng thêm thống kê score/entropy và Positional Encoding
- Đưa chuỗi L vector qua 1-2 lớp TransformerEncoder (tự nhìn ngữ cảnh ngắn và dài)
- Với mỗi ứng viên k tại vị trí t, chấm điểm:
    * score[t, k] = dot(MLP(ctx_vec[t]), word_emb(cand_ids[t, k])) + alpha * log_probs[t, k]
  (Giữ lại bias từ acoustic log_prob nên mô hình dễ học KEEP khi word model đã chắc chắn!)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ContextRefiner(nn.Module):
    """Reranker chọn lại 1 trong top-K ứng viên tại mỗi vị trí (có giữ điểm gốc)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        # Kết hợp embedding có trọng số + (max_score, margin_1_2, entropy)
        self.in_proj = nn.Linear(d_model + 3, d_model)
        self.pos_enc = PositionalEncoding(d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        # Hệ số giữ lại điểm acoustic gốc (khởi tạo 1.0 để lúc đầu không làm hỏng dự đoán đúng)
        self.acoustic_weight = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        cand_ids: torch.Tensor,
        cand_log_probs: torch.Tensor,
        seq_mask: torch.Tensor,
        cand_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        cand_ids:       (B, L, K) id của top-K từ ứng viên
        cand_log_probs: (B, L, K) log xác suất từ word recognizer
        seq_mask:       (B, L) bool (True = vị trí hợp lệ, False = padding)
        cand_mask:      (B, L, K) bool (True = ứng viên hợp lệ)
        Trả về:         scores (B, L, K)
        """
        bsz, seq_len, top_k = cand_ids.shape
        if cand_mask is None:
            cand_mask = torch.ones_like(cand_ids, dtype=torch.bool)

        masked_lp = cand_log_probs.masked_fill(~cand_mask, -1e9)
        probs = torch.softmax(masked_lp, dim=-1)  # (B, L, K)
        probs = probs * cand_mask.float()

        emb = self.word_emb(cand_ids)  # (B, L, K, D)
        weighted_emb = torch.sum(emb * probs.unsqueeze(-1), dim=2)  # (B, L, D)

        # Thống kê độ tự tin: top1 prob, margin(top1 - top2), entropy
        top1_p = probs[:, :, 0:1]
        if top_k >= 2:
            margin = top1_p - probs[:, :, 1:2]
        else:
            margin = top1_p
        entropy = -(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1, keepdim=True)
        stats = torch.cat([top1_p, margin, entropy], dim=-1)  # (B, L, 3)

        h = self.in_proj(torch.cat([weighted_emb, stats], dim=-1))
        h = self.pos_enc(h)

        # TransformerEncoder dùng src_key_padding_mask=True cho vị trí PAD
        ctx = self.encoder(h, src_key_padding_mask=~seq_mask)
        query = self.out_proj(ctx)  # (B, L, D)

        ctx_scores = torch.sum(query.unsqueeze(2) * emb, dim=-1) / math.sqrt(emb.size(-1))
        total_scores = ctx_scores + self.acoustic_weight * cand_log_probs
        total_scores = total_scores.masked_fill(~cand_mask, -1e9)
        return total_scores
