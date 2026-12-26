"""Bước 5: Train Context Refiner trên các cửa sổ 1, 2, 3-5 từ và cả câu.

Lưu ý:
- Chỉ giữ những vị trí mà từ đúng nằm trong top-K để tính loss CrossEntropy cho reranker.
- Có thêm nhiễu hoán đổi ứng viên (noise_swap_prob) trong lúc train để mô hình học sửa lỗi
  kể cả khi word recognizer trên tập train đang gần đúng 100%, đồng thời vẫn giữ ví dụ sạch để học KEEP.

Chạy:
  .venv/bin/python scripts/05_train_context.py --config configs/context.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_manifest import load_jsonl, load_vocab
from src.model_boundary import count_parameters
from src.model_context import ContextRefiner
from src.pipeline import resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_context_windows(records: List[dict], window_lengths: List[int]) -> List[List[dict]]:
    """Tạo các cửa sổ n-gram (1, 2, 3, 4, 5 từ) và cả câu (0 = full utterance)."""
    windows: List[List[dict]] = []
    seen = set()
    for rec in records:
        pos = rec["positions"]
        n = len(pos)
        if n == 0:
            continue
        for wlen in window_lengths:
            if wlen == 0 or wlen >= n:
                key = (rec["id"], 0, n)
                if key not in seen:
                    seen.add(key)
                    windows.append(pos)
            else:
                for start in range(0, n - wlen + 1):
                    key = (rec["id"], start, start + wlen)
                    if key not in seen:
                        seen.add(key)
                        windows.append(pos[start : start + wlen])
    return windows


class ContextWindowDataset(Dataset):
    def __init__(self, windows: List[List[dict]], top_k: int, noise_swap_prob: float = 0.0, seed: int = 42) -> None:
        self.windows = windows
        self.top_k = top_k
        self.noise_swap_prob = noise_swap_prob
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        win = self.windows[idx]
        cand_ids = []
        cand_lps = []
        target_pos = []

        for p in win:
            ids = list(p["cand_ids"][: self.top_k])
            lps = list(p["cand_log_probs"][: self.top_k])
            tid = int(p["target_id"])

            # Giả lập lỗi nhận dạng nhẹ: hoán đổi vị trí #0 với #1 hoặc #2 và giảm điểm top-1
            if self.noise_swap_prob > 0 and len(ids) >= 2 and self.rng.random() < self.noise_swap_prob:
                swap_k = self.rng.randint(1, len(ids) - 1)
                ids[0], ids[swap_k] = ids[swap_k], ids[0]
                # Giữ điểm hơi mơ hồ để mô hình học dựa vào ngữ cảnh
                lps[0] = max(lps[0] - 0.5, lps[swap_k])
                lps[swap_k] = lps[0] - 0.2

            cand_ids.append(ids)
            cand_lps.append(lps)
            target_pos.append(ids.index(tid) if tid in ids else -100)

        return (
            torch.tensor(cand_ids, dtype=torch.long),
            torch.tensor(cand_lps, dtype=torch.float32),
            torch.tensor(target_pos, dtype=torch.long),
        )


def collate_context(batch):
    ids_list, lps_list, tgt_list = zip(*batch)
    bsz = len(batch)
    max_len = max(x.size(0) for x in ids_list)
    top_k = ids_list[0].size(1)

    ids_pad = torch.zeros(bsz, max_len, top_k, dtype=torch.long)
    lps_pad = torch.full((bsz, max_len, top_k), -10.0, dtype=torch.float32)
    tgt_pad = torch.full((bsz, max_len), -100, dtype=torch.long)
    seq_mask = torch.zeros(bsz, max_len, dtype=torch.bool)
    cand_mask = torch.zeros(bsz, max_len, top_k, dtype=torch.bool)

    for i, (ids, lps, tgt) in enumerate(zip(ids_list, lps_list, tgt_list)):
        L = ids.size(0)
        ids_pad[i, :L] = ids
        lps_pad[i, :L] = lps
        tgt_pad[i, :L] = tgt
        seq_mask[i, :L] = True
        cand_mask[i, :L] = True
    return ids_pad, lps_pad, tgt_pad, seq_mask, cand_mask


@torch.no_grad()
def evaluate_context(model: ContextRefiner, loader: DataLoader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tok = 0
    raw_ok = 0
    ref_ok = 0
    fixed = 0
    broken = 0

    for ids, lps, tgt, seq_mask, cand_mask in loader:
        ids, lps, tgt = ids.to(device), lps.to(device), tgt.to(device)
        seq_mask, cand_mask = seq_mask.to(device), cand_mask.to(device)
        scores = model(ids, lps, seq_mask, cand_mask)

        flat_scores = scores.view(-1, scores.size(-1))
        flat_tgt = tgt.view(-1)
        valid = flat_tgt != -100
        if valid.any():
            loss = criterion(flat_scores[valid], flat_tgt[valid])
            total_loss += float(loss.item()) * int(valid.sum().item())
            total_tok += int(valid.sum().item())

            preds = flat_scores[valid].argmax(dim=-1)
            gt = flat_tgt[valid]
            raw_pred = torch.zeros_like(gt)  # candidate index 0 = top-1 gốc
            r_hit = raw_pred == gt
            f_hit = preds == gt
            raw_ok += int(r_hit.sum().item())
            ref_ok += int(f_hit.sum().item())
            fixed += int((~r_hit & f_hit).sum().item())
            broken += int((r_hit & ~f_hit).sum().item())

    return {
        "loss": total_loss / max(1, total_tok),
        "raw_acc": raw_ok / max(1, total_tok),
        "refined_acc": ref_ok / max(1, total_tok),
        "fixed": fixed,
        "broken": broken,
        "n_tokens": total_tok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/context.yaml")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg.get("device", "auto"))
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    word_to_id, _ = load_vocab(ROOT / cfg["vocab_path"])
    top_k = int(cfg["top_k"])
    window_lengths = [int(w) for w in cfg["window_lengths"]]

    train_recs = load_jsonl(ROOT / cfg["candidates_train"])
    dev_recs = load_jsonl(ROOT / cfg["candidates_dev"])
    train_wins = build_context_windows(train_recs, window_lengths)
    # Dev đánh giá cả trên cửa sổ đầy đủ + ngắn (không chèn noise nhân tạo)
    dev_wins = build_context_windows(dev_recs, [0])

    train_ds = ContextWindowDataset(
        train_wins, top_k=top_k, noise_swap_prob=float(cfg.get("noise_swap_prob", 0.15)), seed=int(cfg["seed"])
    )
    dev_ds = ContextWindowDataset(dev_wins, top_k=top_k, noise_swap_prob=0.0, seed=int(cfg["seed"]))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, collate_fn=collate_context)
    dev_loader = DataLoader(dev_ds, batch_size=int(cfg["batch_size"]), shuffle=False, collate_fn=collate_context)

    model_args = {
        "vocab_size": len(word_to_id),
        "d_model": int(cfg["d_model"]),
        "n_heads": int(cfg["n_heads"]),
        "n_layers": int(cfg["n_layers"]),
        "ff_dim": int(cfg["ff_dim"]),
        "dropout": float(cfg["dropout"]),
    }
    model = ContextRefiner(**model_args).to(device)
    print(
        f"[ContextRefiner] params={count_parameters(model):,} "
        f"train_windows={len(train_ds)} dev_utts={len(dev_ds)} device={device}"
    )

    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    best_score = -1.0
    best_loss = 1e9
    bad_epochs = 0
    patience = int(cfg["early_stopping_patience"])
    t0 = time.time()
    history = []

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for ids, lps, tgt, seq_mask, cand_mask in train_loader:
            ids, lps, tgt = ids.to(device), lps.to(device), tgt.to(device)
            seq_mask, cand_mask = seq_mask.to(device), cand_mask.to(device)
            optimizer.zero_grad()
            scores = model(ids, lps, seq_mask, cand_mask)
            flat_scores = scores.view(-1, scores.size(-1))
            flat_tgt = tgt.view(-1)
            valid = flat_tgt != -100
            if not valid.any():
                continue
            loss = criterion(flat_scores[valid], flat_tgt[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            optimizer.step()
            tr_loss_sum += float(loss.item()) * int(valid.sum().item())
            tr_n += int(valid.sum().item())

        tr_loss = tr_loss_sum / max(1, tr_n)
        dev_m = evaluate_context(model, dev_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, **dev_m})
        print(
            f"Epoch {epoch:02d} | train_loss={tr_loss:.4f} | dev_loss={dev_m['loss']:.4f} "
            f"| raw={dev_m['raw_acc']:.4f} -> refined={dev_m['refined_acc']:.4f} "
            f"(fixed={dev_m['fixed']}, broken={dev_m['broken']})"
        )

        improved = (dev_m["refined_acc"] > best_score + 1e-4) or (
            abs(dev_m["refined_acc"] - best_score) <= 1e-4 and dev_m["loss"] < best_loss
        )
        if improved:
            best_score = dev_m["refined_acc"]
            best_loss = dev_m["loss"]
            bad_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_args": model_args,
                    "epoch": epoch,
                    "dev_metrics": dev_m,
                },
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    elapsed = time.time() - t0
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": round(elapsed, 2), "best_dev_acc": best_score, "history": history}, f, indent=2)
    print(f"[OK] Saved best ContextRefiner -> {out_dir / 'best.pt'} (dev acc={best_score:.4f}, {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
