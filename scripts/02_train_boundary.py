"""Bước 2: Train Boundary Detector (dự đoán xác suất ranh giới từ trên từng frame).

Chạy:
  .venv/bin/python scripts/02_train_boundary.py --config configs/boundary.yaml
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

from src.audio_features import LogMelExtractor, load_wav_mono
from src.boundary_labels import (
    compute_boundary_metrics,
    get_internal_boundaries,
    make_boundary_targets,
    match_boundaries_one_to_one,
    pick_boundary_peaks,
)
from src.data_manifest import load_jsonl
from src.model_boundary import BoundaryDetector, count_parameters
from src.pipeline import resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BoundaryDataset(Dataset):
    def __init__(self, records: List[dict], extractor: LogMelExtractor, cfg: dict) -> None:
        self.items: List[Tuple[torch.Tensor, torch.Tensor, dict]] = []
        sr = int(cfg["sample_rate"])
        hop_ms = float(cfg["hop_length_ms"])
        tol_ms = float(cfg["tolerance_ms"])
        target_type = str(cfg["target_type"])

        for rec in records:
            audio, _ = load_wav_mono(ROOT / rec["audio"], target_sr=sr)
            feats = extractor(audio)  # (T, n_mels)
            targets = make_boundary_targets(
                num_frames=feats.size(0),
                units=rec["units"],
                hop_length_ms=hop_ms,
                tolerance_ms=tol_ms,
                target_type=target_type,
            )
            self.items.append((feats, torch.from_numpy(targets), rec))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate_boundary(batch):
    feats_list, targets_list, recs = zip(*batch)
    lengths = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
    max_len = int(lengths.max().item())
    n_mels = feats_list[0].size(1)

    feats_pad = torch.zeros(len(batch), max_len, n_mels, dtype=torch.float32)
    targets_pad = torch.zeros(len(batch), max_len, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, (f, t) in enumerate(zip(feats_list, targets_list)):
        L = f.size(0)
        feats_pad[i, :L] = f
        targets_pad[i, :L] = t
        mask[i, :L] = True
    return feats_pad, targets_pad, lengths, mask, list(recs)


@torch.no_grad()
def evaluate_boundary(model: BoundaryDetector, loader: DataLoader, criterion, device, cfg: dict):
    model.eval()
    total_loss = 0.0
    total_frames = 0
    tp = fp = fn = 0
    errors: List[float] = []

    for feats, targets, lengths, mask, recs in loader:
        feats = feats.to(device)
        targets = targets.to(device)
        mask = mask.to(device)
        logits = model(feats, lengths)
        raw_loss = criterion(logits, targets)
        masked_loss = (raw_loss * mask.float()).sum()
        total_loss += float(masked_loss.item())
        total_frames += int(mask.sum().item())

        probs_batch = torch.sigmoid(logits).cpu().numpy()
        for i, rec in enumerate(recs):
            L = int(lengths[i].item())
            preds = pick_boundary_peaks(
                probs_batch[i, :L],
                hop_length_ms=float(cfg["hop_length_ms"]),
                threshold=float(cfg["threshold"]),
                min_spacing_ms=float(cfg["min_spacing_ms"]),
                smooth_frames=int(cfg["smooth_frames"]),
            )
            refs = get_internal_boundaries(rec["units"])
            tpi, fpi, fni, errs = match_boundaries_one_to_one(preds, refs, tolerance_ms=50.0)
            tp += tpi
            fp += fpi
            fn += fni
            errors.extend(errs)

    avg_loss = total_loss / max(1, total_frames)
    metrics = compute_boundary_metrics(tp, fp, fn, errors)
    metrics["loss"] = avg_loss
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/boundary.yaml")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg["seed"]))
    device = resolve_device(cfg.get("device", "auto"))
    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    extractor = LogMelExtractor(
        sample_rate=int(cfg["sample_rate"]),
        n_mels=int(cfg["n_mels"]),
        win_length_ms=float(cfg["win_length_ms"]),
        hop_length_ms=float(cfg["hop_length_ms"]),
    )

    train_recs = load_jsonl(ROOT / cfg["manifest_train"])
    dev_recs = load_jsonl(ROOT / cfg["manifest_dev"])
    train_ds = BoundaryDataset(train_recs, extractor, cfg)
    dev_ds = BoundaryDataset(dev_recs, extractor, cfg)

    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, collate_fn=collate_boundary)
    dev_loader = DataLoader(dev_ds, batch_size=int(cfg["batch_size"]), shuffle=False, collate_fn=collate_boundary)

    model_args = {
        "n_mels": int(cfg["n_mels"]),
        "cnn_channels": int(cfg["cnn_channels"]),
        "gru_hidden": int(cfg["gru_hidden"]),
        "dropout": float(cfg["dropout"]),
    }
    model = BoundaryDetector(**model_args).to(device)
    print(f"[BoundaryDetector] params={count_parameters(model):,} device={device}")

    pos_weight = torch.tensor([float(cfg.get("pos_weight", 3.0))], device=device)
    criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    best_f1 = -1.0
    best_loss = 1e9
    patience = int(cfg["early_stopping_patience"])
    bad_epochs = 0
    t0 = time.time()
    history = []

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_frames = 0
        for feats, targets, lengths, mask, _recs in train_loader:
            feats = feats.to(device)
            targets = targets.to(device)
            mask = mask.to(device)
            optimizer.zero_grad()
            logits = model(feats, lengths)
            loss = (criterion(logits, targets) * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            optimizer.step()
            tr_loss_sum += float(loss.item()) * int(mask.sum().item())
            tr_frames += int(mask.sum().item())

        tr_loss = tr_loss_sum / max(1, tr_frames)
        dev_m = evaluate_boundary(model, dev_loader, criterion, device, cfg)
        history.append({"epoch": epoch, "train_loss": tr_loss, **dev_m})
        print(
            f"Epoch {epoch:02d} | train_loss={tr_loss:.4f} | dev_loss={dev_m['loss']:.4f} "
            f"| dev_F1@50ms={dev_m['f1']:.4f} (P={dev_m['precision']:.3f}, R={dev_m['recall']:.3f}, MAE={dev_m['mean_abs_error_ms']:.1f}ms)"
        )

        improved = (dev_m["f1"] > best_f1 + 1e-4) or (
            abs(dev_m["f1"] - best_f1) <= 1e-4 and dev_m["loss"] < best_loss
        )
        if improved:
            best_f1 = dev_m["f1"]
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
        json.dump({"elapsed_sec": round(elapsed, 2), "best_f1": best_f1, "history": history}, f, indent=2)
    print(f"[OK] Saved best BoundaryDetector -> {out_dir / 'best.pt'} (dev F1@50ms={best_f1:.4f}, {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
