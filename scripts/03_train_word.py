"""Bước 3: Train Word Recognizer (Stage A: isolated words -> Stage B: trộn continuous crops).

Chạy:
  .venv/bin/python scripts/03_train_word.py --config configs/word.yaml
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

from src.audio_features import LogMelExtractor, crop_audio, load_wav_mono
from src.data_manifest import UNK_TOKEN, load_jsonl, load_vocab
from src.model_boundary import count_parameters
from src.model_word import WordRecognizer
from src.pipeline import resolve_device
from src.text_utils import normalize_vietnamese


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class WordSegmentDataset(Dataset):
    """Tạo dataset từ manifest isolated (toàn bộ file) hoặc continuous (cắt từng unit)."""

    def __init__(
        self,
        records: List[dict],
        word_to_id: dict,
        extractor: LogMelExtractor,
        sample_rate: int,
        pad_ms: float = 30.0,
        crop_from_units: bool = False,
        augment_noise: bool = False,
    ) -> None:
        self.items: List[Tuple[torch.Tensor, int]] = []
        self.augment_noise = augment_noise
        unk_id = word_to_id[UNK_TOKEN]

        for rec in records:
            audio, _ = load_wav_mono(ROOT / rec["audio"], target_sr=sample_rate)
            if crop_from_units and rec.get("units"):
                for u in rec["units"]:
                    seg = crop_audio(audio, u["start"], u["end"], sample_rate=sample_rate, pad_ms=pad_ms)
                    feats = extractor(seg)
                    wid = word_to_id.get(normalize_vietnamese(u["text"]), unk_id)
                    self.items.append((feats, wid))
            else:
                feats = extractor(audio)
                wid = word_to_id.get(normalize_vietnamese(rec["text"]), unk_id)
                self.items.append((feats, wid))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        feats, wid = self.items[idx]
        if self.augment_noise:
            feats = feats + torch.randn_like(feats) * 0.05
        return feats, wid


def collate_word(batch):
    feats_list, label_list = zip(*batch)
    lengths = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
    max_len = int(lengths.max().item())
    n_mels = feats_list[0].size(1)

    feats_pad = torch.zeros(len(batch), max_len, n_mels, dtype=torch.float32)
    for i, f in enumerate(feats_list):
        feats_pad[i, : f.size(0)] = f
    labels = torch.tensor(label_list, dtype=torch.long)
    return feats_pad, lengths, labels


@torch.no_grad()
def evaluate_word(model: WordRecognizer, loader: DataLoader, criterion, device, top_k: int = 5):
    model.eval()
    total_loss = 0.0
    total = 0
    correct1 = 0
    correctk = 0
    for feats, lengths, labels in loader:
        feats = feats.to(device)
        labels = labels.to(device)
        logits, _ = model(feats, lengths)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        total += labels.size(0)

        preds1 = logits.argmax(dim=-1)
        correct1 += int((preds1 == labels).sum().item())
        k = min(top_k, logits.size(-1))
        topk_idx = logits.topk(k=k, dim=-1).indices
        correctk += int((topk_idx == labels.unsqueeze(1)).any(dim=1).sum().item())

    return {
        "loss": total_loss / max(1, total),
        "top1_acc": correct1 / max(1, total),
        "topk_acc": correctk / max(1, total),
        "n_samples": total,
    }


def run_stage(
    stage_name: str,
    model: WordRecognizer,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    criterion,
    optimizer,
    device,
    epochs: int,
    grad_clip: float,
    patience: int,
    out_dir: Path,
    model_args: dict,
    best_acc_ref: list,
    history: list,
) -> None:
    bad_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for feats, lengths, labels in train_loader:
            feats = feats.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits, _ = model(feats, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * labels.size(0)
            tr_n += labels.size(0)

        tr_loss = tr_loss_sum / max(1, tr_n)
        dev_m = evaluate_word(model, dev_loader, criterion, device)
        history.append({"stage": stage_name, "epoch": epoch, "train_loss": tr_loss, **dev_m})
        print(
            f"[{stage_name}] Epoch {epoch:02d} | train_loss={tr_loss:.4f} | "
            f"dev_loss={dev_m['loss']:.4f} | top1={dev_m['top1_acc']:.4f} | top5={dev_m['topk_acc']:.4f}"
        )

        if dev_m["top1_acc"] >= best_acc_ref[0]:
            best_acc_ref[0] = dev_m["top1_acc"]
            bad_epochs = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_args": model_args,
                    "stage": stage_name,
                    "epoch": epoch,
                    "dev_metrics": dev_m,
                },
                out_dir / "best.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{stage_name}] Early stopping at epoch {epoch}.")
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/word.yaml")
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
    sr = int(cfg["sample_rate"])
    extractor = LogMelExtractor(
        sample_rate=sr,
        n_mels=int(cfg["n_mels"]),
        win_length_ms=float(cfg["win_length_ms"]),
        hop_length_ms=float(cfg["hop_length_ms"]),
    )

    use_iso = bool(cfg.get("use_isolated_pretrain", True))
    iso_path = cfg.get("manifest_isolated")
    iso_recs = load_jsonl(ROOT / iso_path) if (use_iso and iso_path) else []
    train_recs = load_jsonl(ROOT / cfg["manifest_train"])
    dev_recs = load_jsonl(ROOT / cfg["manifest_dev"])

    iso_ds = WordSegmentDataset(iso_recs, word_to_id, extractor, sr, crop_from_units=False, augment_noise=True) if iso_recs else None
    cont_ds = WordSegmentDataset(train_recs, word_to_id, extractor, sr, crop_from_units=True, augment_noise=True)
    dev_ds = WordSegmentDataset(dev_recs, word_to_id, extractor, sr, crop_from_units=True, augment_noise=False)

    model_args = {
        "vocab_size": len(word_to_id),
        "n_mels": int(cfg["n_mels"]),
        "cnn_channels": int(cfg["cnn_channels"]),
        "gru_hidden": int(cfg["gru_hidden"]),
        "embed_dim": int(cfg["embed_dim"]),
        "pooling": str(cfg["pooling"]),
        "dropout": float(cfg["dropout"]),
    }
    model = WordRecognizer(**model_args).to(device)
    print(
        f"[WordRecognizer] params={count_parameters(model):,} vocab={len(word_to_id)} "
        f"iso={len(iso_ds) if iso_ds else 0} cont={len(cont_ds)} dev={len(dev_ds)} device={device}"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    batch_size = int(cfg["batch_size"])
    grad_clip = float(cfg["grad_clip"])
    patience = int(cfg["early_stopping_patience"])
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_word)

    t0 = time.time()
    best_acc_ref = [-1.0]
    history = []

    if use_iso and iso_ds is not None:
        # Stage A: Pretrain trên từ đơn (isolated words)
        iso_loader = DataLoader(iso_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_word)
        opt_a = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
        run_stage(
            "StageA-Isolated", model, iso_loader, dev_loader, criterion, opt_a,
            device, int(cfg["epochs_stage_a"]), grad_clip, patience, out_dir,
            model_args, best_acc_ref, history,
        )

    # Stage B: Fine-tune trên đoạn cắt từ câu liên tục (+ từ đơn nếu có)
    mix_items = list(cont_ds.items) + (list(iso_ds.items) if iso_ds is not None else [])
    mix_ds = Dataset  # placeholder typing
    class _MixDS(Dataset):
        def __len__(self): return len(mix_items)
        def __getitem__(self, i):
            f, y = mix_items[i]
            return f + torch.randn_like(f) * 0.03, y

    mix_loader = DataLoader(_MixDS(), batch_size=batch_size, shuffle=True, collate_fn=collate_word)
    opt_b = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr_stage_b"]))
    run_stage(
        "StageB-Mixed", model, mix_loader, dev_loader, criterion, opt_b,
        device, int(cfg["epochs_stage_b"]), grad_clip, patience, out_dir,
        model_args, best_acc_ref, history,
    )

    elapsed = time.time() - t0
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": round(elapsed, 2), "best_dev_top1": best_acc_ref[0], "history": history}, f, indent=2)
    print(f"[OK] Saved best WordRecognizer -> {out_dir / 'best.pt'} (dev top1={best_acc_ref[0]:.4f}, {elapsed:.1f}s)")


if __name__ == "__main__":
    main()
