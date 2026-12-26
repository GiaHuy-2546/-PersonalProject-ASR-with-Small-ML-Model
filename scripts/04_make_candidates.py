"""Bước 4: Sinh top-K ứng viên từ mô hình Word Recognizer đã đóng băng.

Dữ liệu này là đầu vào cho Context Refiner (05_train_context.py) — đảm bảo
Context Refiner học sửa lỗi THỰC TẾ của Word Recognizer (không chỉ ground truth sạch).

Chạy:
  .venv/bin/python scripts/04_make_candidates.py --config configs/candidates.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio, load_wav_mono
from src.data_manifest import UNK_TOKEN, load_jsonl, load_vocab, save_jsonl
from src.model_word import WordRecognizer
from src.pipeline import resolve_device
from src.text_utils import normalize_vietnamese


@torch.no_grad()
def generate_for_split(
    records: List[dict],
    model: WordRecognizer,
    extractor: LogMelExtractor,
    word_to_id: dict,
    id_to_word: dict,
    cfg: dict,
    device: torch.device,
) -> tuple[List[dict], dict]:
    sr = int(cfg["sample_rate"])
    pad_ms = float(cfg["crop_pad_ms"])
    top_k = int(cfg["top_k"])
    unk_id = word_to_id[UNK_TOKEN]

    out_records: List[dict] = []
    total_words = 0
    top1_hit = 0
    topk_hit = 0

    for rec in records:
        audio, _ = load_wav_mono(ROOT / rec["audio"], target_sr=sr)
        positions = []
        for u in rec["units"]:
            seg = crop_audio(audio, u["start"], u["end"], sample_rate=sr, pad_ms=pad_ms)
            feats = extractor(seg).unsqueeze(0).to(device)
            logits, _ = model(feats)
            log_probs = torch.log_softmax(logits[0], dim=-1)
            k = min(top_k, log_probs.numel())
            vals, idxs = torch.topk(log_probs, k=k)
            cand_ids = [int(i) for i in idxs.cpu().tolist()]
            cand_lps = [round(float(v), 5) for v in vals.cpu().tolist()]
            cand_words = [id_to_word.get(i, UNK_TOKEN) for i in cand_ids]

            target_word = normalize_vietnamese(u["text"])
            target_id = word_to_id.get(target_word, unk_id)
            total_words += 1
            if cand_ids[0] == target_id:
                top1_hit += 1
            if target_id in cand_ids:
                topk_hit += 1

            positions.append(
                {
                    "start": u["start"],
                    "end": u["end"],
                    "target_word": target_word,
                    "target_id": target_id,
                    "cand_ids": cand_ids,
                    "cand_words": cand_words,
                    "cand_log_probs": cand_lps,
                }
            )

        out_records.append(
            {
                "id": rec["id"],
                "speaker": rec.get("speaker"),
                "split": rec.get("split"),
                "text": rec["text"],
                "positions": positions,
            }
        )

    stats = {
        "n_utterances": len(records),
        "n_words": total_words,
        "top1_acc": top1_hit / max(1, total_words),
        "oracle_topk_acc": topk_hit / max(1, total_words),
        "missing_from_topk": 1.0 - (topk_hit / max(1, total_words)),
    }
    return out_records, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/candidates.yaml")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(cfg.get("device", "auto"))
    word_to_id, id_to_word = load_vocab(ROOT / cfg["vocab_path"])
    extractor = LogMelExtractor(
        sample_rate=int(cfg["sample_rate"]),
        n_mels=int(cfg["n_mels"]),
        win_length_ms=float(cfg["win_length_ms"]),
        hop_length_ms=float(cfg["hop_length_ms"]),
    )

    ckpt = torch.load(ROOT / cfg["word_checkpoint"], map_location=device, weights_only=True)
    model = WordRecognizer(**ckpt["model_args"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    out_dir = ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, key in [("train", "manifest_train"), ("dev", "manifest_dev"), ("test", "manifest_test")]:
        recs = load_jsonl(ROOT / cfg[key])
        cand_recs, stats = generate_for_split(recs, model, extractor, word_to_id, id_to_word, cfg, device)
        save_jsonl(cand_recs, out_dir / f"{split_name}_candidates.jsonl")
        print(
            f"[{split_name}] utts={stats['n_utterances']} words={stats['n_words']} "
            f"top1={stats['top1_acc']:.4f} oracle_topK={stats['oracle_topk_acc']:.4f} "
            f"missing={stats['missing_from_topk']:.4f}"
        )


if __name__ == "__main__":
    main()
