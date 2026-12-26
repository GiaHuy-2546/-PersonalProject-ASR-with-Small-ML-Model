"""Bước 1c: Căn chỉnh offline (CTC Forced Alignment) để tạo nhãn `start`/`end` cho từng âm tiết.

Công cụ dùng OFFLINE (CHỈ để chuẩn bị dữ liệu train, KHÔNG dùng lúc inference):
  - `nguyenvulebinh/wav2vec2-base-vietnamese-250h` (Hugging Face, native tiếng Việt có dấu)
  - `torchaudio.functional.forced_align`

Output:
  - data/manifests/vivos_aligned.jsonl
  - data/manifests/vivos_train.jsonl, vivos_dev.jsonl, vivos_test.jsonl (speaker-disjoint)
  - artifacts/vivos_vocab.json
  - reports/alignment_audit.md

Chạy:
  .venv/bin/python scripts/01c_align_offline.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torchaudio.functional as TAF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import load_wav_mono
from src.data_manifest import (
    build_vocab,
    load_jsonl,
    save_jsonl,
    save_vocab,
    split_by_speaker,
    validate_manifest,
)


def align_one_utterance(
    audio: np.ndarray,
    text: str,
    sr: int,
    model,
    vocab: Dict[str, int],
    blank_id: int,
    delim_token: str = "|",
) -> Tuple[List[dict] | None, float, str]:
    """Căn chỉnh 1 câu bằng CTC forced alignment.
    Trả về: (units, avg_confidence, error_msg).
    """
    words = text.strip().split()
    if not words:
        return None, 0.0, "empty_text"

    # Xây chuỗi token ID theo từng ký tự, chèn '|' giữa các âm tiết
    target_ids: List[int] = []
    char_to_word: List[int] = []
    for w_idx, word in enumerate(words):
        if w_idx > 0 and delim_token in vocab:
            target_ids.append(vocab[delim_token])
            char_to_word.append(-1)
        for ch in word:
            if ch in vocab:
                target_ids.append(vocab[ch])
                char_to_word.append(w_idx)
            else:
                return None, 0.0, f"oov_char:{ch!r}"

    if not target_ids:
        return None, 0.0, "no_target_ids"

    # Wav2Vec2 yêu cầu zero-mean unit-variance waveform
    wav = torch.from_numpy(audio.astype(np.float32))
    wav = (wav - wav.mean()) / (wav.std().clamp(min=1e-5))
    inputs = wav.unsqueeze(0)  # (1, N)

    with torch.no_grad():
        logits = model(inputs).logits  # (1, T, V)
        log_probs = torch.log_softmax(logits, dim=-1)

    num_frames = log_probs.size(1)
    if num_frames < len(target_ids):
        return None, 0.0, f"too_short_frames:{num_frames}<{len(target_ids)}"

    targets = torch.tensor([target_ids], dtype=torch.int32)
    try:
        aligned_tokens, token_scores = TAF.forced_align(
            log_probs, targets, blank=blank_id
        )
    except Exception as exc:
        return None, 0.0, f"forced_align_failed:{exc}"

    aligned = aligned_tokens[0].cpu().tolist()
    scores = token_scores[0].exp().cpu().tolist()

    # Tỉ lệ thời gian thực trên mỗi frame CTC
    duration = len(audio) / float(sr)
    sec_per_frame = duration / float(num_frames)

    # Nhóm các frame liên tiếp cùng token thành spans
    merged = TAF.merge_tokens(aligned_tokens[0], token_scores[0].exp(), blank=blank_id)
    if len(merged) != len(target_ids):
        # Fallback: quét thủ công nếu merge_tokens khác độ dài
        return None, 0.0, f"merge_len_mismatch:{len(merged)}!={len(target_ids)}"

    word_starts: Dict[int, float] = {}
    word_ends: Dict[int, float] = {}
    word_scores: List[float] = []
    for span, w_idx in zip(merged, char_to_word):
        word_scores.append(float(span.score))
        if w_idx < 0:
            continue
        s_sec = span.start * sec_per_frame
        e_sec = max((span.end + 1) * sec_per_frame, s_sec + 0.02)
        if w_idx not in word_starts:
            word_starts[w_idx] = s_sec
        word_ends[w_idx] = e_sec

    if len(word_starts) != len(words):
        return None, 0.0, "missing_word_spans"

    units: List[dict] = []
    prev_end = 0.0
    for w_idx, w in enumerate(words):
        s = max(prev_end, word_starts[w_idx])
        e = min(duration, max(word_ends[w_idx], s + 0.02))
        if e <= s:
            return None, 0.0, f"non_positive_span:{w}"
        units.append({"text": w, "start": round(s, 4), "end": round(e, 4)})
        prev_end = e

    avg_conf = float(np.mean(word_scores)) if word_scores else 0.0
    return units, avg_conf, ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-manifest", default="data/manifests/vivos_raw.jsonl")
    parser.add_argument("--model-name", default="nguyenvulebinh/wav2vec2-base-vietnamese-250h")
    parser.add_argument("--min-conf", type=float, default=0.10)
    parser.add_argument("--min-freq", type=int, default=2)
    args = parser.parse_args()

    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    records = load_jsonl(ROOT / args.input_manifest)
    print(f"[Aligner] Loading {args.model_name} on CPU (offline data prep only)...")
    t0 = time.time()
    processor = Wav2Vec2Processor.from_pretrained(args.model_name)
    model = Wav2Vec2ForCTC.from_pretrained(args.model_name)
    model.eval()
    vocab = processor.tokenizer.get_vocab()
    blank_id = int(processor.tokenizer.pad_token_id)
    delim = processor.tokenizer.word_delimiter_token or "|"
    print(f"[Aligner] Loaded in {time.time() - t0:.1f}s (vocab={len(vocab)}, blank={blank_id}, delim={delim!r})")

    aligned_recs: List[dict] = []
    rejected: List[Tuple[str, str]] = []
    confs: List[float] = []
    t_align = time.time()

    for idx, rec in enumerate(records):
        audio, sr = load_wav_mono(ROOT / rec["audio"], target_sr=16000)
        units, conf, err = align_one_utterance(
            audio, rec["text"], sr, model, vocab, blank_id, delim_token=delim
        )
        if units is None:
            rejected.append((rec["id"], err))
            continue
        if conf < args.min_conf:
            rejected.append((rec["id"], f"low_conf:{conf:.3f}"))
            continue

        item = dict(rec)
        item["units"] = units
        item["align_model"] = args.model_name
        item["align_confidence"] = round(conf, 4)
        aligned_recs.append(item)
        confs.append(conf)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
            print(
                f"  aligned {idx + 1}/{len(records)} | kept={len(aligned_recs)} | rejected={len(rejected)} | "
                f"mean_conf={np.mean(confs) if confs else 0:.3f}"
            )

    # Validate toàn bộ manifest đã căn chỉnh
    valid, val_rej = validate_manifest(aligned_recs, unit="syllable", check_audio_exists=True, base_dir=ROOT)
    for r_id, errs in val_rej:
        rejected.append((r_id, ";".join(errs)))

    save_jsonl(valid, ROOT / "data" / "manifests" / "vivos_aligned.jsonl")

    # Chia speaker-disjoint train/dev/test
    splits = split_by_speaker(valid, train_ratio=0.7, dev_ratio=0.15, seed=42)
    for split_name, recs in splits.items():
        save_jsonl(recs, ROOT / "data" / "manifests" / f"vivos_{split_name}.jsonl")

    # Xây vocab CHỈ từ tập train (có lọc min_freq để báo cáo UNK rate rõ ràng)
    vivos_vocab = build_vocab(splits["train"], min_freq=args.min_freq)
    save_vocab(vivos_vocab, ROOT / "artifacts" / "vivos_vocab.json")

    elapsed = time.time() - t_align

    # Viết reports/alignment_audit.md
    audit_path = ROOT / "reports" / "alignment_audit.md"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Alignment Audit Report (VIVOS — Offline Forced Alignment)",
        "",
        f"- Aligner model (offline only): `{args.model_name}`",
        f"- Total input utterances: `{len(records)}`",
        f"- Kept & validated: `{len(valid)}`",
        f"- Rejected: `{len(rejected)}`",
        f"- Alignment runtime (CPU): `{elapsed:.1f}s`",
        f"- Mean token confidence: `{float(np.mean(confs)):.4f}` (min=`{float(np.min(confs)):.4f}`, max=`{float(np.max(confs)):.4f}`)" if confs else "- No alignments kept.",
        "",
        "## Speaker-disjoint splits",
        f"- `train`: `{len(splits['train'])}` utts ({len({r['speaker'] for r in splits['train']})} speakers)",
        f"- `dev`: `{len(splits['dev'])}` utts ({len({r['speaker'] for r in splits['dev']})} speakers)",
        f"- `test`: `{len(splits['test'])}` utts ({len({r['speaker'] for r in splits['test']})} speakers)",
        f"- Vocab (min_freq={args.min_freq}, từ train): `{len(vivos_vocab)}` items",
        "",
        "## 10 mẫu căn chỉnh để kiểm tra tay",
        "",
    ]
    for rec in valid[:10]:
        spans = " | ".join(f"{u['text']}[{u['start']:.2f}-{u['end']:.2f}]" for u in rec["units"])
        lines.append(f"- `{rec['id']}` ({rec['speaker']}, conf={rec['align_confidence']}): {spans}")

    if rejected:
        lines += ["", "## Các mẫu bị loại (tối đa 15)", ""]
        for r_id, reason in rejected[:15]:
            lines.append(f"- `{r_id}`: `{reason}`")

    audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Alignment complete in {elapsed:.1f}s | kept={len(valid)}/{len(records)} | rejected={len(rejected)}")
    print(f"     splits: train={len(splits['train'])}, dev={len(splits['dev'])}, test={len(splits['test'])}")
    print(f"     vocab(min_freq={args.min_freq})={len(vivos_vocab)} -> artifacts/vivos_vocab.json")
    print(f"     audit -> {audit_path}")


if __name__ == "__main__":
    main()
