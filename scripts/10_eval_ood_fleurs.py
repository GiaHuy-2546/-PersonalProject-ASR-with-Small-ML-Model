"""Bước 10: Đánh giá chéo (zero-shot OOD) MiniASR v3 trên tập **google/fleurs (vi_vn/validation)**.

Mục đích:
- Kiểm tra trung thực xem MiniASR v3 (train CHỈ trên VIVOS) có bị overfit theo
  giọng địa phương / micro / điều kiện thu âm của VIVOS hay không.
- KHÔNG train lại, KHÔNG fine-tune trên FLEURS — đánh giá 100% zero-shot!

Chạy:
  .venv/bin/python scripts/10_eval_ood_fleurs.py --max-utts 250
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio
from src.data_manifest import UNK_TOKEN, load_jsonl
from src.model_v3 import (
    BoundaryDetectorV3,
    WordRecognizerV3,
    ctc_greedy_decode,
    decode_3class_to_segments,
)
from src.ngram_lm import SimpleNgramLM
from src.text_utils import compute_cer, compute_wer, normalize_vietnamese


def resample_linear(wav: np.ndarray, in_sr: int, target_sr: int = 16000) -> np.ndarray:
    if in_sr == target_sr:
        return wav.astype(np.float32)
    nl = max(1, int(round(len(wav) * target_sr / in_sr)))
    return np.interp(
        np.linspace(0, len(wav) - 1, nl),
        np.linspace(0, len(wav) - 1, len(wav)),
        wav,
    ).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-utts", type=int, default=250)
    args = parser.parse_args()

    v3_dir = ROOT / "artifacts" / "kaggle_v3" / "miniasr_v3"
    train_manifest = ROOT / "artifacts" / "kaggle_vivos" / "miniasr_out" / "vivos_train.jsonl"

    w2i = json.loads((v3_dir / "vivos_v3_vocab.json").read_text(encoding="utf-8"))
    i2w = {int(v): k for k, v in w2i.items()}
    unk_id = w2i[UNK_TOKEN]
    c2i = json.loads((v3_dir / "vivos_v3_chars.json").read_text(encoding="utf-8"))
    i2c = {int(v): k for k, v in c2i.items()}

    ext = LogMelExtractor(sample_rate=16000, n_mels=40, win_length_ms=25.0, hop_length_ms=10.0)
    bc = torch.load(v3_dir / "boundary_v3_best.pt", map_location="cpu", weights_only=True)
    bm = BoundaryDetectorV3(**bc["model_args"]); bm.load_state_dict(bc["state_dict"]); bm.eval()

    wc = torch.load(v3_dir / "word_v3_best.pt", map_location="cpu", weights_only=True)
    wm = WordRecognizerV3(**wc["model_args"]); wm.load_state_dict(wc["state_dict"]); wm.eval()

    lm = SimpleNgramLM(0.1, 0.3, 0.6)
    lm.fit([r["text"] for r in load_jsonl(train_manifest)])

    print("[FLEURS] Downloading google/fleurs vi_vn/validation/0000.parquet (262 MB)...")
    pq_path = hf_hub_download(
        repo_id="google/fleurs",
        filename="vi_vn/validation/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    table = pq.read_table(pq_path)
    print(f"[FLEURS] Loaded {table.num_rows} rows, columns={table.column_names}")

    refs: List[str] = []
    b1_hyps: List[str] = []
    b1_ctc_hyps: List[str] = []
    b2_hyps: List[str] = []
    total_words = 0
    oov_words = 0
    total_audio_sec = 0.0
    total_infer_sec = 0.0
    seg_counts = []
    ref_counts = []

    with torch.no_grad():
        for i in range(table.num_rows):
            if len(refs) >= args.max_utts:
                break
            raw_text = str(table["transcription"][i].as_py() or "").strip()
            norm_text = normalize_vietnamese(raw_text)
            if not norm_text:
                continue
            words = norm_text.split()
            if len(words) < 3:
                continue

            audio_info = table["audio"][i].as_py()
            raw_bytes = audio_info.get("bytes")
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = resample_linear(wav, sr, 16000)
            dur = len(wav) / 16000.0
            if dur < 1.0 or dur > 20.0:
                continue

            t0 = time.perf_counter()
            probs = torch.softmax(bm(ext(wav).unsqueeze(0))[0], dim=-1).numpy()
            segs = decode_3class_to_segments(probs, dur)
            if not segs:
                continue
            feats_list = [ext(crop_audio(wav, s, e, 16000, pad_ms=0.0)) for s, e in segs]
            lens = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
            ml = int(lens.max().item())
            batch = torch.zeros(len(feats_list), ml, 40)
            for j, f in enumerate(feats_list):
                batch[j, : f.size(0)] = f
            w_lg, c_lg, _ = wm(batch, lens)
            w_lg[:, unk_id] = -1e9
            lps = torch.log_softmax(w_lg, dim=-1)
            vals, idxs = torch.topk(lps, k=5, dim=-1)
            raw_words = [i2w.get(int(row[0]), UNK_TOKEN) for row in idxs]
            c_words = [[i2w.get(int(k), UNK_TOKEN) for k in row] for row in idxs]
            lm_words = lm.decode_top_k(c_words, vals.tolist(), lm_weight=0.45)
            ctc_words = [ctc_greedy_decode(c_lg[j, : int(lens[j])], i2c) for j in range(len(segs))]
            total_infer_sec += time.perf_counter() - t0

            refs.append(norm_text)
            b1_hyps.append(" ".join(raw_words))
            b1_ctc_hyps.append(" ".join(w for w in ctc_words if w))
            b2_hyps.append(" ".join(lm_words))
            total_audio_sec += dur
            total_words += len(words)
            oov_words += sum(1 for w in words if w not in w2i)
            seg_counts.append(len(segs))
            ref_counts.append(len(words))

    b1_wer, b1_we, b1_wt = compute_wer(refs, b1_hyps)
    b1_cer, _, _ = compute_cer(refs, b1_hyps)
    ctc_wer, ctc_we, _ = compute_wer(refs, b1_ctc_hyps)
    ctc_cer, _, _ = compute_cer(refs, b1_ctc_hyps)
    b2_wer, b2_we, _ = compute_wer(refs, b2_hyps)
    b2_cer, _, _ = compute_cer(refs, b2_hyps)

    avg_seg_ratio = float(np.mean([s / max(1, r) for s, r in zip(seg_counts, ref_counts)]))
    summary = {
        "dataset": "google/fleurs (vi_vn/validation) — ZERO-SHOT OOD (trained on VIVOS only)",
        "n_utts": len(refs),
        "total_words": total_words,
        "oov_rate_against_vivos_vocab": round(oov_words / max(1, total_words), 4),
        "avg_pred_segs_per_ref_word": round(avg_seg_ratio, 4),
        "cpu_rtf": round(total_infer_sec / max(1e-6, total_audio_sec), 4),
        "results": {
            "B1_3class_word_v3": {"wer": round(b1_wer, 4), "wer_edits": b1_we, "wer_total": b1_wt, "cer": round(b1_cer, 4)},
            "B1_3class_char_ctc": {"wer": round(ctc_wer, 4), "wer_edits": ctc_we, "wer_total": b1_wt, "cer": round(ctc_cer, 4)},
            "B2_3class_word_v3_plus_LM": {"wer": round(b2_wer, 4), "wer_edits": b2_we, "wer_total": b1_wt, "cer": round(b2_cer, 4)},
        },
        "sample_outputs": [
            {"ref": refs[i], "B1_word": b1_hyps[i], "B1_ctc": b1_ctc_hyps[i], "B2_lm": b2_hyps[i]}
            for i in range(min(8, len(refs)))
        ],
    }

    out_path = ROOT / "reports" / "ood_fleurs_eval.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== ZERO-SHOT OOD: FLEURS vi_vn ({len(refs)} utts, {total_words} words) ===")
    print(f"  OOV rate vs VIVOS vocab   : {summary['oov_rate_against_vivos_vocab']:.1%}")
    print(f"  pred_segs / ref_word ratio: {summary['avg_pred_segs_per_ref_word']:.3f} (1.000 = perfect count!)")
    print(f"  CPU RTF                   : {summary['cpu_rtf']:.4f}")
    for name, m in summary["results"].items():
        print(f"  {name:28s}: WER={m['wer']:.4f} ({m['wer_edits']}/{m['wer_total']}) | CER={m['cer']:.4f}")
    print("\nSamples:")
    for s in summary["sample_outputs"][:5]:
        print(f"  REF: {s['ref']}")
        print(f"  B2 : {s['B2_lm']}")
        print(f"  CTC: {s['B1_ctc']}")
        print()


if __name__ == "__main__":
    main()
