"""Bước 7: Đánh giá end-to-end trên tập test (B0 oracle bounds, B1 predicted bounds, B2 + context).

Chạy:
  .venv/bin/python scripts/07_evaluate.py --config configs/eval.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import load_wav_mono
from src.boundary_labels import (
    compute_boundary_metrics,
    get_internal_boundaries,
    match_boundaries_one_to_one,
)
from src.data_manifest import load_jsonl
from src.model_boundary import count_parameters
from src.pipeline import WordCentricASR
from src.text_utils import compute_cer, compute_wer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval.yaml")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = cfg.get("device", "cpu")
    asr = WordCentricASR(config_path=ROOT / cfg["infer_config"], device=device)
    test_recs = load_jsonl(ROOT / cfg["manifest_test"])

    refs: List[str] = []
    b0_hyps: List[str] = []  # Oracle boundaries + word model (no context)
    b1_hyps: List[str] = []  # Predicted boundaries + word model (no context)
    b2_hyps: List[str] = []  # Predicted boundaries + word model + context refiner

    tolerances = [float(t) for t in cfg.get("tolerances_ms", [50.0, 100.0])]
    bound_stats: Dict[float, Dict[str, list | int]] = {
        tol: {"tp": 0, "fp": 0, "fn": 0, "errs": []} for tol in tolerances
    }

    total_audio_sec = 0.0
    total_infer_sec = 0.0
    tracemalloc.start()

    for rec in test_recs:
        audio_path = ROOT / rec["audio"]
        refs.append(rec["text"])
        oracle_segs = [(float(u["start"]), float(u["end"])) for u in rec["units"]]

        # B0: Oracle boundaries
        b0_res = asr.transcribe(audio_path, use_context=False, oracle_segments=oracle_segs)
        b0_hyps.append(b0_res["text"])

        # B1 & B2: Predicted boundaries (đo latency/RTF trên CPU)
        t0 = time.perf_counter()
        b2_res = asr.transcribe(audio_path, use_context=True)
        total_infer_sec += time.perf_counter() - t0
        total_audio_sec += float(rec["duration"])

        b1_hyps.append(b2_res["raw_text"])
        b2_hyps.append(b2_res["text"])

        # Đánh giá boundary F1
        audio, _ = load_wav_mono(audio_path, target_sr=asr.sample_rate)
        pred_bounds = asr.predict_boundaries(audio)
        ref_bounds = get_internal_boundaries(rec["units"])
        for tol in tolerances:
            tp, fp, fn, errs = match_boundaries_one_to_one(pred_bounds, ref_bounds, tolerance_ms=tol)
            bound_stats[tol]["tp"] += tp
            bound_stats[tol]["fp"] += fp
            bound_stats[tol]["fn"] += fn
            bound_stats[tol]["errs"].extend(errs)

    _curr_ram, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rows = []
    for name, hyps in [
        ("B0_oracle_bounds_word_only", b0_hyps),
        ("B1_pred_bounds_word_only", b1_hyps),
        ("B2_pred_bounds_plus_context", b2_hyps),
    ]:
        wer, w_edits, w_total = compute_wer(refs, hyps)
        cer, c_edits, c_total = compute_cer(refs, hyps)
        rows.append(
            {
                "system": name,
                "wer": round(wer, 4),
                "wer_edits": w_edits,
                "wer_total_words": w_total,
                "cer": round(cer, 4),
                "cer_edits": c_edits,
                "cer_total_chars": c_total,
            }
        )

    boundary_summary = {}
    for tol, st in bound_stats.items():
        m = compute_boundary_metrics(st["tp"], st["fp"], st["fn"], st["errs"])
        boundary_summary[f"@{int(tol)}ms"] = {k: round(v, 4) for k, v in m.items()}

    params = {
        "boundary": count_parameters(asr.boundary_model),
        "word": count_parameters(asr.word_model),
        "context": count_parameters(asr.context_model) if asr.context_model else 0,
    }
    params["total"] = sum(params.values())
    rtf = total_infer_sec / max(1e-6, total_audio_sec)

    summary = {
        "dataset_note": "synthetic_fixture (NOT real natural Vietnamese speech)",
        "hardware": {
            "device": str(asr.device),
            "cpu": platform.processor() or platform.machine(),
            "torch_version": torch.__version__,
        },
        "parameters": params,
        "performance": {
            "n_test_utts": len(test_recs),
            "total_audio_sec": round(total_audio_sec, 3),
            "total_infer_sec": round(total_infer_sec, 3),
            "cpu_rtf": round(rtf, 4),
            "tracemalloc_peak_mb": round(peak_ram_bytes / (1024 * 1024), 2),
        },
        "boundary_metrics": boundary_summary,
        "asr_systems": rows,
        "sample_outputs": [
            {"id": rec["id"], "ref": ref, "b0": b0, "b1": b1, "b2": b2}
            for rec, ref, b0, b1, b2 in list(zip(test_recs, refs, b0_hyps, b1_hyps, b2_hyps))[:5]
        ],
    }

    out_json = ROOT / cfg["output_json"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    out_csv = ROOT / cfg["output_csv"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Ghi report markdown
    rep_lines = [
        "# Experiment Report (Initial MVP — Synthetic Fixture)",
        "",
        "> **Lưu ý trung thực**: Các số liệu dưới đây được đo trên bộ **synthetic_fixture** (20 âm tiết, speaker-disjoint), **chưa phải** kết quả trên giọng nói tiếng Việt tự nhiên (VIVOS / Common Voice).",
        "",
        "## 1. Tài nguyên & tốc độ CPU",
        f"- Device: `{summary['hardware']['device']}` | PyTorch `{summary['hardware']['torch_version']}`",
        f"- Parameters: boundary=`{params['boundary']:,}`, word=`{params['word']:,}`, context=`{params['context']:,}`, **total=`{params['total']:,}`**",
        f"- Test audio: `{total_audio_sec:.2f}s` ({len(test_recs)} utterances)",
        f"- Inference time (B2): `{total_infer_sec:.2f}s` -> **RTF = `{rtf:.4f}`** (càng nhỏ hơn 1.0 càng nhanh hơn real-time)",
        f"- Peak Python memory (tracemalloc): `{summary['performance']['tracemalloc_peak_mb']:.2f} MB`",
        "",
        "## 2. Boundary Detection",
        "| Tolerance | Precision | Recall | F1 | MAE (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, m in boundary_summary.items():
        rep_lines.append(
            f"| {k} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['mean_abs_error_ms']:.2f} |"
        )

    rep_lines += [
        "",
        "## 3. So sánh các hệ thống (B0 / B1 / B2)",
        "| System | WER | Edits/Words | CER | Edits/Chars |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        rep_lines.append(
            f"| `{r['system']}` | {r['wer']:.4f} | {r['wer_edits']}/{r['wer_total_words']} | {r['cer']:.4f} | {r['cer_edits']}/{r['cer_total_chars']} |"
        )

    rep_lines += ["", "## 4. Ví dụ đầu ra (5 câu test đầu)", ""]
    for ex in summary["sample_outputs"]:
        rep_lines.append(f"- `{ex['id']}`: ref=`{ex['ref']}` | B1=`{ex['b1']}` | B2=`{ex['b2']}`")
    rep_lines.append("")

    report_path = ROOT / cfg["report_path"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(rep_lines), encoding="utf-8")

    print(json.dumps(summary["asr_systems"], ensure_ascii=False, indent=2))
    print(f"[OK] Boundary: {boundary_summary}")
    print(f"[OK] Total params={params['total']:,}, CPU RTF={rtf:.4f}")
    print(f"[OK] Saved -> {out_json}, {out_csv}, {report_path}")


if __name__ == "__main__":
    main()
