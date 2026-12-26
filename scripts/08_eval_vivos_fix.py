"""Bước 8: Kiểm chứng fix silence trimming (VAD) + so sánh SimpleNgramLM vs ContextRefiner
trên TOÀN BỘ 760 câu test VIVOS chính thức ngay trên CPU local.

Chạy:
  .venv/bin/python scripts/08_eval_vivos_fix.py
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio, trim_segment_silence
from src.boundary_labels import boundaries_to_segments, pick_boundary_peaks
from src.data_manifest import UNK_TOKEN, load_jsonl, load_vocab
from src.model_boundary import BoundaryDetector, count_parameters
from src.model_context import ContextRefiner
from src.model_word import WordRecognizer
from src.ngram_lm import SimpleNgramLM
from src.text_utils import compute_cer, compute_wer, normalize_vietnamese


def load_vivos_test_audio() -> Dict[Tuple[str, str], np.ndarray]:
    pq_path = hf_hub_download(
        repo_id="AILAB-VNUHCM/vivos",
        filename="default/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    table = pq.read_table(pq_path)
    lookup: Dict[Tuple[str, str], np.ndarray] = {}
    for i in range(table.num_rows):
        spk = str(table["speaker_id"][i].as_py()).strip()
        txt = normalize_vietnamese(str(table["sentence"][i].as_py() or ""))
        raw = table["audio"][i].as_py().get("bytes")
        wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            nl = max(1, int(round(len(wav) * 16000 / sr)))
            wav = np.interp(np.linspace(0, len(wav) - 1, nl), np.linspace(0, len(wav) - 1, len(wav)), wav).astype(np.float32)
        lookup[(spk, txt)] = wav
    return lookup


@torch.no_grad()
def recognize_segs(
    wm: WordRecognizer,
    ext: LogMelExtractor,
    wav: np.ndarray,
    segs: List[Tuple[float, float]],
    unk_id: int,
    do_trim: bool,
    top_k: int = 5,
) -> Tuple[List[List[int]], List[List[float]]]:
    if not segs:
        return [], []
    feats_list = []
    for s, e in segs:
        seg = crop_audio(wav, s, e, sample_rate=16000, pad_ms=30.0)
        if do_trim:
            seg = trim_segment_silence(seg, sample_rate=16000, rel_threshold=0.08, abs_min_rms=0.005, pad_ms=30.0)
        feats_list.append(ext(seg))
    lens = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
    ml = int(lens.max().item())
    batch = torch.zeros(len(feats_list), ml, feats_list[0].size(1), dtype=torch.float32)
    for i, f in enumerate(feats_list):
        batch[i, : f.size(0)] = f
    logits, _ = wm(batch, lens)
    logits[:, unk_id] = -1e9
    lps = torch.log_softmax(logits, dim=-1)
    vals, idxs = torch.topk(lps, k=min(top_k, lps.size(-1)), dim=-1)
    return idxs.tolist(), vals.tolist()


def main() -> None:
    s1_dir = ROOT / "artifacts" / "kaggle_vivos" / "miniasr_out"
    s2_dir = ROOT / "artifacts" / "kaggle_stage2" / "miniasr_stage2"

    w2i, i2w = load_vocab(s1_dir / "vivos_vocab.json")
    unk_id = w2i[UNK_TOKEN]
    train_recs = load_jsonl(s1_dir / "vivos_train.jsonl")
    test_recs = load_jsonl(s1_dir / "vivos_test.jsonl")

    # Fit simple bigram/trigram LM from VIVOS train transcripts (0.2s!)
    lm = SimpleNgramLM(lambda1=0.1, lambda2=0.3, lambda3=0.6)
    lm.fit([r["text"] for r in train_recs])
    print(f"[LM] Fitted SimpleNgramLM on {len(train_recs)} sentences (vocab={lm.vocab_size})")

    ext = LogMelExtractor(sample_rate=16000, n_mels=40, win_length_ms=25.0, hop_length_ms=10.0)
    bc = torch.load(s1_dir / "boundary_best.pt", map_location="cpu", weights_only=True)
    bm = BoundaryDetector(**bc["model_args"]); bm.load_state_dict(bc["state_dict"]); bm.eval()

    wc = torch.load(s1_dir / "word_best.pt", map_location="cpu", weights_only=True)
    wm = WordRecognizer(**wc["model_args"]); wm.load_state_dict(wc["state_dict"]); wm.eval()

    cc = torch.load(s2_dir / "context_best.pt", map_location="cpu", weights_only=True)
    cm = ContextRefiner(**cc["model_args"]); cm.load_state_dict(cc["state_dict"]); cm.eval()

    print("[VIVOS] Loading official test parquet (760 utts)...")
    lookup = load_vivos_test_audio()

    refs: List[str] = []
    b0_hyps: List[str] = []
    b1_raw_hyps: List[str] = []
    b1_trim_hyps: List[str] = []
    b2_trf_hyps: List[str] = []
    b2_ng_hyps: List[str] = []
    b2_ng_strong_hyps: List[str] = []

    audio_sec = 0.0
    infer_trim_sec = 0.0

    with torch.no_grad():
        for rec in test_recs:
            wav = lookup.get((rec["speaker"], rec["text"]))
            if wav is None:
                continue
            refs.append(rec["text"])
            dur = len(wav) / 16000.0
            audio_sec += dur

            # B0: Oracle bounds
            o_segs = [(u["start"], u["end"]) for u in rec["units"]]
            o_ids, _ = recognize_segs(wm, ext, wav, o_segs, unk_id, do_trim=False)
            b0_hyps.append(" ".join(i2w.get(x[0], UNK_TOKEN) for x in o_ids))

            # Predicted boundaries (NO ground truth!)
            t0 = time.perf_counter()
            probs = torch.sigmoid(bm(ext(wav).unsqueeze(0)))[0].numpy()
            p_bounds = pick_boundary_peaks(probs, hop_length_ms=10.0, threshold=0.45, min_spacing_ms=110.0, smooth_frames=3)
            p_segs = bounds_to_segs_local(p_bounds, dur)
            p_trim_ids, p_trim_lps = recognize_segs(wm, ext, wav, p_segs, unk_id, do_trim=True)
            infer_trim_sec += time.perf_counter() - t0
            b1_trim_hyps.append(" ".join(i2w.get(x[0], UNK_TOKEN) for x in p_trim_ids))

            # B1 without trim (old bug comparison)
            p_raw_ids, _ = recognize_segs(wm, ext, wav, p_segs, unk_id, do_trim=False)
            b1_raw_hyps.append(" ".join(i2w.get(x[0], UNK_TOKEN) for x in p_raw_ids))

            # B2 with ContextRefiner Transformer (on trimmed segments)
            if p_trim_ids:
                sc = cm(
                    torch.tensor([p_trim_ids], dtype=torch.long),
                    torch.tensor([p_trim_lps], dtype=torch.float32),
                    torch.ones((1, len(p_trim_ids)), dtype=torch.bool),
                )[0]
                bk = sc.argmax(dim=-1).tolist()
                b2_trf_hyps.append(" ".join(i2w.get(p_trim_ids[pos][k], UNK_TOKEN) for pos, k in enumerate(bk)))
            else:
                b2_trf_hyps.append("")

            # B2 with SimpleNgramLM (on trimmed segments)
            c_words = [[i2w.get(i, UNK_TOKEN) for i in row] for row in p_trim_ids]
            b2_ng_hyps.append(" ".join(lm.decode_top_k(c_words, p_trim_lps, lm_weight=0.35)))
            b2_ng_strong_hyps.append(" ".join(lm.decode_top_k(c_words, p_trim_lps, lm_weight=0.60)))

    systems = [
        ("B0_oracle_bounds_word_only", b0_hyps),
        ("B1_pred_bounds_NO_trim_(old)", b1_raw_hyps),
        ("B1_pred_bounds_WITH_VAD_trim", b1_trim_hyps),
        ("B2_VAD_trim_plus_Transformer", b2_trf_hyps),
        ("B2_VAD_trim_plus_NgramLM_0.35", b2_ng_hyps),
        ("B2_VAD_trim_plus_NgramLM_0.60", b2_ng_strong_hyps),
    ]

    summary = {
        "n_test_utts": len(refs),
        "total_audio_sec": round(audio_sec, 2),
        "cpu_infer_sec_B1_trim": round(infer_trim_sec, 2),
        "cpu_rtf_B1_trim": round(infer_trim_sec / max(1e-6, audio_sec), 4),
        "params": {
            "boundary": count_parameters(bm),
            "word": count_parameters(wm),
            "context": count_parameters(cm),
        },
        "results": {},
        "sample_outputs": [
            {
                "ref": refs[i],
                "old_no_trim": b1_raw_hyps[i],
                "fixed_vad_trim": b1_trim_hyps[i],
                "with_ngram_0.60": b2_ng_strong_hyps[i],
            }
            for i in range(min(10, len(refs)))
        ],
    }

    print(f"\n=== OFFICIAL VIVOS TEST ({len(refs)} utts, CPU RTF={summary['cpu_rtf_B1_trim']:.4f}) ===")
    for name, hyps in systems:
        wer, we, wt = compute_wer(refs, hyps)
        cer, ce, ct = compute_cer(refs, hyps)
        summary["results"][name] = {"wer": round(wer, 4), "wer_edits": we, "wer_total": wt, "cer": round(cer, 4), "cer_edits": ce, "cer_total": ct}
        print(f"  {name:32s}: WER={wer:.4f} ({we}/{wt}) | CER={cer:.4f}")

    out_path = ROOT / "reports" / "vivos_vad_and_lm_comparison.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved -> {out_path}")


def bounds_to_segs_local(bounds: List[float], dur: float):
    return boundaries_to_segments(bounds, duration_sec=dur, min_segment_ms=80.0, max_segment_ms=1500.0)


if __name__ == "__main__":
    main()
