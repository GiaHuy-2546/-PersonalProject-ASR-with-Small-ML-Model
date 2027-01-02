"""Đánh giá MiniASR (RAW vs DeepFilterNet3) trên VIVOS / FLEURS / nhiễu / nhạc nền tách riêng."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio import SAMPLE_RATE, LogMel
from src.decode import decode_segments
from src.denoise import DeepFilterDenoiser
from src.lm import SimpleNgramLM
from src.models import MiniASR
from src.text import Vocab, wer_cer


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def mix_at_snr(sig: np.ndarray, bg: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    if bg.size < sig.size:
        bg = np.tile(bg, int(math.ceil(sig.size / max(1, bg.size))))
    s0 = rng.randint(0, max(0, bg.size - sig.size))
    chunk = bg[s0 : s0 + sig.size]
    sr, br = float(np.sqrt(np.mean(sig * sig) + 1e-10)), float(np.sqrt(np.mean(chunk * chunk) + 1e-10))
    if sr < 1e-5 or br < 1e-5:
        return sig
    return np.clip(sig + chunk * (sr / br) * (10.0 ** (-snr_db / 20.0)), -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def eval_one(model: MiniASR, ext: LogMel, vocab: Vocab, lm: SimpleNgramLM, clips, device, use_df3: bool, bg=None, snr_db=None, lm_weight: float = 0.45):
    refs, b1, b2, ctc, segs_ratio = [], [], [], [], []
    rng = random.Random(123)
    t_aud = t_inf = 0.0
    for txt, wav in clips:
        w = mix_at_snr(wav, rng.choice(bg), snr_db, rng) if (bg and snr_db is not None) else wav
        t_aud += w.size / float(SAMPLE_RATE)
        t0 = time.perf_counter()
        if use_df3:
            with DeepFilterDenoiser() as df:
                w = df.enhance(w, SAMPLE_RATE)
        h, b_lg = model.encode(ext(w).unsqueeze(0).to(device))
        segs = decode_segments(torch.softmax(b_lg[0], -1).cpu().numpy())
        if not segs:
            continue
        w_lg, c_list = model.classify_segments(h, [segs])
        w_lg[:, vocab.unk_id] = -1e9
        vals, idxs = torch.topk(torch.log_softmax(w_lg, -1), k=min(5, w_lg.size(-1)), dim=-1)
        cw = [[vocab.decode_word(int(j)) for j in row] for row in idxs.cpu()]
        b2_w = lm.decode_top_k(cw, vals.cpu().tolist(), lm_weight=lm_weight)
        c_w = [vocab.decode_ctc(c.argmax(-1).cpu().tolist()) for c in c_list]
        t_inf += time.perf_counter() - t0
        refs.append(txt); b1.append(" ".join(r[0] for r in cw)); b2.append(" ".join(b2_w)); ctc.append(" ".join(x for x in c_w if x))
        segs_ratio.append(len(segs) / max(1, len(txt.split())))
    return {
        "n_utts": len(refs),
        "avg_seg_ratio": round(float(np.mean(segs_ratio)), 4) if segs_ratio else 0.0,
        "rtf": round(t_inf / max(1e-6, t_aud), 4),
        "B1": wer_cer(refs, b1),
        "B2_lm": wer_cer(refs, b2),
        "CTC": wer_cer(refs, ctc),
        "samples": [{"ref": refs[i], "B2": b2[i]} for i in range(min(4, len(refs)))],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default="/tmp/miniasr_v7_data")
    p.add_argument("--out-dir", default="/kaggle/working/miniasr_v7")
    p.add_argument("--lm-weight", type=float, default=0.45)
    p.add_argument("--zip", action="store_true", help="Nén out-dir thành .zip để tải về")
    args = p.parse_args()

    work, out = Path(args.work_dir), Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = Vocab.load(out / "vocab.json")
    ck = torch.load(out / "miniasr_v7_best.pt", map_location=device, weights_only=True)
    model = MiniASR(**ck["model_args"]).to(device).eval()
    model.load_state_dict(ck["state_dict"])

    lm = SimpleNgramLM(0.1, 0.3, 0.6)
    lm.fit((out / "train_texts.txt").read_text(encoding="utf-8").splitlines())
    ext = LogMel(sr=SAMPLE_RATE, n_mels=ck["model_args"]["n_mels"])

    vivos = [(r["text"], sf.read(r["wav_path"], dtype="float32")[0]) for r in load_jsonl(work / "vivos_test.jsonl")]
    fleurs = [(r["text"], sf.read(r["wav_path"], dtype="float32")[0]) for r in load_jsonl(work / "fleurs_eval.jsonl")]
    bg_ev = json.loads((work / "bg_eval.json").read_text(encoding="utf-8"))
    noise_ev = [sf.read(fp, dtype="float32")[0] for fp in bg_ev["noise_ev"]]
    music_ev = [sf.read(fp, dtype="float32")[0] for fp in bg_ev["music_ev"]]

    results = {"raw": {}, "df3": {}}
    for name, clips, bg, snr in [
        ("vivos_clean", vivos, None, None),
        ("fleurs_clean", fleurs, None, None),
        ("fleurs_noise_10dB", fleurs, noise_ev, 10.0),
        ("fleurs_noise_5dB", fleurs, noise_ev, 5.0),
        ("fleurs_music_10dB", fleurs, music_ev, 10.0),
        ("fleurs_music_5dB", fleurs, music_ev, 5.0),
    ]:
        r0 = eval_one(model, ext, vocab, lm, clips, device, False, bg, snr, args.lm_weight)
        r1 = eval_one(model, ext, vocab, lm, clips, device, True, bg, snr, args.lm_weight)
        results["raw"][name], results["df3"][name] = r0, r1
        print(f"[{name:18s}] RAW B2={r0['B2_lm']['wer']:.4f} (seg={r0['avg_seg_ratio']:.3f}) | DF3 B2={r1['B2_lm']['wer']:.4f} (seg={r1['avg_seg_ratio']:.3f}) | Δ={r1['B2_lm']['wer'] - r0['B2_lm']['wer']:+.4f}")

    summary = {
        "best_epoch": ck["epoch"],
        "params": model.count_parameters(),
        "dev_metrics": {k: ck[k] for k in ("dev_b_acc", "dev_word_iv1", "dev_word_iv5")},
        "data": json.loads((work / "data_meta.json").read_text(encoding="utf-8")),
        "eval": results,
    }
    (out / "v7_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.zip:
        zp = shutil.make_archive(str(out), "zip", str(out.parent), out.name)
        print(f"[DONE] Zipped -> {zp}")


if __name__ == "__main__":
    main()
