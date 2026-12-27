"""Demo web local cho **MiniASR v6** (64-Mel, ResConv + 3×BiGRU, 3.22M params, đa vùng miền + nhiễu/nhạc thật).

Chạy:
  .venv/bin/python scripts/11_demo_v4_web.py
  # Mở trình duyệt: http://localhost:7860
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from http.server import HTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio
from src.data_manifest import UNK_TOKEN
from src.model_boundary import count_parameters
from src.model_v3 import ctc_greedy_decode, decode_3class_to_segments
from src.model_v4 import BoundaryDetectorV4, WordRecognizerV4
from src.ngram_lm import SimpleNgramLM

import importlib.util

_spec = importlib.util.spec_from_file_location("demo_v3", ROOT / "scripts" / "09_demo_v3_web.py")
_v3_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v3_mod)


def _resolve_model_files(model_dir: Path) -> dict:
    for ver in ("v6", "v5", "v4"):
        files = {
            "version": ver,
            "vocab": model_dir / f"{ver}_vocab.json",
            "chars": model_dir / f"{ver}_chars.json",
            "boundary": model_dir / f"boundary_{ver}_best.pt",
            "word": model_dir / f"word_{ver}_best.pt",
            "texts": model_dir / f"{ver}_train_texts.txt",
        }
        if all(files[k].exists() for k in ("vocab", "chars", "boundary", "word", "texts")):
            return files
    raise FileNotFoundError(f"Không tìm thấy đầy đủ file checkpoint v6/v5/v4 trong {model_dir}")


class MiniASRv4Engine:
    def __init__(self, model_dir: Path) -> None:
        files = _resolve_model_files(model_dir)
        self.version = files["version"]
        self.w2i = json.loads(files["vocab"].read_text(encoding="utf-8"))
        self.i2w = {int(v): k for k, v in self.w2i.items()}
        self.unk_id = self.w2i[UNK_TOKEN]

        c2i = json.loads(files["chars"].read_text(encoding="utf-8"))
        self.i2c = {int(v): k for k, v in c2i.items()}

        self.n_mels = 64
        self.ext = LogMelExtractor(sample_rate=16000, n_mels=self.n_mels, win_length_ms=25.0, hop_length_ms=10.0)

        bc = torch.load(files["boundary"], map_location="cpu", weights_only=True)
        self.bm = BoundaryDetectorV4(**bc["model_args"])
        self.bm.load_state_dict(bc["state_dict"])
        self.bm.eval()

        wc = torch.load(files["word"], map_location="cpu", weights_only=True)
        self.wm = WordRecognizerV4(**wc["model_args"])
        self.wm.load_state_dict(wc["state_dict"])
        self.wm.eval()

        self.lm = SimpleNgramLM(0.1, 0.3, 0.6)
        sents = files["texts"].read_text(encoding="utf-8").splitlines()
        self.lm.fit(sents)

        print(
            f"[MiniASR {self.version} Engine] Ready on CPU | "
            f"boundary={count_parameters(self.bm):,} | word+ctc={count_parameters(self.wm):,} | "
            f"vocab={len(self.w2i)} | LM sents={len(sents):,}"
        )

    @torch.no_grad()
    def transcribe_bytes(self, wav_bytes: bytes, lm_weight: float = 0.45) -> dict:
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            nl = max(1, int(round(len(audio) * 16000 / sr)))
            audio = np.interp(np.linspace(0, len(audio) - 1, nl), np.linspace(0, len(audio) - 1, len(audio)), audio).astype(np.float32)

        dur = len(audio) / 16000.0
        if dur < 0.08:
            return {"error": "Audio quá ngắn (< 0.08s)."}

        t0 = time.perf_counter()
        probs = torch.softmax(self.bm(self.ext(audio).unsqueeze(0))[0], dim=-1).numpy()
        segs = decode_3class_to_segments(probs, dur)

        feats_list = [self.ext(crop_audio(audio, s, e, 16000, pad_ms=0.0)) for s, e in segs]
        lens = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
        ml = int(lens.max().item())
        batch = torch.zeros(len(feats_list), ml, self.n_mels, dtype=torch.float32)
        for i, f in enumerate(feats_list):
            batch[i, : f.size(0)] = f

        w_lg, c_lg, _ = self.wm(batch, lens)
        w_lg[:, self.unk_id] = -1e9
        lps = torch.log_softmax(w_lg, dim=-1)
        vals, idxs = torch.topk(lps, k=min(5, lps.size(-1)), dim=-1)

        raw_words = [self.i2w.get(int(row[0]), UNK_TOKEN) for row in idxs]
        c_words = [[self.i2w.get(int(j), UNK_TOKEN) for j in row] for row in idxs]
        lm_words = self.lm.decode_top_k(c_words, vals.tolist(), lm_weight=lm_weight)
        ctc_words = [ctc_greedy_decode(c_lg[i, : int(lens[i])], self.i2c) for i in range(len(segs))]

        infer_sec = time.perf_counter() - t0
        seg_out = [
            {
                "start": round(float(s), 3),
                "end": round(float(e), 3),
                "ctc_word": ctc_words[i],
                "candidates": [
                    {"word": c_words[i][k], "score": round(float(np.exp(vals[i, k].item())), 4)}
                    for k in range(vals.size(1))
                ],
            }
            for i, (s, e) in enumerate(segs)
        ]

        return {
            "text": " ".join(lm_words),
            "raw_text": " ".join(raw_words),
            "ctc_text": " ".join(w for w in ctc_words if w),
            "duration_sec": round(dur, 2),
            "infer_ms": round(infer_sec * 1000.0, 1),
            "rtf": round(infer_sec / max(1e-6, dur), 4),
            "segments": seg_out,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-dir", "--v4-dir", dest="model_dir", default="artifacts/kaggle_v6/miniasr_v6")
    args = parser.parse_args()

    engine = MiniASRv4Engine(ROOT / args.model_dir)
    _v3_mod.HTML_PAGE = (
        _v3_mod.HTML_PAGE
        .replace("MiniASR v3", f"MiniASR {engine.version}")
        .replace("1.21M tham số neural", "3.22M tham số neural · VIVOS + FPT-FOSD + ViMD + FLEURS · Noise/Music")
        .replace("WordRecognizerV3", "WordRecognizerV4")
    )
    server = HTTPServer((args.host, args.port), _v3_mod.make_handler(engine))
    print(f"\n>>> Mở trình duyệt tại: http://localhost:{args.port}\n    (Ctrl+C để dừng)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Stopped]")


if __name__ == "__main__":
    main()
