"""Chuẩn bị dữ liệu sạch cho MiniASR:
- Căn chỉnh offline bằng `wav2vec2-base-vietnamese-250h` (chỉ dùng tạo nhãn biên):
  VIVOS (tách dev speaker-disjoint), FPT-FOSD, ViMD (3 miền), FLEURS train.
- Tải riêng nhiễu & nhạc nền *chỉ để đánh giá* (`noise_ev`, `music_ev`) cho `scripts/eval.py`.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import List

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as TAF
from huggingface_hub import HfApi, hf_hub_download
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio import SAMPLE_RATE, resample
from src.text import normalize_text

SEED = 42
ALIGN_MODEL = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
ALIGN_MIN_CONF = 0.15


def decode_audio(cell) -> np.ndarray | None:
    if not isinstance(cell, dict):
        return None
    if cell.get("bytes") is not None:
        try:
            w, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32", always_2d=False)
        except Exception:
            return None
    elif cell.get("array") is not None:
        w, sr = np.asarray(cell["array"], dtype=np.float32), cell.get("sampling_rate", SAMPLE_RATE)
    else:
        return None
    if w.ndim > 1:
        w = w.mean(axis=1)
    if w.size == 0:
        return None
    return resample(w - float(w.mean()), int(sr), SAMPLE_RATE)


def write_jsonl(recs: List[dict], path: Path) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")


def save_eval_bg(repo: str, shard: str, max_clips: int, out_dir: Path, max_sec: float) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl = pq.read_table(hf_hub_download(repo, shard, repo_type="dataset"), columns=["audio"])
    idxs = list(range(tbl.num_rows))
    rng = random.Random(SEED)
    rng.shuffle(idxs)
    seg_len = int(max_sec * SAMPLE_RATE)
    paths: List[str] = []
    for i in idxs:
        if len(paths) >= max_clips:
            break
        w = decode_audio(tbl["audio"][i].as_py())
        if w is None or w.size < SAMPLE_RATE:
            continue
        if w.size > seg_len:
            s0 = rng.randint(0, w.size - seg_len)
            w = w[s0 : s0 + seg_len]
        wp = out_dir / f"{len(paths):04d}.wav"
        sf.write(str(wp), w, SAMPLE_RATE, subtype="PCM_16")
        paths.append(str(wp))
    print(f"[bg:{out_dir.name}] saved {len(paths)} clips")
    return paths


def align_words(wav: np.ndarray, text: str, amodel, avocab: dict, blank_id: int, delim: str, device: torch.device, max_dur: float) -> List[dict] | None:
    words = text.split()
    dur = wav.size / float(SAMPLE_RATE)
    if len(words) < 2 or not (0.8 <= dur <= max_dur):
        return None

    t_ids, c2w = [], []
    for wi, w in enumerate(words):
        if wi > 0 and delim in avocab:
            t_ids.append(avocab[delim]); c2w.append(-1)
        for ch in w:
            if ch in avocab:
                t_ids.append(avocab[ch]); c2w.append(wi)
    if not t_ids:
        return None

    x = torch.from_numpy(wav).to(device)
    x = (x - x.mean()) / x.std().clamp(min=1e-5)
    with torch.no_grad():
        lp = torch.log_softmax(amodel(x.unsqueeze(0)).logits, dim=-1)
    if lp.size(1) < len(t_ids):
        return None

    try:
        al, sc = TAF.forced_align(lp.cpu(), torch.tensor([t_ids], dtype=torch.int32), blank=blank_id)
        merged = TAF.merge_tokens(al[0], sc[0].exp(), blank=blank_id)
    except Exception:
        return None
    if len(merged) != len(t_ids):
        return None

    spf = dur / float(lp.size(1))
    starts, ends, scores = {}, {}, []
    for sp, wi in zip(merged, c2w):
        scores.append(float(sp.score))
        if wi < 0:
            continue
        s = sp.start * spf
        e = max((sp.end + 1) * spf, s + 0.02)
        starts.setdefault(wi, s)
        ends[wi] = e
    if len(starts) != len(words) or float(np.mean(scores)) < ALIGN_MIN_CONF:
        return None

    units, prev = [], 0.0
    for wi, w in enumerate(words):
        s, e = max(prev, starts[wi]), min(dur, max(ends[wi], prev + 0.02))
        if e <= s:
            return None
        units.append({"text": w, "start": round(s, 4), "end": round(e, 4)})
        prev = e
    return units


def prepare_split(
    repo: str,
    shards: List[str],
    max_utts: int,
    tag: str,
    wav_dir: Path,
    aligner: tuple,
    revision: str = "main",
    max_dur: float = 40.0,
    regions: Counter | None = None,
) -> List[dict]:
    amodel, avocab, blank_id, delim, device = aligner
    recs: List[dict] = []
    for sh in shards:
        if len(recs) >= max_utts:
            break
        tbl = pq.read_table(hf_hub_download(repo, sh, repo_type="dataset", revision=revision))
        tcol = next(c for c in ("transcription", "sentence", "text", "raw_text", "transcript") if c in tbl.column_names)
        for i in range(tbl.num_rows):
            if len(recs) >= max_utts:
                break
            txt = normalize_text(str(tbl[tcol][i].as_py() or ""))
            wav = decode_audio(tbl["audio"][i].as_py()) if txt else None
            units = align_words(wav, txt, amodel, avocab, blank_id, delim, device, max_dur) if wav is not None else None
            if not units:
                continue
            reg = str(tbl["region"][i].as_py()) if "region" in tbl.column_names else "unknown"
            spk = str(tbl["speaker_id"][i].as_py()) if "speaker_id" in tbl.column_names else f"{tag}_{len(recs)}"
            if regions is not None:
                regions[reg] += 1
            wp = wav_dir / f"{tag}_{len(recs):06d}.wav"
            sf.write(str(wp), wav, SAMPLE_RATE, subtype="PCM_16")
            recs.append({"id": wp.stem, "wav_path": str(wp), "text": txt, "source": tag, "speaker": spk, "region": reg, "units": units})
    print(f"[{tag}] kept={len(recs)}")
    return recs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default="/tmp/miniasr_v7_data")
    p.add_argument("--max-fpt", type=int, default=12000)
    p.add_argument("--max-vimd", type=int, default=3500)
    p.add_argument("--max-fleurs-train", type=int, default=2500)
    p.add_argument("--max-fleurs-eval", type=int, default=250)
    args = p.parse_args()

    work = Path(args.work_dir)
    wav_dir, bg_dir = work / "wavs", work / "bg"
    wav_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bg_eval = {
        "noise_ev": save_eval_bg("corypaik/musan", "noise/train-00001-of-00002.parquet", 80, bg_dir / "noise_ev", 15.0),
        "music_ev": save_eval_bg("livekit/musan-music", "data/test-00000.parquet", 60, bg_dir / "music_ev", 18.0),
    }
    (work / "bg_eval.json").write_text(json.dumps(bg_eval, indent=2), encoding="utf-8")

    proc = Wav2Vec2Processor.from_pretrained(ALIGN_MODEL)
    amodel = Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL).to(device).eval()
    aligner = (amodel, proc.tokenizer.get_vocab(), int(proc.tokenizer.pad_token_id), proc.tokenizer.word_delimiter_token or "|", device)

    vivos_all = prepare_split("AILAB-VNUHCM/vivos", [f"default/train/000{i}.parquet" for i in range(4)], 12000, "vivos_tr", wav_dir, aligner, revision="refs/convert/parquet", max_dur=16.0)
    vivos_test = prepare_split("AILAB-VNUHCM/vivos", ["default/test/0000.parquet"], 1000, "vivos_te", wav_dir, aligner, revision="refs/convert/parquet", max_dur=16.0)
    fpt = prepare_split("doof-ferb/fpt_fosd", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"], args.max_fpt, "fpt", wav_dir, aligner, max_dur=20.0)

    vimd_all = sorted(f for f in HfApi().list_repo_files("nguyendv02/ViMD_Dataset", repo_type="dataset") if "train-" in f and f.endswith(".parquet"))
    vimd_shards = vimd_all[:: max(1, len(vimd_all) // 24)][:24]
    vimd_regions = Counter()
    vimd = prepare_split("nguyendv02/ViMD_Dataset", vimd_shards, args.max_vimd, "vimd", wav_dir, aligner, max_dur=40.0, regions=vimd_regions)
    fleurs_tr = prepare_split("google/fleurs", ["vi_vn/train/0000.parquet"], args.max_fleurs_train, "fleurs_tr", wav_dir, aligner, revision="refs/convert/parquet", max_dur=25.0)

    del amodel, proc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Tách dev theo speaker-disjoint từ VIVOS
    spks = sorted({r["speaker"] for r in vivos_all})
    random.Random(SEED).shuffle(spks)
    dev_spks = set(spks[: max(2, int(0.08 * len(spks)))])
    v_train = [r for r in vivos_all if r["speaker"] not in dev_spks]
    dev = [r for r in vivos_all if r["speaker"] in dev_spks]
    train = v_train + fpt + vimd + fleurs_tr

    # FLEURS val giữ riêng để eval
    ftbl = pq.read_table(hf_hub_download("google/fleurs", "vi_vn/validation/0000.parquet", repo_type="dataset", revision="refs/convert/parquet"))
    fleurs_ev = []
    for i in range(ftbl.num_rows):
        if len(fleurs_ev) >= args.max_fleurs_eval:
            break
        txt = normalize_text(str(ftbl["transcription"][i].as_py() or ""))
        wav = decode_audio(ftbl["audio"][i].as_py()) if len(txt.split()) >= 3 else None
        if wav is not None and 1.0 <= (wav.size / float(SAMPLE_RATE)) <= 20.0:
            wp = wav_dir / f"fleurs_ev_{len(fleurs_ev):04d}.wav"
            sf.write(str(wp), wav, SAMPLE_RATE, subtype="PCM_16")
            fleurs_ev.append({"text": txt, "wav_path": str(wp)})

    write_jsonl(train, work / "train.jsonl")
    write_jsonl(dev, work / "dev.jsonl")
    write_jsonl(vivos_test, work / "vivos_test.jsonl")
    write_jsonl(fleurs_ev, work / "fleurs_eval.jsonl")

    meta = {"train": {"vivos": len(v_train), "fpt": len(fpt), "vimd": len(vimd), "fleurs_tr": len(fleurs_tr), "total": len(train)}, "vimd_regions": dict(vimd_regions), "dev": len(dev), "vivos_test": len(vivos_test), "fleurs_eval": len(fleurs_ev)}
    (work / "data_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DATA READY:", meta)


if __name__ == "__main__":
    main()
