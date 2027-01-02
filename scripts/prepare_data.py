"""Chuẩn bị dữ liệu cho MiniASR v7:
- Tải nhiễu & nhạc nền thật tách bạch train/eval (`corypaik/musan`, `livekit/musan-music`).
- Căn chỉnh offline (chỉ dùng tạo nhãn biên!) bằng `wav2vec2-base-vietnamese-250h`:
  VIVOS (dev tách speaker-disjoint), FPT-FOSD, ViMD (3 miền), FLEURS train.
- Lưu manifest JSON + file wav đã resample 16 kHz vào `work_dir` để `scripts/train.py` đọc lại.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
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
ALIGN_MIN_CONF = 0.15


def decode_audio_cell(ainfo) -> np.ndarray | None:
    if not isinstance(ainfo, dict):
        return None
    raw = ainfo.get("bytes")
    if raw is not None:
        try:
            w, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception:
            return None
    elif ainfo.get("array") is not None:
        w = np.asarray(ainfo["array"], dtype=np.float32)
        sr = ainfo.get("sampling_rate", SAMPLE_RATE)
    else:
        return None
    if w.ndim > 1:
        w = w.mean(axis=1)
    if w.size > 0:
        w = w - float(np.mean(w))
    return resample(w, int(sr), SAMPLE_RATE)


def save_bg_clips(repo_id: str, shards: List[str], max_clips: int, out_dir: Path, max_sec: float = 18.0, tag: str = "BG") -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    rng = random.Random(SEED)
    seg_len = int(max_sec * SAMPLE_RATE)
    for sh in shards:
        if len(paths) >= max_clips:
            break
        print(f"[{tag}] Downloading {repo_id} :: {sh} ...")
        try:
            p = hf_hub_download(repo_id=repo_id, filename=sh, repo_type="dataset")
            tbl = pq.read_table(p, columns=["audio"])
        except Exception as exc:
            print(f"  [warn] failed {repo_id}/{sh}: {exc}")
            continue
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        for i in idxs:
            if len(paths) >= max_clips:
                break
            w = decode_audio_cell(tbl["audio"][i].as_py())
            if w is None or w.size < SAMPLE_RATE:
                continue
            if w.size > seg_len:
                s0 = rng.randint(0, w.size - seg_len)
                w = w[s0 : s0 + seg_len].copy()
            wp = out_dir / f"{tag.lower()}_{len(paths):04d}.wav"
            sf.write(str(wp), w, SAMPLE_RATE, subtype="PCM_16")
            paths.append(str(wp))
    print(f"[{tag}] Saved {len(paths)} clips")
    return paths


def align_audio_row(audio: np.ndarray, text: str, amodel, avocab, blank_id: int, delim: str, device: torch.device, max_dur_sec: float = 40.0):
    words = text.split()
    if len(words) < 2:
        return None
    dur = audio.size / float(SAMPLE_RATE)
    if dur < 0.8 or dur > max_dur_sec:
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
    wav = torch.from_numpy(audio).to(device)
    wav = (wav - wav.mean()) / wav.std().clamp(min=1e-5)
    with torch.no_grad():
        lp = torch.log_softmax(amodel(wav.unsqueeze(0)).logits, dim=-1)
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
    ws, we, scores = {}, {}, []
    for sp, wi in zip(merged, c2w):
        scores.append(float(sp.score))
        if wi < 0:
            continue
        s_s = sp.start * spf
        e_s = max((sp.end + 1) * spf, s_s + 0.02)
        if wi not in ws:
            ws[wi] = s_s
        we[wi] = e_s
    if len(ws) != len(words) or float(np.mean(scores)) < ALIGN_MIN_CONF:
        return None
    units, prev = [], 0.0
    for wi, w in enumerate(words):
        s = max(prev, ws[wi])
        e = min(dur, max(we[wi], s + 0.02))
        if e <= s:
            return None
        units.append({"text": w, "start": round(s, 4), "end": round(e, 4)})
        prev = e
    return units


def load_and_align_hf(
    repo_id: str,
    shards: List[str],
    max_utts: int,
    tag: str,
    wav_dir: Path,
    amodel,
    avocab,
    blank_id: int,
    delim: str,
    device: torch.device,
    revision: str = "main",
    max_dur_sec: float = 40.0,
    region_counter: Counter | None = None,
) -> List[dict]:
    recs: List[dict] = []
    t0 = time.time()
    kept = skipped = 0
    for sh in shards:
        if kept >= max_utts:
            break
        print(f"[{tag}] Downloading {sh} ...")
        try:
            pq_path = hf_hub_download(repo_id=repo_id, filename=sh, repo_type="dataset", revision=revision)
            tbl = pq.read_table(pq_path)
        except Exception as exc:
            print(f"  [warn] failed {sh}: {exc}")
            continue
        tcol = next(c for c in ["transcription", "sentence", "text", "raw_text", "transcript"] if c in tbl.column_names)
        has_reg = "region" in tbl.column_names
        has_spk = "speaker_id" in tbl.column_names
        for i in range(tbl.num_rows):
            if kept >= max_utts:
                break
            txt = normalize_text(str(tbl[tcol][i].as_py() or ""))
            if not txt:
                skipped += 1; continue
            wav = decode_audio_cell(tbl["audio"][i].as_py())
            if wav is None:
                skipped += 1; continue
            units = align_audio_row(wav, txt, amodel, avocab, blank_id, delim, device, max_dur_sec=max_dur_sec)
            if units is None:
                skipped += 1; continue
            reg = str(tbl["region"][i].as_py()) if has_reg else "unknown"
            spk = str(tbl["speaker_id"][i].as_py()) if has_spk else f"{tag}_{kept}"
            if region_counter is not None:
                region_counter[reg] += 1
            wpath = wav_dir / f"{tag}_{kept:06d}.wav"
            sf.write(str(wpath), wav, SAMPLE_RATE, subtype="PCM_16")
            recs.append({"id": f"{tag}_{kept:06d}", "wav_path": str(wpath), "text": txt, "source": tag, "speaker": spk, "region": reg, "units": units})
            kept += 1
            if kept % 1000 == 0:
                print(f"  [{tag}] kept={kept} skipped={skipped} ({time.time()-t0:.1f}s)")
    print(f"[{tag}] DONE: kept={kept}, skipped={skipped} ({time.time()-t0:.1f}s)")
    return recs


def save_jsonl(recs: List[dict], path: Path) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/tmp/miniasr_v7_data")
    parser.add_argument("--max-fpt", type=int, default=12000)
    parser.add_argument("--max-vimd", type=int, default=3500)
    parser.add_argument("--max-vimd-shards", type=int, default=24)
    parser.add_argument("--max-fleurs-train", type=int, default=2500)
    parser.add_argument("--max-fleurs-eval", type=int, default=250)
    args = parser.parse_args()

    work = Path(args.work_dir)
    wav_dir = work / "wavs"
    bg_dir = work / "bg"
    wav_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Noise / music banks (tách riêng train vs eval!)
    bg_manifest = {
        "noise_tr": save_bg_clips("corypaik/musan", ["noise/train-00000-of-00002.parquet"], 150, bg_dir / "noise_tr", 15.0, "NOISE_TR"),
        "noise_ev": save_bg_clips("corypaik/musan", ["noise/train-00001-of-00002.parquet"], 80, bg_dir / "noise_ev", 15.0, "NOISE_EV"),
        "music_tr": save_bg_clips("livekit/musan-music", ["data/other-00000.parquet"], 100, bg_dir / "music_tr", 18.0, "MUSIC_TR"),
        "music_ev": save_bg_clips("livekit/musan-music", ["data/test-00000.parquet"], 60, bg_dir / "music_ev", 18.0, "MUSIC_EV"),
    }
    (work / "bg_manifest.json").write_text(json.dumps(bg_manifest, indent=2), encoding="utf-8")

    # 2. Offline aligner (GPU)
    align_name = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
    proc = Wav2Vec2Processor.from_pretrained(align_name)
    amodel = Wav2Vec2ForCTC.from_pretrained(align_name).to(device).eval()
    avocab = proc.tokenizer.get_vocab()
    blank_id = int(proc.tokenizer.pad_token_id)
    delim = proc.tokenizer.word_delimiter_token or "|"

    vivos_tr_all = load_and_align_hf("AILAB-VNUHCM/vivos", [f"default/train/000{i}.parquet" for i in range(4)], 12000, "vivos_tr", wav_dir, amodel, avocab, blank_id, delim, device, revision="refs/convert/parquet", max_dur_sec=16.0)
    vivos_te_recs = load_and_align_hf("AILAB-VNUHCM/vivos", ["default/test/0000.parquet"], 1000, "vivos_te", wav_dir, amodel, avocab, blank_id, delim, device, revision="refs/convert/parquet", max_dur_sec=16.0)
    fpt_recs = load_and_align_hf("doof-ferb/fpt_fosd", ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet"], args.max_fpt, "fpt", wav_dir, amodel, avocab, blank_id, delim, device, max_dur_sec=20.0)

    api = HfApi()
    vimd_all = sorted([f for f in api.list_repo_files("nguyendv02/ViMD_Dataset", repo_type="dataset") if "train-" in f and f.endswith(".parquet")])
    step = max(1, len(vimd_all) // args.max_vimd_shards)
    vimd_shards = [vimd_all[i] for i in range(0, len(vimd_all), step)][: args.max_vimd_shards]
    vimd_regions = Counter()
    vimd_recs = load_and_align_hf("nguyendv02/ViMD_Dataset", vimd_shards, args.max_vimd, "vimd", wav_dir, amodel, avocab, blank_id, delim, device, max_dur_sec=40.0, region_counter=vimd_regions)
    fleurs_tr_recs = load_and_align_hf("google/fleurs", ["vi_vn/train/0000.parquet"], args.max_fleurs_train, "fleurs_tr", wav_dir, amodel, avocab, blank_id, delim, device, revision="refs/convert/parquet", max_dur_sec=25.0)

    del amodel, proc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Tách VIVOS dev theo speaker-disjoint
    speakers = sorted({r["speaker"] for r in vivos_tr_all})
    random.Random(SEED).shuffle(speakers)
    dev_spks = set(speakers[: max(2, int(0.08 * len(speakers)))])
    v_train = [r for r in vivos_tr_all if r["speaker"] not in dev_spks]
    dev_recs = [r for r in vivos_tr_all if r["speaker"] in dev_spks]
    train_recs = v_train + fpt_recs + vimd_recs + fleurs_tr_recs

    # Lưu riêng FLEURS vi_vn/validation để eval
    fleurs_pq = hf_hub_download("google/fleurs", "vi_vn/validation/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    ftbl = pq.read_table(fleurs_pq)
    fleurs_eval = []
    for i in range(ftbl.num_rows):
        if len(fleurs_eval) >= args.max_fleurs_eval:
            break
        txt = normalize_text(str(ftbl["transcription"][i].as_py() or ""))
        if not txt or len(txt.split()) < 3:
            continue
        wav = decode_audio_cell(ftbl["audio"][i].as_py())
        if wav is not None and 1.0 <= (wav.size / float(SAMPLE_RATE)) <= 20.0:
            wp = wav_dir / f"fleurs_ev_{len(fleurs_eval):04d}.wav"
            sf.write(str(wp), wav, SAMPLE_RATE, subtype="PCM_16")
            fleurs_eval.append({"text": txt, "wav_path": str(wp)})

    save_jsonl(train_recs, work / "train.jsonl")
    save_jsonl(dev_recs, work / "dev.jsonl")
    save_jsonl(vivos_te_recs, work / "vivos_test.jsonl")
    save_jsonl(fleurs_eval, work / "fleurs_eval.jsonl")

    meta = {
        "train_counts": {"vivos": len(v_train), "fpt_fosd": len(fpt_recs), "vimd": len(vimd_recs), "fleurs_train": len(fleurs_tr_recs), "total": len(train_recs)},
        "vimd_regions": dict(vimd_regions),
        "dev_utts": len(dev_recs),
        "dev_speakers": len(dev_spks),
        "vivos_test_utts": len(vivos_te_recs),
        "fleurs_eval_utts": len(fleurs_eval),
        "bg_counts": {k: len(v) for k, v in bg_manifest.items()},
    }
    (work / "data_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DATA READY:", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
