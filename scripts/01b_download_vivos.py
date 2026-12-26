"""Bước 1b: Tải 1 lát cắt nhỏ (~300 câu) dữ liệu tiếng Việt THẬT từ VIVOS (AILAB-VNUHCM).

License: CC BY-NC-SA 4.0 (chỉ dùng cho nghiên cứu / học tập, phi thương mại).
Nguồn: https://huggingface.co/datasets/AILAB-VNUHCM/vivos

Dữ liệu tải về ban đầu CHƯA có mốc thời gian từng âm tiết (`units: null`).
Bước tiếp theo (`01c_align_offline.py`) sẽ dùng forced alignment offline để tạo `units`.

Chạy:
  .venv/bin/python scripts/01b_download_vivos.py --max-utts 320
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import save_wav_mono
from src.data_manifest import save_jsonl
from src.text_utils import normalize_vietnamese


def download_vivos_slice(max_utts: int = 400, output_dir: str = "data/vivos_raw") -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out_dir = ROOT / output_dir
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data" / "manifests" / "vivos_raw.jsonl"

    print(f"[VIVOS] Downloading parquet shard 'default/train/0000.parquet' from AILAB-VNUHCM/vivos (refs/convert/parquet)...")
    pq_path = hf_hub_download(
        repo_id="AILAB-VNUHCM/vivos",
        filename="default/train/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    table = pq.read_table(pq_path)
    print(f"[VIVOS] Loaded shard with {table.num_rows} rows, columns={table.column_names}")

    # Group row indices by speaker_id so we sample evenly across ALL speakers in the shard
    # (critical for proper speaker-disjoint train/dev/test splits!)
    spk_col = table["speaker_id"].to_pylist()
    by_speaker: dict[str, list[int]] = {}
    for i, spk in enumerate(spk_col):
        by_speaker.setdefault(str(spk).strip(), []).append(i)
    sorted_spks = sorted(by_speaker.keys())
    print(f"[VIVOS] Found {len(sorted_spks)} speakers in shard: {sorted_spks}")

    # Round-robin ordering across speakers
    ordered_indices: list[int] = []
    max_per_spk = max(len(v) for v in by_speaker.values())
    for k in range(max_per_spk):
        for spk in sorted_spks:
            lst = by_speaker[spk]
            if k < len(lst):
                ordered_indices.append(lst[k])

    records: List[dict] = []
    skipped = 0
    speakers = set()

    for idx in ordered_indices:
        if len(records) >= max_utts:
            break

        row = {col: table[col][idx].as_py() for col in table.column_names}
        audio_info = row.get("audio") or {}
        raw_bytes = audio_info.get("bytes")
        audio_path = audio_info.get("path") or ""

        try:
            if raw_bytes is not None:
                audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            else:
                audio, sr = sf.read(audio_path, dtype="float32")
        except Exception as exc:
            skipped += 1
            if skipped <= 5:
                print(f"  [warn] skipped row {idx}: {exc}")
            continue

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Resample về 16kHz nếu khác
        target_sr = 16000
        if sr != target_sr:
            new_len = max(1, int(round(len(audio) * target_sr / sr)))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, new_len),
                np.linspace(0, len(audio) - 1, len(audio)),
                audio,
            ).astype(np.float32)
            sr = target_sr

        dur = len(audio) / float(sr)
        if dur < 0.8 or dur > 10.0:
            skipped += 1
            continue

        speaker = str(row.get("speaker_id") or "").strip()
        if not speaker:
            # Suy ra speaker ID từ tên file chuẩn của VIVOS: VIVOSSPK01_R001.wav
            stem = Path(audio_path).stem
            speaker = stem.split("_")[0] if "_" in stem else f"unknown_{idx}"

        raw_text = str(row.get("sentence") or row.get("text") or "").strip()
        norm_text = normalize_vietnamese(raw_text)
        if not norm_text or len(norm_text.split()) < 2:
            skipped += 1
            continue

        utt_id = f"vivos_{len(records):04d}"
        rel_wav = Path(output_dir) / "wavs" / f"{utt_id}.wav"
        save_wav_mono(ROOT / rel_wav, audio, target_sr)

        speakers.add(speaker)
        records.append(
            {
                "id": utt_id,
                "audio": str(rel_wav).replace("\\", "/"),
                "text": norm_text,
                "raw_text": raw_text,
                "speaker": speaker,
                "duration": round(dur, 4),
                "split": "unsplit",
                "source": "AILAB-VNUHCM/vivos",
                "license": "CC-BY-NC-SA-4.0",
                "synthetic": False,
                "units": None,  # Sẽ được điền bởi 01c_align_offline.py
            }
        )

        if len(records) % 50 == 0:
            print(f"  downloaded {len(records)}/{max_utts} utts ({len(speakers)} speakers)...")

    save_jsonl(records, manifest_path)
    meta_path = out_dir / "download_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source": "AILAB-VNUHCM/vivos",
                "license": "CC-BY-NC-SA-4.0",
                "n_utterances": len(records),
                "n_speakers": len(speakers),
                "speakers": sorted(speakers),
                "skipped": skipped,
                "total_duration_sec": round(sum(r["duration"] for r in records), 2),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[OK] Saved {len(records)} VIVOS utterances ({len(speakers)} speakers, skipped={skipped})")
    print(f"     total duration = {sum(r['duration'] for r in records):.1f}s")
    print(f"     manifest -> {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-utts", type=int, default=320)
    parser.add_argument("--output-dir", default="data/vivos_raw")
    args = parser.parse_args()
    download_vivos_slice(max_utts=args.max_utts, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
