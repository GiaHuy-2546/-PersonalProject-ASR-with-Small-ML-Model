"""Upload checkpoint v5 (12 MB) lên Kaggle dataset riêng + đẩy job MiniASR v6 finetune (noise + music + babble)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

token = (os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_API_KEY") or "").strip()
username = (os.getenv("KAGGLE_USERNAME") or os.getenv("username") or "").strip()
if not token or not username:
    raise SystemExit("Missing KAGGLE_API_TOKEN/KAGGLE_API_KEY or username in .env")

os.environ["KAGGLE_API_TOKEN"] = token
os.environ["KAGGLE_USERNAME"] = username

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

DATASET_ID = f"{username}/miniasr-v5-checkpoint"
KERNEL_ID = f"{username}/miniasr-v6-noise-music-gpu"
V5_SRC = ROOT / "artifacts" / "kaggle_v5" / "miniasr_v5"
action = sys.argv[1] if len(sys.argv) > 1 else "push"


def upload_v5_dataset() -> None:
    if not (V5_SRC / "word_v5_best.pt").exists():
        raise SystemExit(f"Missing v5 checkpoint at {V5_SRC}")
    ds_dir = ROOT / "artifacts" / "_kaggle_v5_ds"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)
    for fn in ["boundary_v5_best.pt", "word_v5_best.pt", "v5_vocab.json", "v5_chars.json", "v5_train_texts.txt"]:
        shutil.copy2(V5_SRC / fn, ds_dir / fn)
    meta = {
        "title": "MiniASR v5 Checkpoint",
        "id": DATASET_ID,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    try:
        api.dataset_create_new(str(ds_dir), public=False, quiet=False)
        print("CREATED DATASET:", DATASET_ID)
    except Exception as exc:
        print(f"[info] dataset_create_new skipped/failed ({exc}) -> trying new version...")
        api.dataset_create_version(str(ds_dir), version_notes="Update MiniASR v5 checkpoint", quiet=False)
        print("UPDATED DATASET:", DATASET_ID)


if action == "upload-base":
    upload_v5_dataset()
elif action == "push":
    if "--skip-upload" not in sys.argv:
        upload_v5_dataset()
    kdir = ROOT / "artifacts" / "_kaggle_v6_push"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    shutil.copy2(ROOT / "kaggle_job" / "finetune_v6_noise_music_gpu.py", kdir / "finetune_v6_noise_music_gpu.py")
    meta = {
        "id": KERNEL_ID,
        "title": "MiniASR v6 Noise Music GPU",
        "code_file": "finetune_v6_noise_music_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [DATASET_ID],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    res = api.kernels_push(str(kdir))
    print("PUSHED:", getattr(res, "ref", res))
    print("URL: https://www.kaggle.com/code/" + KERNEL_ID)
elif action == "status":
    st = api.kernels_status(KERNEL_ID)
    print("STATUS:", getattr(st, "status", st), "| failure:", getattr(st, "failure_message", None))
elif action == "output":
    out_dir = ROOT / "artifacts" / "kaggle_v6"
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(KERNEL_ID, path=str(out_dir))
    print("DOWNLOADED TO:", out_dir)
else:
    raise SystemExit("Usage: push_kaggle_v6.py [upload-base|push [--skip-upload]|status|output]")
