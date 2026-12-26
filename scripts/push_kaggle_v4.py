"""Push MiniASR v4 (multi-dataset VIVOS+FPT-FOSD+ViMD, mic-robust WordRecognizerV4) lên Kaggle GPU."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

token = os.getenv("KAGGLE_API_TOKEN", "").strip()
username = (os.getenv("KAGGLE_USERNAME") or os.getenv("username") or "").strip()
if not token or not username:
    raise SystemExit("Missing KAGGLE_API_TOKEN or username in .env")

os.environ["KAGGLE_API_TOKEN"] = token
os.environ["KAGGLE_USERNAME"] = username

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

DS_ID = f"{username}/miniasr-vivos-stage1-artifacts"
KERNEL_ID = f"{username}/miniasr-vivos-v4-multidataset"
action = sys.argv[1] if len(sys.argv) > 1 else "push"

if action == "push":
    kdir = ROOT / "artifacts" / "_kaggle_v4_push"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    shutil.copy2(ROOT / "kaggle_job" / "train_v4_multidataset_gpu.py", kdir / "train_v4_multidataset_gpu.py")
    meta = {
        "id": KERNEL_ID,
        "title": "MiniASR v4 MultiDataset GPU",
        "code_file": "train_v4_multidataset_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [DS_ID],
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
    out_dir = ROOT / "artifacts" / "kaggle_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(KERNEL_ID, path=str(out_dir))
    print("DOWNLOADED TO:", out_dir)
