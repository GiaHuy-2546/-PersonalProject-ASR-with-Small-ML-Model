"""Helper script để push Kaggle GPU kernel mà KHÔNG bao giờ in secrets từ .env."""

from __future__ import annotations

import json
import os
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

job_dir = ROOT / "kaggle_job"
slug = os.getenv("KAGGLE_SLUG", "miniasr-vivos-word-gpu-v2")
code_file = os.getenv("KAGGLE_CODE_FILE", "train_from_git_runner.py")
meta = {
    "id": f"{username}/{slug}",
    "title": "MiniASR VIVOS Word GPU v2",
    "code_file": code_file,
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}
with open(job_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

api = KaggleApi()
api.authenticate()
action = sys.argv[1] if len(sys.argv) > 1 else "push"

if action == "push":
    res = api.kernels_push(str(job_dir))
    print("PUSHED:", getattr(res, "ref", res))
    print("URL: https://www.kaggle.com/code/" + meta["id"])
elif action == "status":
    st = api.kernels_status(meta["id"])
    print("STATUS:", getattr(st, "status", st), "| failure:", getattr(st, "failure_message", None))
elif action == "output":
    out_dir = ROOT / "artifacts" / "kaggle_vivos"
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(meta["id"], path=str(out_dir))
    print("DOWNLOADED TO:", out_dir)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(out_dir), f"({p.stat().st_size / 1024:.1f} KB)")
