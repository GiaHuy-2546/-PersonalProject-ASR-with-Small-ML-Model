"""Upload stage-1 artifacts (boundary_best.pt, word_best.pt, vocab, aligned jsonl)
lên Kaggle private dataset rồi push kernel Stage 2 (`ContextRefiner` + B0/B1/B2).
Không bao giờ in secret từ .env.
"""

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

DS_SLUG = "miniasr-vivos-stage1-artifacts"
DS_ID = f"{username}/{DS_SLUG}"
KERNEL_SLUG = "miniasr-vivos-context-gpu"
KERNEL_ID = f"{username}/{KERNEL_SLUG}"

action = sys.argv[1] if len(sys.argv) > 1 else "all"

if action in ("upload_ds", "all"):
    src = ROOT / "artifacts" / "kaggle_vivos" / "miniasr_out"
    stage_dir = ROOT / "artifacts" / "_ds_upload_stage1"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    for name in [
        "boundary_best.pt",
        "word_best.pt",
        "vivos_vocab.json",
        "vivos_train.jsonl",
        "vivos_dev.jsonl",
        "vivos_test.jsonl",
    ]:
        shutil.copy2(src / name, stage_dir / name)
    meta = {
        "title": "MiniASR VIVOS Stage1 Artifacts",
        "id": DS_ID,
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    try:
        api.dataset_create_new(str(stage_dir), dir_mode="zip", quiet=False)
        print(f"[OK] Created private Kaggle dataset: https://www.kaggle.com/datasets/{DS_ID}")
    except Exception as exc:
        print(f"[info] dataset_create_new: {exc}")
        api.dataset_create_version(str(stage_dir), version_notes="Update Stage 1 artifacts", dir_mode="zip")
        print(f"[OK] Updated dataset version: {DS_ID}")

if action in ("push_kernel", "all"):
    kdir = ROOT / "kaggle_stage2_job"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)
    shutil.copy2(ROOT / "kaggle_job" / "train_context_vivos_gpu.py", kdir / "train_context_vivos_gpu.py")
    kmeta = {
        "id": KERNEL_ID,
        "title": "MiniASR VIVOS Context GPU",
        "code_file": "train_context_vivos_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [DS_ID],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2), encoding="utf-8")
    res = api.kernels_push(str(kdir))
    print("PUSHED:", getattr(res, "ref", res))
    print("URL: https://www.kaggle.com/code/" + KERNEL_ID)

if action == "status":
    st = api.kernels_status(KERNEL_ID)
    print("STATUS:", getattr(st, "status", st), "| failure:", getattr(st, "failure_message", None))

if action == "output":
    out_dir = ROOT / "artifacts" / "kaggle_stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(KERNEL_ID, path=str(out_dir))
    print("DOWNLOADED TO:", out_dir)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(" ", p.relative_to(out_dir), f"({p.stat().st_size / 1024:.1f} KB)")
