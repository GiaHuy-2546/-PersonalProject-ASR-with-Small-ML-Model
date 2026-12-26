"""Kaggle GPU Runner: pull code mới nhất từ GitHub public repo và chạy train_word_vivos_gpu.py."""

import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/GiaHuy-2546/-PersonalProject-ASR-with-Small-ML-Model.git"
REPO_DIR = Path("/kaggle/working/MiniASR")

def run(cmd: list[str], cwd: str | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)

if REPO_DIR.exists():
    run(["git", "pull"], cwd=str(REPO_DIR))
else:
    run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])

run(["nvidia-smi"])
run([sys.executable, "kaggle_job/train_word_vivos_gpu.py"], cwd=str(REPO_DIR))
