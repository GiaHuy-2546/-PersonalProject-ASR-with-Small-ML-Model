"""Bước 6: CLI inference cho 1 file WAV tiếng Việt -> JSON transcript.

Chạy:
  .venv/bin/python scripts/06_infer.py --audio <path.wav> --config configs/infer.yaml
  .venv/bin/python scripts/06_infer.py --audio <path.wav> --no-context
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import WordCentricASR


def main() -> None:
    parser = argparse.ArgumentParser(description="Word-Centric Vietnamese ASR inference CLI")
    parser.add_argument("--audio", required=True, help="Path to mono WAV file")
    parser.add_argument("--config", default="configs/infer.yaml")
    parser.add_argument("--no-context", action="store_true", help="Disable context refiner")
    parser.add_argument("--device", default=None, help="Override device (cpu/cuda)")
    args = parser.parse_args()

    asr = WordCentricASR(config_path=ROOT / args.config, device=args.device)
    result = asr.transcribe(args.audio, use_context=not args.no_context)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
