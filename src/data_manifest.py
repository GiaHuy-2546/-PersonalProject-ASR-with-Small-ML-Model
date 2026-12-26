"""Đọc, ghi, kiểm tra manifest JSONL, xây vocab và chia tập train/dev/test theo speaker."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from .text_utils import normalize_vietnamese, tokenize_units

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"


def load_jsonl(path: str | Path) -> List[dict]:
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return records


def save_jsonl(records: Iterable[dict], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def validate_manifest_record(
    rec: dict,
    unit: str = "syllable",
    check_audio_exists: bool = True,
    base_dir: str | Path = ".",
    duration_tol_sec: float = 0.05,
) -> List[str]:
    """Kiểm tra 1 bản ghi manifest. Trả về danh sách lỗi (rỗng nếu hợp lệ)."""
    errors: List[str] = []
    required_keys = ["id", "audio", "text", "duration", "split"]
    for k in required_keys:
        if k not in rec:
            errors.append(f"Missing required field '{k}'")
    if errors:
        return errors

    duration = float(rec["duration"])
    if duration <= 0:
        errors.append(f"Invalid duration {duration} (must be > 0)")

    if check_audio_exists:
        audio_path = Path(rec["audio"])
        if not audio_path.is_absolute():
            audio_path = Path(base_dir) / audio_path
        if not audio_path.exists():
            errors.append(f"Audio file not found: {audio_path}")

    units = rec.get("units")
    if units is not None:
        if not isinstance(units, list):
            errors.append("'units' must be a list or null")
            return errors

        prev_end = -1e-6
        unit_texts: List[str] = []
        for idx, u in enumerate(units):
            if "text" not in u or "start" not in u or "end" not in u:
                errors.append(f"Unit #{idx} missing text/start/end")
                continue
            start = float(u["start"])
            end = float(u["end"])
            if start < 0:
                errors.append(f"Unit #{idx} start {start} < 0")
            if start >= end:
                errors.append(f"Unit #{idx} start ({start}) >= end ({end})")
            if start < prev_end - 1e-4:
                errors.append(f"Unit #{idx} non-monotonic start ({start}) < prev_end ({prev_end})")
            if end > duration + duration_tol_sec:
                errors.append(f"Unit #{idx} end ({end}) exceeds duration ({duration})")
            prev_end = end
            unit_texts.append(normalize_vietnamese(str(u["text"])))

        expected_tokens = tokenize_units(str(rec["text"]), unit=unit)
        if unit_texts and expected_tokens != unit_texts:
            errors.append(
                f"Transcript/unit mismatch: text tokens={expected_tokens} vs units={unit_texts}"
            )

    return errors


def validate_manifest(
    records: Sequence[dict],
    unit: str = "syllable",
    check_audio_exists: bool = True,
    base_dir: str | Path = ".",
) -> Tuple[List[dict], List[Tuple[str, List[str]]]]:
    """Tách manifest thành (valid_records, rejected_[(id, errors)])."""
    valid: List[dict] = []
    rejected: List[Tuple[str, List[str]]] = []
    seen_ids = set()

    for rec in records:
        rec_id = str(rec.get("id", "<missing-id>"))
        errs = validate_manifest_record(
            rec, unit=unit, check_audio_exists=check_audio_exists, base_dir=base_dir
        )
        if rec_id in seen_ids:
            errs.append(f"Duplicate id: {rec_id}")
        seen_ids.add(rec_id)
        if errs:
            rejected.append((rec_id, errs))
        else:
            valid.append(rec)
    return valid, rejected


def split_by_speaker(
    records: Sequence[dict],
    train_ratio: float = 0.7,
    dev_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    """Chia speaker-disjoint train/dev/test để không lộ giọng người nói giữa các tập."""
    speakers = sorted({str(r["speaker"]) for r in records if r.get("speaker") is not None})
    if not speakers:
        raise ValueError("Records have no 'speaker' IDs; cannot perform speaker-disjoint split.")

    rng = random.Random(seed)
    rng.shuffle(speakers)

    n = len(speakers)
    n_train = max(1, int(round(n * train_ratio)))
    n_dev = max(1, int(round(n * dev_ratio))) if n >= 3 else 0
    if n_train + n_dev >= n and n >= 3:
        n_train = max(1, n - n_dev - 1)

    train_spk = set(speakers[:n_train])
    dev_spk = set(speakers[n_train : n_train + n_dev])

    splits: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}
    for r in records:
        spk = str(r["speaker"])
        if spk in train_spk:
            item = dict(r, split="train")
            splits["train"].append(item)
        elif spk in dev_spk:
            item = dict(r, split="dev")
            splits["dev"].append(item)
        else:
            item = dict(r, split="test")
            splits["test"].append(item)
    return splits


def build_vocab(records: Sequence[dict], min_freq: int = 1) -> Dict[str, int]:
    """Xây từ điển word -> id từ tập train (có PAD, UNK, BOS, EOS)."""
    counts: Dict[str, int] = {}
    for rec in records:
        if rec.get("units"):
            tokens = [normalize_vietnamese(u["text"]) for u in rec["units"]]
        else:
            tokens = normalize_vietnamese(rec["text"]).split()
        for tok in tokens:
            if tok:
                counts[tok] = counts.get(tok, 0) + 1

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, BOS_TOKEN: 2, EOS_TOKEN: 3}
    for word, freq in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if freq >= min_freq and word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def save_vocab(vocab: Dict[str, int], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: str | Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    with open(path, "r", encoding="utf-8") as f:
        word_to_id = json.load(f)
    id_to_word = {int(v): k for k, v in word_to_id.items()}
    return word_to_id, id_to_word
