"""Bước 1: Chuẩn bị dữ liệu & tạo manifest JSONL (mặc định dùng synthetic fixture để học & test).

Chạy:
  .venv/bin/python scripts/01_prepare_data.py --config configs/data.yaml

LƯU Ý QUAN TRỌNG:
- Synthetic fixture được đánh dấu rõ ràng `synthetic: true` và `source: "synthetic_fixture"`.
- KHÔNG bao giờ dùng kết quả synthetic như thể đó là kết quả trên tiếng Việt tự nhiên thật.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import crop_audio, load_wav_mono, save_wav_mono
from src.data_manifest import build_vocab, save_jsonl, save_vocab, validate_manifest
from src.text_utils import normalize_vietnamese

# 20 âm tiết tiếng Việt phổ biến (lệnh nhà thông minh + giao tiếp cơ bản).
# Mỗi âm tiết được gán đặc trưng tần số (f1, f2, f3) & đường cong cao độ (pitch contour) riêng
# để mô phỏng sự khác biệt âm sắc + thanh điệu trong fixture tổng hợp.
SYLLABLE_SPECS: Dict[str, Tuple[float, float, float, float, float]] = {
    # word: (f1_hz, f2_hz, f3_hz, pitch_start_ratio, pitch_end_ratio)
    "bật": (320, 950, 2100, 1.00, 0.82),
    "tắt": (340, 1150, 2350, 1.08, 1.25),
    "đèn": (460, 1650, 2500, 0.96, 0.78),
    "lên": (410, 1950, 2650, 1.00, 1.05),
    "xuống": (390, 820, 2250, 1.05, 1.30),
    "mở": (560, 1300, 2400, 0.92, 0.74),
    "đóng": (520, 900, 2150, 1.02, 1.28),
    "cửa": (430, 1220, 2300, 0.88, 0.98),
    "quạt": (610, 1080, 2200, 0.95, 0.75),
    "tăng": (680, 1450, 2550, 1.00, 1.02),
    "giảm": (640, 1750, 2600, 0.85, 0.96),
    "âm": (500, 1050, 2050, 0.98, 1.00),
    "lượng": (370, 1400, 2450, 0.90, 0.70),
    "xin": (290, 2150, 2900, 1.00, 1.04),
    "chào": (720, 1250, 2400, 0.94, 0.76),
    "cảm": (700, 1550, 2500, 0.86, 0.97),
    "ơn": (480, 1480, 2350, 1.01, 1.02),
    "tạm": (660, 1180, 2280, 0.88, 0.72),
    "biệt": (310, 2050, 2750, 0.84, 0.68),
    "nhà": (740, 1320, 2320, 0.93, 0.77),
}

# Các mẫu câu tiếng Việt có nghĩa (2-5 âm tiết) để Context Refiner học quy luật ngữ cảnh.
PHRASE_TEMPLATES: List[List[str]] = [
    ["bật", "đèn"],
    ["tắt", "đèn"],
    ["bật", "đèn", "lên"],
    ["tắt", "đèn", "nhà"],
    ["mở", "cửa"],
    ["đóng", "cửa"],
    ["mở", "cửa", "nhà"],
    ["đóng", "cửa", "nhà"],
    ["bật", "quạt"],
    ["tắt", "quạt"],
    ["bật", "quạt", "lên"],
    ["tăng", "âm", "lượng"],
    ["giảm", "âm", "lượng"],
    ["tăng", "âm", "lượng", "lên"],
    ["giảm", "âm", "lượng", "xuống"],
    ["xin", "chào"],
    ["cảm", "ơn"],
    ["tạm", "biệt"],
    ["xin", "chào", "cảm", "ơn"],
    ["bật", "đèn", "bật", "quạt"],
    ["tắt", "đèn", "đóng", "cửa"],
    ["mở", "cửa", "bật", "đèn", "lên"],
    ["tắt", "quạt", "tắt", "đèn", "nhà"],
]


def synthesize_syllable(
    word: str,
    rng: np.random.Generator,
    sample_rate: int,
    spk_pitch_hz: float,
    spk_formant_scale: float,
    duration_sec: float | None = None,
) -> np.ndarray:
    """Tạo sóng âm tổng hợp cho 1 âm tiết với formant + pitch contour + nhiễu nhẹ."""
    f1, f2, f3, p0, p1 = SYLLABLE_SPECS[word]
    dur = duration_sec if duration_sec is not None else float(rng.uniform(0.18, 0.30))
    n = max(160, int(round(dur * sample_rate)))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    # Cao độ (f0) biến thiên mượt theo đường cong thanh điệu
    pitch_curve = spk_pitch_hz * np.linspace(p0, p1, n, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(pitch_curve) / float(sample_rate)

    # Trộn hài của f0 với các sóng formant f1, f2, f3
    f_jit = float(rng.uniform(0.96, 1.04)) * spk_formant_scale
    sig = (
        0.35 * np.sin(phase)
        + 0.30 * np.sin(2.0 * np.pi * (f1 * f_jit) * t)
        + 0.22 * np.sin(2.0 * np.pi * (f2 * f_jit) * t)
        + 0.13 * np.sin(2.0 * np.pi * (f3 * f_jit) * t)
    ).astype(np.float32)

    # Envelope (attack/release) mượt để tạo chuyển tiếp tự nhiên
    attack = max(1, int(0.025 * sample_rate))
    release = max(1, int(0.035 * sample_rate))
    env = np.ones(n, dtype=np.float32)
    env[: min(attack, n)] = np.linspace(0.0, 1.0, min(attack, n), dtype=np.float32)
    env[-min(release, n) :] = np.linspace(1.0, 0.0, min(release, n), dtype=np.float32)
    sig *= env

    # Nhiễu nền nhẹ
    noise = rng.normal(0.0, float(rng.uniform(0.005, 0.015)), size=n).astype(np.float32)
    sig = sig * float(rng.uniform(0.65, 0.90)) + noise
    return np.clip(sig, -1.0, 1.0)


def build_synthetic_dataset(cfg: dict) -> None:
    seed = int(cfg.get("seed", 42))
    sr = int(cfg.get("sample_rate", 16000))
    unit = str(cfg.get("unit", "syllable"))
    pad_ms = float(cfg.get("crop_pad_ms", 30.0))

    data_dir = ROOT / cfg["data_dir"]
    manifest_dir = ROOT / cfg["manifest_dir"]
    crops_dir = ROOT / cfg["crops_dir"]
    vocab_path = ROOT / "artifacts" / "vocab.json"
    report_path = ROOT / cfg["report_path"]

    rng = np.random.default_rng(seed)
    words = list(SYLLABLE_SPECS.keys())

    # Tạo danh sách speaker tách biệt hoàn toàn giữa train / dev / test
    split_specs = [
        ("train", int(cfg.get("num_speakers_train", 6)), int(cfg.get("continuous_per_speaker_train", 18))),
        ("dev", int(cfg.get("num_speakers_dev", 2)), int(cfg.get("continuous_per_speaker_dev", 10))),
        ("test", int(cfg.get("num_speakers_test", 2)), int(cfg.get("continuous_per_speaker_test", 10))),
    ]
    isolated_per_word = int(cfg.get("isolated_per_word_per_speaker", 2))

    isolated_train: List[dict] = []
    split_records: Dict[str, List[dict]] = {"train": [], "dev": [], "test": []}
    spk_counter = 0

    for split_name, n_spk, n_cont in split_specs:
        for _ in range(n_spk):
            spk_counter += 1
            spk_id = f"syn_spk{spk_counter:02d}"
            spk_pitch = float(rng.uniform(120.0, 240.0))
            spk_formant_scale = float(rng.uniform(0.92, 1.08))

            # 1. Tạo isolated word audio (chỉ dùng train tập trung cho Word Recognizer)
            if split_name == "train":
                for w in words:
                    for rep in range(isolated_per_word):
                        wav = synthesize_syllable(w, rng, sr, spk_pitch, spk_formant_scale)
                        rel_audio = Path(cfg["data_dir"]) / "isolated" / f"{spk_id}_{w}_{rep}.wav"
                        save_wav_mono(ROOT / rel_audio, wav, sr)
                        dur = len(wav) / float(sr)
                        isolated_train.append(
                            {
                                "id": f"iso_{spk_id}_{w}_{rep}",
                                "audio": str(rel_audio).replace("\\", "/"),
                                "text": w,
                                "raw_text": w,
                                "speaker": spk_id,
                                "duration": round(dur, 4),
                                "split": "train",
                                "source": "synthetic_fixture",
                                "synthetic": True,
                                "units": [{"text": w, "start": 0.0, "end": round(dur, 4)}],
                            }
                        )

            # 2. Tạo câu liên tục (continuous) có ranh giới chính xác
            for utt_i in range(n_cont):
                phrase = PHRASE_TEMPLATES[int(rng.integers(0, len(PHRASE_TEMPLATES)))]
                lead_sil = float(rng.uniform(0.03, 0.06))
                parts: List[np.ndarray] = [
                    rng.normal(0.0, 0.008, int(round(lead_sil * sr))).astype(np.float32)
                ]
                cursor = len(parts[0]) / float(sr)
                units: List[dict] = []

                for w_idx, w in enumerate(phrase):
                    seg = synthesize_syllable(w, rng, sr, spk_pitch, spk_formant_scale)
                    start = cursor
                    parts.append(seg)
                    cursor += len(seg) / float(sr)
                    units.append(
                        {"text": w, "start": round(start, 4), "end": round(cursor, 4)}
                    )
                    if w_idx < len(phrase) - 1:
                        gap = float(rng.uniform(0.015, 0.05))
                        gap_wav = rng.normal(0.0, 0.008, int(round(gap * sr))).astype(np.float32)
                        parts.append(gap_wav)
                        cursor += len(gap_wav) / float(sr)

                tail_sil = float(rng.uniform(0.03, 0.06))
                parts.append(rng.normal(0.0, 0.008, int(round(tail_sil * sr))).astype(np.float32))
                full_wav = np.concatenate(parts)
                duration = len(full_wav) / float(sr)

                utt_id = f"{split_name}_{spk_id}_{utt_i:03d}"
                rel_audio = Path(cfg["data_dir"]) / split_name / f"{utt_id}.wav"
                save_wav_mono(ROOT / rel_audio, full_wav, sr)
                text = " ".join(phrase)
                split_records[split_name].append(
                    {
                        "id": utt_id,
                        "audio": str(rel_audio).replace("\\", "/"),
                        "text": normalize_vietnamese(text),
                        "raw_text": text,
                        "speaker": spk_id,
                        "duration": round(duration, 4),
                        "split": split_name,
                        "source": "synthetic_fixture",
                        "synthetic": True,
                        "units": units,
                    }
                )

    # Validate tất cả manifests
    all_rejected = []
    for name, recs in [("isolated_train", isolated_train)] + list(split_records.items()):
        valid, rej = validate_manifest(recs, unit=unit, check_audio_exists=True, base_dir=ROOT)
        if rej:
            all_rejected.extend([(name, r_id, errs) for r_id, errs in rej])
        save_jsonl(valid, manifest_dir / f"{name}.jsonl")

    # Cắt các đoạn từ từ câu liên tục train -> manifest cho Stage B của Word Recognizer
    cont_crops: List[dict] = []
    for rec in split_records["train"]:
        audio, _ = load_wav_mono(ROOT / rec["audio"], target_sr=sr)
        for u_idx, u in enumerate(rec["units"]):
            seg_wav = crop_audio(audio, u["start"], u["end"], sample_rate=sr, pad_ms=pad_ms)
            rel_crop = Path(cfg["crops_dir"]) / f"{rec['id']}_u{u_idx:02d}.wav"
            save_wav_mono(ROOT / rel_crop, seg_wav, sr)
            dur = len(seg_wav) / float(sr)
            cont_crops.append(
                {
                    "id": f"crop_{rec['id']}_u{u_idx:02d}",
                    "audio": str(rel_crop).replace("\\", "/"),
                    "text": u["text"],
                    "speaker": rec["speaker"],
                    "source_utterance": rec["id"],
                    "duration": round(dur, 4),
                    "split": "train",
                    "source": "synthetic_fixture_crop",
                    "synthetic": True,
                    "units": [{"text": u["text"], "start": 0.0, "end": round(dur, 4)}],
                }
            )
    save_jsonl(cont_crops, manifest_dir / "continuous_crops_train.jsonl")

    # Xây vocab CHỈ từ tập train
    vocab = build_vocab(isolated_train + split_records["train"])
    save_vocab(vocab, vocab_path)

    # Viết reports/data_report.md
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "# Data Report",
        "",
        "> **Lưu ý trung thực dữ liệu**: Bộ dữ liệu hiện tại là **synthetic_fixture** (tự sinh bằng sóng formant + pitch contour) chỉ để kiểm tra đường ống end-to-end, unit test và học kiến trúc. **Chưa có dataset tiếng Việt thật được tải về.**",
        "",
        "## Thống kê",
        f"- Đơn vị (unit): `{unit}`",
        f"- Sample rate: `{sr} Hz` (mono PCM 16-bit)",
        f"- Vocab size (bao gồm PAD/UNK/BOS/EOS): `{len(vocab)}` ({len(words)} âm tiết)",
        f"- Isolated words (train): `{len(isolated_train)}` files",
        f"- Continuous train: `{len(split_records['train'])}` câu (`{len(cont_crops)}` cropped segments)",
        f"- Continuous dev: `{len(split_records['dev'])}` câu",
        f"- Continuous test: `{len(split_records['test'])}` câu",
        f"- Rejected records: `{len(all_rejected)}`",
        "",
        "## Phân chia người nói (speaker-disjoint)",
        f"- Train speakers: `{sorted({r['speaker'] for r in split_records['train']})}`",
        f"- Dev speakers: `{sorted({r['speaker'] for r in split_records['dev']})}`",
        f"- Test speakers: `{sorted({r['speaker'] for r in split_records['test']})}`",
        "",
        "## Danh sách âm tiết (vocab)",
        ", ".join(words),
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"[OK] Prepared synthetic fixture in {data_dir}")
    print(f"     vocab={len(vocab)}, iso_train={len(isolated_train)}, train={len(split_records['train'])}, dev={len(split_records['dev'])}, test={len(split_records['test'])}, rejected={len(all_rejected)}")
    print(f"     report -> {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg.get("mode", "synthetic") == "synthetic":
        build_synthetic_dataset(cfg)
    else:
        raise NotImplementedError("Only mode='synthetic' is enabled until a real Vietnamese dataset is provided.")


if __name__ == "__main__":
    main()
