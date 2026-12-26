"""Unit tests cho toàn bộ các thành phần cốt lõi của Word-Centric Vietnamese ASR."""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio, frame_to_time, time_to_frame, trim_segment_silence
from src.ngram_lm import SimpleNgramLM
from src.boundary_labels import (
    boundaries_to_segments,
    make_boundary_targets,
    match_boundaries_one_to_one,
    pick_boundary_peaks,
)
from src.data_manifest import split_by_speaker, validate_manifest_record
from src.model_boundary import BoundaryDetector
from src.model_context import ContextRefiner
from src.model_word import WordRecognizer
from src.text_utils import compute_cer, compute_wer, normalize_vietnamese, tokenize_units


def test_unicode_normalization_and_tones():
    # NFD vs NFC của "bật đèn lên" phải chuẩn hoá giống nhau và giữ nguyên thanh điệu
    nfd = unicodedata.normalize("NFD", "Bật Đèn, Lên!")
    nfc = unicodedata.normalize("NFC", "bật đèn lên")
    assert normalize_vietnamese(nfd) == normalize_vietnamese(nfc) == "bật đèn lên"


def test_tokenize_syllable_and_lexical():
    assert tokenize_units("học sinh về nhà", unit="syllable") == ["học", "sinh", "về", "nhà"]
    assert tokenize_units("học sinh về nhà", unit="lexical_word", lexical_dict=["học sinh"]) == [
        "học_sinh",
        "về",
        "nhà",
    ]


def test_wer_and_cer():
    wer, edits, total = compute_wer(["bật đèn lên"], ["bật đèn nên"])
    assert edits == 1 and total == 3
    assert abs(wer - (1 / 3)) < 1e-6
    cer, c_edits, c_total = compute_cer(["bật đèn"], ["bật đèn"])
    assert cer == 0.0 and c_edits == 0 and c_total > 0


def test_frame_time_mapping_and_crop():
    assert abs(frame_to_time(25, hop_length_ms=10.0) - 0.25) < 1e-6
    assert time_to_frame(0.25, hop_length_ms=10.0) == 25
    wav = np.zeros(16000, dtype=np.float32)
    seg = crop_audio(wav, 0.2, 0.5, sample_rate=16000, pad_ms=30.0)
    assert len(seg) == int(round((0.3 + 0.06) * 16000))


def test_manifest_validation():
    good = {
        "id": "u1",
        "audio": "nonexistent.wav",
        "text": "bật đèn",
        "duration": 1.0,
        "split": "train",
        "units": [
            {"text": "bật", "start": 0.1, "end": 0.4},
            {"text": "đèn", "start": 0.45, "end": 0.8},
        ],
    }
    assert validate_manifest_record(good, check_audio_exists=False) == []

    bad = dict(good, units=[{"text": "bật", "start": 0.5, "end": 0.4}, {"text": "đèn", "start": 0.3, "end": 1.5}])
    errs = validate_manifest_record(bad, check_audio_exists=False)
    assert len(errs) >= 2


def test_deterministic_speaker_split():
    recs = [{"id": f"u{i}", "speaker": f"s{i % 6}"} for i in range(24)]
    s1 = split_by_speaker(recs, seed=7)
    s2 = split_by_speaker(recs, seed=7)
    assert {r["id"] for r in s1["train"]} == {r["id"] for r in s2["train"]}
    # Đảm bảo không trùng speaker giữa các tập
    spk_tr = {r["speaker"] for r in s1["train"]}
    spk_dv = {r["speaker"] for r in s1["dev"]}
    spk_te = {r["speaker"] for r in s1["test"]}
    assert spk_tr.isdisjoint(spk_dv) and spk_tr.isdisjoint(spk_te) and spk_dv.isdisjoint(spk_te)


def test_boundary_targets_peaks_and_matching():
    units = [
        {"text": "bật", "start": 0.0, "end": 0.30},
        {"text": "đèn", "start": 0.30, "end": 0.65},
        {"text": "lên", "start": 0.65, "end": 1.00},
    ]
    targets = make_boundary_targets(100, units, hop_length_ms=10.0, tolerance_ms=40.0, target_type="gaussian")
    assert targets[30] > 0.9 and targets[65] > 0.9
    assert targets[0] < 0.01 and targets[99] < 0.01

    peaks = pick_boundary_peaks(targets, hop_length_ms=10.0, threshold=0.5, min_spacing_ms=100.0, smooth_frames=3)
    tp, fp, fn, _errs = match_boundaries_one_to_one(peaks, [0.30, 0.65], tolerance_ms=50.0)
    assert tp == 2 and fp == 0 and fn == 0

    segs = boundaries_to_segments(peaks, duration_sec=1.0)
    assert len(segs) == 3
    assert segs[0][0] == 0.0 and segs[-1][1] == 1.0


def test_model_shapes_and_masking():
    extractor = LogMelExtractor(sample_rate=16000, n_mels=40)
    wav = np.random.randn(8000).astype(np.float32) * 0.05
    mel = extractor(wav)
    assert mel.ndim == 2 and mel.shape[1] == 40

    b_model = BoundaryDetector(n_mels=40, cnn_channels=16, gru_hidden=16)
    b_out = b_model(mel.unsqueeze(0), torch.tensor([mel.size(0)]))
    assert b_out.shape == (1, mel.size(0))

    w_model = WordRecognizer(vocab_size=24, n_mels=40, cnn_channels=16, gru_hidden=16, embed_dim=32, pooling="attentive")
    logits, emb = w_model(mel.unsqueeze(0), torch.tensor([mel.size(0)]))
    assert logits.shape == (1, 24) and emb.shape == (1, 32)

    c_model = ContextRefiner(vocab_size=24, d_model=32, n_heads=4, n_layers=1, ff_dim=64)
    cand_ids = torch.randint(1, 24, (2, 4, 5))
    cand_lps = torch.randn(2, 4, 5)
    seq_mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    cand_mask = torch.ones_like(cand_ids, dtype=torch.bool)
    cand_mask[:, :, 4] = False
    scores = c_model(cand_ids, cand_lps, seq_mask, cand_mask)
    assert scores.shape == (2, 4, 5)
    assert torch.all(scores[:, :, 4] < -1e8)


def test_trim_segment_silence():
    sr = 16000
    sil = np.zeros(int(0.5 * sr), dtype=np.float32)
    t = np.linspace(0, 0.25, int(0.25 * sr), endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    wav = np.concatenate([sil, tone, sil])
    trimmed = trim_segment_silence(wav, sample_rate=sr, pad_ms=30.0)
    # Sau khi cắt, độ dài phải gần với 0.25s + 2*0.03s = 0.31s (ngắn hơn rất nhiều so với 1.25s)
    assert len(trimmed) < 0.45 * sr
    assert len(trimmed) > 0.22 * sr


def test_simple_ngram_lm():
    lm = SimpleNgramLM()
    lm.fit(["bật đèn lên", "bật đèn lên", "tắt đèn đi", "bật quạt lên"])
    # Khi acoustic hơi phân vân giữa "nên" và "lên" sau "bật đèn", LM phải chọn "lên"
    decoded = lm.decode_top_k(
        cand_words=[["bật", "mở"], ["đèn", "cửa"], ["nên", "lên"]],
        cand_log_probs=[[-0.1, -2.0], [-0.1, -2.0], [-0.6, -0.7]],
        lm_weight=0.5,
    )
    assert decoded == ["bật", "đèn", "lên"]

