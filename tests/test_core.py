"""Unit tests gọn nhẹ cho toàn bộ lõi `src/` mới của MiniASR."""

from __future__ import annotations

import math
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio import LogMel, SAMPLE_RATE, load_audio, split_chunks
from src.decode import (
    BOUNDARY,
    INSIDE_WORD,
    SILENCE,
    decode_segments,
    make_boundary_targets,
    segments_to_seconds,
)
from src.denoise import DeepFilterDenoiser
from src.lm import SimpleNgramLM
from src.models import MiniASR
from src.text import CTC_BLANK, Vocab, normalize_text, wer_cer


def test_audio_load_chunk_and_logmel() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = np.linspace(0, 2.0, int(44100 * 2.0), endpoint=False, dtype=np.float32)
        wave = 0.25 + 0.3 * np.sin(2 * np.pi * 220 * t)
        stereo = np.stack([wave, wave], axis=1)
        p = Path(td) / "sample.wav"
        sf.write(str(p), stereo, 44100)
        wav = load_audio(p)
        assert wav.shape == (2 * SAMPLE_RATE,)
        assert abs(float(wav.mean())) < 1e-3

    feat = LogMel(n_mels=80)(wav)
    assert tuple(feat.shape) == (201, 80)
    assert abs(float(feat.mean())) < 1e-4
    assert abs(float(feat.std()) - 1.0) < 1e-2

    long_wav = np.random.default_rng(0).normal(0, 0.1, 35 * SAMPLE_RATE).astype(np.float32)
    chunks = split_chunks(long_wav, chunk_sec=18.0)
    assert len(chunks) >= 2
    assert sum(len(c) for _, c in chunks) == len(long_wav)


def test_denoise_reduces_white_noise() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.08, SAMPLE_RATE).astype(np.float32)
    with DeepFilterDenoiser() as df:
        clean = df.enhance(noise)
    assert clean.shape == noise.shape
    assert np.isfinite(clean).all()
    assert float(np.sqrt(np.mean(clean * clean))) < float(np.sqrt(np.mean(noise * noise))) * 0.1


def test_text_vocab_and_metrics() -> None:
    nfd = unicodedata.normalize("NFD", "Xin chào, Việt_Nam!")
    assert normalize_text(nfd) == "xin chào việt nam"

    vocab = Vocab.build(["xin chào việt nam", "xin chào bạn", "hôm nay đẹp"], min_freq=2)
    assert vocab.num_words == 6  # 4 special tokens + xin, chào
    cids = vocab.encode_chars("xin")
    assert vocab.decode_ctc([CTC_BLANK, cids[0], cids[0], CTC_BLANK, cids[1], cids[2]]) == "xin"

    with tempfile.TemporaryDirectory() as td:
        vp = Path(td) / "vocab.json"
        vocab.save(vp)
        loaded = Vocab.load(vp)
        assert loaded.w2i == vocab.w2i and loaded.c2i == vocab.c2i

    metrics = wer_cer(["xin chào việt nam"], ["xin chào nam"])
    assert metrics["wer"] == 0.25 and metrics["wer_edits"] == 1 and metrics["wer_total"] == 4


def test_decode_roundtrip_silence_and_max_seg() -> None:
    spans = [(0.10, 0.40), (0.42, 0.78), (0.80, 1.15)]
    y = make_boundary_targets(130, spans, hop_ms=10.0)
    assert y[0] == SILENCE and y[25] == INSIDE_WORD and y[41] == BOUNDARY

    probs = np.zeros((130, 3), dtype=np.float32)
    probs[np.arange(130), y] = 0.94
    probs[probs == 0] = 0.03
    segs = decode_segments(probs)
    assert len(segs) == 3
    secs = segments_to_seconds(segs)
    assert secs[0][0] < 0.15 and secs[-1][1] > 1.10

    all_sil = np.zeros((50, 3), dtype=np.float32)
    all_sil[:, SILENCE] = 1.0
    assert decode_segments(all_sil) == []

    # Đoạn quá dài (>850ms) phải được ép tách thành nhiều đoạn <= max_seg_ms
    long_speech = np.zeros((200, 3), dtype=np.float32)
    long_speech[:, INSIDE_WORD] = 0.9
    long_speech[:, SILENCE] = 0.05
    long_speech[:, BOUNDARY] = 0.05
    split_segs = decode_segments(long_speech, max_seg_ms=850.0)
    assert len(split_segs) >= 3
    assert all((e - s) <= 85 for s, e in split_segs)


def test_ngram_lm_reranks_close_candidates() -> None:
    lm = SimpleNgramLM()
    lm.fit(["nửa vòng trái đất"] * 20 + ["chúng tôi đi học"] * 5 + ["còn nữa"] * 5)
    cands = [["nữa", "nửa"], ["vòng", "phòng"], ["trái"], ["đất"]]
    lps = [[math.log(0.45), math.log(0.42)], [math.log(0.9), math.log(0.1)], [0.0], [0.0]]
    chosen = lm.decode_top_k(cands, lps, lm_weight=0.5)
    assert chosen == ["nửa", "vòng", "trái", "đất"], chosen
    assert lm.decode_top_k([], []) == []


def test_miniasr_model_forward_backward_and_empty_segs() -> None:
    model = MiniASR(num_words=100, num_chars=30, n_mels=80, cnn_channels=32, gru_hidden=32, gru_layers=2, embed_dim=48)
    feats = torch.randn(2, 60, 80)
    lens = torch.tensor([60, 45])
    h, b_lg = model.encode(feats, lens)
    assert h.shape == (2, 60, 64) and b_lg.shape == (2, 60, 3)

    empty_w, empty_c = model.classify_segments(h, [[], []])
    assert empty_w.shape == (0, 100) and empty_c == []

    segs = [[(5, 25), (25, 50)], [(3, 40)]]
    w_lg, c_list = model.classify_segments(h, segs)
    assert w_lg.shape == (3, 100) and [c.shape for c in c_list] == [(20, 30), (25, 30), (37, 30)]

    loss = 0.5 * F.cross_entropy(b_lg.view(-1, 3), torch.randint(0, 3, (2, 60)).view(-1)) + F.cross_entropy(
        w_lg, torch.randint(0, 100, (3,))
    )
    loss.backward()
    assert model.encoder.stem[0].weight.grad is not None
