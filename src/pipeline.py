"""Pipeline inference end-to-end: WAV -> cắt từ -> nhận dạng top-K -> tinh chỉnh ngữ cảnh -> JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from .audio_features import LogMelExtractor, crop_audio, load_wav_mono, trim_segment_silence
from .boundary_labels import boundaries_to_segments, pick_boundary_peaks
from .data_manifest import load_vocab
from .model_boundary import BoundaryDetector
from .model_context import ContextRefiner
from .model_word import WordRecognizer


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


class WordCentricASR:
    """Bọc 3 mô hình độc lập thành 1 pipeline suy luận thống nhất."""

    def __init__(self, config_path: str | Path = "configs/infer.yaml", device: str | None = None) -> None:
        self.cfg = load_yaml(config_path)
        self.device = resolve_device(device or self.cfg.get("device", "cpu"))
        self.sample_rate = int(self.cfg.get("sample_rate", 16000))
        self.hop_length_ms = float(self.cfg.get("hop_length_ms", 10.0))
        self.unit = str(self.cfg.get("unit", "syllable"))

        self.word_to_id, self.id_to_word = load_vocab(self.cfg["vocab_path"])
        self.extractor = LogMelExtractor(
            sample_rate=self.sample_rate,
            n_mels=int(self.cfg.get("n_mels", 40)),
            win_length_ms=float(self.cfg.get("win_length_ms", 25.0)),
            hop_length_ms=self.hop_length_ms,
        )

        # 1. Load Boundary Detector
        b_ckpt = torch.load(self.cfg["boundary_checkpoint"], map_location=self.device, weights_only=True)
        b_args = b_ckpt["model_args"]
        self.boundary_model = BoundaryDetector(**b_args).to(self.device)
        self.boundary_model.load_state_dict(b_ckpt["state_dict"])
        self.boundary_model.eval()

        # 2. Load Word Recognizer
        w_ckpt = torch.load(self.cfg["word_checkpoint"], map_location=self.device, weights_only=True)
        w_args = w_ckpt["model_args"]
        self.word_model = WordRecognizer(**w_args).to(self.device)
        self.word_model.load_state_dict(w_ckpt["state_dict"])
        self.word_model.eval()

        # 3. Load Context Refiner (optional if checkpoint exists)
        self.context_model: Optional[ContextRefiner] = None
        ctx_path = self.cfg.get("context_checkpoint")
        if ctx_path and Path(ctx_path).exists():
            c_ckpt = torch.load(ctx_path, map_location=self.device, weights_only=True)
            c_args = c_ckpt["model_args"]
            self.context_model = ContextRefiner(**c_args).to(self.device)
            self.context_model.load_state_dict(c_ckpt["state_dict"])
            self.context_model.eval()

    @torch.no_grad()
    def predict_boundaries(self, audio: np.ndarray) -> List[float]:
        feats = self.extractor(audio).unsqueeze(0).to(self.device)  # (1, T, n_mels)
        logits = self.boundary_model(feats)
        probs = torch.sigmoid(logits)[0].cpu().numpy()
        return pick_boundary_peaks(
            probs,
            hop_length_ms=self.hop_length_ms,
            threshold=float(self.cfg.get("boundary_threshold", 0.45)),
            min_spacing_ms=float(self.cfg.get("min_spacing_ms", 120.0)),
            smooth_frames=int(self.cfg.get("smooth_frames", 3)),
        )

    @torch.no_grad()
    def recognize_segments(
        self,
        audio: np.ndarray,
        segments: Sequence[Tuple[float, float]],
        trim_silence: bool | None = None,
    ) -> Tuple[List[List[int]], List[List[float]]]:
        top_k = int(self.cfg.get("top_k", 5))
        pad_ms = float(self.cfg.get("crop_pad_ms", 30.0))
        do_trim = bool(self.cfg.get("trim_silence", True)) if trim_silence is None else trim_silence

        all_ids: List[List[int]] = []
        all_log_probs: List[List[float]] = []
        for s, e in segments:
            seg_wav = crop_audio(audio, s, e, sample_rate=self.sample_rate, pad_ms=pad_ms)
            if do_trim:
                seg_wav = trim_segment_silence(seg_wav, sample_rate=self.sample_rate, pad_ms=pad_ms)
            feats = self.extractor(seg_wav).unsqueeze(0).to(self.device)
            logits, _emb = self.word_model(feats)
            log_probs = torch.log_softmax(logits[0], dim=-1)
            k = min(top_k, log_probs.numel())
            vals, idxs = torch.topk(log_probs, k=k)
            all_ids.append([int(i) for i in idxs.cpu().tolist()])
            all_log_probs.append([float(v) for v in vals.cpu().tolist()])
        return all_ids, all_log_probs

    @torch.no_grad()
    def refine_context(
        self, cand_ids: List[List[int]], cand_log_probs: List[List[float]]
    ) -> List[int]:
        if not cand_ids or self.context_model is None:
            return [ids[0] for ids in cand_ids]

        ids_t = torch.tensor([cand_ids], dtype=torch.long, device=self.device)
        lp_t = torch.tensor([cand_log_probs], dtype=torch.float32, device=self.device)
        seq_mask = torch.ones((1, len(cand_ids)), dtype=torch.bool, device=self.device)
        cand_mask = torch.ones_like(ids_t, dtype=torch.bool)
        scores = self.context_model(ids_t, lp_t, seq_mask, cand_mask)[0]  # (L, K)
        best_k = scores.argmax(dim=-1).cpu().tolist()
        return [cand_ids[pos][k] for pos, k in enumerate(best_k)]

    def transcribe(
        self,
        audio_path: str | Path,
        use_context: bool = True,
        oracle_segments: Sequence[Tuple[float, float]] | None = None,
    ) -> dict:
        audio, sr = load_wav_mono(audio_path, target_sr=self.sample_rate)
        duration = len(audio) / float(sr)

        if oracle_segments is not None:
            segments = list(oracle_segments)
        else:
            bounds = self.predict_boundaries(audio)
            segments = boundaries_to_segments(
                bounds,
                duration_sec=duration,
                min_segment_ms=float(self.cfg.get("min_segment_ms", 80.0)),
                max_segment_ms=float(self.cfg.get("max_segment_ms", 1500.0)),
            )

        cand_ids, cand_log_probs = self.recognize_segments(audio, segments)
        raw_ids = [ids[0] for ids in cand_ids]
        raw_text = " ".join(self.id_to_word.get(i, "<UNK>") for i in raw_ids)

        if use_context and self.context_model is not None:
            final_ids = self.refine_context(cand_ids, cand_log_probs)
        else:
            final_ids = raw_ids
        final_text = " ".join(self.id_to_word.get(i, "<UNK>") for i in final_ids)

        seg_outputs: List[dict] = []
        for (s, e), ids, lps in zip(segments, cand_ids, cand_log_probs):
            seg_outputs.append(
                {
                    "start": round(float(s), 4),
                    "end": round(float(e), 4),
                    "candidates": [
                        {"word": self.id_to_word.get(i, "<UNK>"), "score": round(float(np.exp(lp)), 4)}
                        for i, lp in zip(ids, lps)
                    ],
                }
            )

        return {
            "text": final_text,
            "raw_text": raw_text,
            "segments": seg_outputs,
            "meta": {
                "unit": self.unit,
                "sample_rate": sr,
                "duration_sec": round(duration, 4),
                "used_context": bool(use_context and self.context_model is not None),
                "used_oracle_boundaries": oracle_segments is not None,
                "score_note": "model softmax scores (uncalibrated)",
            },
        }
