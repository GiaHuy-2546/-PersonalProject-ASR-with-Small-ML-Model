"""Tạo nhãn ranh giới từ (soft targets), giải mã đỉnh (peak picking) và tính Boundary F1."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .audio_features import frame_to_time


def get_internal_boundaries(units: Sequence[dict]) -> List[float]:
    """Lấy thời điểm ranh giới BÊN TRONG giữa các đơn vị liên tiếp (không lấy đầu/cuối câu)."""
    if len(units) <= 1:
        return []
    bounds: List[float] = []
    for i in range(len(units) - 1):
        # Trung điểm giữa end của đơn vị i và start của đơn vị i+1
        b = 0.5 * (float(units[i]["end"]) + float(units[i + 1]["start"]))
        bounds.append(b)
    return bounds


def make_boundary_targets(
    num_frames: int,
    units: Sequence[dict],
    hop_length_ms: float = 10.0,
    tolerance_ms: float = 40.0,
    target_type: str = "gaussian",
) -> np.ndarray:
    """Tạo vector nhãn mềm y in [0, 1], shape (num_frames,) quanh các ranh giới bên trong."""
    targets = np.zeros(num_frames, dtype=np.float32)
    internal = get_internal_boundaries(units)
    if not internal or num_frames == 0:
        return targets

    tol_sec = tolerance_ms / 1000.0
    sigma_sec = max(tol_sec / 2.0, 1e-4)
    times = np.arange(num_frames, dtype=np.float32) * (hop_length_ms / 1000.0)

    for b in internal:
        dist = np.abs(times - b)
        if target_type == "gaussian":
            vals = np.exp(-0.5 * (dist / sigma_sec) ** 2)
            vals[dist > tol_sec * 2.0] = 0.0
        elif target_type == "triangle":
            vals = np.maximum(0.0, 1.0 - dist / max(tol_sec, 1e-4))
        else:
            raise ValueError(f"Unsupported target_type: {target_type!r}")
        targets = np.maximum(targets, vals.astype(np.float32))
    return targets


def smooth_probs(probs: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Làm mượt xác suất bằng trung bình trượt (moving average)."""
    if kernel_size <= 1 or len(probs) < kernel_size:
        return probs.astype(np.float32)
    kernel = np.ones(kernel_size, dtype=np.float32) / float(kernel_size)
    pad = kernel_size // 2
    padded = np.pad(probs, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(probs)].astype(np.float32)


def pick_boundary_peaks(
    probs: np.ndarray,
    hop_length_ms: float = 10.0,
    threshold: float = 0.45,
    min_spacing_ms: float = 120.0,
    smooth_frames: int = 3,
) -> List[float]:
    """Tìm các cực đại địa phương (local maxima) > threshold cách nhau >= min_spacing_ms."""
    if len(probs) == 0:
        return []
    smoothed = smooth_probs(probs, kernel_size=smooth_frames)
    min_spacing_frames = max(1, int(round(min_spacing_ms / hop_length_ms)))

    candidates: List[Tuple[int, float]] = []
    for i in range(1, len(smoothed) - 1):
        val = float(smoothed[i])
        if val >= threshold and val >= smoothed[i - 1] and val >= smoothed[i + 1]:
            candidates.append((i, val))

    # Ưu tiên đỉnh cao hơn trước khi lọc min_spacing (non-maximum suppression)
    candidates.sort(key=lambda x: -x[1])
    selected_idx: List[int] = []
    for idx, _val in candidates:
        if all(abs(idx - s) >= min_spacing_frames for s in selected_idx):
            selected_idx.append(idx)

    selected_idx.sort()
    return [frame_to_time(i, hop_length_ms=hop_length_ms) for i in selected_idx]


def boundaries_to_segments(
    boundary_times: Sequence[float],
    duration_sec: float,
    min_segment_ms: float = 80.0,
    max_segment_ms: float = 1500.0,
) -> List[Tuple[float, float]]:
    """Chuyển danh sách ranh giới bên trong thành các đoạn (start, end) đơn điệu tăng.
    Xử lý các đoạn quá ngắn bằng cách gộp với đoạn liền kề.
    """
    duration_sec = max(0.0, float(duration_sec))
    if duration_sec <= 0:
        return []

    inner = sorted(t for t in boundary_times if 0.0 < t < duration_sec)
    pts = [0.0] + inner + [duration_sec]
    segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]

    # Gộp đoạn quá ngắn
    min_sec = min_segment_ms / 1000.0
    merged: List[Tuple[float, float]] = []
    for s, e in segs:
        if merged and (e - s) < min_sec:
            ps, _pe = merged[-1]
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    # Nếu đoạn đầu tiên quá ngắn thì gộp vào đoạn kế tiếp
    if len(merged) >= 2 and (merged[0][1] - merged[0][0]) < min_sec:
        merged[1] = (merged[0][0], merged[1][1])
        merged.pop(0)

    # Tách đôi đều nếu 1 đoạn quá dài so với max_segment_ms (fallback an toàn)
    max_sec = max_segment_ms / 1000.0
    final_segs: List[Tuple[float, float]] = []
    for s, e in merged:
        length = e - s
        if length > max_sec:
            n_parts = int(math.ceil(length / max_sec))
            step = length / n_parts
            for k in range(n_parts):
                final_segs.append((s + k * step, s + (k + 1) * step))
        else:
            final_segs.append((s, e))
    return final_segs


def match_boundaries_one_to_one(
    pred_times: Sequence[float],
    ref_times: Sequence[float],
    tolerance_ms: float = 50.0,
) -> Tuple[int, int, int, List[float]]:
    """Khớp 1-1 giữa ranh giới dự đoán và ranh giới tham chiếu trong ngưỡng tolerance_ms.
    Trả về: (tp, fp, fn, abs_errors_sec).
    """
    tol_sec = tolerance_ms / 1000.0
    preds = sorted(float(t) for t in pred_times)
    refs = sorted(float(t) for t in ref_times)

    used_ref = set()
    tp = 0
    errors: List[float] = []
    for p in preds:
        best_j = -1
        best_err = tol_sec + 1e-9
        for j, r in enumerate(refs):
            if j in used_ref:
                continue
            err = abs(p - r)
            if err <= tol_sec and err < best_err:
                best_err = err
                best_j = j
        if best_j >= 0:
            used_ref.add(best_j)
            tp += 1
            errors.append(best_err)

    fp = len(preds) - tp
    fn = len(refs) - tp
    return tp, fp, fn, errors


def compute_boundary_metrics(
    tp: int,
    fp: int,
    fn: int,
    errors_sec: Sequence[float],
) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mae_ms = (float(np.mean(errors_sec)) * 1000.0) if errors_sec else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_abs_error_ms": mae_ms,
    }
