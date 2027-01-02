"""Đổi qua lại giữa xác suất ranh giới 3 lớp (T, 3) và danh sách mốc frame [f0, f1)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

SILENCE = 0
INSIDE_WORD = 1
BOUNDARY = 2


def make_boundary_targets(
    num_frames: int,
    unit_spans_sec: Sequence[Tuple[float, float]],
    hop_ms: float = 10.0,
    boundary_half_width: int = 1,
) -> np.ndarray:
    """Tạo nhãn 3 lớp (0=silence, 1=inside_word, 2=boundary) từ danh sách (start_sec, end_sec)."""
    y = np.full(num_frames, SILENCE, dtype=np.int64)
    hop_s = hop_ms / 1000.0
    for s_sec, e_sec in unit_spans_sec:
        f0 = max(0, int(round(s_sec / hop_s)))
        f1 = min(num_frames, int(round(e_sec / hop_s)) + 1)
        if f1 > f0:
            y[f0:f1] = INSIDE_WORD

    for i in range(len(unit_spans_sec) - 1):
        mid_sec = 0.5 * (unit_spans_sec[i][1] + unit_spans_sec[i + 1][0])
        bi = int(round(mid_sec / hop_s))
        lo = max(0, bi - boundary_half_width)
        hi = min(num_frames, bi + boundary_half_width + 1)
        if hi > lo:
            y[lo:hi] = BOUNDARY
    return y


def decode_segments(
    probs: np.ndarray,
    hop_ms: float = 10.0,
    min_spacing_ms: float = 110.0,
    bound_thr: float = 0.35,
    sil_thr: float = 0.55,
    min_seg_ms: float = 70.0,
    max_seg_ms: float = 850.0,
) -> List[Tuple[int, int]]:
    """Tách mảng xác suất (T, 3) -> danh sách mốc frame [f0, f1) cho `MiniASR.classify_segments`.

    Trả về [] nếu toàn bộ đoạn là im lặng.
    """
    n = int(probs.shape[0])
    if n == 0:
        return []

    p_sil = probs[:, SILENCE]
    p_b = probs[:, BOUNDARY]

    active = np.where(p_sil < sil_thr)[0]
    if active.size == 0:
        return []
    f_start = int(active[0])
    f_end = int(active[-1]) + 1

    # Làm mượt p_boundary bằng trung bình trượt 3 frame để bỏ đỉnh giả
    kernel = np.ones(3, dtype=np.float32) / 3.0
    sm = np.convolve(np.pad(p_b, (1, 1), mode="edge"), kernel, mode="valid")[:n]

    min_sp = max(1, int(round(min_spacing_ms / hop_ms)))
    min_seg = max(1, int(round(min_seg_ms / hop_ms)))
    max_seg = max(min_seg + 1, int(round(max_seg_ms / hop_ms)))
    edge_guard = max(1, int(round(50.0 / hop_ms)))

    # Chọn các đỉnh cục bộ >= bound_thr theo thứ tự xác suất giảm dần (NMS theo khoảng cách)
    cands = [
        (i, float(sm[i]))
        for i in range(1, n - 1)
        if sm[i] >= bound_thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]
    ]
    cands.sort(key=lambda x: -x[1])

    splits: List[int] = []
    for i, _ in cands:
        if f_start + edge_guard < i < f_end - edge_guard and all(abs(i - s) >= min_sp for s in splits):
            splits.append(i)
    splits.sort()

    pts = [f_start] + splits + [f_end]
    segs: List[Tuple[int, int]] = []
    min_keep = max(1, int(round(50.0 / hop_ms)))

    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if (b - a) < min_seg and segs:
            segs[-1] = (segs[-1][0], b)
            continue

        # Cắt bỏ khoảng lặng thừa ở hai đầu mỗi đoạn
        sub = np.where(p_sil[a:b] < sil_thr)[0]
        if sub.size >= 2:
            a2 = a + int(sub[0])
            b2 = a + int(sub[-1]) + 1
            if (b2 - a2) >= min_keep:
                a, b = a2, b2

        # Ép tách nếu một đoạn quá dài (tránh nuốt tiếng nói chậm + tiếng nền thành 1 âm tiết)
        while (b - a) > max_seg:
            lo = a + max(min_keep, int(round(150.0 / hop_ms)))
            hi = min(b - 1, a + max_seg)
            if hi <= lo + 1:
                break
            cut = lo + int(np.argmax(p_sil[lo:hi] + sm[lo:hi]))
            segs.append((a, cut))
            a = cut

        if (b - a) >= min_keep:
            segs.append((a, b))
    return segs


def segments_to_seconds(segs: Sequence[Tuple[int, int]], hop_ms: float = 10.0) -> List[Tuple[float, float]]:
    """Đổi danh sách mốc frame [f0, f1) sang giây (start_sec, end_sec) để xuất SRT/UI."""
    hop_s = hop_ms / 1000.0
    return [(round(f0 * hop_s, 3), round(f1 * hop_s, 3)) for f0, f1 in segs]
