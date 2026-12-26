"""Chuẩn hoá văn bản tiếng Việt, tách đơn vị (syllable / lexical_word), tính WER & CER."""

from __future__ import annotations

import re
import unicodedata
from typing import List, Sequence, Tuple


# Giữ lại chữ cái (bao gồm tiếng Việt có dấu), chữ số, dấu gạch dưới (cho lexical_word) và khoảng trắng.
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_vietnamese(text: str, keep_underscore: bool = True) -> str:
    """Chuẩn hoá câu tiếng Việt:
    1. Đưa về Unicode NFC (để cùng 1 chữ có dấu luôn có 1 biểu diễn duy nhất).
    2. Chuyển chữ thường (lowercase).
    3. Bỏ dấu câu, GIỮ NGUYÊN thanh điệu (tones).
    4. Gộp khoảng trắng thừa.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    if keep_underscore:
        text = _PUNCT_RE.sub(" ", text)
    else:
        text = _PUNCT_RE.sub(" ", text).replace("_", " ")
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def tokenize_units(
    text: str,
    unit: str = "syllable",
    lexical_dict: Sequence[str] | None = None,
) -> List[str]:
    """Tách văn bản đã chuẩn hoá thành list đơn vị.

    - unit == "syllable": tách theo khoảng trắng (ví dụ: "học sinh" -> ["học", "sinh"]).
      LƯU Ý: ranh giới âm tiết KHÔNG phải luôn là ranh giới từ ghép (lexical word).
    - unit == "lexical_word": ghép các cụm từ có trong lexical_dict bằng "_"
      (ví dụ: "học sinh" -> ["học_sinh"]). Mặc định MVP dùng "syllable".
    """
    norm = normalize_vietnamese(text)
    if not norm:
        return []

    tokens = norm.split(" ")
    if unit == "syllable":
        return tokens
    if unit == "lexical_word":
        if not lexical_dict:
            return tokens
        # Ghép greedy longest-match từ từ điển từ ghép
        phrase_set = {normalize_vietnamese(p, keep_underscore=False) for p in lexical_dict}
        max_len = max((len(p.split(" ")) for p in phrase_set), default=1)
        out: List[str] = []
        i = 0
        while i < len(tokens):
            matched = False
            for span in range(min(max_len, len(tokens) - i), 1, -1):
                cand = " ".join(tokens[i : i + span])
                if cand in phrase_set:
                    out.append("_".join(tokens[i : i + span]))
                    i += span
                    matched = True
                    break
            if not matched:
                out.append(tokens[i])
                i += 1
        return out
    raise ValueError(f"Unsupported unit: {unit!r}. Expected 'syllable' or 'lexical_word'.")


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Khoảng cách chỉnh sửa (edit distance) bằng quy hoạch động O(len(ref) * len(hyp))."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # delete
                curr[j - 1] + 1,  # insert
                prev[j - 1] + cost,  # substitute
            )
        prev, curr = curr, prev
    return prev[m]


def compute_wer(references: Sequence[str], hypotheses: Sequence[str]) -> Tuple[float, int, int]:
    """Tính Word/Syllable Error Rate (WER) trên cùng chuẩn hoá tiếng Việt.
    Trả về: (wer, total_edits, total_ref_words).
    """
    assert len(references) == len(hypotheses), "Mismatched number of references and hypotheses"
    total_edits = 0
    total_words = 0
    for ref, hyp in zip(references, hypotheses):
        r_words = normalize_vietnamese(ref).split()
        h_words = normalize_vietnamese(hyp).split()
        total_edits += levenshtein_distance(r_words, h_words)
        total_words += len(r_words)
    wer = (total_edits / total_words) if total_words > 0 else 0.0
    return wer, total_edits, total_words


def compute_cer(references: Sequence[str], hypotheses: Sequence[str]) -> Tuple[float, int, int]:
    """Tính Character Error Rate (CER) trên cùng chuẩn hoá tiếng Việt.
    Trả về: (cer, total_edits, total_ref_chars).
    """
    assert len(references) == len(hypotheses), "Mismatched number of references and hypotheses"
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses):
        r_chars = list(normalize_vietnamese(ref).replace(" ", ""))
        h_chars = list(normalize_vietnamese(hyp).replace(" ", ""))
        total_edits += levenshtein_distance(r_chars, h_chars)
        total_chars += len(r_chars)
    cer = (total_edits / total_chars) if total_chars > 0 else 0.0
    return cer, total_edits, total_chars
