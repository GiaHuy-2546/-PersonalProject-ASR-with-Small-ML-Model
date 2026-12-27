"""Tool YouTube -> ASR (MiniASR v6, word-by-word) -> phụ đề SRT (+ gắn trực tiếp vào video MP4).

Tham khảo phần tải YouTube từ `Youtube_download/main.py` (dùng `yt-dlp` + `ffmpeg`).
Hỗ trợ 2 chế độ:
  1. `video`: tải MP4 + trích âm thanh + ASR + xuất `.srt` + **gắn (burn) sub trực tiếp vào `*_sub.mp4`**.
  2. `mp3`:   chỉ tải MP3 + ASR + xuất `.srt`, `.txt`, `.json` (nhanh, nhẹ).

Chạy tương tác (giống Youtube_download/main.py):
  .venv/bin/python scripts/youtube_sub.py

Chạy CLI:
  .venv/bin/python scripts/youtube_sub.py --url "https://youtu.be/..." --mode video
  .venv/bin/python scripts/youtube_sub.py --url "https://youtu.be/..." --mode mp3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch
import yt_dlp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio
from src.data_manifest import UNK_TOKEN
from src.model_boundary import count_parameters
from src.model_v3 import ctc_greedy_decode, decode_3class_to_segments
from src.model_v4 import BoundaryDetectorV4, WordRecognizerV4
from src.ngram_lm import SimpleNgramLM

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def format_srt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round((seconds - int(seconds)) * 1000))
    total_s = int(seconds)
    if ms >= 1000:
        total_s += 1
        ms -= 1000
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_subtitle_cues(
    word_items: List[dict],
    max_words: int = 10,
    pause_split_sec: float = 0.50,
    max_cue_sec: float = 5.0,
) -> List[Tuple[float, float, str]]:
    """Gom danh sách từ [start, end, word] thành từng dòng phụ đề dễ đọc."""
    if not word_items:
        return []
    cues: List[Tuple[float, float, str]] = []
    cur: List[dict] = []
    for item in word_items:
        if cur:
            gap = item["start"] - cur[-1]["end"]
            dur = item["end"] - cur[0]["start"]
            if len(cur) >= max_words or gap >= pause_split_sec or dur >= max_cue_sec:
                cues.append((cur[0]["start"], cur[-1]["end"], " ".join(w["word"] for w in cur)))
                cur = []
        cur.append(item)
    if cur:
        cues.append((cur[0]["start"], cur[-1]["end"], " ".join(w["word"] for w in cur)))
    return cues


def write_srt(cues: List[Tuple[float, float, str]], path: Path) -> None:
    lines: List[str] = []
    for idx, (s, e, txt) in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(s)} --> {format_srt_time(max(e, s + 0.25))}")
        lines.append(txt)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def download_youtube(url: str, mode: str, out_dir: Path) -> Path:
    """Tải video MP4 hoặc âm thanh MP3 từ YouTube bằng yt-dlp (dùng bundled ffmpeg)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(out_dir / "%(id)s.%(ext)s")

    if mode == "video":
        print("\n🎬 Đang tải Video (MP4) từ YouTube...")
        ydl_opts = {
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "outtmpl": outtmpl,
            "ffmpeg_location": FFMPEG_EXE,
            "merge_output_format": "mp4",
            "noplaylist": True,
        }
    elif mode == "mp3":
        print("\n🎵 Đang tải Âm thanh (MP3) từ YouTube...")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            "ffmpeg_location": FFMPEG_EXE,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
            "noplaylist": True,
        }
    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Use 'video' or 'mp3'.")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        vid_id = info["id"]

    target_ext = ".mp4" if mode == "video" else ".mp3"
    candidate = out_dir / f"{vid_id}{target_ext}"
    if candidate.exists():
        return candidate
    # Fallback: tìm file mới nhất trùng id
    matches = sorted(out_dir.glob(f"{vid_id}.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f"Downloaded file not found for video id={vid_id}")
    return matches[0]


def extract_wav_16k(media_path: Path, wav_path: Path) -> None:
    cmd = [
        FFMPEG_EXE, "-y", "-i", str(media_path),
        "-ac", "1", "-ar", "16000", "-vn",
        "-c:a", "pcm_s16le", str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def burn_subtitles_into_video(video_path: Path, srt_path: Path, out_video_path: Path) -> None:
    """Gắn cứng (hardsub) phụ đề UTF-8 tiếng Việt trực tiếp vào video MP4."""
    # Escape đường dẫn SRT theo chuẩn ffmpeg filtergraph (tránh lỗi ký tự đặc biệt)
    srt_escaped = str(srt_path.resolve()).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
    vf = f"subtitles='{srt_escaped}':charenc=UTF-8:force_style='FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Alignment=2'"
    cmd = [
        FFMPEG_EXE, "-y", "-i", str(video_path),
        "-vf", vf,
        "-c:a", "copy",
        str(out_video_path),
    ]
    subprocess.run(cmd, check=True)


def _resolve_model_files(model_dir: Path) -> Dict[str, Path]:
    """Tự động nhận diện tiền tố file checkpoint v6 / v5 / v4 (cùng kiến trúc model_v4.py)."""
    for ver in ("v6", "v5", "v4"):
        files = {
            "version": ver,
            "vocab": model_dir / f"{ver}_vocab.json",
            "chars": model_dir / f"{ver}_chars.json",
            "boundary": model_dir / f"boundary_{ver}_best.pt",
            "word": model_dir / f"word_{ver}_best.pt",
            "texts": model_dir / f"{ver}_train_texts.txt",
        }
        if all(files[k].exists() for k in ("vocab", "chars", "boundary", "word", "texts")):
            return files
    raise FileNotFoundError(f"Không tìm thấy đầy đủ file checkpoint v6/v5/v4 trong {model_dir}")


class MiniASRTranscriber:
    def __init__(self, model_dir: Path) -> None:
        files = _resolve_model_files(model_dir)
        self.version = files["version"]
        self.w2i: Dict[str, int] = json.loads(files["vocab"].read_text(encoding="utf-8"))
        self.i2w = {int(v): k for k, v in self.w2i.items()}
        self.unk_id = self.w2i[UNK_TOKEN]

        c2i = json.loads(files["chars"].read_text(encoding="utf-8"))
        self.i2c = {int(v): k for k, v in c2i.items()}

        self.n_mels = 64
        self.ext = LogMelExtractor(sample_rate=16000, n_mels=self.n_mels, win_length_ms=25.0, hop_length_ms=10.0)

        bc = torch.load(files["boundary"], map_location="cpu", weights_only=True)
        self.bm = BoundaryDetectorV4(**bc["model_args"])
        self.bm.load_state_dict(bc["state_dict"])
        self.bm.eval()

        wc = torch.load(files["word"], map_location="cpu", weights_only=True)
        self.wm = WordRecognizerV4(**wc["model_args"])
        self.wm.load_state_dict(wc["state_dict"])
        self.wm.eval()

        self.lm = SimpleNgramLM(0.1, 0.3, 0.6)
        sents = files["texts"].read_text(encoding="utf-8").splitlines()
        self.lm.fit(sents)
        print(
            f"[MiniASR {self.version}] Loaded on CPU | boundary={count_parameters(self.bm):,} "
            f"| word+ctc={count_parameters(self.wm):,} | vocab={len(self.w2i):,} | LM sents={len(sents):,}"
        )

    def _split_long_audio(self, audio: np.ndarray, sr: int = 16000, chunk_sec: float = 18.0) -> List[Tuple[float, np.ndarray]]:
        """Chia audio dài thành từng chunk ~18s, cắt tại điểm năng lượng thấp nhất quanh ranh giới."""
        total = len(audio)
        chunk_len = int(chunk_sec * sr)
        if total <= chunk_len:
            return [(0.0, audio)]

        chunks: List[Tuple[float, np.ndarray]] = []
        pos = 0
        search_win = int(2.0 * sr)
        frame_len = int(0.05 * sr)
        while pos < total:
            if pos + chunk_len >= total:
                chunks.append((pos / float(sr), audio[pos:]))
                break
            target = pos + chunk_len
            lo = max(pos + int(5.0 * sr), target - search_win)
            hi = min(total - frame_len, target + search_win)
            best_idx = target
            best_e = float("inf")
            for k in range(lo, hi, frame_len):
                e = float(np.mean(audio[k : k + frame_len] ** 2))
                if e < best_e:
                    best_e = e
                    best_idx = k + frame_len // 2
            chunks.append((pos / float(sr), audio[pos:best_idx]))
            pos = best_idx
        return chunks

    @torch.no_grad()
    def transcribe_wav(self, wav_path: Path, lm_weight: float = 0.45, use_ctc: bool = False) -> Tuple[List[dict], dict]:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            nl = max(1, int(round(len(audio) * 16000 / sr)))
            audio = np.interp(np.linspace(0, len(audio) - 1, nl), np.linspace(0, len(audio) - 1, len(audio)), audio).astype(np.float32)

        dur = len(audio) / 16000.0
        chunks = self._split_long_audio(audio, sr=16000)
        word_items: List[dict] = []

        t0 = time.perf_counter()
        for offset_sec, ch_wav in chunks:
            ch_dur = len(ch_wav) / 16000.0
            if ch_dur < 0.15:
                continue
            probs = torch.softmax(self.bm(self.ext(ch_wav).unsqueeze(0))[0], dim=-1).numpy()
            segs = decode_3class_to_segments(probs, ch_dur)
            if not segs:
                continue
            # Bỏ qua chunk gần như toàn im lặng
            if float(np.mean(probs[:, 0])) > 0.96:
                continue

            feats_list = [self.ext(crop_audio(ch_wav, s, e, 16000, pad_ms=0.0)) for s, e in segs]
            lens = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
            ml = int(lens.max().item())
            batch = torch.zeros(len(feats_list), ml, self.n_mels, dtype=torch.float32)
            for i, f in enumerate(feats_list):
                batch[i, : f.size(0)] = f

            w_lg, c_lg, _ = self.wm(batch, lens)
            w_lg[:, self.unk_id] = -1e9
            lps = torch.log_softmax(w_lg, dim=-1)
            vals, idxs = torch.topk(lps, k=min(5, lps.size(-1)), dim=-1)

            c_words = [[self.i2w.get(int(j), UNK_TOKEN) for j in row] for row in idxs]
            chosen = (
                [ctc_greedy_decode(c_lg[i, : int(lens[i])], self.i2c) for i in range(len(segs))]
                if use_ctc
                else self.lm.decode_top_k(c_words, vals.tolist(), lm_weight=lm_weight)
            )
            for (s, e), w in zip(segs, chosen):
                if w:
                    word_items.append({"start": round(offset_sec + s, 3), "end": round(offset_sec + e, 3), "word": w})

        infer_sec = time.perf_counter() - t0
        meta = {
            "duration_sec": round(dur, 2),
            "infer_sec": round(infer_sec, 2),
            "rtf": round(infer_sec / max(1e-6, dur), 4),
            "n_chunks": len(chunks),
            "n_words": len(word_items),
        }
        return word_items, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="YouTube -> MiniASR v6 -> SRT / hardsubbed MP4")
    parser.add_argument("--url", help="YouTube URL (if omitted, asks interactively)")
    parser.add_argument("--mode", choices=["video", "mp3"], default=None, help="video (MP4 + burn sub) or mp3 (audio + SRT)")
    parser.add_argument("--output-dir", default="outputs/youtube")
    parser.add_argument("--model-dir", "--v4-dir", dest="model_dir", default="artifacts/kaggle_v6/miniasr_v6")
    parser.add_argument("--lm-weight", type=float, default=0.45)
    parser.add_argument("--use-ctc", action="store_true", help="Use open-vocab char CTC instead of word+LM")
    parser.add_argument("--max-words-per-sub", type=int, default=10)
    args = parser.parse_args()

    url = (args.url or "").strip()
    if not url:
        print("=" * 52)
        print("   MINIASR v6 — TẠO PHỤ ĐỀ YOUTUBE TỰ ĐỘNG")
        print("=" * 52)
        url = input("👉 Nhập link YouTube: ").strip()
    if not url:
        raise SystemExit("❌ Chưa nhập link YouTube!")

    mode = args.mode
    if not mode:
        print("\n1. Tải Video (MP4) + gắn sub trực tiếp vào video")
        print("2. Chỉ tải Âm thanh (MP3) + xuất file phụ đề .srt")
        ch = input("Chọn (1 hoặc 2, mặc định 1): ").strip()
        mode = "mp3" if ch == "2" else "video"

    out_dir = ROOT / args.output_dir
    media_path = download_youtube(url, mode, out_dir)
    wav_path = out_dir / f"{media_path.stem}_16k.wav"
    print(f"🔊 Đang tách WAV 16 kHz mono -> {wav_path.name} ...")
    extract_wav_16k(media_path, wav_path)

    engine = MiniASRTranscriber(ROOT / args.model_dir)
    print(f"🧠 Đang chạy MiniASR {engine.version} (word-by-word trên CPU)...")
    word_items, meta = engine.transcribe_wav(wav_path, lm_weight=args.lm_weight, use_ctc=args.use_ctc)
    cues = build_subtitle_cues(word_items, max_words=args.max_words_per_sub)

    srt_path = out_dir / f"{media_path.stem}.srt"
    txt_path = out_dir / f"{media_path.stem}.txt"
    json_path = out_dir / f"{media_path.stem}.json"
    write_srt(cues, srt_path)
    txt_path.write_text("\n".join(c[2] for c in cues) + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps({"meta": meta, "cues": [{"start": s, "end": e, "text": t} for s, e, t in cues], "words": word_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"✅ Xong ASR trong {meta['infer_sec']}s (audio={meta['duration_sec']}s, RTF={meta['rtf']}, words={meta['n_words']})")
    print(f"   SRT : {srt_path}")
    print(f"   TXT : {txt_path}")

    if mode == "video":
        out_video = out_dir / f"{media_path.stem}_sub.mp4"
        print(f"🔥 Đang gắn phụ đề trực tiếp vào video -> {out_video.name} ...")
        burn_subtitles_into_video(media_path, srt_path, out_video)
        print(f"🎉 HOÀN TẤT! Video có sub: {out_video}")

    # Xóa file wav trung gian cho gọn
    if wav_path.exists():
        wav_path.unlink()


if __name__ == "__main__":
    main()
