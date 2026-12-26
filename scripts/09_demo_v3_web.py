"""Demo web local ZERO-DEPENDENCY cho MiniASR v3 (ghi âm trực tiếp từ micro trình duyệt!).

Ưu điểm:
- Không cần cài Gradio / PyAudio / ffmpeg.
- Hoạt động mượt trên WSL2 (trình duyệt Windows tự thu micro, convert thẳng sang WAV 16kHz mono).
- Hiển thị đầy đủ: câu tinh chỉnh (B2 + NgramLM), câu thô (B1), đánh vần char CTC,
  thời gian chạy CPU / RTF, và bảng các đoạn từ [start - end] + top-5 ứng viên!

Chạy:
  .venv/bin/python scripts/09_demo_v3_web.py
  # Mở trình duyệt: http://localhost:7860
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio_features import LogMelExtractor, crop_audio
from src.data_manifest import UNK_TOKEN, load_jsonl
from src.model_boundary import count_parameters
from src.model_v3 import (
    BoundaryDetectorV3,
    WordRecognizerV3,
    ctc_greedy_decode,
    decode_3class_to_segments,
)
from src.ngram_lm import SimpleNgramLM

HTML_PAGE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MiniASR v3 — Demo Ghi Âm Tiếng Việt Local</title>
<style>
  :root { color-scheme: dark; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: #0f172a; color: #e2e8f0; max-width: 820px;
    margin: 28px auto; padding: 0 16px; line-height: 1.5;
  }
  .card {
    background: #1e293b; border: 1px solid #334155; border-radius: 14px;
    padding: 20px; margin-bottom: 16px;
  }
  h1 { margin: 0 0 6px; font-size: 1.5rem; }
  .sub { color: #94a3b8; font-size: 0.92rem; margin-bottom: 12px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  button, label.btn {
    border: none; border-radius: 10px; padding: 11px 18px;
    font-size: 0.95rem; font-weight: 600; cursor: pointer;
    transition: transform 0.08s ease, opacity 0.15s ease;
  }
  button:active { transform: scale(0.98); }
  #btnRec { background: #ef4444; color: #fff; }
  #btnRec.recording { background: #22c55e; }
  #btnStop { background: #475569; color: #fff; }
  #btnStop:disabled { opacity: 0.45; cursor: not-allowed; }
  label.btn { background: #3b82f6; color: #fff; display: inline-block; }
  input[type=file] { display: none; }
  .status { font-size: 0.9rem; color: #cbd5e1; margin-top: 10px; }
  .big-out {
    font-size: 1.55rem; font-weight: 700; color: #38bdf8;
    background: #0f172a; padding: 14px 16px; border-radius: 10px;
    border: 1px solid #334155; min-height: 36px; margin-top: 8px;
  }
  .meta-line { font-size: 0.88rem; color: #94a3b8; margin-top: 8px; }
  .kv { margin: 6px 0; font-size: 0.95rem; }
  .kv span { color: #94a3b8; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.88rem; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #334155; }
  th { color: #94a3b8; font-weight: 600; }
  .pill {
    display: inline-block; background: #0f172a; border: 1px solid #334155;
    padding: 2px 7px; border-radius: 999px; margin: 2px 3px 2px 0; font-size: 0.82rem;
  }
  audio { width: 100%; margin-top: 10px; }
  .slider-row { margin-top: 12px; display: flex; align-items: center; gap: 10px; font-size: 0.9rem; color: #cbd5e1; }
</style>
</head>
<body>
  <div class="card">
    <h1>MiniASR v3 — Word-Centric Vietnamese ASR</h1>
    <div class="sub">1.21M tham số neural · Chạy 100% CPU local · Tự cắt âm tiết → nhận dạng từng từ → tinh chỉnh ngữ cảnh</div>
    <div class="row">
      <button id="btnRec">🎙 Bắt đầu ghi âm</button>
      <button id="btnStop" disabled>⏹ Dừng & nhận dạng</button>
      <label class="btn">📁 Chọn file WAV<input id="fileIn" type="file" accept="audio/*" /></label>
    </div>
    <div class="slider-row">
      <span>Trọng số N-gram LM:</span>
      <input id="lmWeight" type="range" min="0" max="1.2" step="0.05" value="0.45" />
      <strong id="lmVal">0.45</strong>
    </div>
    <div class="status" id="status">Sẵn sàng. Hãy bấm ghi âm và nói tiếng Việt tự nhiên (rõ ràng, ví dụ: "doanh nghiệp tuyển dụng lao động nước ngoài").</div>
    <audio id="player" controls style="display:none"></audio>
  </div>

  <div class="card" id="resultCard" style="display:none">
    <div class="kv"><span>B2 (tinh chỉnh N-gram LM):</span></div>
    <div class="big-out" id="outB2"></div>
    <div class="kv" style="margin-top:12px"><span>B1 thô (chỉ từ WordRecognizerV3):</span> <strong id="outB1"></strong></div>
    <div class="kv"><span>Đánh vần (char CTC mở từ vựng):</span> <strong id="outCTC"></strong></div>
    <div class="meta-line" id="outMeta"></div>
    <table>
      <thead><tr><th>#</th><th>Đoạn [s - e]</th><th>Từ CTC</th><th>Top-5 ứng viên (Model 2)</th></tr></thead>
      <tbody id="segBody"></tbody>
    </table>
  </div>

<script>
let audioCtx, mediaStream, processor, source, chunks = [], lastWavBlob = null;

const btnRec = document.getElementById('btnRec');
const btnStop = document.getElementById('btnStop');
const statusEl = document.getElementById('status');
const player = document.getElementById('player');
const lmSlider = document.getElementById('lmWeight');
const lmVal = document.getElementById('lmVal');

lmSlider.oninput = () => { lmVal.textContent = Number(lmSlider.value).toFixed(2); };
lmSlider.onchange = () => { if (lastWavBlob) sendAudioBlob(lastWavBlob); };

function downsampleTo16k(buffer, inRate) {
  if (inRate === 16000) return buffer;
  const ratio = inRate / 16000;
  const newLen = Math.round(buffer.length / ratio);
  const out = new Float32Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(buffer.length - 1, i0 + 1);
    out[i] = buffer[i0] + (buffer[i1] - buffer[i0]) * (pos - i0);
  }
  return out;
}

function encodeWav16k(samples) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE'); writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}

btnRec.onclick = async () => {
  try {
    chunks = [];
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    source = audioCtx.createMediaStreamSource(mediaStream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = (e) => {
      chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    source.connect(processor);
    processor.connect(audioCtx.destination);
    btnRec.disabled = true;
    btnRec.classList.add('recording');
    btnRec.textContent = '● Đang ghi âm...';
    btnStop.disabled = false;
    statusEl.textContent = 'Đang thu từ micro... Bấm "Dừng & nhận dạng" khi nói xong.';
  } catch (err) {
    statusEl.textContent = 'Không mở được micro: ' + err.message;
  }
};

btnStop.onclick = async () => {
  if (!processor) return;
  processor.disconnect(); source.disconnect();
  mediaStream.getTracks().forEach(t => t.stop());
  const inRate = audioCtx.sampleRate;
  await audioCtx.close();

  const totalLen = chunks.reduce((s, c) => s + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of chunks) { merged.set(c, offset); offset += c.length; }
  const wav16k = downsampleTo16k(merged, inRate);
  lastWavBlob = encodeWav16k(wav16k);

  player.src = URL.createObjectURL(lastWavBlob);
  player.style.display = 'block';
  btnRec.disabled = false;
  btnRec.classList.remove('recording');
  btnRec.textContent = '🎙 Bắt đầu ghi âm';
  btnStop.disabled = true;
  await sendAudioBlob(lastWavBlob);
};

document.getElementById('fileIn').onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const arr = await f.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await ctx.decodeAudioData(arr);
  const ch0 = decoded.getChannelData(0);
  const wav16k = downsampleTo16k(ch0, decoded.sampleRate);
  await ctx.close();
  lastWavBlob = encodeWav16k(wav16k);
  player.src = URL.createObjectURL(lastWavBlob);
  player.style.display = 'block';
  await sendAudioBlob(lastWavBlob);
};

async function sendAudioBlob(blob) {
  statusEl.textContent = 'Đang nhận dạng trên CPU local...';
  const lmW = lmSlider.value;
  const resp = await fetch(`/transcribe?lm_weight=${encodeURIComponent(lmW)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'audio/wav' },
    body: blob,
  });
  const data = await resp.json();
  if (data.error) {
    statusEl.textContent = 'Lỗi: ' + data.error;
    return;
  }
  document.getElementById('resultCard').style.display = 'block';
  document.getElementById('outB2').textContent = data.text || '(trống)';
  document.getElementById('outB1').textContent = data.raw_text || '(trống)';
  document.getElementById('outCTC').textContent = data.ctc_text || '(trống)';
  document.getElementById('outMeta').textContent =
    `Thời lượng audio: ${data.duration_sec}s · Thời gian xử lý CPU: ${data.infer_ms} ms · RTF: ${data.rtf} · Số đoạn từ: ${data.segments.length}`;
  const tbody = document.getElementById('segBody');
  tbody.innerHTML = '';
  data.segments.forEach((seg, idx) => {
    const tr = document.createElement('tr');
    const cands = seg.candidates.map(c => `<span class="pill">${c.word} <em>${(c.score*100).toFixed(1)}%</em></span>`).join('');
    tr.innerHTML = `<td>${idx+1}</td><td>${seg.start.toFixed(2)}s - ${seg.end.toFixed(2)}s</td><td><strong>${seg.ctc_word}</strong></td><td>${cands}</td>`;
    tbody.appendChild(tr);
  });
  statusEl.textContent = `Xong trong ${data.infer_ms} ms!`;
}
</script>
</body>
</html>
"""


class MiniASRv3Engine:
    def __init__(self, v3_dir: Path, train_manifest: Path) -> None:
        self.w2i = json.loads((v3_dir / "vivos_v3_vocab.json").read_text(encoding="utf-8"))
        self.i2w = {int(v): k for k, v in self.w2i.items()}
        self.unk_id = self.w2i[UNK_TOKEN]

        c2i = json.loads((v3_dir / "vivos_v3_chars.json").read_text(encoding="utf-8"))
        self.i2c = {int(v): k for k, v in c2i.items()}

        self.ext = LogMelExtractor(sample_rate=16000, n_mels=40, win_length_ms=25.0, hop_length_ms=10.0)

        bc = torch.load(v3_dir / "boundary_v3_best.pt", map_location="cpu", weights_only=True)
        self.bm = BoundaryDetectorV3(**bc["model_args"])
        self.bm.load_state_dict(bc["state_dict"])
        self.bm.eval()

        wc = torch.load(v3_dir / "word_v3_best.pt", map_location="cpu", weights_only=True)
        self.wm = WordRecognizerV3(**wc["model_args"])
        self.wm.load_state_dict(wc["state_dict"])
        self.wm.eval()

        self.lm = SimpleNgramLM(0.1, 0.3, 0.6)
        train_recs = load_jsonl(train_manifest)
        self.lm.fit([r["text"] for r in train_recs])

        print(
            f"[MiniASR v3 Engine] Ready on CPU | "
            f"boundary={count_parameters(self.bm):,} | word+ctc={count_parameters(self.wm):,} | "
            f"vocab={len(self.w2i)} | LM sents={len(train_recs)}"
        )

    @torch.no_grad()
    def transcribe_bytes(self, wav_bytes: bytes, lm_weight: float = 0.45) -> dict:
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            new_len = max(1, int(round(len(audio) * 16000 / sr)))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, new_len),
                np.linspace(0, len(audio) - 1, len(audio)),
                audio,
            ).astype(np.float32)

        dur = len(audio) / 16000.0
        if dur < 0.08:
            return {"error": "Audio quá ngắn (< 0.08s)."}

        t0 = time.perf_counter()
        probs = torch.softmax(self.bm(self.ext(audio).unsqueeze(0))[0], dim=-1).numpy()
        segs = decode_3class_to_segments(probs, dur)

        feats_list = [self.ext(crop_audio(audio, s, e, 16000, pad_ms=0.0)) for s, e in segs]
        lens = torch.tensor([f.size(0) for f in feats_list], dtype=torch.long)
        ml = int(lens.max().item())
        batch = torch.zeros(len(feats_list), ml, 40, dtype=torch.float32)
        for i, f in enumerate(feats_list):
            batch[i, : f.size(0)] = f

        w_lg, c_lg, _ = self.wm(batch, lens)
        w_lg[:, self.unk_id] = -1e9
        lps = torch.log_softmax(w_lg, dim=-1)
        vals, idxs = torch.topk(lps, k=min(5, lps.size(-1)), dim=-1)

        raw_words = [self.i2w.get(int(row[0]), UNK_TOKEN) for row in idxs]
        c_words = [[self.i2w.get(int(j), UNK_TOKEN) for j in row] for row in idxs]
        lm_words = self.lm.decode_top_k(c_words, vals.tolist(), lm_weight=lm_weight)
        ctc_words = [ctc_greedy_decode(c_lg[i, : int(lens[i])], self.i2c) for i in range(len(segs))]

        infer_sec = time.perf_counter() - t0
        seg_out = []
        for i, (s, e) in enumerate(segs):
            seg_out.append(
                {
                    "start": round(float(s), 3),
                    "end": round(float(e), 3),
                    "ctc_word": ctc_words[i],
                    "candidates": [
                        {"word": c_words[i][k], "score": round(float(np.exp(vals[i, k].item())), 4)}
                        for k in range(vals.size(1))
                    ],
                }
            )

        return {
            "text": " ".join(lm_words),
            "raw_text": " ".join(raw_words),
            "ctc_text": " ".join(w for w in ctc_words if w),
            "duration_sec": round(dur, 2),
            "infer_ms": round(infer_sec * 1000.0, 1),
            "rtf": round(infer_sec / max(1e-6, dur), 4),
            "segments": seg_out,
        }


def make_handler(engine: MiniASRv3Engine):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/" or self.path.startswith("/index"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path.startswith("/transcribe"):
                lm_weight = 0.45
                if "lm_weight=" in self.path:
                    try:
                        lm_weight = float(self.path.split("lm_weight=")[1].split("&")[0])
                    except ValueError:
                        pass
                length = int(self.headers.get("Content-Length", "0"))
                wav_bytes = self.rfile.read(length)
                try:
                    res = engine.transcribe_bytes(wav_bytes, lm_weight=lm_weight)
                except Exception as exc:
                    res = {"error": str(exc)}
                body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--v3-dir", default="artifacts/kaggle_v3/miniasr_v3")
    parser.add_argument("--train-manifest", default="artifacts/kaggle_vivos/miniasr_out/vivos_train.jsonl")
    args = parser.parse_args()

    engine = MiniASRv3Engine(ROOT / args.v3_dir, ROOT / args.train_manifest)
    server = HTTPServer((args.host, args.port), make_handler(engine))
    print(f"\n>>> Mở trình duyệt tại: http://localhost:{args.port}\n    (Ctrl+C để dừng)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Stopped]")


if __name__ == "__main__":
    main()
