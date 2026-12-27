# MiniASR — Word-Centric Vietnamese ASR

Hệ thống nhận dạng tiếng nói tiếng Việt **từng âm tiết (word-centric)** gọn nhẹ, chạy CPU local (~**3.22M tham số neural**, ~**12 MB**), không dùng Whisper hay LLM:

```text
Audio 16kHz mono
  -> 64-bin Log-Mel Spectrogram
  -> [Model 1] BoundaryDetectorV4 (104K params, 3 lớp: silence / inside_word / boundary)
  -> [Model 2] WordRecognizerV4   (3.11M params, ResConv + 3×BiGRU + AttentivePool + Aux Char CTC)
  -> [Model 3] SimpleNgramLM      (trigram/bigram/unigram nội suy, beam search)
  -> Transcript tiếng Việt
```

## Kết quả thực tế (**MiniASR v6** — finetune từ v5 với nhiễu/nhạc nền thật tách train/eval)
| Điều kiện | `v5` B2 WER (CER) | **`v6` B2 WER (CER)** | Thay đổi WER |
|---|---:|---:|---:|
| **VIVOS test** (`760` câu, clean) | `0.2178` (`0.1356`) | **`0.2154` (`0.1349`)** | **`-0.24 pp`** |
| **FLEURS val** (`250` câu, clean*) | **`0.5027` (`0.3560`)** | `0.5062` (`0.3585`) | `+0.35 pp` |
| **FLEURS noise 10dB** (unseen) | `0.6248` (`0.4585`) | **`0.6191` (`0.4524`)** | **`-0.57 pp`** |
| **FLEURS noise 5dB** (unseen) | `0.7078` (`0.5294`) | **`0.7037` (`0.5228`)** | **`-0.41 pp`** |
| **FLEURS music 10dB** (unseen) | `0.6229` (`0.4549`) | **`0.6042` (`0.4372`)** | **`-1.87 pp`** |
| **FLEURS music 5dB** (unseen) | `0.7714` (`0.5798`) | **`0.7297` (`0.5459`)** | **`-4.17 pp`** |

*\*Từ v5 trở đi có dùng `fleurs_train` nên `FLEURS val` là khác split cùng corpus (v4 zero-shot OOD đạt `0.5573` WER).*

Xem đầy đủ quá trình thử nghiệm (v1 → v6) trong [reports/experiment_report.md](reports/experiment_report.md).

## Sử dụng nhanh

```bash
source .venv/bin/activate

# 1. Demo ghi âm trực tiếp bằng micro trên trình duyệt (http://localhost:7860)
python scripts/11_demo_v4_web.py

# 2. Tải video/MP3 YouTube -> ASR bằng MiniASR v6 -> xuất .srt & gắn sub trực tiếp vào MP4
python scripts/youtube_sub.py                                     # chế độ hỏi tương tác
python scripts/youtube_sub.py --url "https://youtu.be/..." --mode video
python scripts/youtube_sub.py --url "https://youtu.be/..." --mode mp3

# 3. Unit tests
pytest -q
```

## Cấu trúc thư mục chính
- `src/`: các module lõi dễ đọc, dễ tự code tay lại (`audio_features.py`, `boundary_labels.py`, `model_v3.py`, `model_v4.py`, `ngram_lm.py`, `text_utils.py`, `data_manifest.py`, `pipeline.py`).
- `scripts/`:
  - `11_demo_v4_web.py`: demo ghi âm trực tiếp từ trình duyệt (CPU local).
  - `youtube_sub.py`: tool YouTube → MiniASR v6 → `.srt` / `*_sub.mp4` (tự nhận diện checkpoint v6/v5/v4).
  - `01..07`: pipeline gốc chuẩn hoá/train/eval.
  - `10_eval_ood_fleurs.py`: script chấm chéo OOD trên `google/fleurs`.
  - `push_kaggle_v4.py`, `push_kaggle_v5.py`, `push_kaggle_v6.py`: đẩy job train/finetune lên Kaggle GPU.
- `kaggle_job/`:
  - `train_v4_multidataset_gpu.py`: train v4 (VIVOS + FPT-FOSD + ViMD).
  - `train_v5_robust_gpu.py`: train v5 (đa vùng miền Bắc/Trung/Nam + nhiễu thật + tốc độ `0.75x–1.25x`).
  - `finetune_v6_noise_music_gpu.py`: finetune v6 từ v5 (nhiễu thật + nhạc nền thật + babble tách riêng train/eval).
- `reports/`: báo cáo và JSON kết quả thực nghiệm (đầy đủ lịch sử v1 → v6).
- `artifacts/kaggle_v6/miniasr_v6/`: checkpoint v6 hiện hành (ignored trên git).
