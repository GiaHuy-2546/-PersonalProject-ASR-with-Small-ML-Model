# MiniASR — Word-Centric Vietnamese ASR

Hệ thống nhận dạng tiếng nói tiếng Việt **từng âm tiết (word-centric)** gọn nhẹ, chạy CPU local (~**3.15M tham số neural**, ~**12 MB**), không dùng Whisper hay LLM:

```text
Audio 16kHz mono
  -> 64-bin Log-Mel Spectrogram
  -> [Model 1] BoundaryDetectorV4 (104K params, 3 lớp: silence / inside_word / boundary)
  -> [Model 2] WordRecognizerV4   (3.05M params, ResConv + 3×BiGRU + AttentivePool + Aux Char CTC)
  -> [Model 3] SimpleNgramLM      (trigram/bigram/unigram nội suy, beam search)
  -> Transcript tiếng Việt
```

## Kết quả thực tế (**MiniASR v4**)
| Tập đánh giá | `B1` (word only) | **`B2` (+ SimpleNgramLM)** | `B1_char_ctc` | `avg_seg_ratio` |
|---|---:|---:|---:|---:|
| **VIVOS test** (`760` câu, in-domain) | `0.3020` WER (`0.1784` CER) | **`0.2041` WER (`0.1275` CER)** | `0.4618` WER (`0.2231` CER) | `1.0013` |
| **FLEURS `vi_vn/validation`** (`250` câu, zero-shot OOD) | `0.6210` WER (`0.4396` CER) | **`0.5573` WER (`0.4033` CER)** | `0.7812` WER (`0.4716` CER) | `1.0215` |

Xem đầy đủ quá trình thử nghiệm (v1 → v4) trong [reports/experiment_report.md](reports/experiment_report.md).

## Sử dụng nhanh

```bash
source .venv/bin/activate

# 1. Demo ghi âm trực tiếp bằng micro trên trình duyệt (http://localhost:7860)
python scripts/11_demo_v4_web.py

# 2. Tải video/MP3 YouTube -> ASR bằng MiniASR v4 -> xuất .srt & gắn sub trực tiếp vào MP4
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
  - `youtube_sub.py`: tool YouTube → MiniASR v4 → `.srt` / `*_sub.mp4`.
  - `01..07`: pipeline gốc chuẩn hoá/train/eval.
  - `10_eval_ood_fleurs.py`: script chấm chéo OOD trên `google/fleurs`.
  - `push_kaggle_v4.py`: push job train v4 lên Kaggle GPU.
- `kaggle_job/train_v4_multidataset_gpu.py`: script huấn luyện v4 trên Kaggle Tesla T4 (VIVOS + FPT-FOSD + ViMD).
- `reports/`: báo cáo và JSON kết quả thực nghiệm (đã lưu đầy đủ lịch sử v1 → v4).
- `artifacts/kaggle_v4/miniasr_v4/`: checkpoint v4 hiện hành (ignored trên git).
