# MiniASR — Word-Centric Vietnamese ASR (MVP)

Nguyên mẫu ASR tiếng Việt theo hướng **nhận dạng từng từ (word-centric)**, triển khai đúng theo [word_centric_vietnamese_asr_pipeline.md](word_centric_vietnamese_asr_pipeline.md):

```text
Audio (16 kHz mono)
  -> log-Mel spectrogram (src/audio_features.py)
  -> Boundary Detector (src/model_boundary.py)
  -> Proposed word segments
  -> Word Recognizer (src/model_word.py) -> top-K candidates + scores
  -> Context Refiner (src/model_context.py)
  -> Final transcript JSON (src/pipeline.py)
```

## Cấu trúc dễ học (mỗi bước = 1 file)

- `src/text_utils.py`: chuẩn hoá Unicode NFC (giữ thanh điệu), tách âm tiết (`syllable`) / từ ghép (`lexical_word`), tính WER & CER.
- `src/data_manifest.py`: đọc/ghi/kiểm tra manifest JSONL, xây vocab, chia train/dev/test theo người nói (`speaker-disjoint`).
- `src/audio_features.py`: đọc/ghi WAV mono 16kHz (không phụ thuộc `ffmpeg`), tự tạo Mel filterbank + log-Mel spectrogram, đổi frame ↔ giây.
- `src/boundary_labels.py`: tạo nhãn ranh giới mềm (Gaussian/tam giác), làm mượt & tìm đỉnh (peak picking), khớp 1-1 & tính Boundary F1.
- `src/model_boundary.py`: CNN 1D + BiGRU dự đoán xác suất ranh giới theo từng frame.
- `src/model_word.py`: CNN 1D + BiGRU + Masked Mean / Attentive Pooling phân loại âm tiết/từ.
- `src/model_context.py`: Transformer Encoder nhỏ chấm điểm lại top-K ứng viên.
- `src/pipeline.py`: ghép 3 mô hình chạy suy luận end-to-end trên CPU -> JSON.

## Chạy từng bước

```bash
source .venv/bin/activate
pytest -q
python scripts/01_prepare_data.py --config configs/data.yaml
python scripts/02_train_boundary.py --config configs/boundary.yaml
python scripts/03_train_word.py --config configs/word.yaml
python scripts/04_make_candidates.py --config configs/candidates.yaml
python scripts/05_train_context.py --config configs/context.yaml
python scripts/06_infer.py --audio data/synthetic/test/test_syn_spk09_000.wav --config configs/infer.yaml
python scripts/07_evaluate.py --config configs/eval.yaml
```

> **Lưu ý dữ liệu**: Bước MVP mặc định dùng bộ **`synthetic_fixture`** (20 âm tiết tự sinh) để kiểm chứng kiến trúc, unit tests và luồng train/eval. Để đánh giá trên tiếng Việt tự nhiên thật, cần chuẩn bị dữ liệu thật (ví dụ VIVOS / Common Voice + căn chỉnh offline bằng MFA).
