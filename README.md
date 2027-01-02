# MiniASR — Clean Word-Centric Vietnamese ASR

Hệ thống nhận dạng tiếng nói tiếng Việt **từng âm tiết (word-centric)** viết lại từ đầu cho gọn nhẹ, rõ ràng, dễ học và chạy mượt trên CPU (~**3.13M tham số neural**, không dùng Whisper hay LLM).

## Kiến trúc hiện tại (`Shared Encoder + Segment Pooling`)

```text
Audio (bất kỳ định dạng)
  -> [src/denoise.py] DeepFilterDenoiser (DeepFilterNet3 C/ONNX, tùy chọn bật/tắt)
  -> [src/audio.py]   load_audio (16kHz mono, anti-aliased) -> split_chunks -> Log-Mel (T, 80)
  -> [src/models.py]  SharedEncoder (ResConv + 3×BiGRU) -> h (B, T, 384)
        ├── boundary_head: Linear(384 -> 3) [0=silence, 1=inside_word, 2=boundary]
        │     -> [src/decode.py] decode_segments() -> danh sách mốc frame [(f0, f1), ...]
        └── classify_segments(h, mốc):
              ├── AttentivePool -> proj(256) -> word_head (top-5 âm tiết)
              └── char_ctc_head (đánh vần ký tự từng frame, dự phòng mở từ vựng)
  -> [src/lm.py]      SimpleNgramLM (trigram/bigram/unigram nội suy, beam search)
  -> Transcript tiếng Việt
```

## Cấu trúc mã nguồn (`src/` — 6 file, ~690 dòng)
| File | Chức năng |
| --- | --- |
| `src/audio.py` | `resample` (anti-aliasing), `load_audio`, `split_chunks`, `LogMel` (`(T, 80)`) |
| `src/denoise.py` | `DeepFilterDenoiser` (lọc nhiễu DeepFilterNet3 tách rời, bật/tắt tự do) |
| `src/text.py` | `normalize_text` (Unicode NFC), `Vocab` (từ + ký tự CTC chung 1 file JSON), `wer_cer` |
| `src/models.py` | `SharedEncoder`, `AttentivePool`, `MiniASR` (`encode`, `classify_segments`) |
| `src/decode.py` | `make_boundary_targets` (`0/1/2`), `decode_segments` (`[f0, f1)`), `segments_to_seconds` |
| `src/lm.py` | `SimpleNgramLM` + `decode_top_k` beam search |

> Lịch sử các bản thử nghiệm cũ (v1 → v6, báo cáo và script cũ) vẫn được lưu đầy đủ ở commit `df19073`.

## Kiểm thử nhanh
```bash
source .venv/bin/activate
pytest -v
```

## Huấn luyện trên Kaggle GPU
Xem notebook `kaggle_job/train_miniasr_v7_gpu.ipynb` (tự pull mã nguồn `src/` mới từ repo này, căn chỉnh offline `VIVOS + FPT-FOSD + ViMD + FLEURS`, train `MiniASR` đa nhiệm và so sánh trực tiếp `raw` vs `DeepFilterNet3`).
