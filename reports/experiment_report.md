# Experiment Report (Initial MVP — Synthetic Fixture)

> **Lưu ý trung thực**: Các số liệu dưới đây được đo trên bộ **synthetic_fixture** (20 âm tiết, speaker-disjoint), **chưa phải** kết quả trên giọng nói tiếng Việt tự nhiên (VIVOS / Common Voice).

## 1. Tài nguyên & tốc độ CPU
- Device: `cpu` | PyTorch `2.16.0+cpu`
- Parameters: boundary=`38,593`, word=`50,969`, context=`81,153`, **total=`170,715`**
- Test audio: `18.39s` (20 utterances)
- Inference time (B2): `0.47s` -> **RTF = `0.0253`** (càng nhỏ hơn 1.0 càng nhanh hơn real-time)
- Peak Python memory (tracemalloc): `0.43 MB`

## 2. Boundary Detection
| Tolerance | Precision | Recall | F1 | MAE (ms) |
|---|---:|---:|---:|---:|
| @50ms | 1.0000 | 0.9767 | 0.9882 | 2.27 |
| @100ms | 1.0000 | 0.9767 | 0.9882 | 2.27 |

## 3. So sánh các hệ thống (B0 / B1 / B2)
| System | WER | Edits/Words | CER | Edits/Chars |
|---|---:|---:|---:|---:|
| `B0_oracle_bounds_word_only` | 0.0159 | 1/63 | 0.0189 | 4/212 |
| `B1_pred_bounds_word_only` | 0.0317 | 2/63 | 0.0330 | 7/212 |
| `B2_pred_bounds_plus_context` | 0.0159 | 1/63 | 0.0142 | 3/212 |

## 4. Ví dụ đầu ra (5 câu test đầu)

- `test_syn_spk09_000`: ref=`mở cửa` | B1=`mở cửa` | B2=`mở cửa`
- `test_syn_spk09_001`: ref=`tăng âm lượng lên` | B1=`tăng âm lượng lên` | B2=`tăng âm lượng lên`
- `test_syn_spk09_002`: ref=`tắt quạt tắt đèn nhà` | B1=`tắt quạt tắt đèn nhà` | B2=`tắt quạt tắt đèn nhà`
- `test_syn_spk09_003`: ref=`cảm ơn` | B1=`cảm ơn` | B2=`cảm ơn`
- `test_syn_spk09_004`: ref=`tăng âm lượng lên` | B1=`tăng âm lượng lên` | B2=`tăng âm lượng lên`
