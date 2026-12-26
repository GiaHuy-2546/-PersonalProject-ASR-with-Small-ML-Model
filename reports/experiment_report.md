# Experiment Report — Word-Centric Vietnamese ASR

## 1. Full VIVOS (Real Vietnamese Speech, Kaggle Tesla T4)

- Dataset: `AILAB-VNUHCM/vivos` (`default/train/0000..0003.parquet` + official `default/test/0000.parquet`)
- Offline forced aligner (data prep only): `nguyenvulebinh/wav2vec2-base-vietnamese-250h`
- Splits (speaker-disjoint): `train = 10,441` utts, `dev = 1,048` utts, `test = 760` utts (`7,722` syllables)
- Vocab (built from train only, `min_freq = 5`): `2,247` items (from `4,681` unique train syllables)

### Model 1 — `BoundaryDetector` (`96,193` params, `386.8 KB`)
| Split | Precision | Recall | F1@50ms | MAE (ms) | Train time (T4) |
|---|---:|---:|---:|---:|---:|
| dev (`1,048` utts) | — | — | `0.9841` | — | `290.4s` |
| **test (`760` utts)** | **`0.9828`** | **`0.9786`** | **`0.9807`** | **`9.20 ms`** | — |

### Model 2 — `WordRecognizer` (`999,720` params, `3.92 MB`, `gru_layers=2`)
Training improvements over the 400-utt CPU slice:
- Full VIVOS training set (`10,441` utts vs `264`)
- `<UNK>` excluded from loss (`ignore_index=unk_id`) to remove class-imbalance bias
- Light SpecAugment (time/freq masking) + Gaussian noise + Cosine LR + AMP

| Metric (official VIVOS test, `7,722` syllables) | 400-utt CPU slice (`vocab=580`) | **Full VIVOS T4 (`vocab=2,247`)** |
|---|---:|---:|
| UNK rate | `29.70%` | **`5.10%`** (`394 / 7,722`) |
| **In-vocab top-1** | `25.15%` | **`71.07%`** (`7,328` words) |
| **In-vocab top-5** | `60.16%` | **`93.52%`** (`7,328` words) |
| Overall top-1 (no UNK) | — | **`67.44%`** |
| Overall top-5 (no UNK) | — | **`88.75%`** |

> **Key takeaway**: With `< 1M` parameters (`3.9 MB`) and `93.52%` in-vocab top-5 recall, **Model 3 (`ContextRefiner`)** has substantial headroom to improve top-1 syllable accuracy using short & long Vietnamese context.

---

## 2. Initial Synthetic Fixture Verification (CPU)

- Dataset: `synthetic_fixture` (20 syllables, speaker-disjoint: 6 train / 2 dev / 2 test, NOT real speech)
- Total params: `170,715` | CPU RTF: `0.0253`
- Boundary F1@50ms: `0.9882` (MAE `2.27 ms`)
- `B0_oracle_bounds_word_only`: WER `0.0159` (`1/63`), CER `0.0189` (`4/212`)
- `B1_pred_bounds_word_only`: WER `0.0317` (`2/63`), CER `0.0330` (`7/212`)
- `B2_pred_bounds_plus_context`: WER `0.0159` (`1/63`), CER `0.0142` (`3/212`)
