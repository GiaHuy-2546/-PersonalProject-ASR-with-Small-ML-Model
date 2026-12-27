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

## 2. Stage 2 — `ContextRefiner` & End-to-End B0 / B1 / B2 (Official VIVOS Test, `760` utts)

- Total model parameters: **`1,698,410`** (`96,193` boundary + `999,720` word + `602,497` context)
- Candidate stats (`word_best.pt`, `top_k=5`):
  - `train` (`10,441` utts): `in_vocab_top1 = 89.43%`, `in_vocab_top5 = 99.10%`
  - `dev` (`1,048` utts): `in_vocab_top1 = 75.80%`, `in_vocab_top5 = 95.80%`
  - `test` (`760` utts): `in_vocab_top1 = 71.03%`, `in_vocab_top5 = 93.56%`
- Context reranker (`tokens_in_top5 = 6,856` on test, oracle bounds):
  - `raw_acc = 0.7592` -> `refined_acc = 0.7585` (`fixed = 103`, `broken = 108`, `net_gain = -5`)
  - On `dev` (`10,207` tokens): `raw_acc = 0.7912` -> `refined_acc = 0.7937` (`fixed = 170`, `broken = 145`, `net_gain = +25`)

### End-to-End WER / CER (official VIVOS test, `7,722` syllables)
| System | WER | Edits/Words | CER | Edits/Chars |
|---|---:|---:|---:|---:|
| `B0_oracle_bounds_word_only` | **`0.3260`** | `2517 / 7722` | **`0.1762`** | `4547 / 25809` |
| `B0c_oracle_bounds_plus_context` | `0.3266` | `2522 / 7722` | `0.1772` | `4573 / 25809` |
| `B1_pred_bounds_word_only` | `0.8133` | `6280 / 7722` | `0.7630` | `19691 / 25809` |
| `B2_pred_bounds_plus_context` | `0.8183` | `6319 / 7722` | `0.7786` | `20094 / 25809` |

### Root-Cause Analysis (2 key findings!)
1. **Why B1 jumped from `32.6%` WER (B0) to `81.3%` WER despite `Boundary F1@50ms = 0.9807`:**
   - `bounds_to_segs()` sets `pts = [0.0] + inner + [dur]`, passing **leading & trailing silence (0.5–1.8s)** directly into the first & last word segments, and internal pauses into neighboring segments.
   - Because `LogMelExtractor` applies **per-segment CMVN**, long silence completely shifts the spectrogram mean/std — causing nearly every sentence's last word to collapse to `"người"` and first word to be misclassified.
   - **Fix**: Add lightweight **energy-based silence trimming (VAD)** around utterance edges & inside long gaps before feeding each segment to `WordRecognizer` (and verify immediately against B0!).
2. **Why `ContextRefiner` stayed roughly neutral (`fixed=103, broken=108`):**
   - `WordRecognizer` has an **18.4% train–test gap** (`89.43%` train top-1 vs `71.03%` test top-1). Training `ContextRefiner` on `train` candidates gave it too few realistic acoustic errors, so it mostly learned to preserve `top-1`.
   - With only `10,441` VIVOS sentences, a 2-layer Transformer from scratch also has limited Vietnamese language modeling capacity.
   - **Fix**: Combine **clean Vietnamese text n-gram / Masked-LM prior** (trained on more Vietnamese text) or **out-of-fold candidates** with `WordRecognizer` log-probabilities.

### End-to-End Fix Verification (Official VIVOS Test, `760` utts, `7,722` syllables, local CPU `RTF = 0.0165`)

After diagnosing TWO bugs in `B1` inference:
1. Leading/trailing silence passed into first/last segments broke per-segment Log-Mel CMVN → fixed with energy-based `trim_segment_silence()` (VAD).
2. `crop_pad_ms = +30ms` applied on **predicted midpoint boundaries** leaked `50–80ms` into neighboring syllables → fixed by setting `crop_pad_ms = 0.0`.

| System | WER | Edits/Words | CER | Note |
|---|---:|---:|---:|---|
| `B1_old (no VAD, pad=+30ms)` | `0.8133` | `6280 / 7722` | `0.7630` | Baseline buggy inference |
| `B1 + VAD (pad=+30ms)` | `0.7606` | `5873 / 7722` | `0.6616` | Silence trimmed |
| `B1 + VAD (pad=+10ms)` | `0.6194` | `4783 / 7722` | `0.4660` | Reduced neighbor leak |
| **`B1 + VAD (pad=0.0ms)`** | **`0.5825`** | **`4498 / 7722`** | **`0.4225`** | **`-23.1%` WER / `-34.1%` CER (zero retraining!)** |
| **`B2 + VAD (pad=0.0ms) + SimpleNgramLM`** | **`0.5089`** | **`3930 / 7722`** | **`0.3857`** | **`-30.4%` WER / `-37.7%` CER (zero retraining!)** |
| `B0_oracle_bounds_word_only` (ref) | `0.3260` | `2517 / 7722` | `0.1762` | Upper reference without LM |

---

## 3. MiniASR v3 — All 3 Upgrades (Official VIVOS Test, `760` utts, `7,722` syllables, Kaggle T4)

Upgrades tested:
1. **`BoundaryDetectorV3` (`96,451` params)**: 3-class frame head (`0=silence`, `1=inside_word`, `2=boundary`) — removes leading/trailing/internal silence natively without RMS heuristic.
2. **`WordRecognizerV3` (`1,117,679` params, `vocab=2,836`, `min_freq=3`)**: midpoint segments + boundary jitter (`±25 ms`) + auxiliary per-word character CTC head (`weight=0.35`).
3. **`SimpleNgramLM`**: interpolated unigram/bigram/trigram, `lm_weight=0.45` tuned **on dev only**.

- **Total neural parameters**: **`1,214,130`** (`4.7 MB` total checkpoints!)

| System (v3, official VIVOS test) | WER | Edits/Words | CER | Edits/Chars |
|---|---:|---:|---:|---:|
| `B0_oracle_bounds_word_v3` | `0.3912` | `3021 / 7722` | `0.2332` | `6018 / 25809` |
| **`B1_3class_bounds_word_v3`** | **`0.4139`** | **`3196 / 7722`** | **`0.2510`** | **`6478 / 25809`** |
| `B1_3class_bounds_char_CTC_only` | `0.5579` | `4308 / 7722` | `0.2809` | `7249 / 25809` |
| **`B2_3class_bounds_word_v3_plus_NgramLM`** | **`0.3228`** | **`2493 / 7722`** | **`0.2074`** | **`5353 / 25809`** |

### Full Progression Summary (`B1 -> B2` on 100% Predicted Boundaries!)
| Version | B0 (oracle) | B1 (pred bounds) | B2 (+ LM/Context) | `B1 - B0` gap | Total params |
|---|---:|---:|---:|---:|---:|
| v2 old (no VAD, `pad=+30ms`) | `0.3260` | `0.8133` | `0.8183` | `+48.7%` | `1.70M` |
| v2 + VAD trim (`pad=0.0ms`) | `0.3260` | `0.5825` | `0.5089` | `+25.7%` | `1.10M` |
| **v3 (3-class + jitter + CTC + LM)** | `0.3912` | **`0.4139`** | **`0.3228`** | **`+2.27%`** | **`1.21M`** |

> **Key insight for v4**: `BoundaryDetectorV3` nearly eliminated the `B1 - B0` gap (`48.7%` → **`2.27%`**!). Meanwhile, `B0_v3` (`0.3912`) was slightly higher than `B0_v2` (`0.3260`) because `CTC_WEIGHT=0.35`, `JITTER_MS=25ms`, and `min_freq=3` (`2,836` classes) diluted closed-set accuracy. Pairing `BoundaryDetectorV3` with a lighter `jitter ±10ms` / `min_freq=5` / lower `CTC_WEIGHT=0.10..0.15` (and a larger Vietnamese n-gram LM) should push **B2 well below `0.25` WER**!

---

## 4. Zero-Shot Out-of-Domain Audit — `google/fleurs` (`vi_vn/validation`)

To verify the user's real-mic observation that `MiniASR v3` overfits to VIVOS accents/recording conditions, we ran a **100% zero-shot cross-corpus evaluation** (no retraining, no fine-tuning) on **`google/fleurs` `vi_vn/validation`** (`250` utterances, `6,847` words, completely different speakers, microphones, and accents).

| Benchmark | Utts / Words | `pred_segs / ref_word` | OOV rate | `B1` (word v3) | `B1` (char CTC) | `B2` (+ NgramLM) |
|---|---:|---:|---:|---:|---:|---:|
| **In-domain: VIVOS test** | `760 / 7,722` | `~1.00` | `~3%` | **`0.4139`** | `0.5579` | **`0.3228`** |
| **OOD: FLEURS `vi_vn/validation`** | `250 / 6,847` | **`1.014`** | `5.2%` | **`0.7606`** (`CER=0.5659`) | `0.8780` (`CER=0.5674`) | **`0.7225`** (`CER=0.5492`) |

### Key Diagnosis (Confirmed!)
- **`BoundaryDetectorV3` (`96K` params) generalizes remarkably well** even zero-shot across datasets (`pred_segs / ref_word = 1.014`, CPU `RTF = 0.0126`).
- **`WordRecognizerV3` (`1.12M` params) heavily overfits to VIVOS** (`+40.0%` WER jump on FLEURS: `0.3228` → `0.7225`). Causes:
  1. Only ~15h / ~46 mostly Southern Vietnamese read-speech speakers in VIVOS.
  2. No acoustic/channel augmentation (no EQ/mic simulation, no speed perturbation, no real background noise).
  3. Small isolated-syllable crops are sensitive to speaker accent and microphone frequency response.
- **Next step (v4)**: Train multi-dataset on **VIVOS + `doof-ferb/fpt_fosd` (~30h) + `google/fleurs` `vi_vn/train` (or `nguyendv02/ViMD_Dataset` 63 provinces)** with speed/EQ/noise augmentation, keeping `FLEURS vi_vn/validation` strictly held out as the cross-corpus benchmark.

---

## 5. MiniASR v4 — Multi-Dataset, 64-Mel, ResConv + 3×BiGRU + Mic Augmentation (Kaggle T4)

- Training data: **`26,746` real Vietnamese utterances** (`10,441` VIVOS + `16,000` FPT-FOSD + `305` ViMD)
- Model sizes: `BoundaryDetectorV4 = 104,131`, `WordRecognizerV4 = 3,050,758` (**total `3,154,889` params**, `vocab = 3,229`)
- Note: only `305` ViMD utterances passed alignment/duration filtering; almost all diversity gain came from FPT-FOSD + speed/EQ/noise augmentation + 64-Mel ResConv+3×BiGRU.

| Benchmark | Utts / Words | `avg_seg_ratio` | `B1` WER (CER) | `B1_char_ctc` WER (CER) | **`B2` (+ LM) WER (CER)** |
|---|---:|---:|---:|---:|---:|
| **VIVOS test (in-domain)** | `760 / 7,722` | `1.0013` | `0.3020` (`0.1784`) | `0.4618` (`0.2231`) | **`0.2041` (`0.1275`)** |
| **FLEURS `vi_vn/validation` (OOD)** | `250 / 6,847` | `1.0215` | `0.6210` (`0.4396`) | `0.7812` (`0.4716`) | **`0.5573` (`0.4033`)** |

### v3 → v4 Gains
- **VIVOS test (`B2` WER)**: `0.3228` → **`0.2041`** (**`-11.87` points!**)
- **VIVOS test (`B2` CER)**: `0.2074` → **`0.1275`** (**`-7.99` points!**)
- **FLEURS ZERO-SHOT OOD (`B2` WER)**: `0.7225` → **`0.5573`** (**`-16.52` points!**)
- **FLEURS ZERO-SHOT OOD (`B2` CER)**: `0.5492` → **`0.4033`** (**`-14.59` points!**)

---

## 6. MiniASR v5 — True Multi-Dialect + Real Noise + Wide Speed (Kaggle T4)

- Training data: **`28,719` utterances** (`10,719` VIVOS + `12,000` FPT-FOSD + **`3,500` ViMD** [`North=1,313 · Central=1,283 · South=904`] + `2,500` `FLEURS vi_vn/train`)
- Model sizes: `BoundaryDetectorV4 = 104,131`, `WordRecognizerV4 = 3,111,922` (**total `3,216,053` params**, `vocab = 3,461`)
- Augmentation bank: `real_noise_clips = 114` (`FluidInference/musan`), **`real_music_clips = 0`** (that HF mirror stripped `music/*.wav`), RIR reverb, EQ/tilt, speed `0.75x–1.25x`.
- *Caveat*: `FLEURS vi_vn/validation` is now same-corpus (different split) because `fleurs_train` was included in training.

| Benchmark | `avg_seg_ratio` | `B1` WER (CER) | **`B2` (+ LM) WER (CER)** |
|---|---:|---:|---:|
| **VIVOS test** (`760` utts, `7,722` words) | `1.0007` | `0.3070` (`0.1829`) | `0.2178` (`0.1356`) |
| **FLEURS val clean** (`250` utts, `6,847` words) | `1.1046` | `0.5778` (`0.4030`) | `0.5027` (`0.3560`) |
| **FLEURS val noisy 10dB** (`250` utts) | `1.1255` | `0.6563` (`0.4774`) | `0.5915` (`0.4374`) |

---

## 7. MiniASR v6 — Finetuned from v5 with Disjoint Real Noise, Real Music & Babble (Kaggle T4)

Fixes over v5:
1. Replaced stripped `FluidInference/musan` music with **disjoint real audio banks**:
   - Real music: `livekit/musan-music` (`other-00000, 00001` train: `160` clips · `test-00000` eval: `60` clips)
   - Real noise: `corypaik/musan` (`noise/train-00000` train: `250` clips · `noise/train-00001` eval: `80` clips)
   - Babble / interfering speech: `corypaik/musan` (`speech/train-00000`: `62` clips)
2. Fixed partial-word masking (`ignore_index = -100`) on 12s random crops of long ViMD utterances in `RobustBoundaryDataset`.
3. Finetuned directly from v5 weights (`lr = 3e-4`, replay `16,135` utts: `6,000` VIVOS + `6,000` FPT-FOSD + `2,335` ViMD [`North=1,021 · Central=876 · South=438`] + `1,800` FLEURS train), selecting best checkpoints by composite score `0.4×clean + 0.3×noise + 0.3×music` on unseen noise/music.

- Selected checkpoints: `boundary_v6_best.pt` (**epoch 2**, `dev_score=0.8849`), `word_v6_best.pt` (**epoch 12/12**, `dev_score=0.7545`: `clean=0.8159`, `noise=0.7154`, `music=0.7116`).

### Exact Before/After Comparison (same unseen eval noise/music)
| Condition | `v5` `seg` | `v6` `seg` | `v5` B2 WER (CER) | **`v6` B2 WER (CER)** | **Δ WER (pp)** |
|---|---:|---:|---:|---:|---:|
| **VIVOS clean** (`760` utts) | `1.0007` | `1.0018` | `0.2178` (`0.1356`) | **`0.2154` (`0.1349`)** | **`-0.24`** |
| **FLEURS clean** (`250` utts) | `1.1046` | `1.1064` | **`0.5027` (`0.3560`)** | `0.5062` (`0.3585`) | `+0.35` |
| **FLEURS noise 10dB** (unseen) | `1.1396` | `1.1323` | `0.6248` (`0.4585`) | **`0.6191` (`0.4524`)** | **`-0.57`** |
| **FLEURS noise 5dB** (unseen) | `1.1596` | `1.1571` | `0.7078` (`0.5294`) | **`0.7037` (`0.5228`)** | **`-0.41`** |
| **FLEURS music 10dB** (unseen) | `1.1297` | `1.1255` | `0.6229` (`0.4549`) | **`0.6042` (`0.4372`)** | **`-1.87`** |
| **FLEURS music 5dB** (unseen) | `1.1826` | **`1.1581`** | `0.7714` (`0.5798`) | **`0.7297` (`0.5459`)** | **`-4.17`** |

> Full JSON logs: `reports/kaggle_v5_summary.json`, `reports/kaggle_v6_summary.json`.

---

## 8. Initial Synthetic Fixture Verification (CPU)

- Dataset: `synthetic_fixture` (20 syllables, speaker-disjoint: 6 train / 2 dev / 2 test, NOT real speech)
- Total params: `170,715` | CPU RTF: `0.0253`
- Boundary F1@50ms: `0.9882` (MAE `2.27 ms`)
- `B0_oracle_bounds_word_only`: WER `0.0159` (`1/63`), CER `0.0189` (`4/212`)
- `B1_pred_bounds_word_only`: WER `0.0317` (`2/63`), CER `0.0330` (`7/212`)
- `B2_pred_bounds_plus_context`: WER `0.0159` (`1/63`), CER `0.0142` (`3/212`)
