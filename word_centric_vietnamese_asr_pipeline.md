# Word-Centric Vietnamese ASR --- Implementation specification

## 0. Agent mandate

Implement a reproducible, lightweight Vietnamese continuous-speech ASR
prototype. The primary recognition unit is a word, not an utterance. The
system must learn segmentation, recognize each proposed word, and use
short and long contexts to normalize predictions. Do not replace the
design with Whisper, a conventional utterance-level encoder-decoder, or
an LLM. Existing ASR/alignment models may be used offline for data
preparation only. Do not assume this design is novel or superior; test
it.

Start with a small vertical slice (100--500 utterances, 50--200
vocabulary items), then scale. Use Python/PyTorch, CPU inference and
optional CUDA training. Prefer modular code and reproducible configs. No
dataset download or full training without checking storage and user
approval if substantial.

## 1. Target architecture

Audio (16 kHz mono) -\> log-Mel features -\> shared acoustic frontend
-\> boundary head -\> proposed segments -\> word recognizer -\> top-K
word hypotheses + acoustic scores -\> context refiner -\> final
transcript.

Three trainable functions: 1. Boundary detector: per-frame boundary
probability, trained with aligned continuous audio. 2. Word recognizer:
segment audio -\> word distribution (primary task); use isolated words
and extracted continuous segments. 3. Context refiner: noisy word
candidates + confidence + optional acoustic embeddings -\> corrected
sequence. Train on 1, 2, 3--5 words and full utterances. Do not use
reference text at inference.

Use a shared frontend if experiments support it; initially permit
independent checkpoints. Baseline frontend: 40 or 64 log-Mel bins, 25 ms
window, 10 ms hop; 3 small CNN blocks + 1 bidirectional GRU (offline).
Word pooling: masked mean or attentive pooling. Boundary head: linear +
sigmoid. Context: 1--2 small Transformer encoder layers, masked padding,
candidate scoring or sequence correction. Start \~1--5M parameters as a
target, not a measured result. No architecture scaling shortcuts until
baseline works.

## 2. Definition of a word (critical)

Vietnamese spaces can separate syllables, not lexical words. Implement
configurable unit: - `syllable`: space-delimited orthographic units
(e.g. học \| sinh). - `lexical_word`: tokenizer-defined units
(e.g. học_sinh). Default MVP: syllable-level; retain lexical-word
experiment as a separate config. Never call syllable boundaries lexical
boundaries. Document tokenizer and normalization (Unicode NFC,
punctuation, casing, numbers). Preserve tones. Save both raw and
normalized text. Evaluate with the same normalization across systems.

## 3. Data and alignment

Data families: - Isolated word recordings: train word recognizer. Public
options to investigate: Multilingual Spoken Words Corpus (Vietnamese
coverage/license to verify). - Continuous Vietnamese speech +
transcript: e.g. Common Voice Vietnamese, VLSP/VIVOS or other licensed
corpora. Verify actual access, sample rate, speaker IDs, splits and
license before use. Do not assume every corpus has word timestamps. -
Alignment: Montreal Forced Aligner with available Vietnamese
acoustic/dictionary models if compatible; alternatively WhisperX/other
forced alignment. Verify Vietnamese support and output quality on
samples. Alignment is a teacher, not manual ground truth.

Manifest JSONL: {"id":"utt001","audio":"data/raw/utt001.wav","text":"bật
đèn
lên","speaker":"spk01","duration":1.2,"split":"train","units":\[{"text":"bật","start":0.12,"end":0.35},{"text":"đèn","start":0.35,"end":0.68},{"text":"lên","start":0.68,"end":0.91}\]}
Use null units for unaligned data. Validate start \< end, monotonic
ordering, duration bounds, transcript/unit agreement and audio
existence. Never invent speaker IDs or timestamps. Keep dataset source,
license, original ID, alignment model/version, confidence/provenance.

Pipeline: 1. Inventory datasets; write data_report.md before bulk
download. 2. Normalize audio to 16 kHz mono, retain original path. 3.
Normalize transcripts and tokenize with selected unit. 4. Align only
training data using an external aligner; inspect 50--100 samples across
durations and speakers. Save TextGrid/JSON and rejected examples. 5.
Extract isolated segment audio with modest padding (e.g. 20--50 ms) and
store source utterance and speaker ID. 6. Build speaker-disjoint
train/dev/test splits. If source has no speaker ID, do not claim
speaker-independent evaluation; prefer another corpus with IDs. Prevent
utterance/segment overlap between splits. 7. Use synthetic
concatenations of isolated recordings as auxiliary data only, with exact
boundaries, optional silence, gain and crossfade. Mark synthetic; never
substitute for natural continuous test speech. 8. Generate n-gram
windows (1, 2, 3--5, full) from training alignments. Keep source split
and timestamps.

## 4. Boundary labels

For each frame, label positive near internal unit boundaries, not
utterance start/end by default. Use soft triangular or Gaussian targets
around boundary, configurable tolerance (e.g. 30--60 ms). Mask padding
and unreliable alignment regions. Silence is not the definition of a
boundary. Train with BCEWithLogitsLoss (weighted if needed); compare
focal loss only after baseline. Report boundary precision/recall/F1 with
explicit matching tolerance (e.g. ±50 ms and ±100 ms), one-to-one
matching. Also report downstream WER with predicted versus oracle
boundaries.

Inference: smooth probability, find local maxima with threshold and
minimum spacing; add utterance endpoints; optionally use VAD only to
remove long silence. Do not use reference boundaries. Compare
threshold/min spacing on dev only. Include failure handling for
too-short/long segments, optional merging and splitting based on
confidence; avoid forced fixed word duration.

## 5. Word recognition

Primary model: segment features -\> encoder -\> pooled embedding -\>
classifier over training vocabulary + UNK. Loss: cross entropy, optional
label smoothing. Train stages: A. isolated word data (speaker-balanced
batches, noise/reverb/speed augmentation). B. extracted real segments
from continuous training utterances; mix isolated and continuous
segments, tune ratio on dev. C. optional joint fine-tuning of frontend +
heads with aligned crops. Keep boundary and word losses separately
logged.

Fixed-vocabulary classifier cannot recognize unseen words. Report
coverage and UNK rate. Optional extension: character/subword CTC on each
segment for open vocabulary; this is auxiliary to word segmentation, not
full utterance ASR. Another extension: prototype/cosine classifier for
new words; evaluate separately. Do not claim arbitrary vocabulary with
closed-set head.

## 6. Context refiner

Input per position: top-K candidate IDs, log probabilities,
confidence/entropy, optional projected acoustic embedding. Output
corrected word IDs or candidate scores. Start with candidate reranker
constrained to top-K, plus KEEP/no-change option; later test generative
sequence correction if needed. For constrained reranker, report oracle
top-K accuracy and proportion of references missing from candidate sets.
For variable segment counts, candidate-only reranking cannot fix
insertion/deletion: document this and test optional local merge/split
proposals or sequence correction.

Training: - Generate recognizer predictions out-of-fold or from frozen
checkpoint on training split, not ground-truth-only inputs. - Mix
natural recognizer errors with controlled
substitutions/deletions/insertions; preserve clean examples to learn
KEEP. - Train on windows of 1, 2, 3--5, and full utterance. Sample
lengths explicitly and log metrics by length. - Do not leak dev/test
transcripts or use oracle candidates at inference. - Loss: candidate
cross entropy or sequence CE, optional identity-preservation penalty.
Tune on dev. - Compare no context, bigram/trigram text baseline, and
refiner. Report corrected-error rate AND newly introduced error rate.
Retain raw recognizer output.

## 7. Training orchestration

Separate scripts/configs: - `prepare_data.py`: validate, normalize,
align, build manifests/crops. - `train_boundary.py`: frame-level labels
and boundary head. - `train_word.py`: isolated + continuous segment
training. - `make_candidates.py`: frozen/out-of-fold top-K generation. -
`train_context.py`: context windows and correction. - `infer.py`: WAV
-\> predicted boundaries -\> word candidates -\> refined transcript. -
`evaluate.py`: WER/CER, boundary metrics, word accuracy, resource
metrics. - `demo.py`: CLI; optional Gradio only after CLI works.

Example commands (adapt to implemented CLI, do not pretend already
implemented):

``` bash
python scripts/prepare_data.py --config configs/data.yaml
python scripts/train_boundary.py --config configs/boundary.yaml
python scripts/train_word.py --config configs/word.yaml
python scripts/make_candidates.py --config configs/candidates.yaml
python scripts/train_context.py --config configs/context.yaml
python scripts/infer.py --audio examples/test.wav --config configs/infer.yaml
python scripts/evaluate.py --config configs/eval.yaml
```

Use fixed seeds, config snapshots, checkpoints, early stopping, gradient
clipping, mixed precision only on supported CUDA, CPU fallback, gradient
accumulation. Log per epoch loss, dev WER/accuracy, best checkpoint and
runtime. On small GPUs reduce batch, workers and feature cache size;
avoid assuming a specific GPU.

## 8. Inference contract

Input: mono WAV, arbitrary length within configured limit. Output JSON:

``` json
{"text":"bật đèn lên","raw_text":"bật đèn nên","segments":[{"start":0.12,"end":0.35,"candidates":[{"word":"bật","score":0.92}]}],"meta":{"unit":"syllable","sample_rate":16000}}
```

Scores must be labeled as model scores, not calibrated probabilities
unless calibrated. Provide `--no-context`, `--oracle-boundaries` only
for evaluation, never production. Process long audio with overlapping
chunks and deduplicate boundaries; define latency separately for offline
and streaming. MVP is offline; bidirectional models require future
audio. Streaming is optional later with causal frontend and measured
lookahead.

## 9. Evaluation and ablations

Metrics: - WER and CER (consistent Vietnamese normalization). - Boundary
F1 at ±50/100 ms, precision/recall, timing error. - Word top-1/top-K
accuracy on isolated and continuous segments. - Oracle vs predicted
boundary WER; top-K oracle coverage; context correction gains/harm. -
Parameters, checkpoint size, peak RAM, CPU real-time factor (processing
time/audio duration), latency and optional GPU peak memory. Measure on
stated hardware, not theoretical claims. - Speaker-disjoint test,
noise/accent breakdown only when metadata supports it.

Required baselines: B0: word recognizer only with oracle segmentation
(upper reference, not deployable). B1: predicted boundaries + word
recognizer. B2: B1 + context refiner. B3: B2 without isolated-word
pretraining. B4: B2 with only short context / only full context. B5:
synthetic vs natural boundary data. B6: simple conventional CTC baseline
trained on same continuous data, as external comparator, not
replacement. Keep train data budget comparable and report differences.
Run 3 seeds if feasible; otherwise clearly mark preliminary.

## 10. Tests and acceptance criteria

Unit tests: manifest validation, Unicode/tones, frame-to-time mapping,
boundary target generation, crop alignment, padded pooling, candidate
masking, deterministic splits, WER/CER normalization, JSON schema.
Integration test: tiny synthetic corpus with known boundaries,
end-to-end overfit 10--20 examples, then run on real held-out
utterances. No fabricated metrics. Acceptance: pipeline runs end-to-end;
outputs valid monotonic timestamps; no ground truth at normal inference;
checkpoints reload; CPU inference works; baseline and proposed metrics
saved to CSV/JSON. Do not set arbitrary WER threshold before data audit.

## 11. Repository layout

    word-centric-asr/
      configs/{data,boundary,word,candidates,context,infer,eval}.yaml
      src/{data,features,models,alignment,decoding,metrics,utils}/
      scripts/{prepare_data,train_boundary,train_word,make_candidates,train_context,infer,evaluate}.py
      tests/
      examples/
      reports/{data_report,alignment_audit,experiment_report}.md
      artifacts/  # ignored
      README.md
      requirements.txt
      .gitignore

Do not commit datasets, credentials, or large checkpoints. Pin
dependencies and record versions. Prefer torchaudio/librosa only as
needed. Handle Windows/Linux paths.

## 12. Execution plan for agent

Phase 1: inspect repository, Python/PyTorch/CUDA, disk and available
datasets; produce short plan and blockers. Phase 2: implement manifests,
synthetic fixture, tests, data audit and 100--500 utterance sample.
Phase 3: align and manually audit subset; implement/train boundary and
word models on tiny slice. Phase 4: generate candidates, train context
refiner and end-to-end CLI. Phase 5: evaluate ablations, report errors
and measured resources. Phase 6: scale only after working MVP and user
approval for large downloads/training.

After each phase, provide changed files, exact commands, actual results,
unresolved issues and next step. If alignment quality is poor, stop and
report before training at scale. Ask only for missing dataset access or
irreversible/expensive actions. Do not claim implementation or training
success without running tests and showing outputs.

## 13. Research question

Can isolated-word pretraining plus a small amount of aligned continuous
speech reduce continuous Vietnamese ASR error or required sentence-level
data versus the same word-centric model trained without isolated words?
Separate segmentation, recognition and contextual correction
contributions. Treat novelty as a literature-review question, not an
assumption.
