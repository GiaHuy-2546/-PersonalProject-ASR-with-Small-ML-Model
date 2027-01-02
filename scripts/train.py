"""Huấn luyện & đánh giá MiniASR v7 (SharedEncoder 80-Mel) từ output của `scripts/prepare_data.py`."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import fftconvolve
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio import SAMPLE_RATE, LogMel, resample
from src.decode import decode_segments, make_boundary_targets
from src.denoise import DeepFilterDenoiser
from src.lm import SimpleNgramLM
from src.models import MiniASR
from src.text import Vocab, wer_cer

N_MELS = 80
HOP_MS = 10.0
MAX_CROP_SEC = 12.0
JITTER_FRAMES = 2


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def mix_at_snr(sig: np.ndarray, bg: np.ndarray, snr_db: float, rng=None) -> np.ndarray:
    r = rng if rng is not None else random
    n = sig.size
    if bg.size < n:
        bg = np.tile(bg, int(math.ceil(n / max(1, bg.size))))
    s0 = r.randint(0, max(0, bg.size - n))
    chunk = bg[s0 : s0 + n]
    sig_rms = float(np.sqrt(np.mean(sig * sig) + 1e-10))
    bg_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-10))
    if sig_rms < 1e-5 or bg_rms < 1e-5:
        return sig
    scale = (sig_rms / bg_rms) * (10.0 ** (-snr_db / 20.0))
    return np.clip(sig + chunk * scale, -1.0, 1.0).astype(np.float32)


def apply_light_reverb(sig: np.ndarray) -> np.ndarray:
    rt60 = random.uniform(0.10, 0.30)
    rir_len = int(SAMPLE_RATE * rt60)
    t = np.linspace(0.0, rt60, rir_len, dtype=np.float32)
    rir = np.random.normal(0.0, 1.0, rir_len).astype(np.float32) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    rir /= float(np.sqrt(np.sum(rir * rir)) + 1e-8)
    wet = fftconvolve(sig, rir, mode="full")[: sig.size].astype(np.float32)
    alpha = random.uniform(0.12, 0.35)
    return np.clip((1.0 - alpha) * sig + alpha * wet, -1.0, 1.0).astype(np.float32)


class SharedASRDataset(Dataset):
    def __init__(self, recs: List[dict], vocab: Vocab, ext: LogMel, noise_paths: List[str], music_paths: List[str], train: bool = False) -> None:
        self.recs = recs
        self.vocab = vocab
        self.ext = ext
        self.noise_paths = noise_paths
        self.music_paths = music_paths
        self.train = train

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        wav, sr = sf.read(r["wav_path"], dtype="float32")
        if sr != SAMPLE_RATE:
            wav = resample(wav, sr, SAMPLE_RATE)
        units = r["units"]
        dur = wav.size / float(SAMPLE_RATE)
        masked_ranges: List[Tuple[float, float]] = []

        # Cắt ngẫu nhiên <= 12s với câu ViMD dài; mask -100 cho từ cắt ngang mép
        if self.train and dur > MAX_CROP_SEC:
            win = int(MAX_CROP_SEC * SAMPLE_RATE)
            s0 = random.randint(0, wav.size - win)
            s_sec = s0 / float(SAMPLE_RATE)
            e_sec = s_sec + MAX_CROP_SEC
            wav = wav[s0 : s0 + win]
            kept = []
            for u in units:
                if u["end"] <= s_sec or u["start"] >= e_sec:
                    continue
                if u["start"] < s_sec or u["end"] > e_sec:
                    masked_ranges.append((max(0.0, u["start"] - s_sec), min(MAX_CROP_SEC, u["end"] - s_sec)))
                else:
                    kept.append({"text": u["text"], "start": u["start"] - s_sec, "end": u["end"] - s_sec})
            units = kept
            if not units:
                units = r["units"][:1]
                wav, _ = sf.read(r["wav_path"], dtype="float32")
                wav = wav[:win]
                masked_ranges = []

        # Augmentation nhẹ (vì DF3 đã xử lý phần lớn nhiễu khi infer)
        if self.train:
            if random.random() < 0.25 and wav.size > 400:
                wav = apply_light_reverb(wav)
            p = random.random()
            if p < 0.15 and self.noise_paths:
                bg, _ = sf.read(random.choice(self.noise_paths), dtype="float32")
                wav = mix_at_snr(wav, bg, random.uniform(8.0, 22.0))
            elif p < 0.25 and self.music_paths:
                bg, _ = sf.read(random.choice(self.music_paths), dtype="float32")
                wav = mix_at_snr(wav, bg, random.uniform(10.0, 24.0))

        feats = self.ext(wav)
        if self.train:
            if random.random() < 0.5:
                slope = random.uniform(-0.5, 0.5)
                feats = feats + torch.linspace(-slope, slope, feats.size(1), dtype=feats.dtype).unsqueeze(0)
            if random.random() < 0.5:
                fw = random.randint(1, 10)
                f0 = random.randint(0, max(0, feats.size(1) - fw))
                feats[:, f0 : f0 + fw] = 0.0
            if random.random() < 0.5 and feats.size(0) > 16:
                tw = random.randint(1, min(8, feats.size(0) // 10))
                t0 = random.randint(0, feats.size(0) - tw)
                feats[t0 : t0 + tw, :] = 0.0

        num_frames = feats.size(0)
        hop_s = HOP_MS / 1000.0
        b_tgt = make_boundary_targets(num_frames, [(u["start"], u["end"]) for u in units], hop_ms=HOP_MS)
        for a, b in masked_ranges:
            b_tgt[max(0, int(round(a / hop_s))) : min(num_frames, int(round(b / hop_s)) + 1)] = -100

        segs, wids, cids_list = [], [], []
        for i, u in enumerate(units):
            s_sec = 0.5 * (units[i - 1]["end"] + u["start"]) if i > 0 else u["start"]
            e_sec = 0.5 * (u["end"] + units[i + 1]["start"]) if i < len(units) - 1 else u["end"]
            f0 = int(round(s_sec / hop_s))
            f1 = int(round(e_sec / hop_s)) + 1
            if self.train:
                f0 += random.randint(-JITTER_FRAMES, JITTER_FRAMES)
                f1 += random.randint(-JITTER_FRAMES, JITTER_FRAMES)
            f0 = max(0, min(f0, num_frames - 2))
            f1 = max(f0 + 2, min(f1, num_frames))
            segs.append((f0, f1))
            wids.append(self.vocab.w2i.get(u["text"], self.vocab.unk_id))
            cids_list.append(self.vocab.encode_chars(u["text"]))
        return feats, torch.from_numpy(b_tgt), segs, wids, cids_list


def collate_fn(batch):
    fs, bs, segs_b, wids_b, cids_b = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max().item())
    fp = torch.zeros(len(batch), ml, N_MELS, dtype=torch.float32)
    bp = torch.full((len(batch), ml), -100, dtype=torch.long)
    all_w, all_c = [], []
    for i, (f, b, ws, cs) in enumerate(zip(fs, bs, wids_b, cids_b)):
        fp[i, : f.size(0)] = f
        bp[i, : b.size(0)] = b
        all_w.extend(ws)
        all_c.extend(cs)
    return fp, bp, lens, list(segs_b), torch.tensor(all_w, dtype=torch.long), all_c


def compute_ctc_loss(ctc_crit, num_chars: int, ctc_list, cids_list, device: torch.device) -> torch.Tensor:
    valid = [(lg, tg) for lg, tg in zip(ctc_list, cids_list) if len(tg) > 0 and lg.size(0) >= len(tg)]
    if not valid:
        return torch.tensor(0.0, device=device)
    lgs, tgs = zip(*valid)
    in_lens = torch.tensor([x.size(0) for x in lgs], dtype=torch.long)
    pad = torch.zeros(int(in_lens.max().item()), len(lgs), num_chars, dtype=torch.float32, device=device)
    for i, x in enumerate(lgs):
        pad[: x.size(0), i] = F.log_softmax(x.float(), dim=-1)
    tgt_lens = torch.tensor([len(t) for t in tgs], dtype=torch.long)
    tgt_cat = torch.tensor([c for t in tgs for c in t], dtype=torch.long, device=device)
    return ctc_crit(pad, tgt_cat, in_lens, tgt_lens)


@torch.no_grad()
def eval_suite(model: MiniASR, ext: LogMel, vocab: Vocab, lm: SimpleNgramLM, clips, device: torch.device, use_df3: bool, bg_clips=None, snr_db=None, lm_weight: float = 0.45):
    refs, b1_h, b2_h, ctc_h, seg_ratios = [], [], [], [], []
    rng_e = random.Random(123)
    t_audio = t_infer = 0.0
    for txt, wav in clips:
        w = mix_at_snr(wav, rng_e.choice(bg_clips), snr_db=snr_db, rng=rng_e) if (bg_clips and snr_db is not None) else wav
        t_audio += w.size / float(SAMPLE_RATE)
        t0 = time.perf_counter()
        if use_df3:
            with DeepFilterDenoiser() as df:
                w = df.enhance(w, SAMPLE_RATE)
        h, b_lg = model.encode(ext(w).unsqueeze(0).to(device))
        segs = decode_segments(torch.softmax(b_lg[0], dim=-1).cpu().numpy(), hop_ms=HOP_MS)
        if not segs:
            continue
        w_lg, c_list = model.classify_segments(h, [segs])
        w_lg[:, vocab.unk_id] = -1e9
        vals, idxs = torch.topk(torch.log_softmax(w_lg, dim=-1), k=min(5, w_lg.size(-1)), dim=-1)
        c_words = [[vocab.decode_word(int(j)) for j in row] for row in idxs.cpu()]
        b2_words = lm.decode_top_k(c_words, vals.cpu().tolist(), lm_weight=lm_weight)
        ctc_words = [vocab.decode_ctc(c.argmax(dim=-1).cpu().tolist()) for c in c_list]
        t_infer += time.perf_counter() - t0
        refs.append(txt)
        b1_h.append(" ".join(row[0] for row in c_words))
        b2_h.append(" ".join(b2_words))
        ctc_h.append(" ".join(x for x in ctc_words if x))
        seg_ratios.append(len(segs) / max(1, len(txt.split())))
    return {
        "n_utts": len(refs),
        "avg_seg_ratio": round(float(np.mean(seg_ratios)), 4) if seg_ratios else 0.0,
        "rtf": round(t_infer / max(1e-6, t_audio), 4),
        "B1": wer_cer(refs, b1_h),
        "B2_lm": wer_cer(refs, b2_h),
        "CTC": wer_cer(refs, ctc_h),
        "samples": [{"ref": refs[i], "B2": b2_h[i]} for i in range(min(4, len(refs)))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/tmp/miniasr_v7_data")
    parser.add_argument("--out-dir", default="/kaggle/working/miniasr_v7")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    work = Path(args.work_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_recs = load_jsonl(work / "train.jsonl")
    dev_recs = load_jsonl(work / "dev.jsonl")
    vivos_te = load_jsonl(work / "vivos_test.jsonl")
    fleurs_ev = load_jsonl(work / "fleurs_eval.jsonl")
    bg_manifest = json.loads((work / "bg_manifest.json").read_text(encoding="utf-8"))
    data_meta = json.loads((work / "data_meta.json").read_text(encoding="utf-8"))

    vocab = Vocab.build([r["text"] for r in train_recs], min_freq=5)
    vocab.save(out / "vocab.json")
    train_texts = [r["text"] for r in train_recs]
    (out / "train_texts.txt").write_text("\n".join(train_texts) + "\n", encoding="utf-8")
    lm = SimpleNgramLM(0.1, 0.3, 0.6)
    lm.fit(train_texts)

    ext = LogMel(sr=SAMPLE_RATE, n_mels=N_MELS, hop_ms=HOP_MS)
    tr_loader = DataLoader(SharedASRDataset(train_recs, vocab, ext, bg_manifest["noise_tr"], bg_manifest["music_tr"], train=True), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    dv_loader = DataLoader(SharedASRDataset(dev_recs, vocab, ext, [], [], train=False), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    model_args = {"num_words": vocab.num_words, "num_chars": vocab.num_chars, "n_mels": N_MELS, "cnn_channels": 128, "gru_hidden": 192, "gru_layers": 3, "embed_dim": 256, "dropout": 0.25}
    model = MiniASR(**model_args).to(device)
    print(f"MiniASR v7 | device={device} | params={model.count_parameters():,} | vocab={vocab.num_words:,}")

    b_crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 4.0], device=device), ignore_index=-100)
    w_crit = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=vocab.unk_id)
    ctc_crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = tr_n = 0.0
        for fp, bp, lens, segs_b, w_tgt, c_tgt in tr_loader:
            fp, bp, w_tgt = fp.to(device, non_blocking=True), bp.to(device, non_blocking=True), w_tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                h, b_lg = model.encode(fp, lens)
                w_lg, c_list = model.classify_segments(h, segs_b)
                loss_b = b_crit(b_lg.view(-1, 3), bp.view(-1))
                loss_w = w_crit(w_lg, w_tgt) if (w_lg.size(0) > 0 and bool((w_tgt != vocab.unk_id).any())) else torch.tensor(0.0, device=device)
            loss_c = compute_ctc_loss(ctc_crit, vocab.num_chars, c_list, c_tgt, device)
            loss = 0.5 * loss_b + loss_w + 0.2 * loss_c
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            tr_loss += float(loss.item()) * fp.size(0); tr_n += fp.size(0)
        sched.step()

        model.eval()
        b_ok = b_tot = iv_1 = iv_5 = iv_n = 0
        with torch.no_grad():
            for fp, bp, lens, segs_b, w_tgt, _ in dv_loader:
                h, b_lg = model.encode(fp.to(device), lens)
                pr_b = b_lg.argmax(dim=-1).cpu(); m_b = bp != -100
                b_ok += int((pr_b[m_b] == bp[m_b]).sum()); b_tot += int(m_b.sum())
                w_lg, _ = model.classify_segments(h, segs_b)
                if w_lg.size(0) == 0:
                    continue
                w_lg[:, vocab.unk_id] = -1e9
                tk = w_lg.topk(5, dim=-1).indices.cpu(); m_w = w_tgt != vocab.unk_id
                iv_n += int(m_w.sum()); iv_1 += int((tk[:, 0] == w_tgt)[m_w].sum())
                iv_5 += int(((tk == w_tgt.unsqueeze(1)).any(dim=1))[m_w].sum())

        b_acc, iv1, iv5 = b_ok / max(1, b_tot), iv_1 / max(1, iv_n), iv_5 / max(1, iv_n)
        score = 0.3 * b_acc + 0.7 * iv1
        history.append({"epoch": ep, "loss": round(tr_loss / max(1, tr_n), 4), "b_acc": round(b_acc, 4), "iv1": round(iv1, 4), "iv5": round(iv5, 4)})
        print(f"[Ep {ep:02d}/{args.epochs}] loss={tr_loss/max(1,tr_n):.4f} | b_acc={b_acc:.4f} | IV1={iv1:.4f} | IV5={iv5:.4f} | {time.time()-t0:.1f}s")
        if score > best_score:
            best_score = score
            torch.save({"state_dict": model.state_dict(), "model_args": model_args, "epoch": ep, "dev_score": round(score, 4), "dev_b_acc": round(b_acc, 4), "dev_word_iv1": round(iv1, 4), "dev_word_iv5": round(iv5, 4)}, out / "miniasr_v7_best.pt")

    ck = torch.load(out / "miniasr_v7_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"]); model.eval()

    vivos_clips = [(r["text"], sf.read(r["wav_path"], dtype="float32")[0]) for r in vivos_te]
    fleurs_clips = [(r["text"], sf.read(r["wav_path"], dtype="float32")[0]) for r in fleurs_ev]
    noise_ev = [sf.read(p, dtype="float32")[0] for p in bg_manifest["noise_ev"]]
    music_ev = [sf.read(p, dtype="float32")[0] for p in bg_manifest["music_ev"]]

    results = {"raw": {}, "df3": {}}
    for name, clips, bg_l, snr in [
        ("vivos_clean", vivos_clips, None, None),
        ("fleurs_clean", fleurs_clips, None, None),
        ("fleurs_noise_10dB", fleurs_clips, noise_ev, 10.0),
        ("fleurs_noise_5dB", fleurs_clips, noise_ev, 5.0),
        ("fleurs_music_10dB", fleurs_clips, music_ev, 10.0),
        ("fleurs_music_5dB", fleurs_clips, music_ev, 5.0),
    ]:
        r_raw = eval_suite(model, ext, vocab, lm, clips, device, False, bg_l, snr)
        r_df3 = eval_suite(model, ext, vocab, lm, clips, device, True, bg_l, snr)
        results["raw"][name] = r_raw; results["df3"][name] = r_df3
        print(f"[{name:18s}] RAW B2={r_raw['B2_lm']['wer']:.4f} | DF3 B2={r_df3['B2_lm']['wer']:.4f} | Δ={r_df3['B2_lm']['wer'] - r_raw['B2_lm']['wer']:+.4f}")

    summary = {"model": "MiniASR_v7_SharedEncoder_80Mel", "params": model.count_parameters(), "model_args": model_args, "best_epoch": ck["epoch"], "dev_metrics": {k: ck[k] for k in ["dev_b_acc", "dev_word_iv1", "dev_word_iv5"]}, "data": data_meta, "history": history, "eval": results}
    (out / "v7_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    zip_path = shutil.make_archive(str(out), "zip", str(out.parent), out.name)
    print(f"[DONE] Saved & zipped -> {zip_path}")


if __name__ == "__main__":
    main()
