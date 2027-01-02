"""Huấn luyện gọn nhẹ MiniASR (SharedEncoder 80-Mel) trên dữ liệu sạch từ `scripts/prepare_data.py`."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio import SAMPLE_RATE, LogMel
from src.decode import make_boundary_targets
from src.models import MiniASR
from src.text import Vocab

N_MELS = 80
HOP_MS = 10.0
MAX_CROP_SEC = 12.0
JITTER_FRAMES = 2


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class ASRDataset(Dataset):
    """Đọc audio sạch -> Log-Mel (T, 80) + nhãn ranh giới (T,) + mốc frame từng từ."""

    def __init__(self, recs: List[dict], vocab: Vocab, ext: LogMel, train: bool = False) -> None:
        self.recs, self.vocab, self.ext, self.train = recs, vocab, ext, train

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int):
        r = self.recs[idx]
        wav, _ = sf.read(r["wav_path"], dtype="float32")
        units = r["units"]
        masked: List[Tuple[float, float]] = []

        # Câu ViMD dài > 12s: cắt ngẫu nhiên 12s và mask -100 cho từ bị cắt ngang mép
        if self.train and wav.size > int(MAX_CROP_SEC * SAMPLE_RATE):
            win = int(MAX_CROP_SEC * SAMPLE_RATE)
            s0 = random.randint(0, wav.size - win)
            s_sec, e_sec = s0 / float(SAMPLE_RATE), s0 / float(SAMPLE_RATE) + MAX_CROP_SEC
            kept = []
            for u in units:
                if u["end"] <= s_sec or u["start"] >= e_sec:
                    continue
                if u["start"] < s_sec or u["end"] > e_sec:
                    masked.append((max(0.0, u["start"] - s_sec), min(MAX_CROP_SEC, u["end"] - s_sec)))
                else:
                    kept.append({"text": u["text"], "start": u["start"] - s_sec, "end": u["end"] - s_sec})
            if kept:
                wav, units = wav[s0 : s0 + win], kept
            else:
                wav, units, masked = wav[:win], r["units"][:1], []

        feats = self.ext(wav)
        # SpecAugment nhẹ chống overfit
        if self.train:
            if random.random() < 0.5:
                fw = random.randint(1, 10)
                f0 = random.randint(0, feats.size(1) - fw)
                feats[:, f0 : f0 + fw] = 0.0
            if random.random() < 0.5 and feats.size(0) > 16:
                tw = random.randint(1, min(8, feats.size(0) // 10))
                t0 = random.randint(0, feats.size(0) - tw)
                feats[t0 : t0 + tw, :] = 0.0

        t_len, hop_s = feats.size(0), HOP_MS / 1000.0
        b_tgt = make_boundary_targets(t_len, [(u["start"], u["end"]) for u in units], hop_ms=HOP_MS)
        for a, b in masked:
            b_tgt[max(0, int(round(a / hop_s))) : min(t_len, int(round(b / hop_s)) + 1)] = -100

        segs, wids, cids = [], [], []
        for i, u in enumerate(units):
            s = 0.5 * (units[i - 1]["end"] + u["start"]) if i > 0 else u["start"]
            e = 0.5 * (u["end"] + units[i + 1]["start"]) if i < len(units) - 1 else u["end"]
            f0, f1 = int(round(s / hop_s)), int(round(e / hop_s)) + 1
            if self.train:
                f0 += random.randint(-JITTER_FRAMES, JITTER_FRAMES)
                f1 += random.randint(-JITTER_FRAMES, JITTER_FRAMES)
            f0 = max(0, min(f0, t_len - 2))
            f1 = max(f0 + 2, min(f1, t_len))
            segs.append((f0, f1))
            wids.append(self.vocab.w2i.get(u["text"], self.vocab.unk_id))
            cids.append(self.vocab.encode_chars(u["text"]))
        return feats, torch.from_numpy(b_tgt), segs, wids, cids


def collate_fn(batch):
    fs, bs, segs, ws, cs = zip(*batch)
    lens = torch.tensor([x.size(0) for x in fs], dtype=torch.long)
    ml = int(lens.max())
    fp = torch.zeros(len(batch), ml, N_MELS)
    bp = torch.full((len(batch), ml), -100, dtype=torch.long)
    all_w, all_c = [], []
    for i, (f, b, w, c) in enumerate(zip(fs, bs, ws, cs)):
        fp[i, : f.size(0)], bp[i, : b.size(0)] = f, b
        all_w.extend(w); all_c.extend(c)
    return fp, bp, lens, list(segs), torch.tensor(all_w, dtype=torch.long), all_c


def ctc_loss(crit, num_chars: int, ctc_list, cids_list, device: torch.device) -> torch.Tensor:
    valid = [(lg, tg) for lg, tg in zip(ctc_list, cids_list) if tg and lg.size(0) >= len(tg)]
    if not valid:
        return torch.tensor(0.0, device=device)
    lgs, tgs = zip(*valid)
    in_lens = torch.tensor([x.size(0) for x in lgs], dtype=torch.long)
    pad = torch.zeros(int(in_lens.max()), len(lgs), num_chars, device=device)
    for i, x in enumerate(lgs):
        pad[: x.size(0), i] = F.log_softmax(x.float(), dim=-1)
    tgt = torch.tensor([c for t in tgs for c in t], dtype=torch.long, device=device)
    return crit(pad, tgt, in_lens, torch.tensor([len(t) for t in tgs], dtype=torch.long))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default="/tmp/miniasr_v7_data")
    p.add_argument("--out-dir", default="/kaggle/working/miniasr_v7")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    work, out = Path(args.work_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_recs, dev_recs = read_jsonl(work / "train.jsonl"), read_jsonl(work / "dev.jsonl")
    vocab = Vocab.build([r["text"] for r in train_recs], min_freq=5)
    vocab.save(out / "vocab.json")
    (out / "train_texts.txt").write_text("\n".join(r["text"] for r in train_recs) + "\n", encoding="utf-8")

    ext = LogMel(sr=SAMPLE_RATE, n_mels=N_MELS, hop_ms=HOP_MS)
    tr_ld = DataLoader(ASRDataset(train_recs, vocab, ext, train=True), args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    dv_ld = DataLoader(ASRDataset(dev_recs, vocab, ext, train=False), args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    m_args = {"num_words": vocab.num_words, "num_chars": vocab.num_chars, "n_mels": N_MELS, "cnn_channels": 128, "gru_hidden": 192, "gru_layers": 3, "embed_dim": 256, "dropout": 0.25}
    model = MiniASR(**m_args).to(device)
    print(f"MiniASR | device={device} | params={model.count_parameters():,} | vocab={vocab.num_words:,} | train={len(train_recs)} | dev={len(dev_recs)}")

    b_crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, 4.0], device=device), ignore_index=-100)
    w_crit = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=vocab.unk_id)
    c_crit = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        t0, tr_loss = time.time(), 0.0
        model.train()
        for fp, bp, lens, segs, w_tgt, c_tgt in tr_ld:
            fp, bp, w_tgt = fp.to(device, non_blocking=True), bp.to(device, non_blocking=True), w_tgt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                h, b_lg = model.encode(fp, lens)
                w_lg, c_list = model.classify_segments(h, segs)
                lb = b_crit(b_lg.view(-1, 3), bp.view(-1))
                lw = w_crit(w_lg, w_tgt) if (w_lg.size(0) and bool((w_tgt != vocab.unk_id).any())) else torch.tensor(0.0, device=device)
            lc = ctc_loss(c_crit, vocab.num_chars, c_list, c_tgt, device)
            loss = 0.5 * lb + lw + 0.2 * lc
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            tr_loss += float(loss.item()) * fp.size(0)
        sched.step()

        model.eval()
        b_ok = b_tot = iv1 = iv5 = iv_n = 0
        with torch.no_grad():
            for fp, bp, lens, segs, w_tgt, _ in dv_ld:
                h, b_lg = model.encode(fp.to(device), lens)
                mb = bp != -100
                b_ok += int((b_lg.argmax(-1).cpu()[mb] == bp[mb]).sum()); b_tot += int(mb.sum())
                w_lg, _ = model.classify_segments(h, segs)
                if not w_lg.size(0):
                    continue
                w_lg[:, vocab.unk_id] = -1e9
                tk, mw = w_lg.topk(5, -1).indices.cpu(), w_tgt != vocab.unk_id
                iv_n += int(mw.sum()); iv1 += int((tk[:, 0] == w_tgt)[mw].sum())
                iv5 += int((tk == w_tgt.unsqueeze(1)).any(1)[mw].sum())

        ba, r1, r5 = b_ok / max(1, b_tot), iv1 / max(1, iv_n), iv5 / max(1, iv_n)
        score = 0.3 * ba + 0.7 * r1
        avg_loss = tr_loss / max(1, len(train_recs))
        history.append({"ep": ep, "loss": round(avg_loss, 4), "b_acc": round(ba, 4), "iv1": round(r1, 4), "iv5": round(r5, 4)})
        print(f"[Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} | b_acc={ba:.4f} | IV1={r1:.4f} | IV5={r5:.4f} | {time.time()-t0:.1f}s")
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "model_args": m_args, "epoch": ep, "dev_b_acc": round(ba, 4), "dev_word_iv1": round(r1, 4), "dev_word_iv5": round(r5, 4)}, out / "miniasr_v7_best.pt")

    (out / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[DONE] Best dev score={best:.4f} -> {out / 'miniasr_v7_best.pt'}")


if __name__ == "__main__":
    main()
