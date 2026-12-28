"""Train the forward Molecular Transformer on USPTO-50k (reactants -> product).

Token-level batching, noam schedule, multi-seed for the ensemble oracle.
Usage:
  python train.py --seed 1 --epochs 30
  python train.py --seed 2 --depth 6   # heterogeneous variant for the ensemble
"""
import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mt_forward.configs import MTConfig  # noqa: E402
from mt_forward.model import TransformerSeq2Seq  # noqa: E402
from mt_forward.smi_utils import BOS, EOS, PAD, Vocab  # noqa: E402


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_pairs(data_dir, split):
    with open(f"{data_dir}/src-{split}.txt", encoding="utf-8") as f:
        src = [l.strip() for l in f]
    with open(f"{data_dir}/tgt-{split}.txt", encoding="utf-8") as f:
        tgt = [l.strip() for l in f]
    return src, tgt


class BatchSampler:
    """Token-budget batches: sort by length, bucket, shuffle buckets."""

    def __init__(self, src, tgt, tok_fn, batch_tokens, max_len, shuffle=True, seed=0):
        self.data = []
        for s, t in zip(src, tgt):
            s_ids = tok_fn(s); t_ids = tok_fn(t)
            if len(s_ids) > max_len - 2 or len(t_ids) > max_len - 2:
                continue
            self.data.append((s_ids, t_ids))
        self.batch_tokens = batch_tokens
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.data)

    def epoch_batches(self):
        idx = list(range(len(self.data)))
        if self.shuffle:
            self.rng.shuffle(idx)
        # sort within chunks to make similar-length batches but keep global randomness
        chunk = 1024
        batches = []
        for start in range(0, len(idx), chunk):
            part = sorted(idx[start:start + chunk], key=lambda i: len(self.data[i][0]))
            cur, cur_tokens = [], 0
            for i in part:
                s, t = self.data[i]
                n = max(len(s), len(t)) + 2
                if cur and cur_tokens + n * (len(cur) + 1) > self.batch_tokens:
                    batches.append(cur); cur, cur_tokens = [], 0
                cur.append(i); cur_tokens += n * (len(cur))
            if cur:
                batches.append(cur)
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches


def collate(data, batch_ids, vocab, device):
    pad = vocab.stoi[PAD]; bos = vocab.stoi[BOS]; eos = vocab.stoi[EOS]
    seqs = [data[i] for i in batch_ids]
    max_s = max(len(s) for s, _ in seqs) + 0
    max_t = max(len(t) for _, t in seqs) + 1
    B = len(seqs)
    src = torch.full((B, max_s), pad, dtype=torch.long)
    tgt_in = torch.full((B, max_t), pad, dtype=torch.long)
    tgt_out = torch.full((B, max_t), pad, dtype=torch.long)
    for i, (s, t) in enumerate(seqs):
        src[i, : len(s)] = torch.tensor(vocab.encode(s))
        t_full = [bos] + vocab.encode(t) + [eos]
        tgt_in[i, : len(t_full) - 1] = torch.tensor(t_full[:-1])
        tgt_out[i, : len(t_full) - 1] = torch.tensor(t_full[1:])
    return src.to(device), tgt_in.to(device), tgt_out.to(device)


def noam_lr(step, d_model, warmup, factor=1.0):
    step = max(step, 1)
    return factor * d_model ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))


def evaluate_acc(model, vocab, val_batches, sampler, device, max_batches=40):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for bi, batch_ids in enumerate(val_batches):
            if bi >= max_batches:
                break
            src, tgt_in, tgt_out = collate(sampler.data, batch_ids, vocab, device)
            # greedy step-by-step (fast check)
            memory = model.encode(src)
            mem_pad = model._enc_pad_mask(src)
            ys = torch.full((src.size(0), 1), vocab.stoi[BOS], dtype=torch.long, device=device)
            for _ in range(tgt_out.size(1)):
                logits = model.decode_step(ys, memory, mem_pad)[:, -1]
                nxt = logits.argmax(-1, keepdim=True)
                ys = torch.cat([ys, nxt], dim=1)
            pred = [vocab.decode(y.tolist()) for y in ys[:, 1:]]
            gold = [vocab.decode(t.tolist()) for t in tgt_out]
            correct += sum(p == g for p, g in zip(pred, gold))
            total += len(pred)
    model.train()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--depth", type=int, default=4, help="enc/dec layers")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--data_dir", default=None, help="override cfg.data_dir")
    ap.add_argument("--batch_tokens", type=int, default=None)
    args = ap.parse_args()

    cfg = MTConfig()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.batch_tokens:
        cfg.batch_tokens = args.batch_tokens
        cfg.accum_steps = max(1, 6144 * 8 // args.batch_tokens)
    cfg.seed = args.seed
    cfg.enc_layers = cfg.dec_layers = args.depth
    if args.epochs:
        cfg.epochs = args.epochs
    cfg.run_name = args.run_name or (f"seed{args.seed}" if args.depth == 4 else f"seed{args.seed}_d{args.depth}")
    Path(cfg.model_dir).mkdir(parents=True, exist_ok=True)

    set_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = Vocab.load(cfg.vocab_file)
    src_train, tgt_train = load_pairs(cfg.data_dir, "train")
    src_val, tgt_val = load_pairs(cfg.data_dir, "val")

    tok = lambda s: s.split()
    train_sampler = BatchSampler(src_train, tgt_train, tok, cfg.batch_tokens, cfg.max_len, True, cfg.seed)
    val_sampler = BatchSampler(src_val, tgt_val, tok, cfg.batch_tokens, cfg.max_len, False)

    model = TransformerSeq2Seq(
        len(vocab), cfg.d_model, cfg.n_heads, cfg.enc_layers, cfg.dec_layers,
        cfg.dim_ff, cfg.dropout, cfg.max_len, pad_id=vocab.stoi[PAD],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{cfg.run_name}] params: {n_params/1e6:.2f}M  vocab: {len(vocab)}  device: {device}", flush=True)

    optim = torch.optim.Adam(model.parameters(), lr=1e-7, betas=(cfg.beta1, cfg.beta2))
    base_lrs = [noam_lr(1, cfg.d_model, cfg.warmup_steps)] * 2

    step = 0
    best_acc = 0.0
    t0 = time.time()
    log = open(Path(cfg.model_dir) / f"mt_{cfg.run_name}.log", "a")

    for epoch in range(cfg.epochs):
        batches = train_sampler.epoch_batches()
        running = 0.0
        for bi, batch_ids in enumerate(batches):
            # noam schedule per optimizer step
            step += 1
            lr = noam_lr(step, cfg.d_model, cfg.warmup_steps)
            for g in optim.param_groups:
                g["lr"] = lr
            src, tgt_in, tgt_out = collate(train_sampler.data, batch_ids, vocab, device)
            logits = model(src, tgt_in)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                ignore_index=vocab.stoi[PAD], label_smoothing=cfg.label_smoothing,
            )
            (loss / cfg.accum_steps).backward()
            running += loss.item()
            if step % cfg.accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optim.step()
                optim.zero_grad(set_to_none=True)

            if step % 200 == 0:
                el = time.time() - t0
                msg = f"[{cfg.run_name}] ep{epoch} step{step} loss {running/200:.4f} lr {lr:.2e} {el:.0f}s"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                running = 0.0

            if step % cfg.val_every == 0:
                acc = evaluate_acc(model, vocab, val_sampler.epoch_batches(), val_sampler, device)
                msg = f"[{cfg.run_name}] ep{epoch} step{step} VAL greedy top1 {acc*100:.2f}%"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                if acc > best_acc:
                    best_acc = acc
                    torch.save({"model": model.state_dict(), "cfg": vars(cfg),
                                "vocab_size": len(vocab), "val_acc": acc},
                               cfg.ckpt_path)
                    print(f"  saved best -> {cfg.ckpt_path}", flush=True)

    # final eval + save regardless
    acc = evaluate_acc(model, vocab, val_sampler.epoch_batches(), val_sampler, device)
    if acc > best_acc:
        best_acc = acc
        torch.save({"model": model.state_dict(), "cfg": vars(cfg),
                    "vocab_size": len(vocab), "val_acc": acc}, cfg.ckpt_path)
    msg = f"[{cfg.run_name}] DONE best val greedy top1 {best_acc*100:.2f}% -> {cfg.ckpt_path}"
    print(msg, flush=True); log.write(msg + "\n"); log.close()


if __name__ == "__main__":
    main()
