"""Batch translate with the self-trained MT (beam search top-k).

Shared inference entry for: oracle audit, ensemble soft reward, round-trip eval.

Usage (library):
    from mt_forward.translate import MTEnsemble, load_mt
    mt = load_mt(ckpt, device="cuda")
    preds = mt.translate_batch(smiles_list, n_best=5)   # list[list[str]] (detokenized)

CLI:
    python translate.py --ckpt models/mt_seed1_best.pt --input in.txt --output out.txt --n_best 5
"""
import argparse
import os
import sys
from pathlib import Path
from typing import List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mt_forward.model import TransformerSeq2Seq  # noqa: E402
from mt_forward.smi_utils import PAD, Vocab, canonical, smi_tokenizer  # noqa: E402


def load_mt(ckpt_path: str, device: str = "cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    # vocab path resolution: prefer data_dir/vocab.share recorded in cfg
    vp = os.path.join(cfg.get("data_dir", ""), "vocab.share")
    vocab = Vocab.load(vp)
    model = TransformerSeq2Seq(
        ckpt["vocab_size"], cfg["d_model"], cfg["n_heads"],
        cfg["enc_layers"], cfg["dec_layers"], cfg["dim_ff"], 0.0,
        cfg["max_len"], pad_id=0,
    )
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model, vocab


class MTWrapper:
    def __init__(self, model, vocab, device="cuda"):
        self.model = model
        self.vocab = vocab
        self.device = device

    @torch.no_grad()
    def translate_batch(self, smiles: List[str], n_best=5, beam_size=5,
                        batch_size=128, max_len=220) -> List[List[str]]:
        """Tokenize -> beam search -> detokenized predictions (may contain duplicates)."""
        out: List[List[str]] = []
        for i in range(0, len(smiles), batch_size):
            chunk = smiles[i : i + batch_size]
            enc = [self.vocab.encode(smi_tokenizer(s).split()) for s in chunk]
            max_s = max(len(e) for e in enc)
            pad = self.vocab.stoi[PAD]
            src = torch.full((len(enc), max_s), pad, dtype=torch.long)
            for j, e in enumerate(enc):
                src[j, : len(e)] = torch.tensor(e)
            src = src.to(self.device)
            preds = self.model.beam_search(src, self.vocab, beam_size=beam_size,
                                           n_best=n_best, max_len=max_len,
                                           device=self.device)
            out.extend(preds)
        return out


class MTEnsemble:
    """K self-trained MTs; used as (a) oracle ensemble reward, (b) ensemble RT evaluation."""

    def __init__(self, ckpts: List[str], device="cuda"):
        self.members = []
        for c in ckpts:
            m, v = load_mt(c, device)
            self.members.append(MTWrapper(m, v, device))
        self.device = device

    def translate_batch(self, smiles, n_best=5, beam_size=5, batch_size=128):
        """Returns per-model predictions: (K, N, n_best)."""
        return [m.translate_batch(smiles, n_best, beam_size, batch_size)
                for m in self.members]

    def vote(self, smiles, prod_smiles, n_best=5, beam_size=5):
        """Fraction of ensemble members whose top-n_best contain the canonical product.

        Returns (votes (N,), disagreement (N,)) where votes in [0,1]."""
        canon = [canonical(p) for p in prod_smiles]
        K = len(self.members)
        per_model = self.translate_batch(smiles, n_best, beam_size)
        N = len(smiles)
        votes = [0.0] * N
        for preds in per_model:
            for i, topk in enumerate(preds):
                for s in topk:
                    c = canonical(s)
                    if c is not None and c == canon[i]:
                        votes[i] += 1.0 / K
                        break
        return votes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="txt: one SMILES per line")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n_best", type=int, default=5)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    with open(args.input) as f:
        smiles = [l.strip() for l in f if l.strip()]
    m, v = load_mt(args.ckpt)
    w = MTWrapper(m, v)
    preds = w.translate_batch(smiles, n_best=args.n_best, beam_size=args.beam,
                              batch_size=args.batch)
    with open(args.output, "w") as f:
        for topk in preds:
            f.write("\t".join(topk) + "\n")
    print(f"wrote {len(preds)} x top-{args.n_best} -> {args.output}")
