"""Lightweight Transformer seq2seq (Molecular Transformer style) in pure PyTorch 2.x.

Designed to be checkpoint-compatible with our own translate.py only (no onmt).
Supports greedy/beam decoding with KV-cache-free simple loop (50k-scale data, fine).
"""
import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from mt_forward.smi_utils import BOS, EOS, PAD, Vocab


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, L, D)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerSeq2Seq(nn.Module):
    def __init__(self, vocab_size: int, d_model=256, n_heads=8, enc_layers=4,
                 dec_layers=4, dim_ff=2048, dropout=0.1, max_len=220, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len + 8)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout,
                                       batch_first=True, norm_first=True),
            num_layers=enc_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, n_heads, dim_ff, dropout,
                                       batch_first=True, norm_first=True),
            num_layers=dec_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.out = nn.Linear(d_model, vocab_size)
        # share embedding weight with output projection (like MT); scale logits
        # so tied weights produce reasonable magnitudes
        self.out.weight = self.embed.weight
        self.logit_scale = d_model ** -0.5

    def _embed(self, ids):
        return self.pos(self.embed(ids) * math.sqrt(self.d_model))

    def _enc_pad_mask(self, src):
        return src.eq(self.pad_id)

    def encode(self, src):
        h = self.encoder(self._embed(src), src_key_padding_mask=self._enc_pad_mask(src))
        return h

    def decode_step(self, tgt_in, memory, memory_pad_mask):
        L = tgt_in.size(1)
        causal = torch.triu(torch.ones(L, L, device=tgt_in.device, dtype=torch.bool), 1)
        h = self.decoder(
            self._embed(tgt_in),
            memory,
            tgt_mask=causal,
            memory_key_padding_mask=memory_pad_mask,
        )
        return self.out(h) * self.logit_scale  # (B, L, V) logits

    def forward(self, src, tgt_in):
        memory = self.encode(src)
        return self.decode_step(tgt_in, memory, self._enc_pad_mask(src))

    # ---------------- decoding ----------------

    @staticmethod
    def _batch_beam_index(B, beam_size, beam_src, device):
        """(B, bm) beam indices -> flat (B, bm, 1) row indices into (B*bm, ...) tensors."""
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, beam_size)
        return (batch_idx * beam_size + beam_src).reshape(-1)  # (B*bm,)

    @torch.no_grad()
    def beam_search(self, src: torch.Tensor, vocab: Vocab, beam_size=5, n_best=5,
                    max_len=220, len_penalty=0.0, device=None):
        """Batched beam search with terminated beams removed from expansion.

        Scores are kept as unnormalised log probabilities during the search.
        Length normalisation is applied only when ranking completed candidates.
        With ``beam_size=1`` and no length penalty, the top prediction is exactly
        the greedy decoding path; this invariant is covered by diagnostics.
        """
        B = src.size(0)
        device = device or src.device
        bos = vocab.stoi[BOS]
        eos = vocab.stoi[EOS]
        pad = vocab.stoi[PAD]
        memory = self.encode(src).repeat_interleave(beam_size, dim=0)
        mem_pad = self._enc_pad_mask(src).repeat_interleave(beam_size, dim=0)
        alive = torch.full((B * beam_size, 1), bos, dtype=torch.long, device=device)
        scores = torch.full((B, beam_size), float("-inf"), device=device)
        scores[:, 0] = 0.0
        finished: List[List] = [[] for _ in range(B)]  # (raw_score, length, text)

        for _ in range(max_len):
            logits = self.decode_step(alive, memory, mem_pad)[:, -1]
            logp = F.log_softmax(logits, dim=-1)
            V = logp.size(-1)
            cand = (scores.view(-1, 1) + logp).view(B, beam_size * V)
            top_scores, top_idx = cand.topk(beam_size, dim=-1)
            beam_src = top_idx // V
            tok = top_idx % V
            new_alive = torch.cat(
                [alive[self._batch_beam_index(B, beam_size, beam_src, device)],
                 tok.reshape(-1, 1)], dim=-1)
            new_scores = top_scores.clone()

            done_mask = tok.eq(eos)
            active_batch = torch.isfinite(scores).any(dim=1)
            done_mask &= active_batch.unsqueeze(1)
            if done_mask.any():
                seqs = new_alive.view(B, beam_size, -1)
                for b, j in done_mask.nonzero(as_tuple=False).tolist():
                    ids = seqs[b, j, 1:].tolist()
                    ids = ids[:ids.index(eos)] if eos in ids else ids
                    finished[b].append((top_scores[b, j].item(), len(ids), vocab.decode(ids)))
                    # An EOS candidate is retained in `finished`, never expanded again.
                    new_alive.view(B, beam_size, -1)[b, j, :] = pad
                    new_alive.view(B, beam_size, -1)[b, j, 0] = bos
                    new_scores[b, j] = float("-inf")
            alive, scores = new_alive, new_scores
            if bool(torch.isinf(scores).all()):
                break

        out = []
        alive_view = alive.view(B, beam_size, -1)
        for b in range(B):
            candidates = list(finished[b])
            # If too few sequences terminated, use still-active beams as fallbacks.
            if len(candidates) < n_best:
                for j in range(beam_size):
                    if not torch.isfinite(scores[b, j]):
                        continue
                    ids = alive_view[b, j, 1:].tolist()
                    ids = ids[:ids.index(eos)] if eos in ids else ids
                    candidates.append((scores[b, j].item(), len(ids), vocab.decode(ids)))
            candidates.sort(key=lambda x: -(x[0] / (((5.0 + x[1]) / 6.0) ** len_penalty)))
            seen, preds = set(), []
            for _, _, text in candidates:
                if text not in seen:
                    seen.add(text)
                    preds.append(text)
                if len(preds) >= n_best:
                    break
            out.append(preds)
        return out
