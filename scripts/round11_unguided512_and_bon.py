"""Score all 512 unguided products (rpf_ep300_combined512_n50.jsonl) with 3-seed MTs
and re-evaluate selected top-1 candidates of all 4 Round 11 formal variants under
both forward top-5 (Round 11 native) and forward top-1 (strict RT@top1) protocols.

Uses an exact KV-cached + active-batch-compacted beam search (self-tested against
TransformerSeq2Seq.beam_search on 32 real inputs before full execution).

Outputs (read-only on existing data; writes new files to $BRTA_OUTPUT_DIR/):
  1. round11_unguided512_3seed_scored.jsonl
  2. round11_selected_top1_fwdtop1_reeval.jsonl
"""
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from mt_forward.smi_utils import BOS, EOS, PAD, canonical, canonical_lenient, schwallerize, smi_tokenizer  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from brta_flow.steering.soft_rewards import tanimoto  # noqa: E402

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
SEED1 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_noaug240_graphpath_seed1_best.pt")
SEED2 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_graphpath_seed2_best.pt")
SEED3 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_graphpath_seed3_best.pt")
VARIANTS = ("ours_full", "hard_baseline", "soft_only", "smc_only")


def strict_ok(smi):
    if not smi:
        return False
    try:
        return Chem.MolFromSmiles(smi, sanitize=True) is not None
    except Exception:
        return False


def to_mt_input(smi):
    text = str(smi)
    try:
        can = canonical(text)
        return schwallerize(can if can is not None else text)
    except Exception:
        return schwallerize(text)


def select_freq_top1(cands):
    usable = [c for c in cands if c.get("smiles")]
    if not usable:
        return None, []
    cnt = Counter(c["smiles"] for c in usable)
    ordered = sorted(usable, key=lambda c: (-cnt[c["smiles"]], c["generation_rank"]))
    seen, ranked = set(), []
    for c in ordered:
        s = c["smiles"]
        if s not in seen:
            seen.add(s)
            ranked.append(s)
    return ordered[0], ranked


@torch.no_grad()
def beam_search_fast(model, src, vocab, beam_size=5, n_best=5, max_len=220, len_penalty=0.0):
    """KV-cached + active-batch-compacted exact equivalent of model.beam_search."""
    device = src.device
    B = src.size(0)
    D = model.d_model
    layers = model.decoder.layers
    L_num = len(layers)
    H = layers[0].self_attn.num_heads
    dh = D // H

    bos = vocab.stoi[BOS]
    eos = vocab.stoi[EOS]

    mem = model.encode(src).repeat_interleave(beam_size, dim=0)  # (B*bm, S, D)
    mem_pad = model._enc_pad_mask(src).repeat_interleave(beam_size, dim=0)  # (B*bm, S)
    mem_mask = torch.zeros(
        (B * beam_size, 1, 1, src.size(1)), dtype=mem.dtype, device=device
    ).masked_fill(mem_pad[:, None, None, :], float("-inf"))

    # Precompute cross-attention K/V once per layer
    k_cross, v_cross = [], []
    for layer in layers:
        ca = layer.multihead_attn
        wk, wv = ca.in_proj_weight[D : 2 * D], ca.in_proj_weight[2 * D : 3 * D]
        bk, bv = ca.in_proj_bias[D : 2 * D], ca.in_proj_bias[2 * D : 3 * D]
        kc = F.linear(mem, wk, bk).view(B * beam_size, -1, H, dh).transpose(1, 2).contiguous()
        vc = F.linear(mem, wv, bv).view(B * beam_size, -1, H, dh).transpose(1, 2).contiguous()
        k_cross.append(kc)
        v_cross.append(vc)

    k_self = [None] * L_num
    v_self = [None] * L_num

    alive_ids = torch.full((B, beam_size, 1), bos, dtype=torch.long, device=device)
    scores = torch.full((B, beam_size), float("-inf"), device=device)
    scores[:, 0] = 0.0
    active_orig = list(range(B))
    finished = [[] for _ in range(B)]
    scale_emb = math.sqrt(D)

    for step in range(max_len):
        B_act = len(active_orig)
        N = B_act * beam_size
        cur_tok = alive_ids[:, :, -1].reshape(N, 1)
        x = model.embed(cur_tok) * scale_emb + model.pos.pe[:, step : step + 1, :]

        for li, layer in enumerate(layers):
            # 1) Self-attention with KV cache (norm_first=True)
            xn = layer.norm1(x)
            sa = layer.self_attn
            qkv = F.linear(xn, sa.in_proj_weight, sa.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(N, 1, H, dh).transpose(1, 2)
            k = k.view(N, 1, H, dh).transpose(1, 2)
            v = v.view(N, 1, H, dh).transpose(1, 2)
            if k_self[li] is None:
                k_self[li] = k
                v_self[li] = v
            else:
                k_self[li] = torch.cat([k_self[li], k], dim=2)
                v_self[li] = torch.cat([v_self[li], v], dim=2)
            sa_out = F.scaled_dot_product_attention(q, k_self[li], v_self[li])
            sa_out = sa_out.transpose(1, 2).contiguous().view(N, 1, D)
            x = x + F.linear(sa_out, sa.out_proj.weight, sa.out_proj.bias)

            # 2) Cross-attention with precomputed K/V
            xn = layer.norm2(x)
            ca = layer.multihead_attn
            qc = F.linear(xn, ca.in_proj_weight[:D], ca.in_proj_bias[:D])
            qc = qc.view(N, 1, H, dh).transpose(1, 2)
            ca_out = F.scaled_dot_product_attention(qc, k_cross[li], v_cross[li], attn_mask=mem_mask)
            ca_out = ca_out.transpose(1, 2).contiguous().view(N, 1, D)
            x = x + F.linear(ca_out, ca.out_proj.weight, ca.out_proj.bias)

            # 3) FFN
            xn = layer.norm3(x)
            x = x + layer.linear2(layer.activation(layer.linear1(xn)))

        if model.decoder.norm is not None:
            x = model.decoder.norm(x)
        logits = model.out(x[:, 0, :]) * model.logit_scale
        logp = F.log_softmax(logits, dim=-1)
        V = logp.size(-1)
        cand = (scores.view(-1, 1) + logp).view(B_act, beam_size * V)
        top_scores, top_idx = cand.topk(beam_size, dim=-1)
        beam_src = top_idx // V
        tok = top_idx % V

        flat_src = (
            torch.arange(B_act, device=device).unsqueeze(1) * beam_size + beam_src
        ).reshape(-1)
        for li in range(L_num):
            k_self[li] = k_self[li][flat_src]
            v_self[li] = v_self[li][flat_src]

        new_alive = torch.cat(
            [alive_ids.reshape(N, -1)[flat_src], tok.reshape(-1, 1)], dim=-1
        ).view(B_act, beam_size, -1)
        new_scores = top_scores.clone()

        done_mask = tok.eq(eos) & torch.isfinite(scores).any(dim=1).unsqueeze(1)
        if done_mask.any():
            for b_loc, j in done_mask.nonzero(as_tuple=False).tolist():
                orig_b = active_orig[b_loc]
                ids = new_alive[b_loc, j, 1:].tolist()
                ids = ids[: ids.index(eos)] if eos in ids else ids
                finished[orig_b].append((top_scores[b_loc, j].item(), len(ids), vocab.decode(ids)))
                new_scores[b_loc, j] = float("-inf")

        alive_ids, scores = new_alive, new_scores
        still_active = torch.isfinite(scores).any(dim=1)
        if not bool(still_active.any()):
            active_orig = []
            break
        if not bool(still_active.all()):
            keep_b = still_active.nonzero(as_tuple=False).squeeze(1)
            active_orig = [active_orig[i] for i in keep_b.tolist()]
            alive_ids = alive_ids[keep_b]
            scores = scores[keep_b]
            keep_flat = (
                keep_b.unsqueeze(1) * beam_size + torch.arange(beam_size, device=device).unsqueeze(0)
            ).reshape(-1)
            mem_mask = mem_mask[keep_flat]
            for li in range(L_num):
                k_self[li] = k_self[li][keep_flat]
                v_self[li] = v_self[li][keep_flat]
                k_cross[li] = k_cross[li][keep_flat]
                v_cross[li] = v_cross[li][keep_flat]

    for b_loc, orig_b in enumerate(active_orig):
        if len(finished[orig_b]) < n_best:
            for j in range(beam_size):
                if not torch.isfinite(scores[b_loc, j]):
                    continue
                ids = alive_ids[b_loc, j, 1:].tolist()
                ids = ids[: ids.index(eos)] if eos in ids else ids
                finished[orig_b].append((scores[b_loc, j].item(), len(ids), vocab.decode(ids)))

    out = []
    for b in range(B):
        cands = list(finished[b])
        cands.sort(key=lambda item: -(item[0] / (((5.0 + item[1]) / 6.0) ** len_penalty)))
        seen, preds = set(), []
        for _, _, text in cands:
            if text not in seen:
                seen.add(text)
                preds.append(text)
            if len(preds) >= n_best:
                break
        out.append(preds)
    return out


@torch.no_grad()
def translate_batch_fast(wrapper, smiles, n_best=5, beam_size=5, batch_size=256, max_len=220):
    out = []
    pad = wrapper.vocab.stoi[PAD]
    for i in range(0, len(smiles), batch_size):
        chunk = smiles[i : i + batch_size]
        enc = [wrapper.vocab.encode(smi_tokenizer(s).split()) for s in chunk]
        max_s = max(len(e) for e in enc)
        src = torch.full((len(enc), max_s), pad, dtype=torch.long)
        for j, e in enumerate(enc):
            src[j, : len(e)] = torch.tensor(e)
        src = src.to(wrapper.device)
        preds = beam_search_fast(
            wrapper.model, src, wrapper.vocab,
            beam_size=beam_size, n_best=n_best, max_len=max_len,
        )
        out.extend(preds)
    return out


def verify_fast_equivalence(wrapper, ordered_inputs):
    """Self-test fast KV-cached beam search vs original model.beam_search on 32 diverse samples."""
    step = max(1, len(ordered_inputs) // 32)
    sample = ordered_inputs[::step][:32]
    t0 = time.time()
    ref = wrapper.translate_batch(sample, n_best=5, beam_size=5, batch_size=32, max_len=220)
    t_ref = time.time() - t0
    t1 = time.time()
    fast = translate_batch_fast(wrapper, sample, n_best=5, beam_size=5, batch_size=32, max_len=220)
    t_fast = time.time() - t1
    exact_top5 = sum(a == b for a, b in zip(ref, fast))
    exact_top1 = sum((a[0] if a else "") == (b[0] if b else "") for a, b in zip(ref, fast))
    print(
        f"[equiv_test] n={len(sample)} exact_top5={exact_top5}/{len(sample)} "
        f"exact_top1={exact_top1}/{len(sample)} orig={t_ref:.2f}s fast={t_fast:.2f}s "
        f"speedup={t_ref / max(t_fast, 1e-6):.1f}x",
        flush=True,
    )
    if exact_top1 < len(sample) - 1 or exact_top5 < len(sample) - 2:
        raise RuntimeError(f"Fast beam search equivalence check failed: top5={exact_top5}/32")


def translate_unique(wrappers, unique_mt_inputs):
    """Translate deduplicated SMILES with per-seed disk cache and progress logs."""
    ordered_inputs = sorted(unique_mt_inputs, key=lambda s: (len(s), s))
    total = len(ordered_inputs)
    verify_fast_equivalence(wrappers["s1"], ordered_inputs)

    preds_by_seed = {}
    for sname, wrapper in wrappers.items():
        cache_path = OUT / f".cache_ung512_preds_{sname}.json"
        cached = {}
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text())
            except Exception:
                cached = {}
        missing = [s for s in ordered_inputs if s not in cached]
        if not missing:
            print(f"[translate] {sname}: loaded {total} cached predictions", flush=True)
            preds_by_seed[sname] = cached
            continue
        t0 = time.time()
        print(f"[translate] {sname}: {len(missing)}/{total} to run", flush=True)
        bs = 256
        for start in range(0, len(missing), bs):
            chunk = missing[start : start + bs]
            raw_preds = translate_batch_fast(
                wrapper, chunk, n_best=5, beam_size=5, batch_size=len(chunk), max_len=220
            )
            for k, v in zip(chunk, raw_preds):
                cached[k] = v
            done = start + len(chunk)
            if done % 1024 == 0 or done == len(missing):
                el = time.time() - t0
                rate = done / max(el, 1e-6)
                rem = (len(missing) - done) / max(rate, 1e-6)
                print(
                    f"[translate] {sname}: {done}/{len(missing)} elapsed={el:.1f}s eta={rem:.1f}s",
                    flush=True,
                )
        cache_path.write_text(json.dumps(cached, ensure_ascii=False))
        preds_by_seed[sname] = cached
        print(
            f"[translate] {sname}: finished in {time.time() - t0:.1f}s (cached -> {cache_path.name})",
            flush=True,
        )
    return preds_by_seed


def main():
    t_all = time.time()
    ood_df = pd.read_csv(
        os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv"))
    ).set_index("test_idx")["is_ood"]

    ung_rows = [
        json.loads(line)
        for line in (OUT / "rpf_ep300_combined512_n50.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ung_rows.sort(key=lambda r: r["cache_index"])
    print(f"Loaded unguided rows: {len(ung_rows)}", flush=True)

    var_rows = {}
    unique_mt = set()
    for r in ung_rows:
        for c in r["candidates"]:
            if c.get("smiles"):
                unique_mt.add(to_mt_input(c["smiles"]))

    var_top1 = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        p = OUT / f"round11_formal_{v}.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        by_idx = {r["cache_index"]: r for r in rows}
        var_rows[v] = by_idx
        print(f"Loaded {v}: {len(by_idx)} unique cache_index", flush=True)
        for ci, r in by_idx.items():
            top, _ = select_freq_top1(r["candidates"])
            var_top1[v][ci] = top
            if top and top.get("smiles"):
                unique_mt.add(to_mt_input(top["smiles"]))

    print(f"Total unique MT inputs across unguided(512x50) + 4-var top1: {len(unique_mt)}", flush=True)

    wrappers = {}
    for sname, ckpt in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        m, voc = load_mt(ckpt, "cuda")
        wrappers[sname] = MTWrapper(m, voc, "cuda")
        print(f"Loaded oracle {sname}", flush=True)

    preds_by_seed = translate_unique(wrappers, unique_mt)

    canon_preds = {
        s: {
            mt_in: [canonical_lenient(x) for x in topk[:5]]
            for mt_in, topk in d.items()
        }
        for s, d in preds_by_seed.items()
    }

    # 1) Write scored unguided 512 JSONL
    out_ung = OUT / "round11_unguided512_3seed_scored.jsonl"
    tan_cache = {}
    with out_ung.open("w") as fout:
        for idx_n, r in enumerate(ung_rows):
            ci = r["cache_index"]
            tgt = canonical_lenient(r["product"])
            cands_out = []
            for c in r["candidates"]:
                smi = c.get("smiles")
                s_ok = strict_ok(smi)
                if not smi:
                    cands_out.append({
                        "generation_rank": c["generation_rank"],
                        "smiles": None,
                        "strict_valid": False,
                        "reward_3seed_mean": 0.0,
                        "reward_3seed_var": 0.0,
                        "per_seed_hit": None,
                        "per_seed_hit_top1": None,
                        "tanimoto_s1_top5": 0.0,
                    })
                    continue
                mt_in = to_mt_input(smi)
                h5 = {}
                h1 = {}
                for s in ("s1", "s2", "s3"):
                    cp = canon_preds[s][mt_in]
                    h5[s] = bool(tgt is not None and tgt in cp)
                    h1[s] = bool(tgt is not None and len(cp) > 0 and cp[0] == tgt)
                arr5 = np.array([h5["s1"], h5["s2"], h5["s3"]], dtype=float)
                tan_key = (mt_in, tgt)
                if tan_key not in tan_cache:
                    if tgt is None:
                        tan_cache[tan_key] = 0.0
                    else:
                        raw_s1 = preds_by_seed["s1"][mt_in][:5]
                        tan_cache[tan_key] = float(
                            max((tanimoto(x, tgt) for x in raw_s1), default=0.0)
                        )
                cands_out.append({
                    "generation_rank": c["generation_rank"],
                    "smiles": smi,
                    "strict_valid": s_ok,
                    "reward_3seed_mean": float(arr5.mean()),
                    "reward_3seed_var": float(arr5.var()),
                    "per_seed_hit": h5,
                    "per_seed_hit_top1": h1,
                    "tanimoto_s1_top5": tan_cache[tan_key],
                })

            top, ranked = select_freq_top1(cands_out)
            exact = r["true_reactants"]
            hits = {str(k): exact in ranked[:k] for k in (1, 3, 5, 10, 50)}
            v5 = bool(top and sum(1 for v in (top["per_seed_hit"] or {}).values() if v) >= 2)
            v1 = bool(top and sum(1 for v in (top["per_seed_hit_top1"] or {}).values() if v) >= 2)
            rec = {
                "cache_index": ci,
                "dataset_idx": int(r["dataset_idx"]),
                "is_ood": bool(ood_df.get(ci, False)),
                "variant": "unguided",
                "seconds": float(r.get("seconds", 0.0)),
                "product": r["product"],
                "true_reactants": exact,
                "candidates": cands_out,
                "exact_hits": hits,
                "rt_vote2of3_selected_top1": v5,
                "rt_fwdtop1_vote2of3_selected_top1": v1,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx_n + 1) % 128 == 0:
                print(f"[unguided] scored {idx_n + 1}/{len(ung_rows)}", flush=True)

    # 2) Re-evaluate selected top-1 of all 4 formal variants under both fwd-top5 & fwd-top1
    out_reeval = OUT / "round11_selected_top1_fwdtop1_reeval.jsonl"
    mismatch_counts = {v: 0 for v in VARIANTS}
    with out_reeval.open("w") as fout:
        for v in VARIANTS:
            for ci in sorted(var_rows[v]):
                r = var_rows[v][ci]
                top = var_top1[v][ci]
                tgt = canonical_lenient(r["product"])
                if not top or not top.get("smiles"):
                    h5 = {"s1": False, "s2": False, "s3": False}
                    h1 = {"s1": False, "s2": False, "s3": False}
                else:
                    mt_in = to_mt_input(top["smiles"])
                    h5, h1 = {}, {}
                    for s in ("s1", "s2", "s3"):
                        cp = canon_preds[s][mt_in]
                        h5[s] = bool(tgt is not None and tgt in cp)
                        h1[s] = bool(tgt is not None and len(cp) > 0 and cp[0] == tgt)
                v5 = sum(h5.values()) >= 2
                v1 = sum(h1.values()) >= 2
                if v5 != bool(r["rt_vote2of3_selected_top1"]):
                    mismatch_counts[v] += 1
                fout.write(json.dumps({
                    "variant": v,
                    "cache_index": ci,
                    "is_ood": bool(r["is_ood"]),
                    "selected_smiles": top["smiles"] if top else None,
                    "per_seed_hit_top5": h5,
                    "per_seed_hit_top1": h1,
                    "rt_fwdtop5_vote2of3": v5,
                    "rt_fwdtop1_vote2of3": v1,
                    "stored_rt_vote2of3": bool(r["rt_vote2of3_selected_top1"]),
                }, ensure_ascii=False) + "\n")

    print("Top-5 reeval vs stored vote mismatches:", mismatch_counts, flush=True)
    print(f"ALL_DONE elapsed={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
