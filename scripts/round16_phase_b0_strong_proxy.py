"""Phase B0: 2x2x2 Proxy-Quality x KL-Regularization x Identity-Guard Phase Diagram.

Reuses the EXACT 512 x 200 unguided RPF discrete flow-matching trajectories
(round14_unguided512_n200_raw.jsonl, 25,142 unique candidates, ZERO resampling).

Experimental Factorial Design (all evaluated on N in {10, 25, 50, 100, 200}):
  Axis 1 - Proxy Quality:
    - Weak-50k   : 3-seed USPTO-50k Molecular Transformer ensemble (s1/s2/s3, ~51% gold)
    - Strong-ORD : Pure-ORD sagawa/ReactionT5v2-forward (~1.5M ORD, zero USPTO, 75% gold)
  Axis 2 - KL Regularization (continuous temperature sweep):
    - lambda = 0   (unguided frequency top-1)
    - lambda in {1.0, 2.0, 3.0, 5.0} (KL-regularized Terminal IS: w ~ exp(lam * r))
    - lambda -> inf (unregularized Greedy Argmax)
  Axis 3 - Identity-Guard (IG):
    - No-IG   : unfiltered candidate set
    - With-IG : zero-cost deterministic RDKit filter removing vacuous identity/spectator
                reactions where canonical_lenient(product) appears verbatim as a reactant fragment
  Bonus Reward Forms under Strong-ORD + IG:
    - top1 (binary), mrr (1/rank), smooth ([1.0,0.80,0.65,0.55,0.45]),
      smooth_sa (smooth - 0.15 * max(0, sa_max - prod_sa))

Strict Separation of Independent Evaluators (NEVER used in Strong-ORD guidance):
  1. IBM GT4SD Text+Chem T5 (ICML 2023, cross-lab & cross-corpus forward oracle)
  2. Held-out USPTO-50k forward oracles: seed4 (4L) & het6L (6L)
  3. IBM RXNMapper (Science Advances 2021, unsupervised 1.31M ALBERT atom-mapping)
  4. RDKit oracle-free chemistry (SAscore, delta-SA, MW_ratio, IdHack%, strict validity)
  5. Ground-truth Exact-1/3/5
  (rt5_mit is also recorded transparently as same-backbone reference to rt5_ord.)

All outputs are written to NEW files under $BRTA_OUTPUT_DIR/:
  - phase_b0_caches/
  - round16_phase_b0_selections.jsonl
  - round16_phase_b0_summary.json
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import wilcoxon

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

from mt_forward.smi_utils import canonical, canonical_lenient  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_unguided512_and_bon import (  # noqa: E402
    select_freq_top1,
    to_mt_input,
    translate_batch_fast,
)
from round11_final_analysis import mcnemar_p  # noqa: E402
from round15_phase_a2_external_eval import (  # noqa: E402
    bootstrap_ci,
    canon_for_external,
    clean_seq2seq_output,
    format_seq2seq_input,
    heavy_atom_counts,
    holm_bonferroni,
    load_cache,
    save_cache,
)

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
A2_CACHE = OUT / "phase_a2_caches"
B0_CACHE = OUT / "phase_b0_caches"
EXT_DIR = Path(os.environ.get("BRTA_EXTERNAL_ORACLES_DIR", str(_REPO_ROOT / "external_oracles")))
MODS = Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models")))

SEED4 = str(MODS / "mt_graphpath_seed4_best.pt")
HET6L = str(MODS / "mt_graphpath_het6L_seed11_best.pt")

SMOOTH_W = (1.0, 0.80, 0.65, 0.55, 0.45)
BUDGETS = (10, 25, 50, 100, 200)


def is_identity_hack(prod_l: str, react_smi: str) -> bool:
    if not prod_l or not react_smi:
        return False
    if canonical_lenient(react_smi) == prod_l:
        return True
    for frag in react_smi.split("."):
        frag = frag.strip()
        if frag and canonical_lenient(frag) == prod_l:
            return True
    return False


def score_all_rt5_ord_bf16(unique_smis, bs_short=128, bs_long=64, smoke_limit=0):
    """Score all 25,142 unique N=200 candidate SMILES using Pure-ORD ReactionT5v2-forward in bf16."""
    cpath = B0_CACHE / "rt5_ord_n200_bf16.json"
    cached = load_cache(cpath)
    target_smis = unique_smis[:smoke_limit] if smoke_limit > 0 else unique_smis
    missing = [s for s in target_smis if s not in cached]
    print(f"[b0:rt5_ord] total={len(target_smis)} cached={len(target_smis)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    mdir = EXT_DIR / "ReactionT5v2-forward"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(mdir), local_files_only=True, torch_dtype=torch.bfloat16
    ).cuda().eval()
    print(f"[b0:rt5_ord] loaded bf16 model in {time.time()-t0:.1f}s", flush=True)

    valid_items = []
    for s in missing:
        prompt = format_seq2seq_input("rt5_ord", s)
        if not prompt:
            cached[s] = {"lenient": [], "strict": []}
        else:
            valid_items.append((s, prompt))

    # Length-sorted batching for minimal padding overhead
    valid_items.sort(key=lambda x: (len(x[1]), x[0]))
    t_run = time.time()
    done = 0
    i = 0
    last_ckpt = 0
    while i < len(valid_items):
        # Use bs_long for long SMILES (>180 chars) to guarantee zero OOM
        bs = bs_long if len(valid_items[i][1]) > 180 else bs_short
        chunk = valid_items[i : i + bs]
        prompts = [x[1] for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=5,
                num_return_sequences=5,
                max_new_tokens=200,
                return_dict_in_generate=True,
            )
        dec = [
            clean_seq2seq_output("rt5_ord", tok.decode(seq, skip_special_tokens=True))
            for seq in out.sequences
        ]
        for j, (orig_smi, _) in enumerate(chunk):
            raw_k = dec[j * 5 : (j + 1) * 5]
            cached[orig_smi] = {
                "lenient": [canonical_lenient(x) for x in raw_k],
                "strict": [canonical(x) for x in raw_k],
            }
        i += len(chunk)
        done += len(chunk)
        if done - last_ckpt >= 1024 or done == len(valid_items):
            el = time.time() - t_run
            rate = done / max(el, 1e-6)
            eta_m = (len(valid_items) - done) / max(rate, 1e-6) / 60.0
            save_cache(cpath, cached)
            last_ckpt = done
            print(
                f"[b0:rt5_ord] {done}/{len(valid_items)} ({100*done/len(valid_items):.1f}%) "
                f"rate={rate:.1f}/s elapsed={el/60:.1f}m eta={eta_m:.1f}m",
                flush=True,
            )

    del model, tok
    torch.cuda.empty_cache()
    print(f"[b0:rt5_ord] DONE total_cached={len(cached)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    return cached


def compute_rdkit_for_pairs(pairs, cache_name="rdkit_n200_cand.json", seed_from_a2=True):
    """Compute RDKit SAscore, MW_ratio, heavy-atom conservation, strict validity, and IdHack."""
    cpath = B0_CACHE / cache_name
    cached = load_cache(cpath)
    if seed_from_a2 and not cached and (A2_CACHE / "rdkit_chem.json").exists():
        cached = load_cache(A2_CACHE / "rdkit_chem.json")
    missing = [
        p for p in pairs
        if (f"{p[1]}>>{p[0]}" not in cached) or ("id_hack" not in cached[f"{p[1]}>>{p[0]}"])
    ]
    print(f"[b0:rdkit] total={len(pairs)} cached={len(pairs)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    prod_cache = {}
    t0 = time.time()
    for prod_smi, react_smi in missing:
        key = f"{react_smi}>>{prod_smi}"
        if prod_smi not in prod_cache:
            pm = Chem.MolFromSmiles(prod_smi, sanitize=True)
            if pm is None:
                pm = Chem.MolFromSmiles(prod_smi, sanitize=False)
                if pm is not None:
                    try:
                        pm.UpdatePropertyCache(strict=False)
                    except Exception:
                        pass
            p_sa = None
            if pm is not None:
                try:
                    p_sa = float(sascorer.calculateScore(pm))
                except Exception:
                    p_sa = None
            p_mw = float(Descriptors.MolWt(pm)) if pm is not None else None
            prod_cache[prod_smi] = (canonical_lenient(prod_smi), heavy_atom_counts(pm), p_sa, p_mw)

        prod_l, p_cnt, p_sa, p_mw = prod_cache[prod_smi]

        rm = Chem.MolFromSmiles(react_smi, sanitize=True)
        strict_valid = rm is not None
        if rm is None:
            rm = Chem.MolFromSmiles(react_smi, sanitize=False)
            if rm is not None:
                try:
                    rm.UpdatePropertyCache(strict=False)
                except Exception:
                    pass

        r_cnt = heavy_atom_counts(rm)
        missing_heavy = sum(max(0, c - r_cnt[el]) for el, c in p_cnt.items())
        heavy_conserved = (rm is not None) and (missing_heavy == 0)

        sa_list = []
        r_mw = None
        if strict_valid and rm is not None:
            try:
                r_mw = float(Descriptors.MolWt(rm))
            except Exception:
                r_mw = None
            try:
                frags = Chem.GetMolFrags(rm, asMols=True, sanitizeFrags=False)
            except Exception:
                frags = []
            for fm in frags:
                try:
                    Chem.SanitizeMol(fm)
                except Exception:
                    continue
                if fm.GetNumHeavyAtoms() < 1:
                    continue
                try:
                    sa_list.append(float(sascorer.calculateScore(fm)))
                except Exception:
                    pass

        sa_max = max(sa_list) if sa_list else None
        delta_sa = (sa_max - p_sa) if (sa_max is not None and p_sa is not None) else None
        mw_ratio = (r_mw / p_mw) if (r_mw is not None and p_mw and p_mw > 0) else None
        ih = is_identity_hack(prod_l, react_smi)

        cached[key] = {
            "strict_valid": strict_valid,
            "heavy_conserved": heavy_conserved,
            "sa_max": round(sa_max, 4) if sa_max is not None else None,
            "prod_sa": round(p_sa, 4) if p_sa is not None else None,
            "delta_sa": round(delta_sa, 4) if delta_sa is not None else None,
            "mw_ratio": round(mw_ratio, 4) if mw_ratio is not None else None,
            "id_hack": ih,
        }

    save_cache(cpath, cached)
    print(f"[b0:rdkit] computed {len(missing)} pairs in {time.time()-t0:.1f}s", flush=True)
    return cached


def select_with_kl(cands, reward_fn, mode="is", lam=2.0, use_ig=False):
    """Select top-1 + ranked list + exact empirical KL(q_lam || p_0) & ESS/N."""
    usable = [c for c in cands if c.get("smiles")]
    if not usable:
        return None, [], 0.0, 0.0, 0.0

    pool = usable
    if use_ig:
        filtered = [c for c in usable if not c.get("id_hack")]
        if filtered:
            pool = filtered

    N_eff = len(pool)
    cnt = Counter(c["smiles"] for c in pool)
    first_cand = {}
    for c in sorted(pool, key=lambda x: x["generation_rank"]):
        if c["smiles"] not in first_cand:
            first_cand[c["smiles"]] = c

    uniq_smis = list(first_cand.keys())
    p0 = {s: cnt[s] / N_eff for s in uniq_smis}

    if mode == "freq":
        ranked = sorted(uniq_smis, key=lambda s: (-cnt[s], first_cand[s]["generation_rank"]))
        top_s = ranked[0]
        kl_dist = 0.0
        ess_ratio = 1.0
        top1_surp = -math.log(max(p0[top_s], 1e-12))
        return first_cand[top_s], ranked, kl_dist, ess_ratio, top1_surp

    if mode == "is":
        # Numerically stable log-sum-exp for q_lam(s) proportional to p0(s) * exp(lam * r(s))
        log_w = {s: math.log(p0[s]) + lam * reward_fn(first_cand[s]) for s in uniq_smis}
        m_lw = max(log_w.values())
        unnorm = {s: math.exp(lw - m_lw) for s, lw in log_w.items()}
        Z = sum(unnorm.values())
        q = {s: u / Z for s, u in unnorm.items()}

        # Exact KL(q || p0) in nats
        kl_dist = sum(q[s] * math.log(max(q[s], 1e-15) / p0[s]) for s in uniq_smis if q[s] > 0)

        # Particle-level ESS / N_eff
        w_part = [math.exp(lam * reward_fn(c) - max(lam * reward_fn(x) for x in pool)) for c in pool]
        sw = sum(w_part)
        sw2 = sum(w * w for w in w_part)
        ess_ratio = ((sw * sw) / max(sw2, 1e-15)) / N_eff

        ranked = sorted(uniq_smis, key=lambda s: (-q[s], -cnt[s], first_cand[s]["generation_rank"]))
        top_s = ranked[0]
        top1_surp = -math.log(max(p0[top_s], 1e-12))
        return first_cand[top_s], ranked, kl_dist, ess_ratio, top1_surp

    if mode == "argmax":
        ranked = sorted(
            uniq_smis,
            key=lambda s: (-reward_fn(first_cand[s]), -cnt[s], first_cand[s]["generation_rank"]),
        )
        top_s = ranked[0]
        # Point-mass limit lambda -> inf: KL(delta_{x*} || p0) = -log p0(x*)
        kl_dist = -math.log(max(p0[top_s], 1e-12))
        ess_ratio = cnt[top_s] / N_eff
        top1_surp = kl_dist
        return first_cand[top_s], ranked, kl_dist, ess_ratio, top1_surp

    raise ValueError(mode)


def eval_hf_selected(validator_name, model_dir: Path, unique_smis, seed_a2_file: str, bs=64):
    """Evaluate selected top-1 SMILES on independent HF T5 oracle (fp32 exact, seeded from Phase A2)."""
    cpath = B0_CACHE / f"{validator_name}_sel.json"
    cached = load_cache(cpath)
    if not cached and (A2_CACHE / seed_a2_file).exists():
        cached = load_cache(A2_CACHE / seed_a2_file)
    missing = [s for s in unique_smis if s not in cached]
    print(f"[b0:{validator_name}] total={len(unique_smis)} cached={len(unique_smis)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), local_files_only=True).cuda().eval()

    valid_items = []
    for s in missing:
        prompt = format_seq2seq_input(validator_name, s)
        if not prompt:
            cached[s] = {"lenient": [], "strict": []}
        else:
            valid_items.append((s, prompt))

    valid_items.sort(key=lambda x: (len(x[1]), x[0]))
    for start in range(0, len(valid_items), bs):
        chunk = valid_items[start : start + bs]
        prompts = [x[1] for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=5,
                num_return_sequences=5,
                max_new_tokens=200,
                return_dict_in_generate=True,
            )
        dec = [
            clean_seq2seq_output(validator_name, tok.decode(seq, skip_special_tokens=True))
            for seq in out.sequences
        ]
        for j, (orig_smi, _) in enumerate(chunk):
            raw_k = dec[j * 5 : (j + 1) * 5]
            cached[orig_smi] = {
                "lenient": [canonical_lenient(x) for x in raw_k],
                "strict": [canonical(x) for x in raw_k],
            }
        done = min(len(valid_items), start + len(chunk))
        if done % 256 == 0 or done == len(valid_items):
            print(f"[b0:{validator_name}] {done}/{len(valid_items)} elapsed={time.time()-t0:.1f}s", flush=True)
            save_cache(cpath, cached)

    save_cache(cpath, cached)
    del model, tok
    torch.cuda.empty_cache()
    print(f"[b0:{validator_name}] DONE in {time.time()-t0:.1f}s", flush=True)
    return cached


def eval_mt_selected(name, ckpt_path, unique_smis, seed_bon_file):
    """Evaluate selected top-1 SMILES on independent held-out seed4 / het6L MT models."""
    cpath = B0_CACHE / f"{name}_sel.json"
    cached = load_cache(cpath)
    if not cached and (OUT / seed_bon_file).exists():
        cached = load_cache(OUT / seed_bon_file)

    smi_to_mt = {s: to_mt_input(s) for s in unique_smis if s}
    missing_mt = sorted({inp for inp in smi_to_mt.values() if inp and inp.strip() and inp not in cached}, key=lambda x: (len(x), x))
    print(f"[b0:{name}] unique_smis={len(unique_smis)} missing_mt={len(missing_mt)}", flush=True)
    if missing_mt:
        t0 = time.time()
        m, voc = load_mt(ckpt_path, "cuda")
        w = MTWrapper(m, voc, "cuda")
        for start in range(0, len(missing_mt), 64):
            chunk = missing_mt[start : start + 64]
            preds = translate_batch_fast(w, chunk, n_best=5, beam_size=5, batch_size=len(chunk), max_len=220)
            for inp, topk in zip(chunk, preds):
                cached[inp] = [canonical_lenient(x) for x in topk[:5]]
        save_cache(cpath, cached)
        del w, m
        torch.cuda.empty_cache()
        print(f"[b0:{name}] translated {len(missing_mt)} in {time.time()-t0:.1f}s", flush=True)
    return cached


def eval_rxnmapper_selected(unique_pairs, batch_size=32):
    """Evaluate selected (product, smiles) pairs on unsupervised RXNMapper (seeded from Phase A2)."""
    cpath = B0_CACHE / "rxnmapper_sel.json"
    cached = load_cache(cpath)
    if not cached and (A2_CACHE / "rxnmapper.json").exists():
        cached = load_cache(A2_CACHE / "rxnmapper.json")
    missing = [p for p in unique_pairs if f"{p[1]}>>{p[0]}" not in cached]
    print(f"[b0:rxnmapper] total={len(unique_pairs)} cached={len(unique_pairs)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    from rxnmapper import RXNMapper

    t0 = time.time()
    mapper = RXNMapper()
    work = []
    for prod_smi, react_smi in missing:
        key = f"{react_smi}>>{prod_smi}"
        rc = canon_for_external(react_smi)
        pc = canon_for_external(prod_smi)
        if not rc or not pc:
            cached[key] = {"ok": False, "conf": 0.0}
        else:
            work.append((key, f"{rc}>>{pc}"))

    for start in range(0, len(work), batch_size):
        chunk = work[start : start + batch_size]
        rxns = [x[1] for x in chunk]
        try:
            outs = mapper.get_attention_guided_atom_maps(rxns)
            for (key, _), out in zip(chunk, outs):
                cached[key] = {"ok": True, "conf": round(float(out.get("confidence", 0.0)), 6)}
        except Exception:
            for key, rxn in chunk:
                try:
                    out = mapper.get_attention_guided_atom_maps([rxn])[0]
                    cached[key] = {"ok": True, "conf": round(float(out.get("confidence", 0.0)), 6)}
                except Exception:
                    cached[key] = {"ok": False, "conf": 0.0}
        done = min(len(work), start + len(chunk))
        if done % 512 == 0 or done == len(work):
            print(f"[b0:rxnmapper] {done}/{len(work)} elapsed={time.time()-t0:.1f}s", flush=True)
            save_cache(cpath, cached)

    save_cache(cpath, cached)
    del mapper
    torch.cuda.empty_cache()
    print(f"[b0:rxnmapper] DONE in {time.time()-t0:.1f}s", flush=True)
    return cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="Run fast smoke test on first K products (0 = full 512)")
    args = ap.parse_args()

    t_all = time.time()
    B0_CACHE.mkdir(parents=True, exist_ok=True)

    raw_rows = [
        json.loads(l)
        for l in (OUT / "round14_unguided512_n200_raw.jsonl").read_text().splitlines()
        if l.strip()
    ]
    raw_rows = list({r["cache_index"]: r for r in raw_rows}.values())
    raw_rows.sort(key=lambda r: r["cache_index"])
    if args.smoke > 0:
        raw_rows = raw_rows[: args.smoke]
    print(f"[b0:init] loaded {len(raw_rows)} products (N=200 trajectories each)", flush=True)

    unique_smis = sorted(
        {c["smiles"] for r in raw_rows for c in r["candidates"] if c.get("smiles")},
        key=lambda s: (len(s), s),
    )
    unique_pairs = sorted(
        {(r["product"], c["smiles"]) for r in raw_rows for c in r["candidates"] if c.get("smiles")},
        key=lambda kv: (len(kv[1]), kv[0], kv[1]),
    )
    print(f"[b0:init] {len(unique_smis)} unique candidate SMILES, {len(unique_pairs)} unique (product, smiles) pairs", flush=True)

    # Stage 1: Score all N=200 candidates with Strong-ORD (rt5_ord) + RDKit chemistry (SAscore, IdHack)
    c_ord = score_all_rt5_ord_bf16(unique_smis, bs_short=128, bs_long=64)
    c_rd = compute_rdkit_for_pairs(unique_pairs, cache_name="rdkit_n200_cand.json", seed_from_a2=True)

    # Load existing Weak-50k (s1, s2, s3) candidate caches
    c_w50k = {
        s: load_cache(OUT / f".cache_bon200_canon_{s}.json")
        for s in ("s1", "s2", "s3")
    }

    # Enrich every candidate with Weak-50k smooth reward, Strong-ORD rewards, SAscore & IdHack flag
    for r in raw_rows:
        prod = r["product"]
        tgt = canonical_lenient(prod)
        for c in r["candidates"]:
            smi = c.get("smiles")
            if not smi or tgt is None:
                c["r_w50k_smooth"] = 0.0
                c["r_ord_top1"] = 0.0
                c["r_ord_smooth"] = 0.0
                c["r_ord_mrr"] = 0.0
                c["r_ord_sa"] = 0.0
                c["id_hack"] = False
                continue

            # Weak-50k smooth reward (exact Phase A1 definition)
            inp50 = canonical_then_schwallerize(smi)
            w_vals = []
            for sname in ("s1", "s2", "s3"):
                cp = c_w50k[sname].get(inp50, [])
                sv = 0.0
                for ridx, p in enumerate(cp[:5]):
                    if p == tgt:
                        sv = SMOOTH_W[ridx]
                        break
                w_vals.append(sv)
            c["r_w50k_smooth"] = sum(w_vals) / 3.0

            # Strong-ORD rewards
            op = c_ord.get(smi, {}).get("lenient", [])
            ord_t1 = 1.0 if (len(op) > 0 and op[0] == tgt) else 0.0
            ord_sm, ord_mrr = 0.0, 0.0
            for ridx, p in enumerate(op[:5]):
                if p == tgt:
                    ord_sm = SMOOTH_W[ridx]
                    ord_mrr = 1.0 / (ridx + 1)
                    break
            rd = c_rd.get(f"{smi}>>{prod}", {})
            ih = bool(rd.get("id_hack", False))
            dsa = rd.get("delta_sa")
            sa_pen = max(0.0, float(dsa)) if dsa is not None else 0.0

            c["r_ord_top1"] = ord_t1
            c["r_ord_smooth"] = ord_sm
            c["r_ord_mrr"] = ord_mrr
            c["r_ord_sa"] = ord_sm - 0.15 * sa_pen
            c["id_hack"] = ih

    # Stage 2: Build complete 2x2x2 + lambda-sweep selection table across N in {10, 25, 50, 100, 200}
    method_specs = [
        ("unguided", None, "freq", 0.0, False),
        # Weak-50k proxy x lambda sweep (No-IG vs With-IG)
        ("w50k_is_lam1", lambda c: c["r_w50k_smooth"], "is", 1.0, False),
        ("w50k_is_lam2", lambda c: c["r_w50k_smooth"], "is", 2.0, False),
        ("w50k_is_lam3", lambda c: c["r_w50k_smooth"], "is", 3.0, False),
        ("w50k_is_lam5", lambda c: c["r_w50k_smooth"], "is", 5.0, False),
        ("w50k_is_lam8", lambda c: c["r_w50k_smooth"], "is", 8.0, False),
        ("w50k_is_lam15", lambda c: c["r_w50k_smooth"], "is", 15.0, False),
        ("w50k_arg", lambda c: c["r_w50k_smooth"], "argmax", 0.0, False),
        ("w50k_is_IG_lam1", lambda c: c["r_w50k_smooth"], "is", 1.0, True),
        ("w50k_is_IG_lam2", lambda c: c["r_w50k_smooth"], "is", 2.0, True),
        ("w50k_is_IG_lam3", lambda c: c["r_w50k_smooth"], "is", 3.0, True),
        ("w50k_is_IG_lam5", lambda c: c["r_w50k_smooth"], "is", 5.0, True),
        ("w50k_is_IG_lam8", lambda c: c["r_w50k_smooth"], "is", 8.0, True),
        ("w50k_is_IG_lam15", lambda c: c["r_w50k_smooth"], "is", 15.0, True),
        ("w50k_arg_IG", lambda c: c["r_w50k_smooth"], "argmax", 0.0, True),
        # Strong-ORD proxy x lambda sweep (No-IG vs With-IG)
        ("ord_is_lam1", lambda c: c["r_ord_smooth"], "is", 1.0, False),
        ("ord_is_lam2", lambda c: c["r_ord_smooth"], "is", 2.0, False),
        ("ord_is_lam3", lambda c: c["r_ord_smooth"], "is", 3.0, False),
        ("ord_is_lam5", lambda c: c["r_ord_smooth"], "is", 5.0, False),
        ("ord_is_lam8", lambda c: c["r_ord_smooth"], "is", 8.0, False),
        ("ord_is_lam15", lambda c: c["r_ord_smooth"], "is", 15.0, False),
        ("ord_arg", lambda c: c["r_ord_smooth"], "argmax", 0.0, False),
        ("ord_is_IG_lam1", lambda c: c["r_ord_smooth"], "is", 1.0, True),
        ("ord_is_IG_lam2", lambda c: c["r_ord_smooth"], "is", 2.0, True),
        ("ord_is_IG_lam3", lambda c: c["r_ord_smooth"], "is", 3.0, True),
        ("ord_is_IG_lam5", lambda c: c["r_ord_smooth"], "is", 5.0, True),
        ("ord_is_IG_lam8", lambda c: c["r_ord_smooth"], "is", 8.0, True),
        ("ord_is_IG_lam15", lambda c: c["r_ord_smooth"], "is", 15.0, True),
        ("ord_arg_IG", lambda c: c["r_ord_smooth"], "argmax", 0.0, True),
        # Strong-ORD reward form ablations (+IG)
        ("ord_is_top1_IG_lam2", lambda c: c["r_ord_top1"], "is", 2.0, True),
        ("ord_arg_top1_IG", lambda c: c["r_ord_top1"], "argmax", 0.0, True),
        ("ord_is_mrr_IG_lam2", lambda c: c["r_ord_mrr"], "is", 2.0, True),
        ("ord_arg_mrr_IG", lambda c: c["r_ord_mrr"], "argmax", 0.0, True),
        ("ord_is_sa_IG_lam2", lambda c: c["r_ord_sa"], "is", 2.0, True),
        ("ord_is_sa_IG_lam3", lambda c: c["r_ord_sa"], "is", 3.0, True),
        ("ord_arg_sa_IG", lambda c: c["r_ord_sa"], "argmax", 0.0, True),
    ]

    selections = {}
    sel_smis = set()
    sel_pairs = set()
    for N in BUDGETS:
        for mname, rfn, mode, lam, use_ig in method_specs:
            selections[(N, mname)] = {}
            for r in raw_rows:
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                top, ranked, kl_dist, ess_ratio, top1_surp = select_with_kl(
                    sub, rfn, mode=mode, lam=lam, use_ig=use_ig
                )
                smi = top["smiles"] if top else None
                selections[(N, mname)][ci] = {
                    "smiles": smi,
                    "e1": r["true_reactants"] in ranked[:1],
                    "e3": r["true_reactants"] in ranked[:3],
                    "e5": r["true_reactants"] in ranked[:5],
                    "kl": kl_dist,
                    "ess_ratio": ess_ratio,
                    "top1_surp": top1_surp,
                }
                if smi:
                    sel_smis.add(smi)
                    sel_pairs.add((r["product"], smi))

    sel_smis_ord = sorted(sel_smis, key=lambda s: (len(s), s))
    sel_pairs_ord = sorted(sel_pairs, key=lambda kv: (len(kv[1]), kv[0], kv[1]))
    print(f"[b0:select] {len(method_specs)} methods x {len(BUDGETS)} budgets -> {len(sel_smis_ord)} unique selected SMILES", flush=True)

    # Stage 3: Evaluate ALL selected top-1 SMILES on independent evaluators
    c_gt4sd = eval_hf_selected("gt4sd", EXT_DIR / "GT4SD-text-chem-t5-base-augm", sel_smis_ord, "gt4sd.json", bs=64)
    c_mit = eval_hf_selected("rt5_mit", EXT_DIR / "ReactionT5v2-forward-USPTO_MIT", sel_smis_ord, "rt5_mit.json", bs=64)
    c_s4 = eval_mt_selected("seed4", SEED4, sel_smis_ord, ".cache_bon200_ho_seed4.json")
    c_h6 = eval_mt_selected("het6L", HET6L, sel_smis_ord, ".cache_bon200_ho_het6L.json")
    c_rxnm = eval_rxnmapper_selected(sel_pairs_ord, batch_size=32)

    # Save selections JSONL (for future analysis / plotting)
    if args.smoke == 0:
        sel_out = OUT / "round16_phase_b0_selections.jsonl"
        with sel_out.open("w") as sf:
            for N in BUDGETS:
                for mname, _, _, _, _ in method_specs:
                    for r in raw_rows:
                        ci = r["cache_index"]
                        rec = selections[(N, mname)][ci]
                        sf.write(json.dumps({
                            "N": N,
                            "method": mname,
                            "cache_index": ci,
                            "is_ood": bool(r["is_ood"]),
                            "selected_smiles": rec["smiles"],
                            "e1": rec["e1"],
                            "kl": round(rec["kl"], 5),
                            "ess_ratio": round(rec["ess_ratio"], 5),
                        }, ensure_ascii=False) + "\n")

    # Stage 4: Score every (N, method, product) cell across all independent evaluators
    meta = {r["cache_index"]: {
        "is_ood": bool(r["is_ood"]),
        "product": r["product"],
        "tgt": canonical_lenient(r["product"]),
        "true_reactants": r["true_reactants"],
    } for r in raw_rows}
    idxs = sorted(meta.keys())

    scored = {}  # (N, mname) -> dict[ci -> row]
    for N in BUDGETS:
        for mname, _, _, _, _ in method_specs:
            scored[(N, mname)] = {}
            for ci in idxs:
                m = meta[ci]
                rec = selections[(N, mname)][ci]
                smi = rec["smiles"]
                tgt = m["tgt"]
                pkey = f"{smi}>>{m['product']}" if smi else None

                if smi and tgt is not None:
                    # Independent forward oracles (ZERO overlap with Strong-ORD!)
                    gp = c_gt4sd.get(smi, {}).get("lenient", [])[:5]
                    g5, g1 = (tgt in gp), (len(gp) > 0 and gp[0] == tgt)

                    inp_mt = to_mt_input(smi)
                    cp4 = c_s4.get(inp_mt, [])[:5]
                    cp6 = c_h6.get(inp_mt, [])[:5]
                    s4_5, s4_1 = (tgt in cp4), (len(cp4) > 0 and cp4[0] == tgt)
                    h6_5, h6_1 = (tgt in cp6), (len(cp6) > 0 and cp6[0] == tgt)

                    # Reference (same-backbone to Strong-ORD)
                    op = c_ord.get(smi, {}).get("lenient", [])[:5]
                    o5, o1 = (tgt in op), (len(op) > 0 and op[0] == tgt)
                    mp = c_mit.get(smi, {}).get("lenient", [])[:5]
                    m5, m1 = (tgt in mp), (len(mp) > 0 and mp[0] == tgt)
                else:
                    g5 = g1 = s4_5 = s4_1 = h6_5 = h6_1 = o5 = o1 = m5 = m1 = False

                rd = c_rd.get(pkey, {}) if pkey else {}
                ih = bool(rd.get("id_hack", False))
                rx = c_rxnm.get(pkey, {}) if pkey else {}
                rx_conf = float(rx["conf"]) if rx.get("ok") else 0.0

                both_ho_1 = s4_1 and h6_1
                both_ho_5 = s4_5 and h6_5
                indep_all3_1 = g1 and s4_1 and h6_1
                indep_maj_1 = (int(g1) + int(s4_1) + int(h6_1)) >= 2
                indep_all3_5 = g5 and s4_5 and h6_5

                scored[(N, mname)][ci] = {
                    "is_ood": m["is_ood"],
                    "e1": rec["e1"],
                    "e3": rec["e3"],
                    "e5": rec["e5"],
                    "kl": rec["kl"],
                    "ess_ratio": rec["ess_ratio"],
                    "top1_surp": rec["top1_surp"],
                    "id_hack": ih,
                    "gt4sd_5": g5, "gt4sd_1": g1, "nt_gt4sd_1": (not ih) and g1,
                    "s4_5": s4_5, "s4_1": s4_1, "h6_5": h6_5, "h6_1": h6_1,
                    "both_ho_5": both_ho_5, "both_ho_1": both_ho_1, "nt_both_ho_1": (not ih) and both_ho_1,
                    "indep_all3_5": indep_all3_5, "indep_all3_1": indep_all3_1,
                    "nt_indep_all3_1": (not ih) and indep_all3_1,
                    "indep_maj_1": indep_maj_1, "nt_indep_maj_1": (not ih) and indep_maj_1,
                    "rt5_ord_5": o5, "rt5_ord_1": o1, "nt_ord_1": (not ih) and o1,
                    "rt5_mit_5": m5, "rt5_mit_1": m1, "nt_mit_1": (not ih) and m1,
                    "rxnm_conf": rx_conf, "rxnm_ge70": rx_conf >= 0.70, "rxnm_ge80": rx_conf >= 0.80,
                    "strict_valid": bool(rd.get("strict_valid", False)),
                    "heavy_conserved": bool(rd.get("heavy_conserved", False)),
                    "sa_max": rd.get("sa_max"),
                    "delta_sa": rd.get("delta_sa"),
                    "mw_ratio": rd.get("mw_ratio"),
                }

    def agg(xs, with_ci=False):
        n = len(xs)
        if not n:
            return {"n": 0}
        pct = lambda k: round(100.0 * sum(1 for x in xs if x.get(k)) / n, 2)
        sa = [x["sa_max"] for x in xs if x["sa_max"] is not None]
        dsa = [x["delta_sa"] for x in xs if x["delta_sa"] is not None]
        mwr = [x["mw_ratio"] for x in xs if x["mw_ratio"] is not None]
        confs = [x["rxnm_conf"] for x in xs]
        out = {
            "n": n,
            "e1": pct("e1"), "e3": pct("e3"), "e5": pct("e5"),
            "kl_mean": round(float(np.mean([x["kl"] for x in xs])), 4),
            "ess_ratio_mean": round(float(np.mean([x["ess_ratio"] for x in xs])), 4),
            "top1_surp_mean": round(float(np.mean([x["top1_surp"] for x in xs])), 4),
            "id_hack": pct("id_hack"),
            "gt4sd_5": pct("gt4sd_5"), "gt4sd_1": pct("gt4sd_1"), "nt_gt4sd_1": pct("nt_gt4sd_1"),
            "s4_5": pct("s4_5"), "s4_1": pct("s4_1"), "h6_5": pct("h6_5"), "h6_1": pct("h6_1"),
            "both_ho_5": pct("both_ho_5"), "both_ho_1": pct("both_ho_1"), "nt_both_ho_1": pct("nt_both_ho_1"),
            "indep_all3_5": pct("indep_all3_5"), "indep_all3_1": pct("indep_all3_1"),
            "nt_indep_all3_1": pct("nt_indep_all3_1"),
            "indep_maj_1": pct("indep_maj_1"), "nt_indep_maj_1": pct("nt_indep_maj_1"),
            "rt5_ord_5": pct("rt5_ord_5"), "rt5_ord_1": pct("rt5_ord_1"), "nt_ord_1": pct("nt_ord_1"),
            "rt5_mit_5": pct("rt5_mit_5"), "rt5_mit_1": pct("rt5_mit_1"), "nt_mit_1": pct("nt_mit_1"),
            "rxnm_mean": round(float(np.mean(confs)), 4),
            "rxnm_ge70": pct("rxnm_ge70"), "rxnm_ge80": pct("rxnm_ge80"),
            "sa_max_mean": round(float(np.mean(sa)), 3) if sa else None,
            "delta_sa_mean": round(float(np.mean(dsa)), 3) if dsa else None,
            "mw_ratio_mean": round(float(np.mean(mwr)), 4) if mwr else None,
            "strict_valid": pct("strict_valid"),
            "heavy_conserved": pct("heavy_conserved"),
        }
        if with_ci:
            for k in ("e1", "nt_gt4sd_1", "nt_both_ho_1", "nt_indep_all3_1", "nt_indep_maj_1"):
                out[f"{k}_ci95"] = bootstrap_ci([100.0 if x[k] else 0.0 for x in xs])
        return out

    summary = {"n_products": len(idxs), "budgets": list(BUDGETS), "results": {}, "paired_N200": {}}
    for N in BUDGETS:
        summary["results"][str(N)] = {}
        for mname, _, _, _, _ in method_specs:
            xs = [scored[(N, mname)][i] for i in idxs]
            summary["results"][str(N)][mname] = {
                "ALL": agg(xs, with_ci=(N == 200)),
                "ID": agg([x for x in xs if not x["is_ood"]]),
                "OOD": agg([x for x in xs if x["is_ood"]]),
            }

    # Paired statistical tests at N=200 (McNemar + Wilcoxon + Holm-Bonferroni)
    pair_specs = [
        # Strong-ORD + IG + IS vs Unguided
        ("ord_is_IG_lam2", "unguided"),
        ("ord_is_IG_lam3", "unguided"),
        ("ord_is_sa_IG_lam2", "unguided"),
        ("ord_is_sa_IG_lam3", "unguided"),
        # Strong-ORD + IG + IS vs Strong-ORD Argmax (both No-IG and With-IG!)
        ("ord_is_IG_lam2", "ord_arg"),
        ("ord_is_IG_lam2", "ord_arg_IG"),
        ("ord_is_IG_lam3", "ord_arg_IG"),
        ("ord_is_sa_IG_lam2", "ord_arg_sa_IG"),
        # Strong-ORD vs Weak-50k at matched lambda=2 & Argmax
        ("ord_is_IG_lam2", "w50k_is_IG_lam2"),
        ("ord_is_IG_lam3", "w50k_is_IG_lam2"),
        ("ord_is_lam2", "w50k_is_lam2"),
        ("ord_arg_IG", "w50k_arg_IG"),
        # Effect of Identity-Guard alone on Argmax
        ("ord_arg_IG", "ord_arg"),
        ("w50k_arg_IG", "w50k_arg"),
        # Does Strong-ORD Argmax+IG STILL degrade vs Unguided?
        ("ord_arg_IG", "unguided"),
        ("ord_arg", "unguided"),
    ]

    bin_metrics = ("e1", "gt4sd_1", "nt_gt4sd_1", "both_ho_1", "nt_both_ho_1", "indep_all3_1", "nt_indep_all3_1", "indep_maj_1", "nt_indep_maj_1", "id_hack")
    cont_metrics = ("rxnm_conf", "sa_max", "delta_sa", "mw_ratio")

    for split_name, split_idxs in (
        ("ALL", idxs),
        ("ID", [i for i in idxs if not meta[i]["is_ood"]]),
        ("OOD", [i for i in idxs if meta[i]["is_ood"]]),
    ):
        summary["paired_N200"][split_name] = {}
        if not split_idxs:
            continue
        for met in bin_metrics:
            raw_p, det = {}, {}
            for ma, mb in pair_specs:
                b = sum(1 for i in split_idxs if scored[(200, ma)][i][met] and not scored[(200, mb)][i][met])
                c = sum(1 for i in split_idxs if not scored[(200, ma)][i][met] and scored[(200, mb)][i][met])
                p = mcnemar_p(b, c)
                pk = f"{ma}__vs__{mb}"
                raw_p[pk] = p
                det[pk] = {"diff_pt": round(100.0 * (b - c) / len(split_idxs), 2), "b": b, "c": c, "p_raw": round(p, 6)}
            holm = holm_bonferroni(raw_p)
            for pk in det:
                det[pk]["p_holm"] = holm[pk]
            summary["paired_N200"][split_name][met] = det

        for cmet in cont_metrics:
            raw_p, det = {}, {}
            for ma, mb in pair_specs:
                diffs = []
                for i in split_idxs:
                    va = scored[(200, ma)][i].get(cmet)
                    vb = scored[(200, mb)][i].get(cmet)
                    if va is not None and vb is not None:
                        diffs.append(float(va) - float(vb))
                nz = [d for d in diffs if abs(d) > 1e-12]
                if len(nz) >= 5:
                    try:
                        p = float(wilcoxon(nz, alternative="two-sided").pvalue)
                    except Exception:
                        p = 1.0
                else:
                    p = 1.0
                pk = f"{ma}__vs__{mb}"
                raw_p[pk] = p
                det[pk] = {"mean_diff": round(float(np.mean(diffs)), 4) if diffs else 0.0, "n_nonzero": len(nz), "p_raw": round(p, 6)}
            holm = holm_bonferroni(raw_p)
            for pk in det:
                det[pk]["p_holm"] = holm[pk]
            summary["paired_N200"][split_name][f"wilcoxon_{cmet}"] = det

    out_json = OUT / ("round16_phase_b0_smoke_summary.json" if args.smoke > 0 else "round16_phase_b0_summary.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[b0:done] saved -> {out_json}", flush=True)

    # Pretty console table at N=200
    print("\n=== PHASE B0: 2x2x2 PROXY QUALITY x KL REG x IDENTITY-GUARD (N=200, ALL n=%d) ===" % len(idxs), flush=True)
    for mname, _, _, _, _ in method_specs:
        s = summary["results"]["200"][mname]["ALL"]
        so = summary["results"]["200"][mname]["OOD"]
        ood_str = f"OOD_MAJ1={so['nt_indep_maj_1']:5.2f} OOD_E1={so['e1']:5.2f}" if so["n"] > 0 else ""
        print(
            f"{mname:20s} | KL={s['kl_mean']:5.3f} | E1={s['e1']:5.2f} "
            f"| Indep(IBM/HO/ALL3/MAJ)={s['nt_gt4sd_1']:5.2f}/{s['nt_both_ho_1']:5.2f}/{s['nt_indep_all3_1']:5.2f}/{s['nt_indep_maj_1']:5.2f} "
            f"| Ref(ORD/MIT)={s['nt_ord_1']:5.2f}/{s['nt_mit_1']:5.2f} "
            f"| RXNM={s['rxnm_mean']:.4f} SA={s['sa_max_mean']} MW={s['mw_ratio_mean']} IH={s['id_hack']:4.2f}% | {ood_str}",
            flush=True,
        )
    print(f"\nPHASE_B0_DONE elapsed={(time.time()-t_all)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
