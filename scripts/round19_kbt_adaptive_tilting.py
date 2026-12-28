"""Round 19 (EXP-14): KL-Budgeted Adaptive Tilting (KBT) & Theoretical Verification.

Reuses the EXACT frozen candidate pools and full-pool proxy caches from R14/R16/R17/R18
across all 4 benchmarks:
  1. rpf_512       (RETRO PRODFLOW discrete flow matching, 512 products, N=200)
  2. rpf_ood666    (RETRO PRODFLOW on all 666/666 Choe unseen-center OOD, N=200)
  3. rt5_retro_512 (ReactionT5v2-retrosynthesis SOTA 71% Seq2Seq, 512 products, N=50)
  4. gt4sd_retro_512 (IBM GT4SD multi-task T5 6.5% weak-prior control, 512 products, N=50)

Algorithms compared (all with Identity-Guard on r_ens = 0.5*r_ord + 0.5*r_w50k, plus
single-proxy ablations on r_ord, r_w50k, r_ord_sa_clean):
  - unguided / unguided_IG
  - Fixed-lambda KL-IS: lam in {1, 2, 3, 5, 8, 15}
  - Greedy BoN-Argmax (with & without IG)
  - KBT-local(delta): per-product exact 1D bisection solving D_KL(q_lam || p0) = delta
    for delta in {0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50} (zero dataset tuning!)
  - KBT-global(delta): 5-fold out-of-fold calibrated scalar lam(delta) matching mean KL = delta
    (zero label leakage, zero test leakage)
  - ESS-local(rho): per-product Rényi-2 / ESS-ratio constrained tilting ESS/N = rho
    for rho in {0.85, 0.75, 0.65, 0.50}

Any newly selected Top-1 SMILES not already in B0/B1/A2 caches are scored with the EXACT
same 5 independent evaluators (GT4SD, RT5-MIT, seed4, het6L, RXNMapper) into a NEW
directory phase_r19_caches/ so zero missing-oracle bias exists and prior caches stay immutable.

Also runs exact empirical verification of Theorems 1, 2, and 3 directly on the frozen pools.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import GraphDescriptors
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from mt_forward.smi_utils import canonical_lenient  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input  # noqa: E402
from round15_phase_a2_external_eval import (  # noqa: E402
    bootstrap_ci,
    holm_bonferroni,
    load_cache,
    save_cache,
)
from round16_phase_b0_strong_proxy import SMOOTH_W, select_with_kl  # noqa: E402
from round17_phase_b1_ood666 import (  # noqa: E402
    A2_CACHE,
    B0_CACHE,
    B1_CACHE,
    EXT_DIR,
    HET6L,
    OUT,
    SEED4,
    eval_rxnmapper_ood,
    score_hf_cached,
    translate_mt_cached,
)
from round18_phase_b1_cross_backbone import canon_reactant_for_exact  # noqa: E402

R19_CACHE = OUT / "phase_r19_caches"
DELTAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50)
ESS_RHOS = (0.85, 0.75, 0.65, 0.50)
FIXED_LAMS = (1.0, 2.0, 3.0, 5.0, 8.0, 15.0)


# -------------------- Pool Extraction & Exact Information-Theoretic Solvers --------------------

def build_pool_stats(cands, reward_fn, use_ig=True):
    """Extract unique SMILES, empirical prior p0, rewards r, counts, and tie-break ranks."""
    usable = [c for c in cands if c.get("smiles")]
    if not usable:
        return None
    pool = usable
    if use_ig:
        filtered = [c for c in usable if not c.get("id_hack")]
        if filtered:
            pool = filtered
    n_eff = len(pool)
    cnt = Counter(c["smiles"] for c in pool)
    first_cand = {}
    for c in sorted(pool, key=lambda x: x["generation_rank"]):
        if c["smiles"] not in first_cand:
            first_cand[c["smiles"]] = c
    uniq = list(first_cand.keys())
    p0 = np.array([cnt[s] / n_eff for s in uniq], dtype=np.float64)
    r = np.array([float(reward_fn(first_cand[s])) for s in uniq], dtype=np.float64)
    counts = np.array([cnt[s] for s in uniq], dtype=np.int64)
    ranks = np.array([first_cand[s]["generation_rank"] for s in uniq], dtype=np.int64)
    return {
        "uniq": uniq,
        "first_cand": first_cand,
        "p0": p0,
        "r": r,
        "counts": counts,
        "ranks": ranks,
        "n_eff": n_eff,
    }


def tilted_probs_and_stats(p0: np.ndarray, r: np.ndarray, lam: float):
    """Compute exact tilted distribution q_lam, KL(q_lam || p0), ESS/N, E_q[r], Var_q(r)."""
    lr = lam * r
    lw = np.log(np.maximum(p0, 1e-300)) + lr
    m = float(np.max(lw))
    un = np.exp(lw - m)
    q = un / float(np.sum(un))
    # Exact KL(q || p0) = sum_{q>0} q log(q/p0)
    mask = q > 0.0
    kl = float(np.sum(q[mask] * np.log(np.maximum(q[mask], 1e-300) / p0[mask])))
    kl = max(0.0, kl)
    # Particle-level ESS / N_eff = 1 / sum_x (q(x)^2 / p0(x))
    chi2_plus_1 = float(np.sum((q * q) / np.maximum(p0, 1e-300)))
    ess_ratio = 1.0 / max(chi2_plus_1, 1.0)
    mean_r = float(np.sum(q * r))
    var_r = max(0.0, float(np.sum(q * (r - mean_r) ** 2)))
    return q, kl, ess_ratio, mean_r, var_r


def max_achievable_kl(p0: np.ndarray, r: np.ndarray):
    """Exact supremum D_max = lim_{lam->inf} KL(q_lam || p0) = -log p0(argmax r)."""
    r_max = float(np.max(r))
    if r_max - float(np.min(r)) <= 1e-12:
        return 0.0, np.ones_like(r, dtype=bool)
    max_mask = (r_max - r) <= 1e-12
    p_max = float(np.sum(p0[max_mask]))
    d_max = max(0.0, -math.log(max(p_max, 1e-300)))
    return d_max, max_mask


def solve_kbt_local(p0: np.ndarray, r: np.ndarray, delta: float, lam_cap: float = 500.0):
    """Exact 1D bisection for unique lam*(y) solving KL(q_lam || p0) = delta.

    If D_max <= delta, returns the exact lam -> inf limit (p0 restricted to argmax r).
    """
    d_max, max_mask = max_achievable_kl(p0, r)
    if d_max <= delta + 1e-12:
        # Exact limit q_inf(x) = p0(x) * I[x in M] / p0(M)
        if float(np.max(r)) - float(np.min(r)) <= 1e-12:
            return p0.copy(), 0.0, 1.0, 0.0, True
        q = np.where(max_mask, p0, 0.0)
        q = q / float(np.sum(q))
        kl = d_max
        ess_ratio = float(np.sum(p0[max_mask]))
        return q, kl, ess_ratio, float("inf"), True

    # Strictly monotonic D(lam): expand upper bracket until D(hi) >= delta
    lo, hi = 0.0, 2.0
    while hi < lam_cap:
        _, kl_hi, _, _, _ = tilted_probs_and_stats(p0, r, hi)
        if kl_hi >= delta:
            break
        lo = hi
        hi = min(hi * 2.0, lam_cap)

    # 60 iterations of bisection -> bracket width < 1e-15
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, kl_mid, _, _, _ = tilted_probs_and_stats(p0, r, mid)
        if kl_mid < delta:
            lo = mid
        else:
            hi = mid
        if abs(kl_mid - delta) < 1e-11:
            break

    lam_star = 0.5 * (lo + hi)
    q, kl, ess_ratio, _, _ = tilted_probs_and_stats(p0, r, lam_star)
    return q, kl, ess_ratio, lam_star, False


def solve_ess_local(p0: np.ndarray, r: np.ndarray, target_rho: float, lam_cap: float = 500.0):
    """Exact 1D bisection for lam*(y) solving particle ESS/N = target_rho (Rényi-2 budget)."""
    d_max, max_mask = max_achievable_kl(p0, r)
    if float(np.max(r)) - float(np.min(r)) <= 1e-12:
        return p0.copy(), 0.0, 1.0, 0.0, True
    p_max = float(np.sum(p0[max_mask]))
    if p_max >= target_rho - 1e-12:
        q = np.where(max_mask, p0, 0.0)
        q = q / float(np.sum(q))
        return q, d_max, p_max, float("inf"), True

    # ESS/N is strictly decreasing in lam (since D_2(q_lam || p0) is increasing)
    lo, hi = 0.0, 2.0
    while hi < lam_cap:
        _, _, ess_hi, _, _ = tilted_probs_and_stats(p0, r, hi)
        if ess_hi <= target_rho:
            break
        lo = hi
        hi = min(hi * 2.0, lam_cap)

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, _, ess_mid, _, _ = tilted_probs_and_stats(p0, r, mid)
        if ess_mid > target_rho:
            lo = mid
        else:
            hi = mid
        if abs(ess_mid - target_rho) < 1e-11:
            break

    lam_star = 0.5 * (lo + hi)
    q, kl, ess_ratio, _, _ = tilted_probs_and_stats(p0, r, lam_star)
    return q, kl, ess_ratio, lam_star, False


def solve_global_lam_for_mean_kl(pools, delta: float, lam_cap: float = 200.0):
    """Find scalar lam >= 0 such that mean_{y in train_fold} KL(q_lam || p0) = delta."""
    def mean_kl(lam):
        tot = 0.0
        n = 0
        for st in pools:
            if st is None:
                continue
            _, kl, _, _, _ = tilted_probs_and_stats(st["p0"], st["r"], lam)
            tot += kl
            n += 1
        return tot / max(n, 1)

    if mean_kl(lam_cap) <= delta:
        return lam_cap
    lo, hi = 0.0, 2.0
    while hi < lam_cap and mean_kl(hi) < delta:
        lo = hi
        hi = min(hi * 2.0, lam_cap)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if mean_kl(mid) < delta:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-8:
            break
    return 0.5 * (lo + hi)


def rank_from_q(st, q: np.ndarray, is_inf_limit: bool = False):
    """Rank unique SMILES deterministically matching round16/17/18 tie-breaking."""
    uniq = st["uniq"]
    counts = st["counts"]
    ranks = st["ranks"]
    if is_inf_limit:
        # Rank argmax subset first by (-q, -cnt, gen_rank), then remaining by (-r, -cnt, gen_rank)
        order = sorted(
            range(len(uniq)),
            key=lambda i: (-round(float(q[i]), 14), -float(st["r"][i]), -int(counts[i]), int(ranks[i])),
        )
    else:
        order = sorted(
            range(len(uniq)),
            key=lambda i: (-float(q[i]), -int(counts[i]), int(ranks[i])),
        )
    ranked = [uniq[i] for i in order]
    top_smi = ranked[0]
    top_idx = order[0]
    return top_smi, ranked, float(st["p0"][top_idx])


# -------------------- Dataset Loader & Enricher --------------------

DATASETS = {
    "rpf_512": {
        "raw": OUT / "round14_unguided512_n200_raw.jsonl",
        "N": 200,
        "canon_exact": False,
        "w50k": {s: OUT / f".cache_bon200_canon_{s}.json" for s in ("s1", "s2", "s3")},
        "ord": B0_CACHE / "rt5_ord_n200_bf16.json",
        "rdkit": B0_CACHE / "rdkit_n200_cand.json",
        "eval_seeds": {
            "gt4sd": (B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
            "rt5_mit": (B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
            "seed4": (B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
            "het6L": (B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
            "rxnmapper": (B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
        },
    },
    "rpf_ood666": {
        "raw": OUT / "round17_rpf_ood666_n200_raw.jsonl",
        "N": 200,
        "canon_exact": False,
        "w50k": {s: B1_CACHE / f"ood666_w50k_{s}.json" for s in ("s1", "s2", "s3")},
        "ord": B1_CACHE / "ood666_rt5_ord_bf16.json",
        "rdkit": B1_CACHE / "ood666_rdkit.json",
        "eval_seeds": {
            "gt4sd": (B1_CACHE / "ood666_gt4sd_sel.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
            "rt5_mit": (B1_CACHE / "ood666_rt5_mit_sel.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
            "seed4": (B1_CACHE / "ood666_seed4_sel.json", B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
            "het6L": (B1_CACHE / "ood666_het6L_sel.json", B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
            "rxnmapper": (B1_CACHE / "ood666_rxnmapper_sel.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
        },
    },
    "rt5_retro_512": {
        "raw": OUT / "round18_rt5_retro_512_n50_raw.jsonl",
        "N": 50,
        "canon_exact": True,
        "w50k": {s: B1_CACHE / f"rt5_retro_w50k_{s}.json" for s in ("s1", "s2", "s3")},
        "ord": B1_CACHE / "rt5_retro_rt5_ord_bf16.json",
        "rdkit": B1_CACHE / "rt5_retro_rdkit.json",
        "eval_seeds": {
            "gt4sd": (B1_CACHE / "rt5_retro_gt4sd_sel.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
            "rt5_mit": (B1_CACHE / "rt5_retro_rt5_mit_sel.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
            "seed4": (B1_CACHE / "rt5_retro_seed4_sel.json", B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
            "het6L": (B1_CACHE / "rt5_retro_het6L_sel.json", B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
            "rxnmapper": (B1_CACHE / "rt5_retro_rxnmapper_sel.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
        },
    },
    "gt4sd_retro_512": {
        "raw": OUT / "round18_gt4sd_retro_512_n50_raw.jsonl",
        "N": 50,
        "canon_exact": True,
        "w50k": {s: B1_CACHE / f"gt4sd_retro_w50k_{s}.json" for s in ("s1", "s2", "s3")},
        "ord": B1_CACHE / "gt4sd_retro_rt5_ord_bf16.json",
        "rdkit": B1_CACHE / "gt4sd_retro_rdkit.json",
        "eval_seeds": {
            "gt4sd": (B1_CACHE / "gt4sd_retro_gt4sd_sel.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
            "rt5_mit": (B1_CACHE / "gt4sd_retro_rt5_mit_sel.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
            "seed4": (B1_CACHE / "gt4sd_retro_seed4_sel.json", B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
            "het6L": (B1_CACHE / "gt4sd_retro_het6L_sel.json", B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
            "rxnmapper": (B1_CACHE / "gt4sd_retro_rxnmapper_sel.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
        },
    },
}


def load_merged_cache(paths):
    merged = {}
    for p in reversed(paths):
        if Path(p).exists():
            merged.update(load_cache(Path(p)))
    return merged


def load_and_enrich_dataset(ds_name: str):
    cfg = DATASETS[ds_name]
    raw_rows = [json.loads(l) for l in cfg["raw"].read_text().splitlines() if l.strip()]
    raw_rows = list({r["cache_index"]: r for r in raw_rows}.values())
    raw_rows.sort(key=lambda r: r["cache_index"])

    c_w = {s: load_cache(p) for s, p in cfg["w50k"].items()}
    c_ord = load_cache(cfg["ord"])
    c_rd = load_cache(cfg["rdkit"])

    N = cfg["N"]
    for r in raw_rows:
        prod = r["product"]
        tgt = canonical_lenient(prod)
        r["tgt"] = tgt
        r["true_can"] = canon_reactant_for_exact(r["true_reactants"]) if cfg["canon_exact"] else r["true_reactants"]
        r["candidates"] = r["candidates"][:N]
        for c in r["candidates"]:
            smi = c.get("smiles")
            if not smi or tgt is None:
                c["r_w50k"] = c["r_ord"] = c["r_ord_sa"] = c["r_ens"] = 0.0
                c["id_hack"] = False
                continue
            inp50 = canonical_then_schwallerize(smi)
            wv = []
            for sn in ("s1", "s2", "s3"):
                cp = c_w[sn].get(inp50, [])
                sv = 0.0
                for ri, p in enumerate(cp[:5]):
                    if p == tgt:
                        sv = SMOOTH_W[ri]
                        break
                wv.append(sv)
            w50 = sum(wv) / 3.0

            op = c_ord.get(smi, {}).get("lenient", [])
            ord_sm = 0.0
            for ri, p in enumerate(op[:5]):
                if p == tgt:
                    ord_sm = SMOOTH_W[ri]
                    break

            rd = c_rd.get(f"{smi}>>{prod}", {})
            sv_ok = bool(rd.get("strict_valid", False))
            ih = bool(rd.get("id_hack", False))
            dsa = rd.get("delta_sa")
            sa_pen = max(0.0, float(dsa)) if (sv_ok and dsa is not None) else 5.0

            c["r_w50k"] = w50
            c["r_ord"] = ord_sm
            c["r_ord_sa"] = ord_sm - 0.15 * sa_pen
            c["r_ens"] = 0.5 * ord_sm + 0.5 * w50
            c["id_hack"] = ih

    return raw_rows, c_ord, c_rd, cfg


def match_exact(ranked, true_key, canon_exact: bool):
    if true_key is None:
        return False, False, False
    if canon_exact:
        rc = [canon_reactant_for_exact(x) for x in ranked[:5]]
        return (len(rc) > 0 and rc[0] == true_key), (true_key in rc[:3]), (true_key in rc[:5])
    return (len(ranked) > 0 and ranked[0] == true_key), (true_key in ranked[:3]), (true_key in ranked[:5])


# -------------------- Run All Selection Methods for One Dataset --------------------

def run_selections_for_dataset(ds_name: str, raw_rows, cfg):
    canon_exact = cfg["canon_exact"]
    n_rows = len(raw_rows)
    # Deterministic 5-fold split (sorted by cache_index, strided so ID/OOD stay balanced)
    fold_ids = [i % 5 for i in range(n_rows)]

    # Pre-build IG-filtered pool stats for each reward key
    reward_fns = {
        "ens": lambda c: c["r_ens"],
        "ord": lambda c: c["r_ord"],
        "w50k": lambda c: c["r_w50k"],
        "ord_sa": lambda c: c["r_ord_sa"],
    }
    pools_ig = {
        rk: [build_pool_stats(r["candidates"], rfn, use_ig=True) for r in raw_rows]
        for rk, rfn in reward_fns.items()
    }

    selections = {}  # mname -> dict[ci -> rec]

    def record_standard(mname, rfn, mode, lam, use_ig):
        selections[mname] = {}
        for r in raw_rows:
            ci = r["cache_index"]
            uniq = len({c["smiles"] for c in r["candidates"] if c.get("smiles")})
            top, ranked, kl, ess, _ = select_with_kl(r["candidates"], rfn, mode=mode, lam=lam, use_ig=use_ig)
            smi = top["smiles"] if top else None
            e1, e3, e5 = match_exact(ranked, r["true_can"], canon_exact)
            selections[mname][ci] = {
                "smiles": smi, "e1": e1, "e3": e3, "e5": e5,
                "kl": kl, "ess": ess, "uniq": uniq, "lam_used": lam if mode == "is" else float("nan"),
                "saturated": False,
            }

    # 1. Baselines
    record_standard("unguided", None, "freq", 0.0, False)
    record_standard("unguided_IG", None, "freq", 0.0, True)
    for lam in FIXED_LAMS:
        ltag = int(lam)
        record_standard(f"ens_is_IG_lam{ltag}", reward_fns["ens"], "is", lam, True)
    record_standard("ens_arg", reward_fns["ens"], "argmax", 0.0, False)
    record_standard("ens_arg_IG", reward_fns["ens"], "argmax", 0.0, True)

    # Single-proxy & clean-SA fixed baselines
    for rk in ("ord", "w50k", "ord_sa"):
        for lam in (2.0, 5.0):
            record_standard(f"{rk}_is_IG_lam{int(lam)}", reward_fns[rk], "is", lam, True)
        record_standard(f"{rk}_arg_IG", reward_fns[rk], "argmax", 0.0, True)

    # 2. KBT-local(delta) on r_ens (+ single-proxy ablations at delta in {0.15, 0.20})
    kbt_local_specs = [("ens", d) for d in DELTAS] + [
        ("ord", 0.15), ("ord", 0.20),
        ("w50k", 0.15), ("w50k", 0.20),
        ("ord_sa", 0.15), ("ord_sa", 0.20),
    ]
    for rk, delta in kbt_local_specs:
        dtag = f"{int(round(delta * 100)):03d}"
        mname = f"{rk}_kbt_local_d{dtag}"
        selections[mname] = {}
        for idx, r in enumerate(raw_rows):
            ci = r["cache_index"]
            uniq = len({c["smiles"] for c in r["candidates"] if c.get("smiles")})
            st = pools_ig[rk][idx]
            if st is None:
                selections[mname][ci] = {
                    "smiles": None, "e1": False, "e3": False, "e5": False,
                    "kl": 0.0, "ess": 0.0, "uniq": uniq, "lam_used": 0.0, "saturated": True,
                }
                continue
            q, kl, ess, lam_star, sat = solve_kbt_local(st["p0"], st["r"], delta)
            smi, ranked, _ = rank_from_q(st, q, is_inf_limit=sat)
            e1, e3, e5 = match_exact(ranked, r["true_can"], canon_exact)
            selections[mname][ci] = {
                "smiles": smi, "e1": e1, "e3": e3, "e5": e5,
                "kl": kl, "ess": ess, "uniq": uniq,
                "lam_used": lam_star if math.isfinite(lam_star) else 500.0,
                "saturated": sat,
            }

    # 3. KBT-global(delta) with 5-fold out-of-fold calibration (zero test leakage, zero oracle labels)
    kbt_global_specs = [("ens", d) for d in DELTAS] + [
        ("ord", 0.15), ("ord", 0.20), ("ord_sa", 0.20),
    ]
    global_lam_logs = {}
    for rk, delta in kbt_global_specs:
        dtag = f"{int(round(delta * 100)):03d}"
        mname = f"{rk}_kbt_global_d{dtag}"
        selections[mname] = {}
        fold_lams = {}
        for f in range(5):
            train_pools = [pools_ig[rk][i] for i in range(n_rows) if fold_ids[i] != f]
            fold_lams[f] = solve_global_lam_for_mean_kl(train_pools, delta)
        global_lam_logs[mname] = {
            "fold_lams": [round(fold_lams[f], 4) for f in range(5)],
            "mean_lam": round(float(np.mean(list(fold_lams.values()))), 4),
            "std_lam": round(float(np.std(list(fold_lams.values()))), 4),
        }
        for idx, r in enumerate(raw_rows):
            ci = r["cache_index"]
            uniq = len({c["smiles"] for c in r["candidates"] if c.get("smiles")})
            st = pools_ig[rk][idx]
            lam_f = fold_lams[fold_ids[idx]]
            if st is None:
                selections[mname][ci] = {
                    "smiles": None, "e1": False, "e3": False, "e5": False,
                    "kl": 0.0, "ess": 0.0, "uniq": uniq, "lam_used": lam_f, "saturated": False,
                }
                continue
            q, kl, ess, _, _ = tilted_probs_and_stats(st["p0"], st["r"], lam_f)
            smi, ranked, _ = rank_from_q(st, q, is_inf_limit=False)
            e1, e3, e5 = match_exact(ranked, r["true_can"], canon_exact)
            selections[mname][ci] = {
                "smiles": smi, "e1": e1, "e3": e3, "e5": e5,
                "kl": kl, "ess": ess, "uniq": uniq, "lam_used": lam_f, "saturated": False,
            }

    # 4. ESS-local(rho) — Rényi-2 trust region ablation on r_ens
    for rho in ESS_RHOS:
        rtag = f"{int(round(rho * 100)):03d}"
        mname = f"ens_ess_local_r{rtag}"
        selections[mname] = {}
        for idx, r in enumerate(raw_rows):
            ci = r["cache_index"]
            uniq = len({c["smiles"] for c in r["candidates"] if c.get("smiles")})
            st = pools_ig["ens"][idx]
            if st is None:
                selections[mname][ci] = {
                    "smiles": None, "e1": False, "e3": False, "e5": False,
                    "kl": 0.0, "ess": 0.0, "uniq": uniq, "lam_used": 0.0, "saturated": True,
                }
                continue
            q, kl, ess, lam_star, sat = solve_ess_local(st["p0"], st["r"], rho)
            smi, ranked, _ = rank_from_q(st, q, is_inf_limit=sat)
            e1, e3, e5 = match_exact(ranked, r["true_can"], canon_exact)
            selections[mname][ci] = {
                "smiles": smi, "e1": e1, "e3": e3, "e5": e5,
                "kl": kl, "ess": ess, "uniq": uniq,
                "lam_used": lam_star if math.isfinite(lam_star) else 500.0,
                "saturated": sat,
            }

    return selections, global_lam_logs, pools_ig


# -------------------- Theorem 1-3 Exact Empirical Audits --------------------

def audit_theorem1(ds_name: str, raw_rows, pools_ig, cfg):
    """Verify exact derivative identity, three-regime bifurcation statistics, and trust-region protection."""
    canon_exact = cfg["canon_exact"]
    max_deriv_err = 0.0
    n_covered = 0
    n_prior_top1_exact = 0
    delta0_all = []
    delta_inf_all = []
    # For products where prior mode IS x* (prior_top1_exact):
    # classify whether x* is reward-suboptimal (Delta_inf < 0) and compute exact flip KL cost!
    n_mode_exact_subopt = 0
    n_mode_exact_highconf = 0  # p0(x*) > 0.5
    n_mode_exact_highconf_subopt = 0
    flip_kls_all_subopt = []
    flip_kls_highconf = []
    entropies = []
    dmax_vals = []

    for idx, r in enumerate(raw_rows):
        st = pools_ig["ens"][idx]
        if st is None:
            continue
        p0, rv, uniq = st["p0"], st["r"], st["uniq"]
        ent = float(-np.sum(p0 * np.log(np.maximum(p0, 1e-300))))
        entropies.append(ent)
        d_max, _ = max_achievable_kl(p0, rv)
        dmax_vals.append(d_max)

        # Locate ground-truth index x*
        tc = r["true_can"]
        gt_idx = None
        if tc is not None:
            for i, smi in enumerate(uniq):
                key = canon_reactant_for_exact(smi) if canon_exact else smi
                if key == tc:
                    gt_idx = i
                    break
        if gt_idx is None:
            continue
        n_covered += 1

        # 1. Exact derivative identity check at lam=2.0 via central finite difference
        eps = 1e-6
        q0, _, _, mr0, _ = tilted_probs_and_stats(p0, rv, 2.0)
        qp, _, _, _, _ = tilted_probs_and_stats(p0, rv, 2.0 + eps)
        qm, _, _, _, _ = tilted_probs_and_stats(p0, rv, 2.0 - eps)
        num_deriv = (qp[gt_idx] - qm[gt_idx]) / (2.0 * eps)
        ana_deriv = q0[gt_idx] * (rv[gt_idx] - mr0)
        max_deriv_err = max(max_deriv_err, abs(num_deriv - ana_deriv))

        # 2. Initial slope Delta_0 and asymptotic margin Delta_inf
        e_p0_r = float(np.sum(p0 * rv))
        r_star = float(rv[gt_idx])
        r_max = float(np.max(rv))
        delta0_all.append(r_star - e_p0_r)
        delta_inf_all.append(r_star - r_max)

        # 3. Prior mode check & exact minimum KL cost to flip x*
        top0_idx = int(sorted(range(len(uniq)), key=lambda i: (-int(st["counts"][i]), int(st["ranks"][i])))[0])
        if top0_idx == gt_idx:
            n_prior_top1_exact += 1
            p_star = float(p0[gt_idx])
            if p_star > 0.5:
                n_mode_exact_highconf += 1
            # Can any rival x' overtake x* as lam increases? Needs r(x') > r(x*)!
            rivals = [j for j in range(len(uniq)) if rv[j] > r_star + 1e-12]
            if rivals:
                n_mode_exact_subopt += 1
                # Exact overtake temperature: p0(x*) exp(lam r*) = p0(x') exp(lam r')
                # => lam_flip = min_{j: r_j > r*} [ log(p0(x*)/p0(x_j)) / (r_j - r*) ]
                lam_flip = min(
                    max(0.0, math.log(max(p_star, 1e-300) / max(float(p0[j]), 1e-300)) / (float(rv[j]) - r_star))
                    for j in rivals
                )
                _, kl_flip, _, _, _ = tilted_probs_and_stats(p0, rv, lam_flip)
                flip_kls_all_subopt.append(kl_flip)
                if p_star > 0.5:
                    n_mode_exact_highconf_subopt += 1
                    flip_kls_highconf.append(kl_flip)

    return {
        "n_total": len(raw_rows),
        "n_gt_covered": n_covered,
        "gt_coverage_pct": round(100.0 * n_covered / len(raw_rows), 2),
        "mean_prior_entropy_nats": round(float(np.mean(entropies)), 4),
        "median_prior_entropy_nats": round(float(np.median(entropies)), 4),
        "mean_dmax_nats": round(float(np.mean(dmax_vals)), 4),
        "max_derivative_identity_error": float(f"{max_deriv_err:.3e}"),
        "mean_delta0_when_covered": round(float(np.mean(delta0_all)), 4) if delta0_all else None,
        "frac_delta0_pos_when_covered": round(100.0 * sum(1 for x in delta0_all if x > 1e-12) / max(len(delta0_all), 1), 2),
        "frac_delta_inf_neg_when_covered": round(100.0 * sum(1 for x in delta_inf_all if x < -1e-12) / max(len(delta_inf_all), 1), 2),
        "n_prior_mode_exact": n_prior_top1_exact,
        "n_mode_exact_reward_subopt": n_mode_exact_subopt,
        "pct_mode_exact_vulnerable_to_greedy": round(100.0 * n_mode_exact_subopt / max(n_prior_top1_exact, 1), 2),
        "median_flip_kl_all_vulnerable": round(float(np.median(flip_kls_all_subopt)), 4) if flip_kls_all_subopt else None,
        "n_mode_exact_highconf_p0gt05": n_mode_exact_highconf,
        "n_highconf_vulnerable": n_mode_exact_highconf_subopt,
        "median_flip_kl_highconf": round(float(np.median(flip_kls_highconf)), 4) if flip_kls_highconf else None,
        "pct_highconf_protected_at_d015": round(100.0 * sum(1 for k in flip_kls_highconf if k > 0.15) / max(len(flip_kls_highconf), 1), 2) if flip_kls_highconf else None,
        "pct_highconf_protected_at_d020": round(100.0 * sum(1 for k in flip_kls_highconf if k > 0.20) / max(len(flip_kls_highconf), 1), 2) if flip_kls_highconf else None,
    }


def audit_theorem3_shared_split_covariance(rpf512_rows, c_ord_512, c_rd_512, eval_caches_512):
    """Compute exact empirical proxy-evaluator error covariance on RPF-512 selected pairs.

    Defines reference consensus proxy Y_true = NonTriv(GT4SD_1 & MIT_1) or GT4SD_1 alone
    (strictly independent of Weak-50k and Strong-ORD), and measures residual correlation
    Cov(e_proxy, e_eval) for e_m = indicator_m - Y_ref across all non-exact candidates.
    """
    c_w = {s: load_cache(OUT / f".cache_bon200_canon_{s}.json") for s in ("s1", "s2", "s3")}
    c_gt = eval_caches_512["gt4sd"]
    c_mit = eval_caches_512["rt5_mit"]
    c_s4 = eval_caches_512["seed4"]
    c_h6 = eval_caches_512["het6L"]

    # Evaluate over all unique (product, smiles) pairs present in ALL 5 caches (non-trivial)
    vecs = {k: [] for k in ("w50k_maj", "ord1", "s4_1", "h6_1", "gt1", "mit1", "exact")}
    seen = set()
    for r in rpf512_rows:
        prod = r["product"]
        tgt = r["tgt"]
        gt_smi = r["true_reactants"]
        for c in r["candidates"]:
            smi = c.get("smiles")
            if not smi or (prod, smi) in seen:
                continue
            inp = to_mt_input(smi)
            if smi not in c_gt or smi not in c_mit or inp not in c_s4 or inp not in c_h6:
                continue
            seen.add((prod, smi))
            rd = c_rd_512.get(f"{smi}>>{prod}", {})
            if rd.get("id_hack", False):
                continue
            # Proxy indicators
            inp50 = canonical_then_schwallerize(smi)
            w_hits = sum(1 for sn in ("s1", "s2", "s3") if (c_w[sn].get(inp50, [])[:1] == [tgt]))
            w_maj = 1.0 if w_hits >= 2 else 0.0
            op = c_ord_512.get(smi, {}).get("lenient", [])[:1]
            o1 = 1.0 if (op and op[0] == tgt) else 0.0
            gp = c_gt.get(smi, {}).get("lenient", [])[:1]
            g1 = 1.0 if (gp and gp[0] == tgt) else 0.0
            mp = c_mit.get(smi, {}).get("lenient", [])[:1]
            m1 = 1.0 if (mp and mp[0] == tgt) else 0.0
            s4 = 1.0 if (c_s4.get(inp, [])[:1] == [tgt]) else 0.0
            h6 = 1.0 if (c_h6.get(inp, [])[:1] == [tgt]) else 0.0
            ex = 1.0 if smi == gt_smi else 0.0

            vecs["w50k_maj"].append(w_maj)
            vecs["ord1"].append(o1)
            vecs["s4_1"].append(s4)
            vecs["h6_1"].append(h6)
            vecs["gt1"].append(g1)
            vecs["mit1"].append(m1)
            vecs["exact"].append(ex)

    arr = {k: np.array(v, dtype=np.float64) for k, v in vecs.items()}
    n = len(arr["gt1"])
    # Reference signal = IBM GT4SD (strictly independent of BOTH USPTO-50k and ReactionT5v2-ORD/MIT)
    ref = arr["gt1"]
    errs = {k: arr[k] - ref for k in ("w50k_maj", "ord1", "s4_1", "h6_1", "mit1")}

    def cov_corr(a, b):
        cov = float(np.cov(a, b, ddof=1)[0, 1])
        sd = float(np.std(a, ddof=1) * np.std(b, ddof=1))
        corr = cov / max(sd, 1e-12)
        return {"cov": round(cov, 4), "corr": round(corr, 4)}

    return {
        "n_nontrivial_evaluated_pairs": n,
        "reference_oracle": "gt4sd_top1 (cross-lab IBM T5, independent of both USPTO-50k and ORD/MIT)",
        "residual_cov_corr_vs_gt4sd": {
            "w50k_vs_seed4 (same_split_same_arch)": cov_corr(errs["w50k_maj"], errs["s4_1"]),
            "w50k_vs_het6L (same_split_het_arch)": cov_corr(errs["w50k_maj"], errs["h6_1"]),
            "w50k_vs_ord (cross_corpus)": cov_corr(errs["w50k_maj"], errs["ord1"]),
            "w50k_vs_mit (cross_corpus)": cov_corr(errs["w50k_maj"], errs["mit1"]),
            "ord_vs_mit (same_backbone_diff_corpus)": cov_corr(errs["ord1"], errs["mit1"]),
            "ord_vs_seed4 (cross_corpus)": cov_corr(errs["ord1"], errs["s4_1"]),
            "ord_vs_het6L (cross_corpus)": cov_corr(errs["ord1"], errs["h6_1"]),
            "seed4_vs_het6L (same_split_pair)": cov_corr(errs["s4_1"], errs["h6_1"]),
        },
        "raw_agreement_rates": {
            "w50k_vs_seed4": round(float(np.mean(arr["w50k_maj"] == arr["s4_1"])), 4),
            "w50k_vs_het6L": round(float(np.mean(arr["w50k_maj"] == arr["h6_1"])), 4),
            "w50k_vs_ord": round(float(np.mean(arr["w50k_maj"] == arr["ord1"])), 4),
            "w50k_vs_gt4sd": round(float(np.mean(arr["w50k_maj"] == arr["gt1"])), 4),
            "ord_vs_gt4sd": round(float(np.mean(arr["ord1"] == arr["gt1"])), 4),
            "ord_vs_mit": round(float(np.mean(arr["ord1"] == arr["mit1"])), 4),
        },
    }


# -------------------- Evaluation & Paired Statistical Tests --------------------

def evaluate_dataset_results(ds_name: str, raw_rows, selections, c_ord, c_rd, eval_caches, global_lam_logs):
    c_gt = eval_caches["gt4sd"]
    c_mit = eval_caches["rt5_mit"]
    c_s4 = eval_caches["seed4"]
    c_h6 = eval_caches["het6L"]
    c_rx = eval_caches["rxnmapper"]

    # Cache BertzCT complexity per unique SMILES for oracle-free green/complexity chemistry audit
    bertz_cache = {}
    def get_bertz(smi):
        if not smi:
            return None
        if smi not in bertz_cache:
            m = Chem.MolFromSmiles(smi, sanitize=True)
            if m is None:
                bertz_cache[smi] = None
            else:
                try:
                    bertz_cache[smi] = float(GraphDescriptors.BertzCT(m))
                except Exception:
                    bertz_cache[smi] = None
        return bertz_cache[smi]

    def eval_one(prod, tgt, smi):
        if not smi or tgt is None:
            return {k: False for k in ("ih", "sv", "hc", "gt1", "gt5", "s4_1", "s4_5", "h6_1", "h6_5", "ord1", "ord5", "mit1", "mit5")} | {
                "sa": None, "dsa": None, "mw": None, "ae": None, "dbertz": None, "rxnm": 0.0
            }
        rd = c_rd.get(f"{smi}>>{prod}", {})
        ih = bool(rd.get("id_hack", False))
        gp = c_gt.get(smi, {}).get("lenient", [])[:5]
        op = c_ord.get(smi, {}).get("lenient", [])[:5]
        mp = c_mit.get(smi, {}).get("lenient", [])[:5]
        inp = to_mt_input(smi)
        cp4 = c_s4.get(inp, [])[:5]
        cp6 = c_h6.get(inp, [])[:5]
        rx = c_rx.get(f"{smi}>>{prod}", {})
        rxc = float(rx["conf"]) if rx.get("ok") else 0.0
        mw = rd.get("mw_ratio")
        ae = (1.0 / mw) if (mw is not None and mw > 0) else None
        bp = get_bertz(prod)
        br = get_bertz(smi)
        dbertz = (br - bp) if (bp is not None and br is not None) else None
        return {
            "ih": ih,
            "sv": bool(rd.get("strict_valid", False)),
            "hc": bool(rd.get("heavy_conserved", False)),
            "sa": rd.get("sa_max"),
            "dsa": rd.get("delta_sa"),
            "mw": mw,
            "ae": ae,
            "dbertz": dbertz,
            "gt1": bool(gp and gp[0] == tgt), "gt5": tgt in gp,
            "s4_1": bool(cp4 and cp4[0] == tgt), "s4_5": tgt in cp4,
            "h6_1": bool(cp6 and cp6[0] == tgt), "h6_5": tgt in cp6,
            "ord1": bool(op and op[0] == tgt), "ord5": tgt in op,
            "mit1": bool(mp and mp[0] == tgt), "mit5": tgt in mp,
            "rxnm": rxc,
        }

    def enrich_row(ev, rec):
        ih = ev["ih"]
        ho1 = ev["s4_1"] and ev["h6_1"]
        ho5 = ev["s4_5"] and ev["h6_5"]
        ext_all3_1 = ev["gt1"] and ev["ord1"] and ev["mit1"]
        ext_maj_1 = (int(ev["gt1"]) + int(ev["ord1"]) + int(ev["mit1"])) >= 2
        all4_1 = ev["gt1"] and ho1 and ev["ord1"]
        indep_gt_mit_1 = ev["gt1"] and ev["mit1"]
        return {
            "e1": rec["e1"], "e3": rec["e3"], "e5": rec["e5"],
            "kl": rec["kl"], "ess": rec["ess"], "uniq": rec["uniq"],
            "lam_used": rec["lam_used"], "saturated": rec["saturated"],
            "ih": ih, "sv": ev["sv"], "hc": ev["hc"],
            "sa": ev["sa"], "dsa": ev["dsa"], "mw": ev["mw"], "ae": ev["ae"], "dbertz": ev["dbertz"],
            "rxnm": ev["rxnm"], "rx70": ev["rxnm"] >= 0.70,
            "nt_gt1": (not ih) and ev["gt1"], "nt_gt5": (not ih) and ev["gt5"],
            "nt_ho1": (not ih) and ho1, "nt_ho5": (not ih) and ho5,
            "nt_ord1": (not ih) and ev["ord1"], "nt_ord5": (not ih) and ev["ord5"],
            "nt_mit1": (not ih) and ev["mit1"], "nt_mit5": (not ih) and ev["mit5"],
            "nt_ext_all3_1": (not ih) and ext_all3_1,
            "nt_ext_maj_1": (not ih) and ext_maj_1,
            "nt_all4_1": (not ih) and all4_1,
            "nt_gt_mit1": (not ih) and indep_gt_mit_1,
        }

    def agg(xs, with_ci=False):
        n = len(xs)
        p = lambda k: round(100.0 * sum(1 for x in xs if x[k]) / n, 2)
        sa = [x["sa"] for x in xs if x["sa"] is not None]
        dsa = [x["dsa"] for x in xs if x["dsa"] is not None]
        mw = [x["mw"] for x in xs if x["mw"] is not None]
        ae = [x["ae"] for x in xs if x["ae"] is not None]
        db = [x["dbertz"] for x in xs if x["dbertz"] is not None]
        lams = [x["lam_used"] for x in xs if not math.isnan(x["lam_used"])]
        out = {
            "n": n,
            "kl": round(float(np.mean([x["kl"] for x in xs])), 4),
            "kl_p90": round(float(np.percentile([x["kl"] for x in xs], 90)), 4),
            "ess": round(float(np.mean([x["ess"] for x in xs])), 4),
            "uniq": round(float(np.mean([x["uniq"] for x in xs])), 2),
            "lam_median": round(float(np.median(lams)), 3) if lams else None,
            "sat_pct": round(100.0 * sum(1 for x in xs if x["saturated"]) / n, 2),
            "e1": p("e1"), "e3": p("e3"), "e5": p("e5"),
            "sv": p("sv"), "hc": p("hc"), "ih": p("ih"),
            "nt_gt1": p("nt_gt1"), "nt_gt5": p("nt_gt5"),
            "nt_ho1": p("nt_ho1"), "nt_ho5": p("nt_ho5"),
            "nt_ord1": p("nt_ord1"), "nt_mit1": p("nt_mit1"),
            "nt_ext_all3_1": p("nt_ext_all3_1"), "nt_ext_maj_1": p("nt_ext_maj_1"),
            "nt_all4_1": p("nt_all4_1"), "nt_gt_mit1": p("nt_gt_mit1"),
            "rxnm": round(float(np.mean([x["rxnm"] for x in xs])), 4),
            "rx70": p("rx70"),
            "sa": round(float(np.mean(sa)), 3) if sa else None,
            "dsa": round(float(np.mean(dsa)), 3) if dsa else None,
            "mw": round(float(np.mean(mw)), 4) if mw else None,
            "ae": round(float(np.mean(ae)), 4) if ae else None,
            "dbertz": round(float(np.mean(db)), 2) if db else None,
        }
        if with_ci:
            for k in ("e1", "sv", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1"):
                lo, hi = bootstrap_ci([1.0 if x[k] else 0.0 for x in xs], seed=2026)
                out[f"{k}_ci"] = [round(100 * lo, 2), round(100 * hi, 2)]
        return out

    scored = {}
    metrics = {}
    key_ci_methods = {
        "unguided", "ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5", "ens_arg_IG",
        "ens_kbt_local_d010", "ens_kbt_local_d015", "ens_kbt_local_d020", "ens_kbt_local_d025",
        "ens_kbt_global_d010", "ens_kbt_global_d015", "ens_kbt_global_d020", "ens_kbt_global_d025",
        "ens_ess_local_r075", "ens_ess_local_r065",
    }
    for mname, by_ci in selections.items():
        scored[mname] = {}
        xs = []
        for r in raw_rows:
            ci = r["cache_index"]
            rec = by_ci[ci]
            row = enrich_row(eval_one(r["product"], r["tgt"], rec["smiles"]), rec)
            scored[mname][ci] = row
            xs.append(row)
        metrics[mname] = agg(xs, with_ci=(mname in key_ci_methods))

    # Paired exact McNemar & Wilcoxon tests with Holm-Bonferroni correction
    idxs = [r["cache_index"] for r in raw_rows]
    pair_specs = [
        ("ens_kbt_local_d010", "unguided"),
        ("ens_kbt_local_d015", "unguided"),
        ("ens_kbt_local_d020", "unguided"),
        ("ens_kbt_local_d025", "unguided"),
        ("ens_kbt_global_d015", "unguided"),
        ("ens_kbt_global_d020", "unguided"),
        ("ens_kbt_local_d015", "ens_arg_IG"),
        ("ens_kbt_local_d020", "ens_arg_IG"),
        ("ens_kbt_global_d015", "ens_arg_IG"),
        ("ens_kbt_global_d020", "ens_arg_IG"),
        ("ens_kbt_local_d015", "ens_is_IG_lam2"),
        ("ens_kbt_local_d020", "ens_is_IG_lam2"),
        ("ens_kbt_local_d015", "ens_is_IG_lam5"),
        ("ens_kbt_local_d020", "ens_is_IG_lam5"),
        ("ens_kbt_global_d015", "ens_is_IG_lam2"),
        ("ens_kbt_global_d015", "ens_is_IG_lam5"),
        ("ens_kbt_local_d015", "ens_kbt_global_d015"),
        ("ens_kbt_local_d020", "ens_kbt_global_d020"),
        ("ens_kbt_local_d020", "ens_ess_local_r075"),
        ("ens_is_IG_lam2", "unguided"),
        ("ens_is_IG_lam5", "unguided"),
        ("ens_arg_IG", "unguided"),
    ]
    bin_keys = ("e1", "sv", "ih", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1")
    raw_p = {}
    paired = {}
    for m_a, m_b in pair_specs:
        pk = f"{m_a}__vs__{m_b}"
        paired[pk] = {}
        for k in bin_keys:
            b = sum(1 for ci in idxs if scored[m_a][ci][k] and not scored[m_b][ci][k])
            c = sum(1 for ci in idxs if not scored[m_a][ci][k] and scored[m_b][ci][k])
            pv = mcnemar_p(b, c)
            paired[pk][k] = {"delta_pt": round(100.0 * (b - c) / len(idxs), 2), "b": b, "c": c, "p": pv}
            raw_p[(pk, k)] = pv
        for ck in ("rxnm", "sa"):
            va = [scored[m_a][ci][ck] for ci in idxs]
            vb = [scored[m_b][ci][ck] for ci in idxs]
            diffs = [a - b for a, b in zip(va, vb) if a is not None and b is not None]
            nz = [d for d in diffs if abs(d) > 1e-12]
            pv = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            paired[pk][ck] = {
                "mean_diff": round(float(np.mean(diffs)), 4) if diffs else None,
                "n_paired": len(diffs),
                "p": pv,
            }
            raw_p[(pk, ck)] = pv

    # Apply Holm-Bonferroni per comparison pair across its 11 tested metrics
    for m_a, m_b in pair_specs:
        pk = f"{m_a}__vs__{m_b}"
        sub_keys = [k for k in (*bin_keys, "rxnm", "sa")]
        adj = holm_bonferroni({k: raw_p[(pk, k)] for k in sub_keys})
        for k, pv_adj in adj.items():
            paired[pk][k]["p_holm"] = round(pv_adj, 6)
            paired[pk][k]["p"] = round(paired[pk][k]["p"], 6)

    return {
        "n": len(raw_rows),
        "global_lam_cv": global_lam_logs,
        "methods": metrics,
        "paired": paired,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check_only", action="store_true", help="Only count missing cache entries and check CPU runtime")
    args = ap.parse_args()

    t0 = time.time()
    R19_CACHE.mkdir(parents=True, exist_ok=True)

    all_loaded = {}
    all_selections = {}
    all_global_lams = {}
    all_theorem1 = {}
    missing_report = {}

    for ds_name in ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"):
        ts = time.time()
        raw_rows, c_ord, c_rd, cfg = load_and_enrich_dataset(ds_name)
        selections, global_lam_logs, pools_ig = run_selections_for_dataset(ds_name, raw_rows, cfg)
        t1_audit = audit_theorem1(ds_name, raw_rows, pools_ig, cfg)

        all_loaded[ds_name] = (raw_rows, c_ord, c_rd, cfg)
        all_selections[ds_name] = selections
        all_global_lams[ds_name] = global_lam_logs
        all_theorem1[ds_name] = t1_audit

        # Collect all selected unique SMILES & (product, smiles) pairs
        sel_smis = set()
        sel_pairs = set()
        for mname, by_ci in selections.items():
            for r in raw_rows:
                smi = by_ci[r["cache_index"]]["smiles"]
                if smi:
                    sel_smis.add(smi)
                    sel_pairs.add((r["product"], smi))

        eval_caches = {}
        miss = {}
        for ev_name, seed_paths in cfg["eval_seeds"].items():
            r19_p = R19_CACHE / f"{ds_name}_{ev_name}.json"
            merged = load_merged_cache((r19_p, *seed_paths))
            eval_caches[ev_name] = merged
            if ev_name in ("gt4sd", "rt5_mit"):
                m_items = [s for s in sel_smis if s not in merged]
            elif ev_name in ("seed4", "het6L"):
                mt_in = {to_mt_input(s) for s in sel_smis if s}
                m_items = [x for x in mt_in if x and x.strip() and x not in merged]
            else:
                m_items = [p for p in sel_pairs if f"{p[1]}>>{p[0]}" not in merged]
            miss[ev_name] = len(m_items)

        missing_report[ds_name] = {
            "n_methods": len(selections),
            "sel_unique_smis": len(sel_smis),
            "sel_unique_pairs": len(sel_pairs),
            "missing": miss,
            "cpu_seconds": round(time.time() - ts, 2),
        }
        print(
            f"[r19:{ds_name}] methods={len(selections)} uniq_sel={len(sel_smis)} "
            f"missing={miss} cpu={time.time()-ts:.2f}s",
            flush=True,
        )

    if args.check_only:
        print("\n=== THEOREM 1 AUDIT PREVIEW ===")
        print(json.dumps(all_theorem1, indent=2, ensure_ascii=False))
        return

    # Fill ANY missing evaluator scores into NEW phase_r19_caches/ (exact same helpers, zero bias)
    final_eval_caches = {}
    for ds_name in ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"):
        raw_rows, c_ord, c_rd, cfg = all_loaded[ds_name]
        selections = all_selections[ds_name]
        sel_smis = sorted(
            {by_ci[r["cache_index"]]["smiles"] for by_ci in selections.values() for r in raw_rows if by_ci[r["cache_index"]]["smiles"]},
            key=lambda s: (len(s), s),
        )
        sel_pairs = sorted(
            {(r["product"], by_ci[r["cache_index"]]["smiles"]) for by_ci in selections.values() for r in raw_rows if by_ci[r["cache_index"]]["smiles"]},
            key=lambda kv: (len(kv[1]), kv[0], kv[1]),
        )
        sel_mt_in = sorted({to_mt_input(s) for s in sel_smis if s}, key=lambda x: (len(x), x))

        c_gt = score_hf_cached(
            "gt4sd", EXT_DIR / "GT4SD-text-chem-t5-base-augm", sel_smis,
            R19_CACHE / f"{ds_name}_gt4sd.json",
            seed_paths=cfg["eval_seeds"]["gt4sd"], use_bf16=False, bs_short=64, bs_long=64,
        )
        c_mit = score_hf_cached(
            "rt5_mit", EXT_DIR / "ReactionT5v2-forward-USPTO_MIT", sel_smis,
            R19_CACHE / f"{ds_name}_rt5_mit.json",
            seed_paths=cfg["eval_seeds"]["rt5_mit"], use_bf16=False, bs_short=64, bs_long=64,
        )
        c_s4 = translate_mt_cached(
            "seed4", SEED4, sel_mt_in,
            R19_CACHE / f"{ds_name}_seed4.json",
            seed_paths=cfg["eval_seeds"]["seed4"],
        )
        c_h6 = translate_mt_cached(
            "het6L", HET6L, sel_mt_in,
            R19_CACHE / f"{ds_name}_het6L.json",
            seed_paths=cfg["eval_seeds"]["het6L"],
        )
        c_rx = eval_rxnmapper_ood(
            sel_pairs, R19_CACHE / f"{ds_name}_rxnmapper.json",
            seed_paths=cfg["eval_seeds"]["rxnmapper"],
        )
        final_eval_caches[ds_name] = {
            "gt4sd": c_gt, "rt5_mit": c_mit, "seed4": c_s4, "het6L": c_h6, "rxnmapper": c_rx,
        }

    # Aggregate full metrics, paired tests, and Theorem 3 audit
    out_summary = {
        "meta": {
            "script": "round19_kbt_adaptive_tilting.py",
            "contract_id": "EXP-14",
            "deltas": list(DELTAS),
            "ess_rhos": list(ESS_RHOS),
            "fixed_lams": list(FIXED_LAMS),
            "missing_filled_report": missing_report,
        },
        "datasets": {},
        "theorem1_audit": all_theorem1,
        "theorem3_audit": audit_theorem3_shared_split_covariance(
            all_loaded["rpf_512"][0],
            all_loaded["rpf_512"][1],
            all_loaded["rpf_512"][2],
            final_eval_caches["rpf_512"],
        ),
    }

    for ds_name in ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"):
        raw_rows, c_ord, c_rd, cfg = all_loaded[ds_name]
        out_summary["datasets"][ds_name] = evaluate_dataset_results(
            ds_name, raw_rows, all_selections[ds_name], c_ord, c_rd,
            final_eval_caches[ds_name], all_global_lams[ds_name],
        )

    # Cross-backbone minimax / consistency summary across the 3 mid/high-prior settings + weak-prior control
    mid_high = ("rpf_512", "rpf_ood666", "rt5_retro_512")
    all4 = ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512")
    compare_methods = [
        "unguided", "unguided_IG",
        "ens_is_IG_lam1", "ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5", "ens_is_IG_lam8", "ens_is_IG_lam15",
        "ens_arg_IG",
        *[f"ens_kbt_local_d{int(round(d*100)):03d}" for d in DELTAS],
        *[f"ens_kbt_global_d{int(round(d*100)):03d}" for d in DELTAS],
        *[f"ens_ess_local_r{int(round(r*100)):03d}" for r in ESS_RHOS],
    ]
    cross_summary = {}
    for m in compare_methods:
        e1_deltas = {}
        all4_deltas = {}
        all3_deltas = {}
        gt1_deltas = {}
        mit1_deltas = {}
        kls = {}
        for ds in all4:
            base = out_summary["datasets"][ds]["methods"]["unguided"]
            cur = out_summary["datasets"][ds]["methods"][m]
            e1_deltas[ds] = round(cur["e1"] - base["e1"], 2)
            all4_deltas[ds] = round(cur["nt_all4_1"] - base["nt_all4_1"], 2)
            all3_deltas[ds] = round(cur["nt_ext_all3_1"] - base["nt_ext_all3_1"], 2)
            gt1_deltas[ds] = round(cur["nt_gt1"] - base["nt_gt1"], 2)
            mit1_deltas[ds] = round(cur["nt_mit1"] - base["nt_mit1"], 2)
            kls[ds] = cur["kl"]
        cross_summary[m] = {
            "kl_by_ds": kls,
            "kl_ratio_max_min_midhigh": round(
                max(kls[d] for d in mid_high) / max(min(kls[d] for d in mid_high), 1e-6), 2
            ) if max(kls[d] for d in mid_high) > 0 else 1.0,
            "e1_delta_by_ds": e1_deltas,
            "worst_e1_delta_midhigh": min(e1_deltas[d] for d in mid_high),
            "mean_e1_delta_midhigh": round(float(np.mean([e1_deltas[d] for d in mid_high])), 2),
            "mean_all4_delta_midhigh": round(float(np.mean([all4_deltas[d] for d in mid_high])), 2),
            "mean_all3_delta_midhigh": round(float(np.mean([all3_deltas[d] for d in mid_high])), 2),
            "mean_gt1_delta_midhigh": round(float(np.mean([gt1_deltas[d] for d in mid_high])), 2),
            "mean_mit1_delta_midhigh": round(float(np.mean([mit1_deltas[d] for d in mid_high])), 2),
            "all4_delta_by_ds": all4_deltas,
            "all3_delta_by_ds": all3_deltas,
            "gt4sd_e1_delta": e1_deltas["gt4sd_retro_512"],
            "gt4sd_mit1_delta": mit1_deltas["gt4sd_retro_512"],
        }
    out_summary["cross_backbone_summary"] = cross_summary

    out_path = OUT / "round19_kbt_adaptive_tilting_summary.json"
    out_path.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[r19] COMPLETE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
