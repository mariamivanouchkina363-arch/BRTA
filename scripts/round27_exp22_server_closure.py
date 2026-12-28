"""EXP-22: Exact server-side closure of all 4 Round-4 ICML pending items.

Runs 100% CPU over immutable frozen caches under $BRTA_OUTPUT_DIR/:
  1. W1: Exact single-model seed4 / het6L paired replacement audits on RPF-OOD666 (n=666)
         and RPF-512 (s42, n=512; both W50k Greedy no-IG and mirror ORD Greedy+IG),
         plus exact paired diff-of-diffs bootstrap 95% CIs (B=20000, seed 2026) and
         exact unchanged-answer rates.
  2. W3: Exact 2x2 joint cross-tabulations (HO1/seed4/het6L/GT1 gained x Exact-1 lost)
         with Fisher exact test & odds ratio on OOD666 and RPF-512.
  3. W2: Exact 4-way paired bootstrap 95% CIs (B=20000, seed 2026) for Table 14
         interaction I = (G_SA - K_SA) - (G_ORD - K_ORD) across Exact-1, GT1, SV,
         RXNM, SAscore on RPF-512 (s42) and RPF-OOD666 (n=666), plus exact paired
         tests for Greedy vs KBT-g(0.20) under pure ORD and gated ORD+SA.
  4. W4: Strictly disjoint n=593 RPF-OOD666 subset (removing the 73 reactions
         shared with combined512): re-evaluate Table 2 paired audit, Table 3 Ens+IG
         (both cross-dataset RPF-512-calibrated lambda_bar transfer AND in-split
         5-fold OOF), Exact-1 NI tests (-3.0/-3.5/-4.0 pt), per-product KL dispersion,
         W3 2x2 cross-tab, and Table 14 ORD/ORD+SA interaction I.
"""
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, norm, wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input  # noqa: E402
from round15_phase_a2_external_eval import holm_bonferroni, load_cache  # noqa: E402
import round19_kbt_adaptive_tilting as _r19  # noqa: E402
from round19_kbt_adaptive_tilting import (  # noqa: E402
    OUT,
    R19_CACHE,
    build_pool_stats,
    load_and_enrich_dataset,
    load_merged_cache,
    match_exact,
    rank_from_q,
    solve_global_lam_for_mean_kl,
    tilted_probs_and_stats,
)

# Memoize expensive RDKit SMILES canonicalization (zero behavioral change, ~10x faster)
_orig_cts = _r19.canonical_then_schwallerize
_cts_memo = {}
def _fast_cts(s):
    if s not in _cts_memo:
        _cts_memo[s] = _orig_cts(s)
    return _cts_memo[s]
_r19.canonical_then_schwallerize = _fast_cts

_orig_cl = _r19.canonical_lenient
_cl_memo = {}
def _fast_cl(s):
    if s not in _cl_memo:
        _cl_memo[s] = _orig_cl(s)
    return _cl_memo[s]
_r19.canonical_lenient = _fast_cl

_mt_memo = {}
_orig_tmi = to_mt_input
def to_mt_input(s):  # noqa: F811
    if s not in _mt_memo:
        _mt_memo[s] = _orig_tmi(s)
    return _mt_memo[s]

SEED = 2026
B_BOOT = 20000


def paired_bin_stats(a, b):
    """Exact paired binary stats for b_vec - a_vec (a=ref/voting, b=treatment/greedy)."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n = len(a)
    assert n == len(b) and n > 0
    b_cnt = int(np.sum((~a) & b))  # 0 -> 1
    c_cnt = int(np.sum(a & (~b)))  # 1 -> 0
    d = (b_cnt - c_cnt) / n
    var_s = ((b_cnt + c_cnt) - ((b_cnt - c_cnt) ** 2) / n) / max(n - 1, 1)
    se = math.sqrt(max(var_s, 0.0) / n)
    lo = d - 1.959963984540054 * se
    hi = d + 1.959963984540054 * se
    p_mc = float(mcnemar_p(b_cnt, c_cnt))
    return {
        "n": n,
        "ref_pct": round(100.0 * float(np.mean(a)), 2),
        "trt_pct": round(100.0 * float(np.mean(b)), 2),
        "b_01": b_cnt,
        "c_10": c_cnt,
        "delta_pt": round(100.0 * d, 2),
        "ci95_pt": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
        "se_pt": round(100.0 * se, 4),
        "p_raw": p_mc,
    }


def paired_ni_p(a, b, margin_pt):
    """One-sided NI test H0: (b - a) <= -margin_pt vs H1: (b - a) > -margin_pt."""
    st = paired_bin_stats(a, b)
    if st["se_pt"] <= 0:
        return 0.0 if st["delta_pt"] > -margin_pt else 1.0
    z = (st["delta_pt"] + margin_pt) / st["se_pt"]
    return float(1.0 - norm.cdf(z))


def diff_of_diffs_boot(ref_a, trt_a, ref_b, trt_b, rng):
    """Exact paired bootstrap CI for (trt_a - ref_a) - (trt_b - ref_b) in percentage points."""
    da = np.asarray(trt_a, dtype=np.float64) - np.asarray(ref_a, dtype=np.float64)
    db = np.asarray(trt_b, dtype=np.float64) - np.asarray(ref_b, dtype=np.float64)
    diff = 100.0 * (da - db)
    n = len(diff)
    pt = float(np.mean(diff))
    # Paired bootstrap via multinomial weights (fast & exact)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    means = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided bootstrap p-value (null-centered)
    p_two = float(np.mean(np.abs(means - pt) >= abs(pt)))
    return {
        "pt_diff_pt": round(pt, 2),
        "ci95_pt": [round(float(lo), 2), round(float(hi), 2)],
        "p_boot_two": round(p_two, 6),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def crosstab_2x2(ev_ref, ev_trt, e1_ref, e1_trt):
    """Exact 2x2 table: (ev gained 0->1) x (Exact-1 lost 1->0)."""
    ev_ref = np.asarray(ev_ref, dtype=bool)
    ev_trt = np.asarray(ev_trt, dtype=bool)
    e1_ref = np.asarray(e1_ref, dtype=bool)
    e1_trt = np.asarray(e1_trt, dtype=bool)
    gained = (~ev_ref) & ev_trt
    lost = e1_ref & (~e1_trt)
    a = int(np.sum(gained & lost))       # gained & E1 lost
    b = int(np.sum(gained & (~lost)))    # gained & E1 not lost
    c = int(np.sum((~gained) & lost))    # not gained & E1 lost
    d = int(np.sum((~gained) & (~lost))) # not gained & E1 not lost
    or_val, p_fish = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    # Also breakdown of Exact-1 transitions within gained
    e1_stay_0 = int(np.sum(gained & (~e1_ref) & (~e1_trt)))
    e1_stay_1 = int(np.sum(gained & e1_ref & e1_trt))
    e1_gain_01 = int(np.sum(gained & (~e1_ref) & e1_trt))
    return {
        "n": int(len(ev_ref)),
        "gained_and_e1_lost": a,
        "gained_and_e1_not_lost": b,
        "not_gained_and_e1_lost": c,
        "not_gained_and_e1_not_lost": d,
        "total_ev_gained": a + b,
        "total_e1_lost": a + c,
        "pct_of_e1_lost_in_gained": round(100.0 * a / max(a + c, 1), 2),
        "pct_of_gained_losing_e1": round(100.0 * a / max(a + b, 1), 2),
        "gained_e1_breakdown": {
            "e1_1_to_0_lost": a,
            "e1_0_to_0_stay_wrong": e1_stay_0,
            "e1_1_to_1_stay_right": e1_stay_1,
            "e1_0_to_1_gained": e1_gain_01,
        },
        "odds_ratio": None if math.isinf(or_val) or math.isnan(or_val) else round(float(or_val), 3),
        "p_fisher": float(p_fish),
    }


def make_eval_caches(ds_name, cfg):
    eval_caches = {}
    for ev in ("gt4sd", "rt5_mit", "seed4", "het6L", "rxnmapper"):
        paths = (R19_CACHE / f"{ds_name}_{ev}.json",) + tuple(cfg["eval_seeds"][ev])
        eval_caches[ev] = load_merged_cache(paths)
    return eval_caches


def eval_smi(prod, tgt, smi, c_ord, c_rd, ec):
    if not smi or tgt is None:
        return {
            "ih": False, "sv": False, "gt1": False, "ord1": False, "mit1": False,
            "s4_1": False, "h6_1": False, "ho1": False, "all3": False, "all4": False,
            "rxnm": 0.0, "sa": None,
        }
    rd = c_rd.get(f"{smi}>>{prod}", {})
    ih = bool(rd.get("id_hack", False))
    sv = bool(rd.get("strict_valid", False))
    gp = ec["gt4sd"].get(smi, {}).get("lenient", [])[:1]
    op = c_ord.get(smi, {}).get("lenient", [])[:1]
    mp = ec["rt5_mit"].get(smi, {}).get("lenient", [])[:1]
    inp = to_mt_input(smi)
    cp4 = ec["seed4"].get(inp, [])[:1]
    cp6 = ec["het6L"].get(inp, [])[:1]
    rx = ec["rxnmapper"].get(f"{smi}>>{prod}", {})
    rxc = float(rx["conf"]) if rx.get("ok") else 0.0
    gt1 = bool(gp and gp[0] == tgt)
    ord1 = bool(op and op[0] == tgt)
    mit1 = bool(mp and mp[0] == tgt)
    s4_1 = bool(cp4 and cp4[0] == tgt)
    h6_1 = bool(cp6 and cp6[0] == tgt)
    ho1 = s4_1 and h6_1
    return {
        "ih": ih,
        "sv": sv,
        "gt1": gt1,
        "ord1": ord1,
        "mit1": mit1,
        "s4_1": s4_1,
        "h6_1": h6_1,
        "ho1": ho1,
        "all3": gt1 and ord1 and mit1,
        "all4": gt1 and ho1 and ord1,
        "rxnm": rxc,
        "sa": rd.get("sa_max"),
        # NonTriv versions
        "nt_gt1": (not ih) and gt1,
        "nt_ord1": (not ih) and ord1,
        "nt_mit1": (not ih) and mit1,
        "nt_s4_1": (not ih) and s4_1,
        "nt_h6_1": (not ih) and h6_1,
        "nt_ho1": (not ih) and ho1,
        "nt_all3": (not ih) and gt1 and ord1 and mit1,
        "nt_all4": (not ih) and gt1 and ho1 and ord1,
    }


def select_exact(st, mode, lam=0.0):
    """Exact deterministic selector matching round16/17/18/19."""
    if st is None:
        return None, [], 0.0
    uniq = st["uniq"]
    counts = st["counts"]
    ranks = st["ranks"]
    if mode == "freq":
        order = sorted(range(len(uniq)), key=lambda i: (-int(counts[i]), int(ranks[i])))
        ranked = [uniq[i] for i in order]
        return ranked[0], ranked, 0.0
    if mode == "argmax":
        # Exact lexicographic argmax (lambda -> inf) matching round16:328
        order = sorted(range(len(uniq)), key=lambda i: (-float(st["r"][i]), -int(counts[i]), int(ranks[i])))
        ranked = [uniq[i] for i in order]
        p_top = float(st["p0"][order[0]])
        kl = -math.log(max(p_top, 1e-12))
        return ranked[0], ranked, kl
    if mode == "is":
        q, kl, _, _, _ = tilted_probs_and_stats(st["p0"], st["r"], lam)
        smi, ranked, _ = rank_from_q(st, q, is_inf_limit=False)
        return smi, ranked, kl
    raise ValueError(mode)


def check_cache_coverage(raw_rows, sel_smis, c_ord, c_rd, ec, label):
    miss = {k: 0 for k in ("gt4sd", "rt5_mit", "seed4", "het6L", "rxnmapper", "rdkit", "ord")}
    for r, smi in zip(raw_rows, sel_smis):
        if not smi:
            continue
        prod = r["product"]
        if smi not in ec["gt4sd"]:
            miss["gt4sd"] += 1
        if smi not in ec["rt5_mit"]:
            miss["rt5_mit"] += 1
        inp = to_mt_input(smi)
        if inp not in ec["seed4"]:
            miss["seed4"] += 1
        if inp not in ec["het6L"]:
            miss["het6L"] += 1
        if f"{smi}>>{prod}" not in ec["rxnmapper"]:
            miss["rxnmapper"] += 1
        if f"{smi}>>{prod}" not in c_rd:
            miss["rdkit"] += 1
        if smi not in c_ord:
            miss["ord"] += 1
    if any(miss.values()):
        print(f"  [WARN missing cache in {label}]: {miss}", flush=True)
    else:
        print(f"  [OK 100% cache hit] {label} (n={len(raw_rows)})", flush=True)
    return miss


def run_method_vec(raw_rows, pools, mode, c_ord, c_rd, ec, lam=0.0, lams_per_row=None, canon_exact=False):
    smis = []
    e1 = []
    kls = []
    evs = []
    for idx, r in enumerate(raw_rows):
        lv = lams_per_row[idx] if lams_per_row is not None else lam
        smi, ranked, kl = select_exact(pools[idx], mode, lam=lv)
        ok1, _, _ = match_exact(ranked, r["true_can"], canon_exact)
        smis.append(smi)
        e1.append(ok1)
        kls.append(kl)
        evs.append(eval_smi(r["product"], r["tgt"], smi, c_ord, c_rd, ec))
    return {"smis": smis, "e1": np.array(e1, dtype=bool), "kl": np.array(kls, dtype=np.float64), "evs": evs}


def summarize_vec(vec):
    n = len(vec["evs"])
    evs = vec["evs"]
    sas = [e["sa"] for e in evs if e["sa"] is not None]
    return {
        "n": n,
        "kl_mean": round(float(np.mean(vec["kl"])), 4),
        "exact1": round(100.0 * float(np.mean(vec["e1"])), 2),
        "sv": round(100.0 * float(np.mean([e["sv"] for e in evs])), 2),
        "idhack": round(100.0 * float(np.mean([e["ih"] for e in evs])), 2),
        "gt1": round(100.0 * float(np.mean([e["nt_gt1"] for e in evs])), 2),
        "mit1": round(100.0 * float(np.mean([e["nt_mit1"] for e in evs])), 2),
        "ord1": round(100.0 * float(np.mean([e["nt_ord1"] for e in evs])), 2),
        "ho1": round(100.0 * float(np.mean([e["nt_ho1"] for e in evs])), 2),
        "s4_1": round(100.0 * float(np.mean([e["nt_s4_1"] for e in evs])), 2),
        "h6_1": round(100.0 * float(np.mean([e["nt_h6_1"] for e in evs])), 2),
        "all3": round(100.0 * float(np.mean([e["nt_all3"] for e in evs])), 2),
        "all4": round(100.0 * float(np.mean([e["nt_all4"] for e in evs])), 2),
        "rxnm": round(float(np.mean([e["rxnm"] for e in evs])), 4),
        "sa_mean": round(float(np.mean(sas)), 3) if sas else None,
        "sa_n": len(sas),
    }


def four_way_interaction(v_ord_g, v_ord_k, v_sa_g, v_sa_k, rng):
    """Exact I = (G_SA - K_SA) - (G_ORD - K_ORD) with 4-way paired bootstrap 95% CI."""
    res = {}
    n = len(v_ord_g["evs"])
    metrics = [
        ("exact1", lambda v: v["e1"].astype(np.float64), 100.0),
        ("gt1", lambda v: np.array([e["nt_gt1"] for e in v["evs"]], dtype=np.float64), 100.0),
        ("sv", lambda v: np.array([e["sv"] for e in v["evs"]], dtype=np.float64), 100.0),
        ("rxnm", lambda v: np.array([e["rxnm"] for e in v["evs"]], dtype=np.float64), 1.0),
    ]
    for mname, fn, scale in metrics:
        og, ok, sg, sk = fn(v_ord_g), fn(v_ord_k), fn(v_sa_g), fn(v_sa_k)
        d_ord = scale * (og - ok)
        d_sa = scale * (sg - sk)
        I_vec = d_sa - d_ord
        pt_ord = float(np.mean(d_ord))
        pt_sa = float(np.mean(d_sa))
        pt_I = float(np.mean(I_vec))
        idx = rng.integers(0, n, size=(B_BOOT, n))
        boot_I = np.mean(I_vec[idx], axis=1)
        lo, hi = np.percentile(boot_I, [2.5, 97.5])
        p_two = float(np.mean(np.abs(boot_I - pt_I) >= abs(pt_I)))
        # Exact paired test on G_SA vs K_SA and G_ORD vs K_ORD
        if mname == "rxnm":
            diff_sa = sg - sk
            diff_ord = og - ok
            p_sa = float(wilcoxon(diff_sa).pvalue) if np.any(diff_sa != 0) else 1.0
            p_ord = float(wilcoxon(diff_ord).pvalue) if np.any(diff_ord != 0) else 1.0
            extra_sa = {"p_wilcoxon": p_sa}
            extra_ord = {"p_wilcoxon": p_ord}
        else:
            st_sa = paired_bin_stats(sk, sg)
            st_ord = paired_bin_stats(ok, og)
            extra_sa = {"b_01": st_sa["b_01"], "c_10": st_sa["c_10"], "p_mcnemar": st_sa["p_raw"], "ci95": st_sa["ci95_pt"]}
            extra_ord = {"b_01": st_ord["b_01"], "c_10": st_ord["c_10"], "p_mcnemar": st_ord["p_raw"], "ci95": st_ord["ci95_pt"]}
        res[mname] = {
            "g_minus_k_ord": round(pt_ord, 4 if scale == 1.0 else 2),
            "g_minus_k_sa": round(pt_sa, 4 if scale == 1.0 else 2),
            "I": round(pt_I, 4 if scale == 1.0 else 2),
            "I_ci95": [round(float(lo), 4 if scale == 1.0 else 2), round(float(hi), 4 if scale == 1.0 else 2)],
            "I_p_boot_two": round(p_two, 6),
            "I_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "ord_paired": extra_ord,
            "sa_paired": extra_sa,
        }
    # SAscore (subset-mean bootstrap omitting None, AND complete-case 4-way paired bootstrap)
    sa_og = np.array([np.nan if e["sa"] is None else float(e["sa"]) for e in v_ord_g["evs"]])
    sa_ok = np.array([np.nan if e["sa"] is None else float(e["sa"]) for e in v_ord_k["evs"]])
    sa_sg = np.array([np.nan if e["sa"] is None else float(e["sa"]) for e in v_sa_g["evs"]])
    sa_sk = np.array([np.nan if e["sa"] is None else float(e["sa"]) for e in v_sa_k["evs"]])
    # 1. Exact Table-14 marginal mean difference
    pt_ord_sa = float(np.nanmean(sa_og) - np.nanmean(sa_ok))
    pt_sa_sa = float(np.nanmean(sa_sg) - np.nanmean(sa_sk))
    pt_I_marg = pt_sa_sa - pt_ord_sa
    # 2. Complete-case 4-way paired
    cc = (~np.isnan(sa_og)) & (~np.isnan(sa_ok)) & (~np.isnan(sa_sg)) & (~np.isnan(sa_sk))
    I_cc = (sa_sg[cc] - sa_sk[cc]) - (sa_og[cc] - sa_ok[cc])
    pt_I_cc = float(np.mean(I_cc))
    idx_cc = rng.integers(0, int(np.sum(cc)), size=(B_BOOT, int(np.sum(cc))))
    boot_cc = np.mean(I_cc[idx_cc], axis=1)
    lo_cc, hi_cc = np.percentile(boot_cc, [2.5, 97.5])
    # 3. Full-n nanmean bootstrap
    idx_all = rng.integers(0, n, size=(B_BOOT, n))
    boot_marg = (
        (np.nanmean(sa_sg[idx_all], axis=1) - np.nanmean(sa_sk[idx_all], axis=1))
        - (np.nanmean(sa_og[idx_all], axis=1) - np.nanmean(sa_ok[idx_all], axis=1))
    )
    lo_m, hi_m = np.percentile(boot_marg, [2.5, 97.5])
    p_m = float(np.mean(np.abs(boot_marg - pt_I_marg) >= abs(pt_I_marg)))
    res["sascore"] = {
        "g_minus_k_ord_marg": round(pt_ord_sa, 3),
        "g_minus_k_sa_marg": round(pt_sa_sa, 3),
        "I_marg": round(pt_I_marg, 3),
        "I_marg_ci95": [round(float(lo_m), 3), round(float(hi_m), 3)],
        "I_marg_p_boot_two": round(p_m, 6),
        "I_marg_excludes_zero": bool(lo_m > 0.0 or hi_m < 0.0),
        "cc_n": int(np.sum(cc)),
        "I_cc": round(pt_I_cc, 3),
        "I_cc_ci95": [round(float(lo_cc), 3), round(float(hi_cc), 3)],
        "I_cc_excludes_zero": bool(lo_cc > 0.0 or hi_cc < 0.0),
    }
    return res


def run_paired_audit(label, raw_rows, v_ref, v_trt, keys, rng, prefix="nt_"):
    """Full Table-2/12 style paired audit with Holm correction + diff-of-diffs vs single/joint ref."""
    same_cnt = sum(1 for a, b in zip(v_ref["smis"], v_trt["smis"]) if a == b)
    out = {
        "label": label,
        "n": len(raw_rows),
        "unchanged_n": same_cnt,
        "unchanged_pct": round(100.0 * same_cnt / len(raw_rows), 2),
        "changed_n": len(raw_rows) - same_cnt,
        "metrics": {},
        "diff_of_diffs": {},
    }
    vecs_ref, vecs_trt = {}, {}
    p_raws = []
    m_order = []
    for k in keys:
        if k == "exact1":
            ra, tb = v_ref["e1"], v_trt["e1"]
        elif k in ("sv", "ih"):
            ra = np.array([e[k] for e in v_ref["evs"]], dtype=bool)
            tb = np.array([e[k] for e in v_trt["evs"]], dtype=bool)
        else:
            fld = f"{prefix}{k}" if prefix else k
            ra = np.array([e[fld] for e in v_ref["evs"]], dtype=bool)
            tb = np.array([e[fld] for e in v_trt["evs"]], dtype=bool)
        vecs_ref[k], vecs_trt[k] = ra, tb
        st = paired_bin_stats(ra, tb)
        out["metrics"][k] = st
        p_raws.append(st["p_raw"])
        m_order.append(k)
    p_dict = {k: out["metrics"][k]["p_raw"] for k in m_order}
    p_holms = holm_bonferroni(p_dict)
    for k in m_order:
        out["metrics"][k]["p_holm"] = float(p_holms[k])
    # Diff-of-diffs bootstrap (same-split single & joint vs diff-source / non-guidance)
    pairs = [
        ("ho1", "ord1"), ("ho1", "mit1"), ("ho1", "gt1"),
        ("s4_1", "ord1"), ("s4_1", "mit1"), ("s4_1", "gt1"),
        ("h6_1", "ord1"), ("h6_1", "mit1"), ("h6_1", "gt1"),
        ("s4_1", "h6_1"), ("ord1", "s4_1"), ("ord1", "ho1"),
        ("mit1", "s4_1"), ("gt1", "s4_1"), ("gt1", "ho1"),
    ]
    for ka, kb in pairs:
        if ka in vecs_ref and kb in vecs_ref:
            out["diff_of_diffs"][f"{ka}_minus_{kb}"] = diff_of_diffs_boot(
                vecs_ref[ka], vecs_trt[ka], vecs_ref[kb], vecs_trt[kb], rng
            )
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    summary = {"exp_id": "EXP-22", "seed": SEED, "B_boot": B_BOOT}

    # --- Load both frozen datasets ---
    print("[EXP-22] Loading rpf_512 and rpf_ood666...", flush=True)
    r512, ord512, rd512, cfg512 = load_and_enrich_dataset("rpf_512")
    ec512 = make_eval_caches("rpf_512", cfg512)
    rood, ordood, rdood, cfgood = load_and_enrich_dataset("rpf_ood666")
    ecood = make_eval_caches("rpf_ood666", cfgood)

    assert len(r512) == 512 and len(rood) == 666
    ids_512 = {r["cache_index"] for r in r512}
    ids_ood = {r["cache_index"] for r in rood}
    overlap_ids = sorted(ids_512 & ids_ood)
    disjoint_ids = sorted(ids_ood - ids_512)
    print(f"[EXP-22] combined512={len(ids_512)}, ood666={len(ids_ood)}, overlap={len(overlap_ids)}, disjoint={len(disjoint_ids)}", flush=True)
    assert len(overlap_ids) == 73 and len(disjoint_ids) == 593
    summary["split_accounting"] = {
        "combined512": len(ids_512),
        "ood666": len(ids_ood),
        "overlap": len(overlap_ids),
        "disjoint_ood": len(disjoint_ids),
    }

    # Pre-build pools
    def make_pools(rows, rkey, use_ig):
        return [build_pool_stats(r["candidates"], lambda c, k=rkey: c[k], use_ig=use_ig) for r in rows]

    p512_w_noig = make_pools(r512, "r_w50k", False)
    p512_ord_ig = make_pools(r512, "r_ord", True)
    p512_ordsa_ig = make_pools(r512, "r_ord_sa", True)
    p512_ens_ig = make_pools(r512, "r_ens", True)

    pood_w_noig = make_pools(rood, "r_w50k", False)
    pood_ord_ig = make_pools(rood, "r_ord", True)
    pood_ordsa_ig = make_pools(rood, "r_ord_sa", True)
    pood_ens_ig = make_pools(rood, "r_ens", True)

    # =================== 1. W1 + W3 ON RPF-OOD666 (n=666) ===================
    print("[EXP-22] Computing W1 & W3 on RPF-OOD666 (n=666)...", flush=True)
    ood_ung = run_method_vec(rood, pood_w_noig, "freq", ordood, rdood, ecood)
    ood_wgr = run_method_vec(rood, pood_w_noig, "argmax", ordood, rdood, ecood)
    m_u = check_cache_coverage(rood, ood_ung["smis"], ordood, rdood, ecood, "ood666_unguided")
    m_g = check_cache_coverage(rood, ood_wgr["smis"], ordood, rdood, ecood, "ood666_w50k_greedy")

    audit_keys_ood = ["ho1", "s4_1", "h6_1", "ord1", "mit1", "gt1", "exact1", "sv"]
    w1_ood_nt = run_paired_audit("OOD666 W50k Greedy vs Voting (NonTriv)", rood, ood_ung, ood_wgr, audit_keys_ood, rng, prefix="nt_")
    w1_ood_raw = run_paired_audit("OOD666 W50k Greedy vs Voting (raw)", rood, ood_ung, ood_wgr, audit_keys_ood, rng, prefix="")
    w1_ood_nt["cache_missing_ref"] = m_u
    w1_ood_nt["cache_missing_trt"] = m_g

    # Verify exact reproduction of published HO1/ORD1/MIT1/GT1/E1/SV
    print("  [check OOD666 NonTriv]", {k: (w1_ood_nt["metrics"][k]["b_01"], w1_ood_nt["metrics"][k]["c_10"], w1_ood_nt["metrics"][k]["delta_pt"]) for k in audit_keys_ood}, flush=True)

    w3_ood = {
        "ho1_x_e1_lost_nt": crosstab_2x2([e["nt_ho1"] for e in ood_ung["evs"]], [e["nt_ho1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
        "s4_1_x_e1_lost_nt": crosstab_2x2([e["nt_s4_1"] for e in ood_ung["evs"]], [e["nt_s4_1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
        "h6_1_x_e1_lost_nt": crosstab_2x2([e["nt_h6_1"] for e in ood_ung["evs"]], [e["nt_h6_1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
        "gt1_x_e1_lost_nt": crosstab_2x2([e["nt_gt1"] for e in ood_ung["evs"]], [e["nt_gt1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
        "ho1_x_e1_lost_raw": crosstab_2x2([e["ho1"] for e in ood_ung["evs"]], [e["ho1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
        "s4_1_x_e1_lost_raw": crosstab_2x2([e["s4_1"] for e in ood_ung["evs"]], [e["s4_1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
        "h6_1_x_e1_lost_raw": crosstab_2x2([e["h6_1"] for e in ood_ung["evs"]], [e["h6_1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"]),
    }

    # =================== 2. W1 + W3 ON RPF-512 (s42, n=512) ===================
    print("[EXP-22] Computing W1 & W3 on RPF-512 (s42, n=512)...", flush=True)
    r512_ung = run_method_vec(r512, p512_w_noig, "freq", ord512, rd512, ec512)
    r512_wgr = run_method_vec(r512, p512_w_noig, "argmax", ord512, rd512, ec512)
    r512_ogr = run_method_vec(r512, p512_ord_ig, "argmax", ord512, rd512, ec512)
    check_cache_coverage(r512, r512_ung["smis"], ord512, rd512, ec512, "rpf512_unguided")
    check_cache_coverage(r512, r512_wgr["smis"], ord512, rd512, ec512, "rpf512_w50k_greedy")
    check_cache_coverage(r512, r512_ogr["smis"], ord512, rd512, ec512, "rpf512_ord_greedy_ig")

    w1_512_w_raw = run_paired_audit("RPF-512 W50k Greedy vs Voting (raw)", r512, r512_ung, r512_wgr, audit_keys_ood + ["ih"], rng, prefix="")
    w1_512_w_nt = run_paired_audit("RPF-512 W50k Greedy vs Voting (NonTriv)", r512, r512_ung, r512_wgr, audit_keys_ood + ["ih"], rng, prefix="nt_")
    w1_512_o_nt = run_paired_audit("RPF-512 ORD Greedy+IG vs Voting (NonTriv)", r512, r512_ung, r512_ogr, audit_keys_ood + ["ih"], rng, prefix="nt_")
    w1_512_o_raw = run_paired_audit("RPF-512 ORD Greedy+IG vs Voting (raw)", r512, r512_ung, r512_ogr, audit_keys_ood + ["ih"], rng, prefix="")

    print("  [check RPF-512 W50k raw]", {k: (w1_512_w_raw["metrics"][k]["b_01"], w1_512_w_raw["metrics"][k]["c_10"], w1_512_w_raw["metrics"][k]["delta_pt"]) for k in audit_keys_ood}, flush=True)
    print("  [check RPF-512 ORD+IG NT]", {k: (w1_512_o_nt["metrics"][k]["b_01"], w1_512_o_nt["metrics"][k]["c_10"], w1_512_o_nt["metrics"][k]["delta_pt"]) for k in audit_keys_ood}, flush=True)

    w3_512 = {
        "w50k_s4_1_x_e1_lost_raw": crosstab_2x2([e["s4_1"] for e in r512_ung["evs"]], [e["s4_1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"]),
        "w50k_h6_1_x_e1_lost_raw": crosstab_2x2([e["h6_1"] for e in r512_ung["evs"]], [e["h6_1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"]),
        "w50k_ho1_x_e1_lost_raw": crosstab_2x2([e["ho1"] for e in r512_ung["evs"]], [e["ho1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"]),
        "w50k_ho1_x_e1_lost_nt": crosstab_2x2([e["nt_ho1"] for e in r512_ung["evs"]], [e["nt_ho1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"]),
        "ord_ord1_x_e1_lost_nt": crosstab_2x2([e["nt_ord1"] for e in r512_ung["evs"]], [e["nt_ord1"] for e in r512_ogr["evs"]], r512_ung["e1"], r512_ogr["e1"]),
        "ord_gt1_x_e1_lost_nt": crosstab_2x2([e["nt_gt1"] for e in r512_ung["evs"]], [e["nt_gt1"] for e in r512_ogr["evs"]], r512_ung["e1"], r512_ogr["e1"]),
    }

    summary["W1"] = {
        "ood666_w50k_nontriv": w1_ood_nt,
        "ood666_w50k_raw": w1_ood_raw,
        "rpf512_w50k_raw": w1_512_w_raw,
        "rpf512_w50k_nontriv": w1_512_w_nt,
        "rpf512_ord_ig_nontriv": w1_512_o_nt,
        "rpf512_ord_ig_raw": w1_512_o_raw,
    }
    summary["W3"] = {
        "ood666": w3_ood,
        "rpf512": w3_512,
    }

    # =================== 3. W2: TABLE 14 4-WAY BOOTSTRAP ===================
    print("[EXP-22] Computing W2 Table 14 4-way paired bootstrap CIs...", flush=True)
    def oof_lams(pools, delta):
        n = len(pools)
        fids = [i % 5 for i in range(n)]
        fl = {}
        for f in range(5):
            fl[f] = solve_global_lam_for_mean_kl([pools[i] for i in range(n) if fids[i] != f], delta)
        return [fl[fids[i]] for i in range(n)], fl

    l512_ord20, fl512_ord20 = oof_lams(p512_ord_ig, 0.20)
    l512_sa20, fl512_sa20 = oof_lams(p512_ordsa_ig, 0.20)
    lood_ord20, flood_ord20 = oof_lams(pood_ord_ig, 0.20)
    lood_sa20, flood_sa20 = oof_lams(pood_ordsa_ig, 0.20)

    v512_og = run_method_vec(r512, p512_ord_ig, "argmax", ord512, rd512, ec512)
    v512_ok = run_method_vec(r512, p512_ord_ig, "is", ord512, rd512, ec512, lams_per_row=l512_ord20)
    v512_sg = run_method_vec(r512, p512_ordsa_ig, "argmax", ord512, rd512, ec512)
    v512_sk = run_method_vec(r512, p512_ordsa_ig, "is", ord512, rd512, ec512, lams_per_row=l512_sa20)
    for lbl, vv in [("512_og", v512_og), ("512_ok", v512_ok), ("512_sg", v512_sg), ("512_sk", v512_sk)]:
        check_cache_coverage(r512, vv["smis"], ord512, rd512, ec512, lbl)

    vood_og = run_method_vec(rood, pood_ord_ig, "argmax", ordood, rdood, ecood)
    vood_ok = run_method_vec(rood, pood_ord_ig, "is", ordood, rdood, ecood, lams_per_row=lood_ord20)
    vood_sg = run_method_vec(rood, pood_ordsa_ig, "argmax", ordood, rdood, ecood)
    vood_sk = run_method_vec(rood, pood_ordsa_ig, "is", ordood, rdood, ecood, lams_per_row=lood_sa20)
    for lbl, vv in [("ood_og", vood_og), ("ood_ok", vood_ok), ("ood_sg", vood_sg), ("ood_sk", vood_sk)]:
        check_cache_coverage(rood, vv["smis"], ordood, rdood, ecood, lbl)

    w2_512 = {
        "summaries": {"ord_greedy": summarize_vec(v512_og), "ord_kbt20": summarize_vec(v512_ok), "sa_greedy": summarize_vec(v512_sg), "sa_kbt20": summarize_vec(v512_sk)},
        "interaction": four_way_interaction(v512_og, v512_ok, v512_sg, v512_sk, rng),
    }
    w2_ood = {
        "summaries": {"ord_greedy": summarize_vec(vood_og), "ord_kbt20": summarize_vec(vood_ok), "sa_greedy": summarize_vec(vood_sg), "sa_kbt20": summarize_vec(vood_sk)},
        "interaction": four_way_interaction(vood_og, vood_ok, vood_sg, vood_sk, rng),
    }
    print("  [check W2 RPF-512 I]", {k: (w2_512["interaction"][k].get("I", w2_512["interaction"][k].get("I_marg")), w2_512["interaction"][k].get("I_ci95", w2_512["interaction"][k].get("I_marg_ci95"))) for k in w2_512["interaction"]}, flush=True)
    print("  [check W2 OOD666  I]", {k: (w2_ood["interaction"][k].get("I", w2_ood["interaction"][k].get("I_marg")), w2_ood["interaction"][k].get("I_ci95", w2_ood["interaction"][k].get("I_marg_ci95"))) for k in w2_ood["interaction"]}, flush=True)
    summary["W2"] = {"rpf512_s42": w2_512, "rpf_ood666": w2_ood}

    # =================== 4. W4: DISJOINT n=593 OOD SUBSET ===================
    print("[EXP-22] Computing W4 strictly disjoint n=593 RPF-OOD666 subset...", flush=True)
    dis_idx = [i for i, r in enumerate(rood) if r["cache_index"] not in ids_512]
    assert len(dis_idx) == 593
    rdis = [rood[i] for i in dis_idx]
    pdis_w_noig = [pood_w_noig[i] for i in dis_idx]
    pdis_ens_ig = [pood_ens_ig[i] for i in dis_idx]
    pdis_ord_ig = [pood_ord_ig[i] for i in dis_idx]
    pdis_ordsa_ig = [pood_ordsa_ig[i] for i in dis_idx]

    # (a) Cross-dataset zero-overlap calibration: lambda_bar calibrated ONLY on combined512 (RPF-512)
    lam_512_d15 = solve_global_lam_for_mean_kl(p512_ens_ig, 0.15)
    lam_512_d20 = solve_global_lam_for_mean_kl(p512_ens_ig, 0.20)
    lam_512_ord20 = solve_global_lam_for_mean_kl(p512_ord_ig, 0.20)
    lam_512_sa20 = solve_global_lam_for_mean_kl(p512_ordsa_ig, 0.20)
    # (b) In-split 5-fold OOF on the 593 disjoint targets
    ldis_oof15, fldis_oof15 = oof_lams(pdis_ens_ig, 0.15)
    ldis_oof20, fldis_oof20 = oof_lams(pdis_ens_ig, 0.20)
    ldis_ord20, _ = oof_lams(pdis_ord_ig, 0.20)
    ldis_sa20, _ = oof_lams(pdis_ordsa_ig, 0.20)

    # Full Table 3 Ens+IG re-evaluation on n=593
    vdis_ung = run_method_vec(rdis, pdis_ens_ig, "freq", ordood, rdood, ecood)  # Note: unguided raw (no IG) below
    vdis_ung_raw = run_method_vec(rdis, pdis_w_noig, "freq", ordood, rdood, ecood)
    vdis_l2 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=2.0)
    vdis_l3 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=3.0)
    vdis_l5 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=5.0)
    vdis_gr = run_method_vec(rdis, pdis_ens_ig, "argmax", ordood, rdood, ecood)
    vdis_tr15 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=lam_512_d15)
    vdis_tr20 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=lam_512_d20)
    vdis_oof15 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lams_per_row=ldis_oof15)
    vdis_oof20 = run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lams_per_row=ldis_oof20)

    for lbl, vv in [("dis_ung_raw", vdis_ung_raw), ("dis_tr15", vdis_tr15), ("dis_oof15", vdis_oof15), ("dis_gr", vdis_gr)]:
        check_cache_coverage(rdis, vv["smis"], ordood, rdood, ecood, lbl)

    def ni_pack(v_ref, v_trt):
        e1_st = paired_bin_stats(v_ref["e1"], v_trt["e1"])
        gt_st = paired_bin_stats([e["nt_gt1"] for e in v_ref["evs"]], [e["nt_gt1"] for e in v_trt["evs"]])
        mit_st = paired_bin_stats([e["nt_mit1"] for e in v_ref["evs"]], [e["nt_mit1"] for e in v_trt["evs"]])
        sv_st = paired_bin_stats([e["sv"] for e in v_ref["evs"]], [e["sv"] for e in v_trt["evs"]])
        rx_diff = np.array([e["rxnm"] for e in v_trt["evs"]]) - np.array([e["rxnm"] for e in v_ref["evs"]])
        return {
            "exact1": e1_st,
            "p_ni_m30": round(paired_ni_p(v_ref["e1"], v_trt["e1"], 3.0), 6),
            "p_ni_m35": round(paired_ni_p(v_ref["e1"], v_trt["e1"], 3.5), 6),
            "p_ni_m40": round(paired_ni_p(v_ref["e1"], v_trt["e1"], 4.0), 6),
            "gt1": gt_st,
            "mit1": mit_st,
            "sv": sv_st,
            "rxnm_delta": round(float(np.mean(rx_diff)), 4),
            "rxnm_p_wilcoxon": float(wilcoxon(rx_diff).pvalue) if np.any(rx_diff != 0) else 1.0,
        }

    # W1 + W3 on disjoint n=593
    vdis_wgr = run_method_vec(rdis, pdis_w_noig, "argmax", ordood, rdood, ecood)
    w1_dis_nt = run_paired_audit("OOD593 disjoint W50k Greedy vs Voting (NonTriv)", rdis, vdis_ung_raw, vdis_wgr, audit_keys_ood, rng, prefix="nt_")
    w3_dis = {
        "ho1_x_e1_lost_nt": crosstab_2x2([e["nt_ho1"] for e in vdis_ung_raw["evs"]], [e["nt_ho1"] for e in vdis_wgr["evs"]], vdis_ung_raw["e1"], vdis_wgr["e1"]),
        "s4_1_x_e1_lost_nt": crosstab_2x2([e["nt_s4_1"] for e in vdis_ung_raw["evs"]], [e["nt_s4_1"] for e in vdis_wgr["evs"]], vdis_ung_raw["e1"], vdis_wgr["e1"]),
        "h6_1_x_e1_lost_nt": crosstab_2x2([e["nt_h6_1"] for e in vdis_ung_raw["evs"]], [e["nt_h6_1"] for e in vdis_wgr["evs"]], vdis_ung_raw["e1"], vdis_wgr["e1"]),
    }

    # W2 on disjoint n=593 (both OOF and RPF-512 transfer lambda_bar!)
    vdis_og = run_method_vec(rdis, pdis_ord_ig, "argmax", ordood, rdood, ecood)
    vdis_ok = run_method_vec(rdis, pdis_ord_ig, "is", ordood, rdood, ecood, lams_per_row=ldis_ord20)
    vdis_sg = run_method_vec(rdis, pdis_ordsa_ig, "argmax", ordood, rdood, ecood)
    vdis_sk = run_method_vec(rdis, pdis_ordsa_ig, "is", ordood, rdood, ecood, lams_per_row=ldis_sa20)
    vdis_ok_tr = run_method_vec(rdis, pdis_ord_ig, "is", ordood, rdood, ecood, lam=lam_512_ord20)
    vdis_sk_tr = run_method_vec(rdis, pdis_ordsa_ig, "is", ordood, rdood, ecood, lam=lam_512_sa20)

    # KL dispersion on n=593 for transfer delta=0.15
    kls_tr15 = vdis_tr15["kl"]
    kl_disp_tr15 = {
        "mean": round(float(np.mean(kls_tr15)), 4),
        "median": round(float(np.median(kls_tr15)), 4),
        "p90": round(float(np.percentile(kls_tr15, 90)), 4),
        "max": round(float(np.max(kls_tr15)), 4),
        "pct_gt_015": round(100.0 * float(np.mean(kls_tr15 > 0.15)), 1),
    }

    # Also check mode-flip rates on n=593 prior-correct p0>0.7545 & p0>0.5
    n754, fl754_tr15, fl754_gr = 0, 0, 0
    n50, fl50_tr15, fl50_gr = 0, 0, 0
    for idx in range(len(rdis)):
        st = pdis_ens_ig[idx]
        if st is None or not vdis_ung["e1"][idx]:
            continue
        p0_top = float(np.max(st["p0"]))
        if p0_top > 0.5:
            n50 += 1
            if not vdis_tr15["e1"][idx]:
                fl50_tr15 += 1
            if not vdis_gr["e1"][idx]:
                fl50_gr += 1
        if p0_top > 0.7545:
            n754 += 1
            if not vdis_tr15["e1"][idx]:
                fl754_tr15 += 1
            if not vdis_gr["e1"][idx]:
                fl754_gr += 1

    # Also check transfer delta=0.15 using unguided+IG baseline? Wait: Table 3 uses unguided raw (no IG).
    summary["W4_disjoint_593"] = {
        "n": 593,
        "rpf512_calibrated_lams": {
            "ens_d015": round(lam_512_d15, 4),
            "ens_d020": round(lam_512_d20, 4),
            "ord_d020": round(lam_512_ord20, 4),
            "ordsa_d020": round(lam_512_sa20, 4),
        },
        "ood593_oof_lams": {
            "ens_d015_mean": round(float(np.mean(list(fldis_oof15.values()))), 4),
            "ens_d015_std": round(float(np.std(list(fldis_oof15.values()))), 4),
            "ens_d020_mean": round(float(np.mean(list(fldis_oof20.values()))), 4),
            "ens_d020_std": round(float(np.std(list(fldis_oof20.values()))), 4),
        },
        "table3_ens_ig": {
            "unguided_raw": summarize_vec(vdis_ung_raw),
            "fixed_lam2": summarize_vec(vdis_l2),
            "fixed_lam3": summarize_vec(vdis_l3),
            "fixed_lam5": summarize_vec(vdis_l5),
            "greedy_arg_ig": summarize_vec(vdis_gr),
            "kbt_g_d015_transfer_from_rpf512": summarize_vec(vdis_tr15),
            "kbt_g_d020_transfer_from_rpf512": summarize_vec(vdis_tr20),
            "kbt_g_d015_oof593": summarize_vec(vdis_oof15),
            "kbt_g_d020_oof593": summarize_vec(vdis_oof20),
        },
        "paired_vs_unguided_raw": {
            "kbt_g_d015_transfer": ni_pack(vdis_ung_raw, vdis_tr15),
            "kbt_g_d020_transfer": ni_pack(vdis_ung_raw, vdis_tr20),
            "kbt_g_d015_oof593": ni_pack(vdis_ung_raw, vdis_oof15),
            "greedy_arg_ig": ni_pack(vdis_ung_raw, vdis_gr),
        },
        "kl_dispersion_transfer_d015": kl_disp_tr15,
        "mode_flips_transfer_d015_ig_prior": {
            "p0_gt_07545": {"n": n754, "kbt_tr15_flips": fl754_tr15, "greedy_flips": fl754_gr},
            "p0_gt_05": {"n": n50, "kbt_tr15_flips": fl50_tr15, "greedy_flips": fl50_gr},
        },
        "w1_paired_audit_nontriv": w1_dis_nt,
        "w3_crosstab": w3_dis,
        "w2_interaction_oof": four_way_interaction(vdis_og, vdis_ok, vdis_sg, vdis_sk, rng),
        "w2_interaction_transfer": four_way_interaction(vdis_og, vdis_ok_tr, vdis_sg, vdis_sk_tr, rng),
    }

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT / "round27_exp22_server_closure_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[EXP-22] DONE in {summary['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
