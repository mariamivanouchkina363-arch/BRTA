"""EXP-17b: Zero-GPU Remote Per-Sample Audit Script for Reviewer Response (2026-12-08).

Runs 100% on CPU (< 60s) using frozen caches using the immutable
frozen candidate pools and evaluator caches from R14/R16/R17/R18/R19/R21.
Zero model retraining, zero GPU calls, zero writes to historical caches.

Audits three reviewer-requested per-sample questions:
  1. [P0-1] Global KL budget vs. per-product Theorem 1(c) mode protection across
     all 5 evaluation settings (RPF-512, RetroBridge-512, RPF-OOD666, RT5v2-512,
     GT4SD-512): per-product D_y distribution (mean/median/p75/p90/p95/max,
     % exceeding delta), exact actual flip counts of prior-correct modes
     (all / p0>0.5 / p0>0.754) under KBT-global vs KBT-local vs Greedy, and
     deterministic lambda-margin protection coverage.
  2. [P1-2] Multi-reference sensitivity analysis for Theorem 3(b) residual error
     covariance on the exact n=1,859 non-trivial RPF-512 pairs using:
       (a) IBM GT4SD Top-1 (baseline reference),
       (b) 100% unsupervised RXNMapper >= 0.70 (binary),
       (c) 100% unsupervised RXNMapper continuous score,
       (d) patent Exact-Match indicator, and
       (e) reference-free raw pairwise covariance, Pearson r, and Cohen's kappa.
  3. [P1-1] Complete pairwise McNemar/Wilcoxon tests between consecutive ablation
     stages (A->B->C1/C2->F, D->F, E->F), ORD-free (GT4SD & MIT) paired tests,
     and RetroBridge kl_p90 + w50k_kbt_global check.

Usage on remote server:
  python scripts/round22_exp17b_remote_audit.py
Output:
  $BRTA_OUTPUT_DIR/round22_exp17b_remote_audit_summary.json
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from mt_forward.smi_utils import canonical_lenient  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input  # noqa: E402
from round15_phase_a2_external_eval import holm_bonferroni, load_cache  # noqa: E402
from round17_phase_b1_ood666 import A2_CACHE, B0_CACHE, OUT  # noqa: E402
from round18_phase_b1_cross_backbone import canon_reactant_for_exact  # noqa: E402
from round19_kbt_adaptive_tilting import (  # noqa: E402
    R19_CACHE,
    build_pool_stats,
    load_and_enrich_dataset,
    load_merged_cache,
    max_achievable_kl,
    rank_from_q,
    solve_global_lam_for_mean_kl,
    solve_kbt_local,
    tilted_probs_and_stats,
)


def cohens_kappa_bin(a: np.ndarray, b: np.ndarray) -> float:
    pa = float(np.mean(a == b))
    p1 = float(np.mean(a)) * float(np.mean(b))
    p0 = float(np.mean(1.0 - a)) * float(np.mean(1.0 - b))
    pe = p1 + p0
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (pa - pe) / (1.0 - pe)


def cov_corr(a: np.ndarray, b: np.ndarray):
    cov = float(np.cov(a, b, ddof=1)[0, 1])
    sd = float(np.std(a, ddof=1) * np.std(b, ddof=1))
    corr = cov / max(sd, 1e-12)
    return {"cov": round(cov, 4), "corr": round(corr, 4)}


def load_retrobridge_rows():
    """Load frozen RetroBridge (EXP-16) 512 x 200 candidate pool and enrich from R21 caches."""
    r21_cache = OUT / "phase_r21_caches"
    r20_cache = OUT / "phase_r20_caches"
    raw_path = OUT / "round21_retrobridge512_n200_raw.jsonl"
    if not raw_path.exists():
        raise FileNotFoundError(f"RetroBridge raw jsonl not found at {raw_path}")

    raw_rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    raw_rows = sorted(list({r["cache_index"]: r for r in raw_rows}.values()), key=lambda r: r["cache_index"])[:512]

    c_w = {}
    for sn in ("s1", "s2", "s3"):
        c_w[sn] = load_merged_cache((
            r21_cache / f"mb_w50k_{sn}.json",
            r20_cache / f"w50k_{sn}.json",
            OUT / f".cache_bon200_canon_{sn}.json",
        ))
    c_ord = load_merged_cache((
        r21_cache / "mb_rt5_ord_bf16.json",
        r20_cache / "rt5_ord_bf16.json",
        B0_CACHE / "rt5_ord_n200_bf16.json",
    ))
    c_rd = load_merged_cache((
        r21_cache / "mb_rdkit.json",
        r20_cache / "rdkit.json",
        B0_CACHE / "rdkit_n200_cand.json",
    ))

    smooth_w = (1.0, 0.80, 0.65, 0.55, 0.45)
    for r in raw_rows:
        prod = r["product"]
        tgt = canonical_lenient(prod)
        r["tgt"] = tgt
        r["true_can"] = r["true_reactants"]
        for c in r["candidates"]:
            smi = c.get("smiles")
            if not smi or tgt is None:
                c["r_w50k"] = 0.0
                c["r_ord"] = 0.0
                c["r_ens"] = 0.0
                c["id_hack"] = False
                continue
            rd = c_rd.get(f"{smi}>>{prod}", {})
            c["id_hack"] = bool(rd.get("id_hack", False))
            inp50 = canonical_then_schwallerize(smi)
            ws = []
            for sn in ("s1", "s2", "s3"):
                cp = c_w[sn].get(inp50, [])[:5]
                sc = 0.0
                for ri, p in enumerate(cp):
                    if p == tgt:
                        sc = smooth_w[ri]
                        break
                ws.append(sc)
            r_w = float(np.mean(ws))
            op = c_ord.get(smi, {}).get("lenient", [])[:5]
            r_o = 0.0
            for ri, p in enumerate(op):
                if p == tgt:
                    r_o = smooth_w[ri]
                    break
            c["r_w50k"] = r_w
            c["r_ord"] = r_o
            c["r_ens"] = 0.5 * (r_w + r_o)

    eval_caches = {
        "gt4sd": load_merged_cache((r21_cache / "mb_gt4sd_sel.json", r20_cache / "gt4sd_sel.json", R19_CACHE / "rpf_512_gt4sd.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json")),
        "rt5_mit": load_merged_cache((r21_cache / "mb_rt5_mit_sel.json", r20_cache / "rt5_mit_sel.json", R19_CACHE / "rpf_512_rt5_mit.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json")),
        "seed4": load_merged_cache((r21_cache / "mb_seed4_sel.json", r20_cache / "seed4_sel.json", R19_CACHE / "rpf_512_seed4.json", B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json")),
        "het6L": load_merged_cache((r21_cache / "mb_het6L_sel.json", r20_cache / "het6L_sel.json", R19_CACHE / "rpf_512_het6L.json", B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json")),
        "rxnmapper": load_merged_cache((r21_cache / "mb_rxnmapper_sel.json", r20_cache / "rxnmapper_sel.json", R19_CACHE / "rpf_512_rxnmapper.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json")),
    }
    return raw_rows, c_ord, c_rd, eval_caches, {"canon_exact": False}


def audit_p01_global_vs_local_mode_protection(ds_name: str, raw_rows, canon_exact: bool):
    """P0-1: Exact per-product KL dispersion & actual mode-flip audit under KBT-global vs KBT-local."""
    pools = [build_pool_stats(r["candidates"], lambda c: c["r_ens"], use_ig=True) for r in raw_rows]
    n_rows = len(raw_rows)
    fold_ids = [i % 5 for i in range(n_rows)]

    # Pre-identify prior mode x0, p0, ground-truth index gt_idx, and minimum KL/lambda to flip x0
    meta_rows = []
    for idx, r in enumerate(raw_rows):
        st = pools[idx]
        if st is None:
            meta_rows.append(None)
            continue
        p0, rv, uniq = st["p0"], st["r"], st["uniq"]
        top0_idx = int(sorted(range(len(uniq)), key=lambda i: (-int(st["counts"][i]), int(st["ranks"][i])))[0])
        tc = r["true_can"]
        gt_idx = None
        if tc is not None:
            for i, smi in enumerate(uniq):
                key = canon_reactant_for_exact(smi) if canon_exact else smi
                if key == tc:
                    gt_idx = i
                    break
        prior_exact = (gt_idx is not None and top0_idx == gt_idx)
        p_mode = float(p0[top0_idx])
        r_mode = float(rv[top0_idx])
        rivals = [j for j in range(len(uniq)) if rv[j] > r_mode + 1e-12]
        if rivals:
            lam_flip = min(
                max(0.0, math.log(max(p_mode, 1e-300) / max(float(p0[j]), 1e-300)) / (float(rv[j]) - r_mode))
                for j in rivals
            )
            _, kl_flip_tilted, _, _, _ = tilted_probs_and_stats(p0, rv, lam_flip)
            # Tight Theorem 1(c) universal lower bound over all rivals j != top0_idx:
            # min_{j != top0} -log(1 - (sqrt(p0) - sqrt(p_j))^2)
            p_rival_max = max((float(p0[j]) for j in range(len(uniq)) if j != top0_idx), default=0.0)
            hell = (math.sqrt(p_mode) - math.sqrt(p_rival_max)) ** 2
            kl_lb_thm1c = -math.log(max(1.0 - hell, 1e-300))
        else:
            lam_flip = float("inf")
            kl_flip_tilted = float("inf")
            kl_lb_thm1c = float("inf")
        d_max, _ = max_achievable_kl(p0, rv)
        meta_rows.append({
            "top0_idx": top0_idx,
            "gt_idx": gt_idx,
            "prior_exact": prior_exact,
            "p_mode": p_mode,
            "r_mode": r_mode,
            "has_higher_reward_rival": bool(rivals),
            "lam_flip": lam_flip,
            "kl_flip_tilted": kl_flip_tilted,
            "kl_lb_thm1c": kl_lb_thm1c,
            "d_max": d_max,
        })

    results = {"n_total": n_rows, "by_delta": {}}
    for delta in (0.10, 0.15, 0.20):
        # 5-fold out-of-fold KBT-global
        fold_lams = {}
        for f in range(5):
            train_pools = [pools[i] for i in range(n_rows) if fold_ids[i] != f]
            fold_lams[f] = solve_global_lam_for_mean_kl(train_pools, delta)
        mean_lam = float(np.mean(list(fold_lams.values())))
        p0_thresh_thm1c = 0.5 * (1.0 + math.sqrt(1.0 - math.exp(-2.0 * delta)))

        kl_g_list = []
        kl_l_list = []
        # Counters for prior-correct modes across subsets:
        # all_exact, highconf (p0>0.5), superconf (p0>p0_thresh_thm1c), highconf_vuln (p0>0.5 & rival exists)
        subsets = ("all_exact", "highconf_p0gt05", "superconf_thm1c", "highconf_vuln")
        cnts = {
            s: {
                "n": 0,
                "flipped_kbt_global": 0,
                "flipped_kbt_local": 0,
                "flipped_greedy": 0,
                "local_kl_le_delta_under_global": 0,
                "local_kl_lt_flip_kl_under_global": 0,
                "protected_by_deterministic_lam_margin": 0,
            }
            for s in subsets
        }
        # Also track ALL products' per-product KL exceeding delta / 2*delta / 3*delta
        n_valid = 0
        n_gt_delta = 0
        n_gt_2delta = 0
        n_gt_3delta = 0
        n_sat_delta = 0

        for idx, st in enumerate(pools):
            mr = meta_rows[idx]
            if st is None or mr is None:
                continue
            n_valid += 1
            lam_f = fold_lams[fold_ids[idx]]
            qg, klg, _, _, _ = tilted_probs_and_stats(st["p0"], st["r"], lam_f)
            smi_g, _, _ = rank_from_q(st, qg, is_inf_limit=False)
            ql, kll, _, _, sat_l = solve_kbt_local(st["p0"], st["r"], delta)
            smi_l, _, _ = rank_from_q(st, ql, is_inf_limit=sat_l)
            q_inf, _, _, _, _ = tilted_probs_and_stats(st["p0"], st["r"], 500.0)
            smi_arg, _, _ = rank_from_q(st, q_inf, is_inf_limit=True)

            kl_g_list.append(klg)
            kl_l_list.append(kll)
            if klg > delta + 1e-9:
                n_gt_delta += 1
            if klg > 2.0 * delta + 1e-9:
                n_gt_2delta += 1
            if klg > 3.0 * delta + 1e-9:
                n_gt_3delta += 1
            if mr["d_max"] <= delta + 1e-9:
                n_sat_delta += 1

            if not mr["prior_exact"]:
                continue

            mode_smi = st["uniq"][mr["top0_idx"]]
            flip_g = (smi_g != mode_smi)
            flip_l = (smi_l != mode_smi)
            flip_arg = (smi_arg != mode_smi)
            det_lam_safe = (mr["lam_flip"] > lam_f + 1e-12)
            kl_safe = (klg < mr["kl_flip_tilted"] - 1e-12)
            kl_le_d = (klg <= delta + 1e-9)

            active_subs = ["all_exact"]
            if mr["p_mode"] > 0.5:
                active_subs.append("highconf_p0gt05")
                if mr["has_higher_reward_rival"]:
                    active_subs.append("highconf_vuln")
            if mr["p_mode"] > p0_thresh_thm1c:
                active_subs.append("superconf_thm1c")

            for s in active_subs:
                c = cnts[s]
                c["n"] += 1
                if flip_g:
                    c["flipped_kbt_global"] += 1
                if flip_l:
                    c["flipped_kbt_local"] += 1
                if flip_arg:
                    c["flipped_greedy"] += 1
                if kl_le_d:
                    c["local_kl_le_delta_under_global"] += 1
                if kl_safe:
                    c["local_kl_lt_flip_kl_under_global"] += 1
                if det_lam_safe:
                    c["protected_by_deterministic_lam_margin"] += 1

        arr_g = np.array(kl_g_list, dtype=np.float64)
        sub_summary = {}
        for s, c in cnts.items():
            nn = c["n"]
            sub_summary[s] = dict(c)
            if nn > 0:
                sub_summary[s]["flip_rate_kbt_global_pct"] = round(100.0 * c["flipped_kbt_global"] / nn, 2)
                sub_summary[s]["flip_rate_kbt_local_pct"] = round(100.0 * c["flipped_kbt_local"] / nn, 2)
                sub_summary[s]["flip_rate_greedy_pct"] = round(100.0 * c["flipped_greedy"] / nn, 2)
                sub_summary[s]["pct_local_kl_le_delta"] = round(100.0 * c["local_kl_le_delta_under_global"] / nn, 2)
                sub_summary[s]["pct_protected_global"] = round(100.0 * (nn - c["flipped_kbt_global"]) / nn, 2)
                sub_summary[s]["pct_protected_local"] = round(100.0 * (nn - c["flipped_kbt_local"]) / nn, 2)

        results["by_delta"][f"{delta:.2f}"] = {
            "mean_lam_bar": round(mean_lam, 4),
            "thm1c_p0_threshold": round(p0_thresh_thm1c, 4),
            "per_product_kl_global": {
                "mean": round(float(np.mean(arr_g)), 4),
                "median": round(float(np.median(arr_g)), 4),
                "p75": round(float(np.percentile(arr_g, 75)), 4),
                "p90": round(float(np.percentile(arr_g, 90)), 4),
                "p95": round(float(np.percentile(arr_g, 95)), 4),
                "max": round(float(np.max(arr_g)), 4),
                "pct_exceeding_delta": round(100.0 * n_gt_delta / max(n_valid, 1), 2),
                "pct_exceeding_2delta": round(100.0 * n_gt_2delta / max(n_valid, 1), 2),
                "pct_exceeding_3delta": round(100.0 * n_gt_3delta / max(n_valid, 1), 2),
                "pct_saturated_dmax_le_delta": round(100.0 * n_sat_delta / max(n_valid, 1), 2),
            },
            "per_product_kl_local_mean": round(float(np.mean(kl_l_list)), 4),
            "mode_protection_audit": sub_summary,
        }
    return results


def audit_p12_multiref_covariance(rpf512_rows, c_ord_512, c_rd_512, eval_caches_512):
    """P1-2: Reference-verifier sensitivity analysis on the exact n=1,859 non-trivial pairs."""
    c_w = {s: load_cache(OUT / f".cache_bon200_canon_{s}.json") for s in ("s1", "s2", "s3")}
    c_gt = eval_caches_512["gt4sd"]
    c_mit = eval_caches_512["rt5_mit"]
    c_s4 = eval_caches_512["seed4"]
    c_h6 = eval_caches_512["het6L"]
    c_rx = eval_caches_512["rxnmapper"]

    vecs = {k: [] for k in ("w50k_maj", "ord1", "s4_1", "h6_1", "gt1", "mit1", "rxnm_cont", "rxnm_ge70", "exact")}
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
            rx = c_rx.get(f"{smi}>>{prod}", {})
            rxc = float(rx["conf"]) if rx.get("ok") else 0.0

            vecs["w50k_maj"].append(w_maj)
            vecs["ord1"].append(o1)
            vecs["s4_1"].append(s4)
            vecs["h6_1"].append(h6)
            vecs["gt1"].append(g1)
            vecs["mit1"].append(m1)
            vecs["rxnm_cont"].append(rxc)
            vecs["rxnm_ge70"].append(1.0 if rxc >= 0.70 else 0.0)
            vecs["exact"].append(ex)

    arr = {k: np.array(v, dtype=np.float64) for k, v in vecs.items()}
    pairs = [
        ("w50k_vs_seed4 (same_split_4L)", "w50k_maj", "s4_1", "same_split"),
        ("w50k_vs_het6L (same_split_6L)", "w50k_maj", "h6_1", "same_split"),
        ("seed4_vs_het6L (same_split)", "s4_1", "h6_1", "same_split"),
        ("ord_vs_mit (shared_pretrain)", "ord1", "mit1", "shared_pretrain"),
        ("w50k_vs_ord (cross_corpus)", "w50k_maj", "ord1", "cross_corpus"),
        ("w50k_vs_mit (cross_corpus)", "w50k_maj", "mit1", "cross_corpus"),
        ("ord_vs_seed4 (cross_corpus)", "ord1", "s4_1", "cross_corpus"),
        ("ord_vs_het6L (cross_corpus)", "ord1", "h6_1", "cross_corpus"),
    ]

    refs = {
        "gt4sd_top1": arr["gt1"],
        "rxnmapper_ge70_unsup": arr["rxnm_ge70"],
        "rxnmapper_continuous_unsup": arr["rxnm_cont"],
        "exact_match_patent": arr["exact"],
    }
    by_ref = {}
    for rname, ref in refs.items():
        tbl = {}
        same_covs, cross_covs = [], []
        for label, a_k, b_k, grp in pairs:
            res = cov_corr(arr[a_k] - ref, arr[b_k] - ref)
            tbl[label] = res
            if grp == "same_split":
                same_covs.append(res["cov"])
            elif grp == "cross_corpus":
                cross_covs.append(res["cov"])
        by_ref[rname] = {
            "pairs": tbl,
            "min_same_split_cov": min(same_covs),
            "max_cross_corpus_cov": max(cross_covs),
            "same_strictly_gt_cross": min(same_covs) > max(cross_covs),
            "ratio_w50k_het6L_over_w50k_ord": round(
                tbl["w50k_vs_het6L (same_split_6L)"]["cov"] / max(tbl["w50k_vs_ord (cross_corpus)"]["cov"], 1e-9), 3
            ),
        }

    # Reference-free direct pairwise covariance, Pearson r, and Cohen's kappa
    ref_free = {}
    for label, a_k, b_k, grp in pairs:
        res = cov_corr(arr[a_k], arr[b_k])
        res["kappa"] = round(cohens_kappa_bin(arr[a_k], arr[b_k]), 4)
        ref_free[label] = res

    return {
        "n_pairs": len(arr["gt1"]),
        "by_reference": by_ref,
        "reference_free_raw_pairwise": ref_free,
    }


def audit_p11_ablation_paired_tests(ds_name: str, raw_rows, c_ord, c_rd, eval_caches, canon_exact: bool):
    """P1-1: Run missing paired McNemar/Wilcoxon tests for ablation stages & ORD-free GT^MIT."""
    n_rows = len(raw_rows)
    fold_ids = [i % 5 for i in range(n_rows)]
    reward_fns = {
        "ens": lambda c: c["r_ens"],
        "ord": lambda c: c["r_ord"],
        "w50k": lambda c: c["r_w50k"],
    }
    pools_ig = {rk: [build_pool_stats(r["candidates"], rfn, use_ig=True) for r in raw_rows] for rk, rfn in reward_fns.items()}
    pools_noig = [build_pool_stats(r["candidates"], lambda c: c["r_ens"], use_ig=False) for r in raw_rows]

    def select_global(rk, delta):
        fold_lams = {
            f: solve_global_lam_for_mean_kl([pools_ig[rk][i] for i in range(n_rows) if fold_ids[i] != f], delta)
            for f in range(5)
        }
        out_m = {}
        for idx, r in enumerate(raw_rows):
            st = pools_ig[rk][idx]
            if st is None:
                out_m[r["cache_index"]] = (None, False, 0.0)
                continue
            q, kl, _, _, _ = tilted_probs_and_stats(st["p0"], st["r"], fold_lams[fold_ids[idx]])
            smi, ranked, _ = rank_from_q(st, q, is_inf_limit=False)
            e1 = (canon_reactant_for_exact(ranked[0]) == r["true_can"]) if (canon_exact and ranked and r["true_can"]) else (bool(ranked) and ranked[0] == r["true_can"])
            out_m[r["cache_index"]] = (smi, e1, kl)
        return out_m, round(float(np.mean(list(fold_lams.values()))), 4)

    def select_fixed(pools_list, lam, is_inf=False):
        out_m = {}
        for idx, r in enumerate(raw_rows):
            st = pools_list[idx]
            if st is None:
                out_m[r["cache_index"]] = (None, False, 0.0)
                continue
            q, kl, _, _, _ = tilted_probs_and_stats(st["p0"], st["r"], 500.0 if is_inf else lam)
            smi, ranked, _ = rank_from_q(st, q, is_inf_limit=is_inf)
            e1 = (canon_reactant_for_exact(ranked[0]) == r["true_can"]) if (canon_exact and ranked and r["true_can"]) else (bool(ranked) and ranked[0] == r["true_can"])
            out_m[r["cache_index"]] = (smi, e1, kl)
        return out_m

    sel = {}
    sel["A_unguided"] = select_fixed(pools_noig, 0.0, False)
    sel["B_unguided_IG"] = select_fixed(pools_ig["ens"], 0.0, False)
    sel["C1_w50k_lam2_IG"] = select_fixed(pools_ig["w50k"], 2.0, False)
    sel["C2_ord_lam2_IG"] = select_fixed(pools_ig["ord"], 2.0, False)
    sel["C1_w50k_kbt_g015"], lam_w50k = select_global("w50k", 0.15)
    sel["C2_ord_kbt_g015"], lam_ord = select_global("ord", 0.15)
    sel["D_ens_arg_IG"] = select_fixed(pools_ig["ens"], 0.0, True)
    sel["E_ens_lam2_IG"] = select_fixed(pools_ig["ens"], 2.0, False)
    sel["F_ens_kbt_g015"], lam_ens = select_global("ens", 0.15)
    sel["F20_ens_kbt_g020"], lam_ens20 = select_global("ens", 0.20)

    c_gt = eval_caches["gt4sd"]
    c_mit = eval_caches["rt5_mit"]
    c_s4 = eval_caches["seed4"]
    c_h6 = eval_caches["het6L"]
    c_rx = eval_caches["rxnmapper"]

    scored = {}
    summary = {}
    for mname, by_ci in sel.items():
        scored[mname] = {}
        rows_eval = []
        missing_gt = 0
        for r in raw_rows:
            ci = r["cache_index"]
            prod, tgt = r["product"], r["tgt"]
            smi, e1, kl = by_ci[ci]
            if not smi or tgt is None:
                row = {"e1": False, "sv": False, "ih": False, "gt1": False, "mit1": False, "gt_mit1": False, "all3": False, "rxnm": 0.0, "kl": kl}
            else:
                rd = c_rd.get(f"{smi}>>{prod}", {})
                ih = bool(rd.get("id_hack", False))
                if smi not in c_gt:
                    missing_gt += 1
                gp = c_gt.get(smi, {}).get("lenient", [])[:1]
                op = c_ord.get(smi, {}).get("lenient", [])[:1]
                mp = c_mit.get(smi, {}).get("lenient", [])[:1]
                gt1 = (not ih) and bool(gp and gp[0] == tgt)
                ord1 = (not ih) and bool(op and op[0] == tgt)
                mit1 = (not ih) and bool(mp and mp[0] == tgt)
                rx = c_rx.get(f"{smi}>>{prod}", {})
                rxc = float(rx["conf"]) if rx.get("ok") else 0.0
                row = {
                    "e1": e1, "sv": bool(rd.get("strict_valid", False)), "ih": ih,
                    "gt1": gt1, "mit1": mit1, "gt_mit1": (gt1 and mit1),
                    "all3": (gt1 and ord1 and mit1), "rxnm": rxc, "kl": kl,
                }
            scored[mname][ci] = row
            rows_eval.append(row)
        n = len(rows_eval)
        summary[mname] = {
            "missing_gt_cache": missing_gt,
            "kl": round(float(np.mean([x["kl"] for x in rows_eval])), 4),
            "kl_p90": round(float(np.percentile([x["kl"] for x in rows_eval], 90)), 4),
            "e1": round(100.0 * sum(x["e1"] for x in rows_eval) / n, 2),
            "sv": round(100.0 * sum(x["sv"] for x in rows_eval) / n, 2),
            "ih": round(100.0 * sum(x["ih"] for x in rows_eval) / n, 2),
            "gt1": round(100.0 * sum(x["gt1"] for x in rows_eval) / n, 2),
            "mit1": round(100.0 * sum(x["mit1"] for x in rows_eval) / n, 2),
            "gt_mit1": round(100.0 * sum(x["gt_mit1"] for x in rows_eval) / n, 2),
            "all3": round(100.0 * sum(x["all3"] for x in rows_eval) / n, 2),
            "rxnm": round(float(np.mean([x["rxnm"] for x in rows_eval])), 4),
        }

    pair_list = [
        ("B_unguided_IG", "A_unguided"),
        ("C1_w50k_lam2_IG", "B_unguided_IG"),
        ("C2_ord_lam2_IG", "B_unguided_IG"),
        ("F_ens_kbt_g015", "B_unguided_IG"),
        ("F_ens_kbt_g015", "C1_w50k_lam2_IG"),
        ("F_ens_kbt_g015", "C2_ord_lam2_IG"),
        ("F_ens_kbt_g015", "C2_ord_kbt_g015"),
        ("F_ens_kbt_g015", "D_ens_arg_IG"),
        ("F_ens_kbt_g015", "E_ens_lam2_IG"),
        ("F_ens_kbt_g015", "A_unguided"),
        ("F20_ens_kbt_g020", "A_unguided"),
    ]
    idxs = [r["cache_index"] for r in raw_rows]
    paired_out = {}
    for ma, mb in pair_list:
        pk = f"{ma}__vs__{mb}"
        paired_out[pk] = {}
        raw_p = {}
        for k in ("e1", "sv", "ih", "gt1", "mit1", "gt_mit1", "all3"):
            b = sum(1 for ci in idxs if scored[ma][ci][k] and not scored[mb][ci][k])
            c = sum(1 for ci in idxs if not scored[ma][ci][k] and scored[mb][ci][k])
            pv = mcnemar_p(b, c)
            paired_out[pk][k] = {"delta_pt": round(100.0 * (b - c) / len(idxs), 2), "b": b, "c": c, "p": round(pv, 6)}
            raw_p[k] = pv
        diffs = [scored[ma][ci]["rxnm"] - scored[mb][ci]["rxnm"] for ci in idxs]
        nz = [d for d in diffs if abs(d) > 1e-12]
        pv_rx = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
        paired_out[pk]["rxnm"] = {"mean_diff": round(float(np.mean(diffs)), 4), "p": round(pv_rx, 6)}
        raw_p["rxnm"] = pv_rx
        adj = holm_bonferroni(raw_p)
        for k, pv_adj in adj.items():
            paired_out[pk][k]["p_holm"] = round(pv_adj, 6)

    return {
        "lam_bars_015": {"w50k": lam_w50k, "ord": lam_ord, "ens": lam_ens, "ens_020": lam_ens20},
        "methods": summary,
        "paired": paired_out,
    }


def main():
    t0 = time.time()
    report = {
        "meta": {"script": "round22_exp17b_remote_audit.py", "contract_id": "EXP-17b"},
        "p01_global_vs_local_mode_protection": {},
        "p12_multiref_covariance_sensitivity": {},
        "p11_ablation_and_ord_free_paired": {},
    }

    for ds_name in ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"):
        ts = time.time()
        raw_rows, c_ord, c_rd, cfg = load_and_enrich_dataset(ds_name)
        eval_caches = {
            ev_name: load_merged_cache((R19_CACHE / f"{ds_name}_{ev_name}.json", *seed_paths))
            for ev_name, seed_paths in cfg["eval_seeds"].items()
        }
        report["p01_global_vs_local_mode_protection"][ds_name] = audit_p01_global_vs_local_mode_protection(
            ds_name, raw_rows, cfg["canon_exact"]
        )
        report["p11_ablation_and_ord_free_paired"][ds_name] = audit_p11_ablation_paired_tests(
            ds_name, raw_rows, c_ord, c_rd, eval_caches, cfg["canon_exact"]
        )
        if ds_name == "rpf_512":
            report["p12_multiref_covariance_sensitivity"] = audit_p12_multiref_covariance(
                raw_rows, c_ord, c_rd, eval_caches
            )
        print(f"[exp17b:{ds_name}] done in {time.time() - ts:.2f}s", flush=True)

    # RetroBridge-512 (EXP-16)
    ts = time.time()
    rb_rows, rb_ord, rb_rd, rb_eval, rb_cfg = load_retrobridge_rows()
    report["p01_global_vs_local_mode_protection"]["retrobridge_512"] = audit_p01_global_vs_local_mode_protection(
        "retrobridge_512", rb_rows, rb_cfg["canon_exact"]
    )
    report["p11_ablation_and_ord_free_paired"]["retrobridge_512"] = audit_p11_ablation_paired_tests(
        "retrobridge_512", rb_rows, rb_ord, rb_rd, rb_eval, rb_cfg["canon_exact"]
    )
    print(f"[exp17b:retrobridge_512] done in {time.time() - ts:.2f}s", flush=True)

    report["meta"]["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT / "round22_exp17b_remote_audit_summary.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"EXP17B_DONE -> {out_path} ({report['meta']['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
