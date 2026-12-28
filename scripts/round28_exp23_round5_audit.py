"""EXP-23: Exact Round-5 ICML review audit (W1 changed-only 2x2, W3 fixed-lam interactions & KBT vs lam=3).

Runs 100% CPU on $BRTA_OUTPUT_DIR/ immutable caches.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import round27_exp22_server_closure as r27  # noqa: E402
from round19_kbt_adaptive_tilting import (  # noqa: E402
    OUT,
    build_pool_stats,
    load_and_enrich_dataset,
    solve_global_lam_for_mean_kl,
)

SEED = 2026
B_BOOT = 20000


def dual_crosstab(ev_ref, ev_trt, e1_ref, e1_trt, smis_ref, smis_trt):
    """Return both full-n and changed-only 2x2 cross-tabs, verifying unchanged cells."""
    ev_ref = np.asarray(ev_ref, dtype=bool)
    ev_trt = np.asarray(ev_trt, dtype=bool)
    e1_ref = np.asarray(e1_ref, dtype=bool)
    e1_trt = np.asarray(e1_trt, dtype=bool)
    changed = np.array([a != b for a, b in zip(smis_ref, smis_trt)], dtype=bool)
    unch = ~changed

    # Verify whether unchanged ever changes ev or e1
    unch_ev_diff = int(np.sum(unch & (ev_ref != ev_trt)))
    unch_e1_diff = int(np.sum(unch & (e1_ref != e1_trt)))

    def _ct(mask):
        gained = (~ev_ref[mask]) & ev_trt[mask]
        lost = e1_ref[mask] & (~e1_trt[mask])
        a = int(np.sum(gained & lost))
        b = int(np.sum(gained & (~lost)))
        c = int(np.sum((~gained) & lost))
        d = int(np.sum((~gained) & (~lost)))
        or_val, p_fish = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        return {
            "n": int(np.sum(mask)),
            "a": a, "b": b, "c": c, "d": d,
            "or": None if (math.isinf(or_val) or math.isnan(or_val)) else round(float(or_val), 3),
            "p_fisher": round(float(p_fish), 6) if p_fish >= 1e-4 else float(p_fish),
        }

    return {
        "n_total": int(len(ev_ref)),
        "n_changed": int(np.sum(changed)),
        "n_unchanged": int(np.sum(unch)),
        "unch_ev_diff": unch_ev_diff,
        "unch_e1_diff": unch_e1_diff,
        "full": _ct(np.ones(len(ev_ref), dtype=bool)),
        "changed_only": _ct(changed),
    }


def changed_only_deltas(v_ref, v_trt, keys, prefix="nt_"):
    changed = np.array([a != b for a, b in zip(v_ref["smis"], v_trt["smis"])], dtype=bool)
    res = {"n_changed": int(np.sum(changed)), "n_total": len(changed), "metrics": {}}
    for k in keys:
        if k == "exact1":
            ra, tb = v_ref["e1"][changed], v_trt["e1"][changed]
        elif k in ("sv", "ih"):
            ra = np.array([e[k] for e in v_ref["evs"]], dtype=bool)[changed]
            tb = np.array([e[k] for e in v_trt["evs"]], dtype=bool)[changed]
        else:
            fld = f"{prefix}{k}" if prefix else k
            ra = np.array([e[fld] for e in v_ref["evs"]], dtype=bool)[changed]
            tb = np.array([e[fld] for e in v_trt["evs"]], dtype=bool)[changed]
        st = r27.paired_bin_stats(ra, tb)
        res["metrics"][k] = st
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"exp_id": "EXP-23", "seed": SEED, "B_boot": B_BOOT}

    print("[EXP-23] Loading rpf_512 and rpf_ood666...", flush=True)
    r512, ord512, rd512, cfg512 = load_and_enrich_dataset("rpf_512")
    ec512 = r27.make_eval_caches("rpf_512", cfg512)
    rood, ordood, rdood, cfgood = load_and_enrich_dataset("rpf_ood666")
    ecood = r27.make_eval_caches("rpf_ood666", cfgood)

    ids_512 = {r["cache_index"] for r in r512}
    dis_idx = [i for i, r in enumerate(rood) if r["cache_index"] not in ids_512]
    assert len(dis_idx) == 593
    rdis = [rood[i] for i in dis_idx]

    def mkp(rows, rk, ig):
        return [build_pool_stats(r["candidates"], lambda c, k=rk: c[k], use_ig=ig) for r in rows]

    p512_w_noig = mkp(r512, "r_w50k", False)
    p512_ord_ig = mkp(r512, "r_ord", True)
    p512_sa_ig = mkp(r512, "r_ord_sa", True)
    p512_ens_ig = mkp(r512, "r_ens", True)

    pood_w_noig = mkp(rood, "r_w50k", False)
    pood_ord_ig = mkp(rood, "r_ord", True)
    pood_sa_ig = mkp(rood, "r_ord_sa", True)
    pood_ens_ig = mkp(rood, "r_ens", True)

    # ---- W1: Dual full-n & changed-only 2x2 cross-tabs + changed-only deltas ----
    print("[EXP-23] W1: Dual full-n & changed-only 2x2 cross-tabs...", flush=True)
    ood_ung = r27.run_method_vec(rood, pood_w_noig, "freq", ordood, rdood, ecood)
    ood_wgr = r27.run_method_vec(rood, pood_w_noig, "argmax", ordood, rdood, ecood)
    r512_ung = r27.run_method_vec(r512, p512_w_noig, "freq", ord512, rd512, ec512)
    r512_wgr = r27.run_method_vec(r512, p512_w_noig, "argmax", ord512, rd512, ec512)
    r512_ogr = r27.run_method_vec(r512, p512_ord_ig, "argmax", ord512, rd512, ec512)

    out["W1_dual_crosstabs"] = {
        "ood666_ho1_nt": dual_crosstab([e["nt_ho1"] for e in ood_ung["evs"]], [e["nt_ho1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"], ood_ung["smis"], ood_wgr["smis"]),
        "ood666_s4_1_nt": dual_crosstab([e["nt_s4_1"] for e in ood_ung["evs"]], [e["nt_s4_1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"], ood_ung["smis"], ood_wgr["smis"]),
        "ood666_h6_1_nt": dual_crosstab([e["nt_h6_1"] for e in ood_ung["evs"]], [e["nt_h6_1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"], ood_ung["smis"], ood_wgr["smis"]),
        "ood666_gt1_nt": dual_crosstab([e["nt_gt1"] for e in ood_ung["evs"]], [e["nt_gt1"] for e in ood_wgr["evs"]], ood_ung["e1"], ood_wgr["e1"], ood_ung["smis"], ood_wgr["smis"]),
        "rpf512_w50k_s4_1_raw": dual_crosstab([e["s4_1"] for e in r512_ung["evs"]], [e["s4_1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"], r512_ung["smis"], r512_wgr["smis"]),
        "rpf512_w50k_h6_1_raw": dual_crosstab([e["h6_1"] for e in r512_ung["evs"]], [e["h6_1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"], r512_ung["smis"], r512_wgr["smis"]),
        "rpf512_w50k_ho1_raw": dual_crosstab([e["ho1"] for e in r512_ung["evs"]], [e["ho1"] for e in r512_wgr["evs"]], r512_ung["e1"], r512_wgr["e1"], r512_ung["smis"], r512_wgr["smis"]),
        "rpf512_ord_ord1_nt": dual_crosstab([e["nt_ord1"] for e in r512_ung["evs"]], [e["nt_ord1"] for e in r512_ogr["evs"]], r512_ung["e1"], r512_ogr["e1"], r512_ung["smis"], r512_ogr["smis"]),
        "rpf512_ord_gt1_nt": dual_crosstab([e["nt_gt1"] for e in r512_ung["evs"]], [e["nt_gt1"] for e in r512_ogr["evs"]], r512_ung["e1"], r512_ogr["e1"], r512_ung["smis"], r512_ogr["smis"]),
    }

    keys_ood = ["s4_1", "h6_1", "ho1", "ord1", "mit1", "gt1", "exact1", "sv"]
    out["W1_changed_only_deltas"] = {
        "ood666_w50k_nt": changed_only_deltas(ood_ung, ood_wgr, keys_ood, prefix="nt_"),
        "rpf512_w50k_raw": changed_only_deltas(r512_ung, r512_wgr, keys_ood, prefix=""),
        "rpf512_ord_ig_nt": changed_only_deltas(r512_ung, r512_ogr, keys_ood, prefix="nt_"),
    }

    # Check unchanged discrepancy!
    for nm, ct in out["W1_dual_crosstabs"].items():
        print(f"  {nm:24s}: full OR={ct['full']['or']} (p={ct['full']['p_fisher']:.4g}) | chg({ct['n_changed']}) OR={ct['changed_only']['or']} (p={ct['changed_only']['p_fisher']:.4g}) | unch_diff=({ct['unch_ev_diff']},{ct['unch_e1_diff']})", flush=True)

    # ---- W3a: Reward x Method interaction for Greedy vs Fixed lam=2 and vs Fixed lam=3 ----
    print("[EXP-23] W3a: Greedy vs Fixed lam=2 / lam=3 interactions...", flush=True)
    def oof_lams(pools, delta):
        n = len(pools)
        fids = [i % 5 for i in range(n)]
        fl = {f: solve_global_lam_for_mean_kl([pools[i] for i in range(n) if fids[i] != f], delta) for f in range(5)}
        return [fl[fids[i]] for i in range(n)]

    v512_og = r27.run_method_vec(r512, p512_ord_ig, "argmax", ord512, rd512, ec512)
    v512_sg = r27.run_method_vec(r512, p512_sa_ig, "argmax", ord512, rd512, ec512)
    v512_ol2 = r27.run_method_vec(r512, p512_ord_ig, "is", ord512, rd512, ec512, lam=2.0)
    v512_sl2 = r27.run_method_vec(r512, p512_sa_ig, "is", ord512, rd512, ec512, lam=2.0)
    v512_ol3 = r27.run_method_vec(r512, p512_ord_ig, "is", ord512, rd512, ec512, lam=3.0)
    v512_sl3 = r27.run_method_vec(r512, p512_sa_ig, "is", ord512, rd512, ec512, lam=3.0)
    v512_ok = r27.run_method_vec(r512, p512_ord_ig, "is", ord512, rd512, ec512, lams_per_row=oof_lams(p512_ord_ig, 0.20))
    v512_sk = r27.run_method_vec(r512, p512_sa_ig, "is", ord512, rd512, ec512, lams_per_row=oof_lams(p512_sa_ig, 0.20))

    vood_og = r27.run_method_vec(rood, pood_ord_ig, "argmax", ordood, rdood, ecood)
    vood_sg = r27.run_method_vec(rood, pood_sa_ig, "argmax", ordood, rdood, ecood)
    vood_ol2 = r27.run_method_vec(rood, pood_ord_ig, "is", ordood, rdood, ecood, lam=2.0)
    vood_sl2 = r27.run_method_vec(rood, pood_sa_ig, "is", ordood, rdood, ecood, lam=2.0)
    vood_ol3 = r27.run_method_vec(rood, pood_ord_ig, "is", ordood, rdood, ecood, lam=3.0)
    vood_sl3 = r27.run_method_vec(rood, pood_sa_ig, "is", ordood, rdood, ecood, lam=3.0)
    vood_ok = r27.run_method_vec(rood, pood_ord_ig, "is", ordood, rdood, ecood, lams_per_row=oof_lams(pood_ord_ig, 0.20))
    vood_sk = r27.run_method_vec(rood, pood_sa_ig, "is", ordood, rdood, ecood, lams_per_row=oof_lams(pood_sa_ig, 0.20))

    out["W3_interactions"] = {
        "rpf512_g_vs_kbt20": r27.four_way_interaction(v512_og, v512_ok, v512_sg, v512_sk, rng),
        "rpf512_g_vs_lam2": r27.four_way_interaction(v512_og, v512_ol2, v512_sg, v512_sl2, rng),
        "rpf512_g_vs_lam3": r27.four_way_interaction(v512_og, v512_ol3, v512_sg, v512_sl3, rng),
        "rpf512_kbt20_vs_lam2": r27.four_way_interaction(v512_ok, v512_ol2, v512_sk, v512_sl2, rng),
        "ood666_g_vs_kbt20": r27.four_way_interaction(vood_og, vood_ok, vood_sg, vood_sk, rng),
        "ood666_g_vs_lam2": r27.four_way_interaction(vood_og, vood_ol2, vood_sg, vood_sl2, rng),
        "ood666_g_vs_lam3": r27.four_way_interaction(vood_og, vood_ol3, vood_sg, vood_sl3, rng),
        "ood666_kbt20_vs_lam2": r27.four_way_interaction(vood_ok, vood_ol2, vood_sk, vood_sl2, rng),
    }

    # Check cache coverage for lam=3 (new)
    for lbl, rows, vv, co, cr, ec in [
        ("512_ol3", r512, v512_ol3, ord512, rd512, ec512),
        ("512_sl3", r512, v512_sl3, ord512, rd512, ec512),
        ("ood_ol3", rood, vood_ol3, ordood, rdood, ecood),
        ("ood_sl3", rood, vood_sl3, ordood, rdood, ecood),
    ]:
        r27.check_cache_coverage(rows, vv["smis"], co, cr, ec, lbl)

    # ---- W3b: Exact paired KBT-transfer(0.15) vs Fixed lam=3 on disjoint n=593 ----
    print("[EXP-23] W3b: Paired KBT-g(0.15) transfer vs Fixed lam=3 on n=593...", flush=True)
    pdis_ens_ig = [pood_ens_ig[i] for i in dis_idx]
    lam_512_d15 = solve_global_lam_for_mean_kl(p512_ens_ig, 0.15)
    vdis_tr15 = r27.run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=lam_512_d15)
    vdis_l3 = r27.run_method_vec(rdis, pdis_ens_ig, "is", ordood, rdood, ecood, lam=3.0)
    r27.check_cache_coverage(rdis, vdis_tr15["smis"], ordood, rdood, ecood, "dis_tr15")
    r27.check_cache_coverage(rdis, vdis_l3["smis"], ordood, rdood, ecood, "dis_l3")

    rx_diff = np.array([e["rxnm"] for e in vdis_tr15["evs"]]) - np.array([e["rxnm"] for e in vdis_l3["evs"]])
    same_cnt = sum(1 for a, b in zip(vdis_tr15["smis"], vdis_l3["smis"]) if a == b)
    out["W3_n593_kbt_vs_lam3"] = {
        "n": 593,
        "lam_transfer": round(lam_512_d15, 4),
        "kl_transfer": round(float(np.mean(vdis_tr15["kl"])), 4),
        "kl_lam3": round(float(np.mean(vdis_l3["kl"])), 4),
        "same_pred_n": same_cnt,
        "same_pred_pct": round(100.0 * same_cnt / 593, 2),
        "exact1": r27.paired_bin_stats(vdis_l3["e1"], vdis_tr15["e1"]),
        "gt1": r27.paired_bin_stats([e["nt_gt1"] for e in vdis_l3["evs"]], [e["nt_gt1"] for e in vdis_tr15["evs"]]),
        "mit1": r27.paired_bin_stats([e["nt_mit1"] for e in vdis_l3["evs"]], [e["nt_mit1"] for e in vdis_tr15["evs"]]),
        "sv": r27.paired_bin_stats([e["sv"] for e in vdis_l3["evs"]], [e["sv"] for e in vdis_tr15["evs"]]),
        "rxnm_delta": round(float(np.mean(rx_diff)), 4),
        "rxnm_p_wilcoxon": float(wilcoxon(rx_diff).pvalue) if np.any(rx_diff != 0) else 1.0,
    }
    print("  [n=593 KBT-tr15 vs lam=3]:", out["W3_n593_kbt_vs_lam3"], flush=True)

    # Also double-check EXP-14 datasets list in round19 docstring
    out["W2_exp14_settings"] = ["rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"]
    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = OUT / "round28_exp23_round5_audit_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[EXP-23] DONE in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
