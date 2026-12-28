#!/usr/bin/env python3
"""EXP-18: Zero-GPU quantitative audit for ICML review points W1, W2, W4, W6.
Reads immutable local summaries (round19/20/21) and writes round23_exp18_review_audit_summary.json.
"""
import json
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))

def load(name):
    with open(ROOT / name, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    r19 = load("round19_kbt_adaptive_tilting_summary.json")
    r20 = load("round20_exp15_rpf_3seed_summary.json")
    r21 = load("round21_exp16_retrobridge_summary.json")

    # 1. W1: Multi-metric Greedy+IG vs KBT-global(0.15) vs Unguided divergence
    w1 = {}
    # RPF-512 3-seed
    rpf_n200 = r20["mean_std_by_budget"]["200"]
    w1["RPF-512_3seed"] = {}
    for m in ["unguided", "ens_kbt_global_d015", "ens_kbt_global_d020", "ens_arg_IG"]:
        row = rpf_n200[m]
        w1["RPF-512_3seed"][m] = {
            k: round(row[k]["mean"], 4)
            for k in ["kl", "e1", "sv", "ih", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm", "rx70", "sa", "mw"]
        }
    w1["RPF-512_3seed_paired_KBT015_vs_GreedyIG"] = {
        s: {
            k: r20["per_seed"][s]["paired_N200"]["ens_kbt_global_d015__vs__ens_arg_IG"][k]
            for k in ["e1", "sv", "nt_gt1", "rxnm", "sa"]
            if k in r20["per_seed"][s]["paired_N200"]["ens_kbt_global_d015__vs__ens_arg_IG"]
        }
        for s in ["42", "1024", "2025"]
    }
    # RetroBridge
    rb_n200 = r21["by_budget"]["200"]
    w1["RetroBridge-512"] = {
        m: {k: rb_n200[m][k] for k in ["kl", "e1", "sv", "ih", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm", "sa", "mw"] if k in rb_n200[m]}
        for m in ["unguided", "ens_kbt_global_d015", "ens_kbt_global_d020", "ens_arg_IG"]
    }
    # OOD666 and RT5v2
    for ds_key, label in [("rpf_ood666", "RPF-OOD666"), ("rt5_retro_512", "RT5v2-512")]:
        tbl = r19["datasets"][ds_key]["methods"]
        w1[label] = {
            m: {k: tbl[m][k] for k in ["kl", "e1", "sv", "ih", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm", "rx70", "sa", "mw"] if k in tbl[m]}
            for m in ["unguided", "ens_kbt_global_d015", "ens_kbt_global_d020", "ens_arg_IG"]
        }

    # 2. W2: Exact verification of K=2, R=2 counterexample and revised pointwise bound
    K, R = 2, 2
    p_surv_1 = 0.5  # uniform step 1: 1 - 1/ESS1 = 1 - 1/2 = 0.5
    ess2_if_unmerged = 2.0        # weights (0.5, 0.5) -> 1 - 1/ESS2 = 0.5
    ess2_if_merged = 1.0 / (0.9**2 + 0.1**2)  # weights (0.9, 0.1) -> 1 - 1/ESS2 = 0.18
    true_EA2 = 1.0 + p_surv_1 * (1.0 - 1.0 / ess2_if_unmerged)
    erroneous_product_bound = 1.0 + (K - 1) * (
        p_surv_1 * (1.0 - 1.0 / ess2_if_unmerged) * (1.0 - 1.0 / 2.0)
        + (1.0 - p_surv_1) * (1.0 - 1.0 / ess2_if_merged) * (1.0 - 1.0 / 2.0)
    )
    revised_pointwise_bound = 1.0 + (K - 1) * (1.0 - 1.0 / K) ** R
    w2 = {
        "K": K,
        "R": R,
        "true_E_A2": round(true_EA2, 6),
        "erroneous_product_bound": round(erroneous_product_bound, 6),
        "counterexample_violates_old_bound": true_EA2 > erroneous_product_bound,
        "revised_pointwise_bound": round(revised_pointwise_bound, 6),
        "revised_bound_valid": true_EA2 <= revised_pointwise_bound + 1e-12,
    }

    # 3. W4: Exact randomized 50/50 mixture of fixed lam=2 and lam=5 across 4 mid/high and all 5 settings
    # Pull directly from r20 (3-seed RPF), r21 (RetroBridge), r19 (OOD666, RT5v2, GT4SD)
    settings_data = {}
    def get_row(ds_name, m):
        if ds_name == "RPF-512":
            return {k: rpf_n200[m][k]["mean"] for k in ["kl", "e1", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1", "rxnm"]}
        elif ds_name == "RetroBridge-512":
            return {k: rb_n200[m][k] for k in ["kl", "e1", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1", "rxnm"]}
        else:
            map_key = {"RPF-OOD666": "rpf_ood666", "RT5v2-512": "rt5_retro_512", "GT4SD-512": "gt4sd_retro_512"}[ds_name]
            row = r19["datasets"][map_key]["methods"][m]
            return {k: row[k] for k in ["kl", "e1", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1", "rxnm"]}

    all5 = ["RPF-512", "RetroBridge-512", "RPF-OOD666", "RT5v2-512", "GT4SD-512"]
    midhigh4 = ["RPF-512", "RetroBridge-512", "RPF-OOD666", "RT5v2-512"]

    for ds in all5:
        u = get_row(ds, "unguided")
        l2 = get_row(ds, "ens_is_IG_lam2")
        l5 = get_row(ds, "ens_is_IG_lam5")
        k15 = get_row(ds, "ens_kbt_global_d015")
        k20 = get_row(ds, "ens_kbt_global_d020")
        mix = {k: 0.5 * (l2[k] + l5[k]) for k in l2}
        settings_data[ds] = {
            name: {
                "kl": round(r["kl"], 4),
                "dE1": round(r["e1"] - u["e1"], 3),
                "dGT1": round(r["nt_gt1"] - u["nt_gt1"], 3),
                "dMIT1": round(r["nt_mit1"] - u["nt_mit1"], 3),
                "dALL3": round(r["nt_ext_all3_1"] - u["nt_ext_all3_1"], 3),
                "dALL4": round(r["nt_all4_1"] - u["nt_all4_1"], 3),
                "dRXNM": round(r["rxnm"] - u["rxnm"], 4),
            }
            for name, r in [("lam2", l2), ("lam5", l5), ("mix_50_50_lam2_lam5", mix), ("kbt_d015", k15), ("kbt_d020", k20)]
        }

    w4_agg = {}
    for m in ["lam2", "lam5", "mix_50_50_lam2_lam5", "kbt_d015", "kbt_d020"]:
        kls_4 = [settings_data[ds][m]["kl"] for ds in midhigh4]
        kls_5 = [settings_data[ds][m]["kl"] for ds in all5]
        w4_agg[m] = {
            "midhigh4_mean_kl": round(sum(kls_4) / 4, 4),
            "midhigh4_kl_range": [round(min(kls_4), 4), round(max(kls_4), 4)],
            "midhigh4_kl_ratio": round(max(kls_4) / min(kls_4), 2),
            "all5_kl_range": [round(min(kls_5), 4), round(max(kls_5), 4)],
            "all5_kl_ratio": round(max(kls_5) / min(kls_5), 2),
            "midhigh4_worst_dE1": round(min(settings_data[ds][m]["dE1"] for ds in midhigh4), 2),
            "midhigh4_mean_dGT1": round(sum(settings_data[ds][m]["dGT1"] for ds in midhigh4) / 4, 2),
            "midhigh4_mean_dMIT1": round(sum(settings_data[ds][m]["dMIT1"] for ds in midhigh4) / 4, 2),
            "midhigh4_mean_dALL3": round(sum(settings_data[ds][m]["dALL3"] for ds in midhigh4) / 4, 2),
            "midhigh4_mean_dALL4": round(sum(settings_data[ds][m]["dALL4"] for ds in midhigh4) / 4, 2),
            "rt5v2_dMIT1": round(settings_data["RT5v2-512"][m]["dMIT1"], 2),
        }

    out = {
        "contract_id": "EXP-18",
        "w1_greedy_ig_multimetric_tradeoff": w1,
        "w2_theorem2c_counterexample_and_fix": w2,
        "w4_randomized_fixed_lambda_mixture": {
            "per_setting": settings_data,
            "aggregate": w4_agg,
        },
    }
    out_path = ROOT / "round23_exp18_review_audit_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("WROTE:", out_path)
    print("W2:", w2)
    print("W4_AGG:", json.dumps(w4_agg, indent=2))

if __name__ == "__main__":
    main()
