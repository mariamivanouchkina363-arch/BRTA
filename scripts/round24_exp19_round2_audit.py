"""EXP-19: Round-2 ICML Review Zero-GPU Local Audit Script (2026-12-27).

Programmatically verifies every figure for the ICML Round-2 revision (P0-1..P0-5, P1-2)
from immutable local summaries (round12..round22) and local external model configs:
  1. P0-1: Verifier config.json provenance (_name_or_path, vocab_size, transformers_version).
  2. P0-2: Self-check of Theorem 2(c) conditional expectation example:
           ancestry (A,A,A,B), weights random permutation of (1/6,1/6,1/6,1/2), ESS=3.
  3. P0-3: Table 1 exact metrics (13 rows) including joint HO RT5, IdHack, diversity ratio
           range 1.22x-1.50x, and Phase A2 paired McNemar/Wilcoxon p-values.
  4. P0-4: Exact A->B IdHack counts/McNemar/Holm p-values across 5 settings,
           exact LOCAL/GLOBAL high-conf (p0>0.5, p0>0.7545) and vulnerable denominators,
           and exact 3-seed RPF-512 Greedy+IG deltas vs unguided and vs KBT-global(0.15).
  5. P1-2: Post-hoc matched-budget comparison across all 5 settings (Fixed lam in {2,3,5},
           31.1%/68.9% mean-KL-matched mixture check, 50/50 mixture, KBT-local, KBT-global)
           and controlled ORD vs. validity-gated ORD+SA ablation under identical IG filtering.
"""
import itertools
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCHES = Path(os.environ.get("BRTA_OUTPUT_DIR", str(ROOT / "outputs")))
EXT = Path(os.environ.get("BRTA_EXTERNAL_ORACLES_DIR", str(ROOT / "external_oracles")))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_p01_configs():
    out = {}
    for sub in (
        "ReactionT5v2-forward",
        "ReactionT5v2-forward-USPTO_MIT",
        "ReactionT5v2-retrosynthesis-USPTO_50k",
        "GT4SD-text-chem-t5-base-augm",
    ):
        cfg = load_json(EXT / sub / "config.json")
        out[sub] = {
            "_name_or_path": cfg.get("_name_or_path"),
            "model_type": cfg.get("model_type"),
            "d_model": cfg.get("d_model"),
            "num_layers": cfg.get("num_layers"),
            "vocab_size": cfg.get("vocab_size"),
            "transformers_version": cfg.get("transformers_version"),
        }
    return out


def check_p02_exchangeable_selfcheck():
    """Ancestry (A,A,A,B), weights = random permutation of (1/6, 1/6, 1/6, 1/2), K=4, ESS=3."""
    anc = ["A", "A", "A", "B"]
    K = 4
    base_w = [1 / 6, 1 / 6, 1 / 6, 1 / 2]
    ess = 1.0 / sum(w * w for w in base_w)
    d_prev = sum(1 for i in range(K) for j in range(i + 1, K) if anc[i] != anc[j])  # = 3

    # Conditional on full labeled vector with B getting 1/2:
    p_diff_fixed_B_half = 2 * (1 / 2) * (1 / 2)  # one picks B (1/2), other picks A (1/2) -> 0.5
    e_dpairs_labeled_B_half = (K * (K - 1) / 2) * p_diff_fixed_B_half  # 6 * 0.5 = 3.0

    # Average over all 4! permutations of weights (conditioning only on ancestry + ESS=3):
    perms = list(itertools.permutations(base_w))
    vals = []
    for w in perms:
        p_A = sum(w[i] for i in range(K) if anc[i] == "A")
        p_B = sum(w[i] for i in range(K) if anc[i] == "B")
        p_diff = 2.0 * p_A * p_B
        vals.append((K * (K - 1) / 2) * p_diff)
    e_dpairs_ess_only = float(np.mean(vals))
    formula_val = (1.0 - 1.0 / ess) * d_prev
    return {
        "K": K,
        "ESS": round(ess, 6),
        "D_pairs_prev": d_prev,
        "E_D_pairs_given_labeled_B_half": round(e_dpairs_labeled_B_half, 6),
        "E_D_pairs_given_ancestry_and_ESS": round(e_dpairs_ess_only, 6),
        "formula_1_minus_invESS_times_Dprev": round(formula_val, 6),
        "exact_match": abs(e_dpairs_ess_only - formula_val) < 1e-12,
    }


def check_p03_table1():
    r12 = load_json(PATCHES / "round12_heldout_eval_summary.json")
    r13 = load_json(PATCHES / "round13_clean_mrr_diff_summary.json")
    r14f = load_json(PATCHES / "round14_clean_smooth_fixed_summary.json")
    r14u = load_json(PATCHES / "round14_clean_ut_smooth_diff_summary.json")
    r14b = load_json(PATCHES / "round14_bon200_scaling_summary.json")
    r15 = load_json(PATCHES / "round15_phase_a2_external_summary.json")
    r16 = load_json(PATCHES / "round16_phase_b0_summary.json")
    r19 = load_json(PATCHES / "round19_kbt_adaptive_tilting_summary.json")

    smc_uniqs = [14.46, 13.82, 13.16, 12.15, 12.00, 11.80, 11.74]
    u50 = r14b["scaling"]["50"]["unguided"]["ALL"]["uniq"]
    u200 = r14b["scaling"]["200"]["unguided"]["ALL"]["uniq"]
    return {
        "equal_output_50_ratio_range": [round(u50 / max(smc_uniqs), 2), round(u50 / min(smc_uniqs), 2)],
        "equal_nfe_200_ratio_range": [round(u200 / max(smc_uniqs), 2), round(u200 / min(smc_uniqs), 2)],
        "joint_ho_rt5": {
            "unguided_50": r14b["scaling"]["50"]["unguided"]["ALL"]["both5"],
            "unguided_200": r14b["scaling"]["200"]["unguided"]["ALL"]["both5"],
            "hard_baseline": r12["methods"]["hard_baseline"]["ALL"]["both_ho_5"],
            "smc_only": r12["methods"]["smc_only"]["ALL"]["both_ho_5"],
            "soft_only": r12["methods"]["soft_only"]["ALL"]["both_ho_5"],
            "ours_full": r12["methods"]["ours_full"]["ALL"]["both_ho_5"],
            "clean_mrr_diff": r13["metrics"]["ALL"]["both_ho_5"],
            "clean_ut_smooth_diff": r14u["metrics"]["ALL"]["both_ho_5"],
            "clean_smooth_fixed": r14f["metrics"]["ALL"]["both_ho_5"],
            "bon_is_w50k_50": r14b["scaling"]["50"]["bon_is_smooth"]["ALL"]["both5"],
            "bon_is_w50k_200": r14b["scaling"]["200"]["bon_is_smooth"]["ALL"]["both5"],
            "bon_arg_w50k_200": r14b["scaling"]["200"]["bon_arg_smooth"]["ALL"]["both5"],
            "kbt_global_ens_ig_200": r19["datasets"]["rpf_512"]["methods"]["ens_kbt_global_d015"]["nt_ho5"],
        },
        "id_hack_measured": {
            "unguided_50": r16["results"]["50"]["unguided"]["ALL"]["id_hack"],
            "unguided_200": r16["results"]["200"]["unguided"]["ALL"]["id_hack"],
            "bon_is_w50k_50": r16["results"]["50"]["w50k_is_lam2"]["ALL"]["id_hack"],
            "bon_is_w50k_200": r16["results"]["200"]["w50k_is_lam2"]["ALL"]["id_hack"],
            "bon_arg_w50k_200": r16["results"]["200"]["w50k_arg"]["ALL"]["id_hack"],
            "kbt_global_ens_ig_200": r19["datasets"]["rpf_512"]["methods"]["ens_kbt_global_d015"]["ih"],
        },
        "n200_bon_is_vs_clean_smooth_fixed_paired": {
            k: r15["paired_tests"]["ALL"][k]["N200__bon_is_smooth__vs__clean_smooth_fixed"]
            for k in ("e1", "gt4sd_1", "rt5_ord_1", "ext_all_1", "wilcoxon_rxnm_conf")
        },
    }


def check_p04_stats():
    r17b = load_json(PATCHES / "round22_exp17b_remote_audit_summary.json")
    r20 = load_json(PATCHES / "round20_exp15_rpf_3seed_summary.json")

    ab = {}
    for ds, obj in r17b["p11_ablation_and_ord_free_paired"].items():
        pair = obj["paired"]["B_unguided_IG__vs__A_unguided"]
        ab[ds] = {
            "ih": pair["ih"],
            "gt1": pair["gt1"],
            "all3": pair["all3"],
            "rxnm": pair["rxnm"],
        }

    mp = {}
    for ds, obj in r17b["p01_global_vs_local_mode_protection"].items():
        aud = obj["by_delta"]["0.15"]["mode_protection_audit"]
        mp[ds] = {
            sub: {
                "n": aud[sub]["n"],
                "flipped_G": aud[sub]["flipped_kbt_global"],
                "flipped_L": aud[sub]["flipped_kbt_local"],
                "flipped_Greedy": aud[sub]["flipped_greedy"],
            }
            for sub in ("superconf_thm1c", "highconf_p0gt05", "highconf_vuln")
        }

    u = r20["mean_std_by_budget"]["200"]["unguided"]
    g = r20["mean_std_by_budget"]["200"]["ens_arg_IG"]
    k = r20["mean_std_by_budget"]["200"]["ens_kbt_global_d015"]
    greedy_deltas = {}
    for m in ("e1", "sv", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm", "sa", "mw"):
        greedy_deltas[m] = {
            "unguided": round(u[m]["mean"], 4),
            "kbt_015": round(k[m]["mean"], 4),
            "greedy_ig": round(g[m]["mean"], 4),
            "greedy_minus_unguided": round(g[m]["mean"] - u[m]["mean"], 4),
            "greedy_minus_kbt015": round(g[m]["mean"] - k[m]["mean"], 4),
            "kbt015_minus_unguided": round(k[m]["mean"] - u[m]["mean"], 4),
        }

    return {"a_to_b_paired": ab, "mode_protection_d015": mp, "rpf3seed_greedy_deltas": greedy_deltas}


def check_p12_matched_budget_and_ordsa():
    r16 = load_json(PATCHES / "round16_phase_b0_summary.json")
    r19 = load_json(PATCHES / "round19_kbt_adaptive_tilting_summary.json")
    r20 = load_json(PATCHES / "round20_exp15_rpf_3seed_summary.json")
    r21 = load_json(PATCHES / "round21_exp16_retrobridge_summary.json")

    def get_m(ds, m):
        if ds == "rpf_512_3s":
            d = r20["mean_std_by_budget"]["200"][m]
            return {k: round(d[k]["mean"], 4) for k in ("kl", "e1", "sv", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm")}
        if ds == "retrobridge_512":
            d = r21["by_budget"]["200"][m]
            return {k: round(d[k], 4) for k in ("kl", "e1", "sv", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm")}
        d = r19["datasets"][ds]["methods"][m]
        return {k: round(d[k], 4) for k in ("kl", "e1", "sv", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm")}

    mid4 = ("rpf_512_3s", "retrobridge_512", "rpf_ood666", "rt5_retro_512")
    all5 = (*mid4, "gt4sd_retro_512")
    bases = {d: get_m(d, "unguided") for d in all5}

    methods_summary = {}
    for m in ("ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5", "ens_kbt_local_d015", "ens_kbt_global_d015", "ens_kbt_global_d020"):
        per_ds = {d: get_m(d, m) for d in all5}
        kls4 = [per_ds[d]["kl"] for d in mid4]
        kls5 = [per_ds[d]["kl"] for d in all5]
        methods_summary[m] = {
            "kl4_mean": round(float(np.mean(kls4)), 4),
            "kl4_drift": round(max(kls4) / min(kls4), 2),
            "kl5_drift": round(max(kls5) / min(kls5), 2),
            "worst_dE1_mid4": round(min(per_ds[d]["e1"] - bases[d]["e1"] for d in mid4), 2),
            "mean_dGT1_mid4": round(float(np.mean([per_ds[d]["nt_gt1"] - bases[d]["nt_gt1"] for d in mid4])), 2),
            "mean_dMIT1_mid4": round(float(np.mean([per_ds[d]["nt_mit1"] - bases[d]["nt_mit1"] for d in mid4])), 2),
            "mean_dALL3_mid4": round(float(np.mean([per_ds[d]["nt_ext_all3_1"] - bases[d]["nt_ext_all3_1"] for d in mid4])), 2),
            "mean_dRXNM_mid4": round(float(np.mean([per_ds[d]["rxnm"] - bases[d]["rxnm"] for d in mid4])), 4),
            "per_ds": per_ds,
        }

    lam2 = methods_summary["ens_is_IG_lam2"]["per_ds"]
    lam5 = methods_summary["ens_is_IG_lam5"]["per_ds"]
    kl2_4 = methods_summary["ens_is_IG_lam2"]["kl4_mean"]
    kl5_4 = methods_summary["ens_is_IG_lam5"]["kl4_mean"]
    target_kl4 = methods_summary["ens_kbt_global_d015"]["kl4_mean"]
    w5 = (target_kl4 - kl2_4) / (kl5_4 - kl2_4)

    for label, p5 in (("posthoc_mix_31pct_lam5", w5), ("posthoc_mix_50pct_lam5", 0.50)):
        per_ds = {}
        for d in all5:
            per_ds[d] = {
                k: round((1.0 - p5) * lam2[d][k] + p5 * lam5[d][k], 4)
                for k in ("kl", "e1", "sv", "nt_gt1", "nt_mit1", "nt_ext_all3_1", "rxnm")
            }
        kls4 = [per_ds[d]["kl"] for d in mid4]
        kls5 = [per_ds[d]["kl"] for d in all5]
        methods_summary[label] = {
            "p_lam5": round(float(p5), 4),
            "kl4_mean": round(float(np.mean(kls4)), 4),
            "kl4_drift": round(max(kls4) / min(kls4), 2),
            "kl5_drift": round(max(kls5) / min(kls5), 2),
            "worst_dE1_mid4": round(min(per_ds[d]["e1"] - bases[d]["e1"] for d in mid4), 2),
            "mean_dGT1_mid4": round(float(np.mean([per_ds[d]["nt_gt1"] - bases[d]["nt_gt1"] for d in mid4])), 2),
            "mean_dMIT1_mid4": round(float(np.mean([per_ds[d]["nt_mit1"] - bases[d]["nt_mit1"] for d in mid4])), 2),
            "mean_dALL3_mid4": round(float(np.mean([per_ds[d]["nt_ext_all3_1"] - bases[d]["nt_ext_all3_1"] for d in mid4])), 2),
            "mean_dRXNM_mid4": round(float(np.mean([per_ds[d]["rxnm"] - bases[d]["rxnm"] for d in mid4])), 4),
            "per_ds": per_ds,
        }

    # Validity-gated ORD+SA vs ORD-only under identical IG filter across 4 R19 datasets
    ord_sa_tbl = {}
    for ds in ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"):
        ms = r19["datasets"][ds]["methods"]
        ord_sa_tbl[ds] = {
            m: {k: ms[m][k] for k in ("kl", "e1", "sv", "nt_gt1", "rxnm", "sa")}
            for m in (
                "unguided_IG",
                "ord_is_IG_lam2",
                "ord_arg_IG",
                "ord_sa_is_IG_lam2",
                "ord_sa_is_IG_lam5",
                "ord_sa_arg_IG",
                "ord_sa_kbt_local_d015",
                "ord_sa_kbt_global_d020",
            )
        }
    ord_sa_unguarded_rpf = {
        k: {
            "sv": r16["results"]["200"][k]["ALL"]["strict_valid"],
            "e1": r16["results"]["200"][k]["ALL"]["e1"],
            "nt_gt1": r16["results"]["200"][k]["ALL"]["nt_gt4sd_1"],
            "rxnm": r16["results"]["200"][k]["ALL"]["rxnm_mean"],
            "sa": r16["results"]["200"][k]["ALL"]["sa_max_mean"],
        }
        for k in ("ord_is_sa_IG_lam2", "ord_arg_sa_IG")
    }
    return {
        "matched_budget_methods": methods_summary,
        "ord_vs_validity_gated_ord_sa": ord_sa_tbl,
        "unguarded_ord_sa_rpf512": ord_sa_unguarded_rpf,
    }


def main():
    report = {
        "meta": {"script": "round24_exp19_round2_audit.py", "contract_id": "EXP-19"},
        "p01_local_model_configs": check_p01_configs(),
        "p02_exchangeable_selfcheck": check_p02_exchangeable_selfcheck(),
        "p03_table1_audit": check_p03_table1(),
        "p04_stats_audit": check_p04_stats(),
        "p12_matched_budget_and_ordsa": check_p12_matched_budget_and_ordsa(),
    }
    out_path = PATCHES / "round24_exp19_round2_audit_summary.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("EXP-19 SUMMARY WRITTEN:", out_path)
    print("P0-2 self-check:", report["p02_exchangeable_selfcheck"])
    print("P0-3 ratios:", report["p03_table1_audit"]["equal_output_50_ratio_range"], report["p03_table1_audit"]["equal_nfe_200_ratio_range"])
    mb = report["p12_matched_budget_and_ordsa"]["matched_budget_methods"]
    for k in ("ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5", "posthoc_mix_31pct_lam5", "posthoc_mix_50pct_lam5", "ens_kbt_local_d015", "ens_kbt_global_d015", "ens_kbt_global_d020"):
        v = mb[k]
        print(f"  {k:24s}: kl4={v['kl4_mean']:.4f} d4={v['kl4_drift']}x d5={v['kl5_drift']}x wE1={v['worst_dE1_mid4']:+.2f} dGT1={v['mean_dGT1_mid4']:+.2f} dMIT1={v['mean_dMIT1_mid4']:+.2f} dRXNM={v['mean_dRXNM_mid4']:+.4f}")


if __name__ == "__main__":
    main()
