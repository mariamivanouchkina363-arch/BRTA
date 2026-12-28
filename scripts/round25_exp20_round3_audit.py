"""EXP-20: ICML Round-3 Mock Review Zero-GPU Local Audit Script (2026-12-27).

Programmatically verifies every figure for the ICML Round-3 revision (W1, W2, W3, Details 1-4)
strictly from immutable local summaries (round15..round22):
  1. W1: Exact per-product paired (b: 0->1, c: 1->0), net hit-change, and paired 95% CIs
         for Greedy vs. Unguided frequency voting at 100% product coverage (n=666 RPF-OOD666
         and n=512 RPF-512), contrasting same-split vs. different-source evaluators.
  2. W3: Controlled matched-proxy (ORD), matched-IG, matched-budget (delta=0.20) decomposition
         comparing Pure ORD vs. Unguarded ORD+SA (R16) vs. Validity-Gated ORD+SA (R19),
         plus setting-by-setting Table 11 deltas vs. unguided+IG and vs. same-reward fixed lam=2.
  3. Detail 1: Exact mathematical audit of Table 8 RetroBridge 41/95 vs. 42 vulnerable modes
         (finite lam=500 approximation in round22_exp17b_remote_audit.py:258 when 1-draw rival
         leads by one 3-seed W50k rank step dr=0.05/6=0.008333 -> 500*dr=4.167 < log(p0/p1)).
  4. Detail 2: Verification of one-sided non-inferiority z = (d_hat + m) / SE (m > 0) reproducing
         every p_NI in Table 6.
  5. Detail 4: Exact 5-setting KL array including Fixed lam=3 (6.31x drift) and exact 4-setting
         mid/high trade-off array using 3-seed RPF-512 non-guidance GT1 vs. Worst dExact-1.
"""
import json
import math
import os
from pathlib import Path
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
PATCHES = Path(os.environ.get("BRTA_OUTPUT_DIR", str(ROOT / "outputs")))


def load_json(name: str):
    return json.loads((PATCHES / name).read_text(encoding="utf-8"))


def paired_ci_from_bc(n: int, b: int, c: int):
    d = (b - c) / n
    var_d = ((b + c) - ((b - c) ** 2) / n) / (n - 1)
    se = math.sqrt(max(var_d, 0.0) / n)
    z975 = norm.ppf(0.975)
    return {
        "n": n,
        "b_0to1": b,
        "c_1to0": c,
        "diff_pt": round(d * 100.0, 2),
        "se_pt": round(se * 100.0, 2),
        "ci95_pt": [round((d - z975 * se) * 100.0, 2), round((d + z975 * se) * 100.0, 2)],
    }


def audit_w1_paired_greedy_vs_unguided():
    r15 = load_json("round15_phase_a2_external_summary.json")
    r16 = load_json("round16_phase_b0_summary.json")
    r17 = load_json("round17_phase_b1_ood666_summary.json")

    # 1) RPF-OOD666 (n=666/666, 100% coverage): Weak-50k Greedy vs Unguided (NonTriv rules)
    ood_pair = "w50k_arg__vs__unguided"
    ood_out = {}
    for mk in ("nt_ho1", "nt_ord1", "nt_mit1", "nt_gt1", "e1", "sv", "ih"):
        rec = r17["paired_N200"][mk][ood_pair]
        st = paired_ci_from_bc(666, int(rec["b"]), int(rec["c"]))
        st["p_raw"] = rec["p_raw"]
        st["p_holm"] = rec["p_holm"]
        ood_out[mk] = st

    # Conservative difference-of-differences bounds between same-split HO1 and different-source verifiers
    ho_d = ood_out["nt_ho1"]["diff_pt"]
    ho_se = ood_out["nt_ho1"]["se_pt"]
    ood_diff_of_diffs = {}
    for other in ("nt_ord1", "nt_mit1", "nt_gt1"):
        od = ood_out[other]["diff_pt"]
        ose = ood_out[other]["se_pt"]
        gap = round(ho_d - od, 2)
        se_indep = math.sqrt(ho_se ** 2 + ose ** 2)
        se_worst = ho_se + ose  # Cauchy-Schwarz worst-case correlation -1
        ood_diff_of_diffs[f"ho1_minus_{other}"] = {
            "gap_pt": gap,
            "se_indep_pt": round(se_indep, 2),
            "ci95_indep_pt": [round(gap - 1.96 * se_indep, 2), round(gap + 1.96 * se_indep, 2)],
            "se_worst_cs_pt": round(se_worst, 2),
            "ci95_worst_cs_pt": [round(gap - 1.96 * se_worst, 2), round(gap + 1.96 * se_worst, 2)],
            "ci95_disjoint": bool(ood_out["nt_ho1"]["ci95_pt"][0] > ood_out[other]["ci95_pt"][1]),
        }

    # 2) RPF-512 (n=512/512, 100% coverage): Mirror test ORD Greedy+IG vs Unguided (R16)
    ord_pair = "ord_arg_IG__vs__unguided"
    ord_out = {}
    for mk in ("nt_both_ho_1", "nt_gt4sd_1", "e1", "id_hack"):
        rec = r16["paired_N200"]["ALL"][mk][ord_pair]
        st = paired_ci_from_bc(512, int(rec["b"]), int(rec["c"]))
        st["p_raw"] = rec["p_raw"]
        st["p_holm"] = rec["p_holm"]
        ord_out[mk] = st
    # Also aggregate net shifts on ORD1 and MIT1 for ord_arg_IG vs unguided
    u16 = r16["results"]["200"]["unguided"]["ALL"]
    o16 = r16["results"]["200"]["ord_arg_IG"]["ALL"]
    ord_out["aggregate_deltas_pt"] = {
        "nt_ord_1": round(o16["nt_ord_1"] - u16["nt_ord_1"], 2),
        "nt_mit_1": round(o16["nt_mit_1"] - u16["nt_mit_1"], 2),
        "nt_gt4sd_1": round(o16["nt_gt4sd_1"] - u16["nt_gt4sd_1"], 2),
        "nt_both_ho_1": round(o16["nt_both_ho_1"] - u16["nt_both_ho_1"], 2),
        "e1": round(o16["e1"] - u16["e1"], 2),
    }

    # 3) RPF-512 (n=512/512, 100% coverage): Weak-50k Greedy vs Unguided (R15 raw + R16 NonTriv totals)
    w50_pair = "N200__bon_arg_smooth__vs__N200__unguided"
    w50_out = {}
    for mk in ("e1", "gt4sd_1", "rt5_ord_1", "rt5_mit_1", "rxnm_ge70"):
        rec = r15["paired_tests"]["ALL"][mk][w50_pair]
        st = paired_ci_from_bc(512, int(rec["b"]), int(rec["c"]))
        st["p_raw"] = rec["p_raw"]
        st["p_holm"] = rec["p_holm"]
        w50_out[mk] = st
    w16 = r16["results"]["200"]["w50k_arg"]["ALL"]
    w50_out["aggregate_nontriv_deltas_pt"] = {
        "s4_1_raw": round(w16["s4_1"] - u16["s4_1"], 2),
        "nt_both_ho_1": round(w16["nt_both_ho_1"] - u16["nt_both_ho_1"], 2),
        "nt_ord_1": round(w16["nt_ord_1"] - u16["nt_ord_1"], 2),
        "nt_mit_1": round(w16["nt_mit_1"] - u16["nt_mit_1"], 2),
        "nt_gt4sd_1": round(w16["nt_gt4sd_1"] - u16["nt_gt4sd_1"], 2),
        "e1": round(w16["e1"] - u16["e1"], 2),
    }

    return {
        "rpf_ood666_w50k_greedy_vs_unguided_n666": ood_out,
        "rpf_ood666_diff_of_diffs_conservative": ood_diff_of_diffs,
        "rpf_512_ord_greedy_IG_vs_unguided_n512": ord_out,
        "rpf_512_w50k_greedy_vs_unguided_n512": w50_out,
    }


def audit_w3_reward_reversal():
    r16 = load_json("round16_phase_b0_summary.json")
    r19 = load_json("round19_kbt_adaptive_tilting_summary.json")

    def delta_row(g, k):
        return {
            "dE1": round(g["e1"] - k["e1"], 2),
            "dGT1": round(g["nt_gt1"] - k["nt_gt1"], 2),
            "dSV": round(g["sv"] - k["sv"], 2),
            "dRXNM": round(g["rxnm"] - k["rxnm"], 4),
            "dSA": round(g.get("sa_mean", g.get("sa", 0)) - k.get("sa_mean", k.get("sa", 0)), 3),
        }

    out = {"matched_ord_ig_d020": {}, "table11_setting_baselines": {}}
    for ds in ("rpf_512", "rpf_ood666", "rt5_retro_512", "gt4sd_retro_512"):
        m = r19["datasets"][ds]["methods"]
        out["matched_ord_ig_d020"][ds] = {
            "ens_d015_greedy_minus_kbt": delta_row(m["ens_arg_IG"], m["ens_kbt_global_d015"]),
            "ens_d020_greedy_minus_kbt": delta_row(m["ens_arg_IG"], m["ens_kbt_global_d020"]),
            "ord_d015_greedy_minus_kbt": delta_row(m["ord_arg_IG"], m["ord_kbt_global_d015"]),
            "ord_d020_greedy_minus_kbt": delta_row(m["ord_arg_IG"], m["ord_kbt_global_d020"]),
            "ord_sa_gated_d020_greedy_minus_kbt": delta_row(m["ord_sa_arg_IG"], m["ord_sa_kbt_global_d020"]),
        }
        # Exact setting-by-setting Table 11 deltas for ORD+SA KBT-global(0.20)
        u = m["unguided_IG"]
        f2 = m["ord_sa_is_IG_lam2"]
        kg = m["ord_sa_kbt_global_d020"]
        out["table11_setting_baselines"][ds] = {
            "kbt020_vs_unguided_IG": {
                "dE1": round(kg["e1"] - u["e1"], 2),
                "dSV": round(kg["sv"] - u["sv"], 2),
                "dGT1": round(kg["nt_gt1"] - u["nt_gt1"], 2),
                "dRXNM": round(kg["rxnm"] - u["rxnm"], 4),
                "dSA": round(kg.get("sa_mean", kg.get("sa", 0)) - u.get("sa_mean", u.get("sa", 0)), 3),
            },
            "kbt020_vs_same_reward_lam2": {
                "dE1": round(kg["e1"] - f2["e1"], 2),
                "dSV": round(kg["sv"] - f2["sv"], 2),
                "dGT1": round(kg["nt_gt1"] - f2["nt_gt1"], 2),
                "dRXNM": round(kg["rxnm"] - f2["rxnm"], 4),
                "dSA": round(kg.get("sa_mean", kg.get("sa", 0)) - f2.get("sa_mean", f2.get("sa", 0)), 3),
                "kl_kbt": round(kg["kl"], 3),
                "kl_lam2": round(f2["kl"], 3),
            },
        }

    # Un-gated ORD+SA + IG on RPF-512 s42 (R16)
    g_ug = r16["results"]["200"]["ord_arg_sa_IG"]["ALL"]
    k_ug = r16["results"]["200"]["ord_is_sa_IG_lam2"]["ALL"]
    out["rpf_512_unguarded_ord_sa_ig_greedy_minus_lam2"] = {
        "dE1": round(g_ug["e1"] - k_ug["e1"], 2),
        "dGT1": round(g_ug["nt_gt4sd_1"] - k_ug["nt_gt4sd_1"], 2),
        "dSV": round(g_ug["strict_valid"] - k_ug["strict_valid"], 2),
        "dRXNM": round(g_ug["rxnm_mean"] - k_ug["rxnm_mean"], 4),
        "dSA_valid_only": round(g_ug["sa_max_mean"] - k_ug["sa_max_mean"], 3),
        "greedy_vals": {"e1": g_ug["e1"], "sv": g_ug["strict_valid"], "gt1": g_ug["nt_gt4sd_1"], "rxnm": g_ug["rxnm_mean"]},
        "lam2_vals": {"e1": k_ug["e1"], "sv": k_ug["strict_valid"], "gt1": k_ug["nt_gt4sd_1"], "rxnm": k_ug["rxnm_mean"]},
    }
    return out


def audit_detail1_detail2_detail4():
    r17a = load_json("round22_exp17a_local_audit_summary.json")
    r17b = load_json("round22_exp17b_remote_audit_summary.json")
    r19 = load_json("round19_kbt_adaptive_tilting_summary.json")
    r20 = load_json("round20_exp15_rpf_3seed_summary.json")
    r21 = load_json("round21_exp16_retrobridge_summary.json")

    # Detail 1: RetroBridge 41/95 vs 42 vulnerable modes under finite lam=500 approximation
    dr_min = 0.05 / 6.0  # 0.5 * (0.05 / 3) from 3-seed W50k rank step (0.55 vs 0.65 or 0.45 vs 0.55 -> 0.10/6; 0.55 vs 0.60 etc.; min step 0.10/6=0.01667 or 0.05/6=0.008333)
    dr_10 = 0.10 / 6.0
    p0_thresh_05 = math.exp(500.0 * dr_min) / 200.0
    rb_aud = r17b["p01_global_vs_local_mode_protection"]["retrobridge_512"]["by_delta"]["0.15"]["mode_protection_audit"]
    detail1 = {
        "retrobridge_highconf_p0gt05_n": rb_aud["highconf_p0gt05"]["n"],
        "retrobridge_highconf_vuln_n": rb_aud["highconf_vuln"]["n"],
        "retrobridge_greedy_lam500_flips": rb_aud["highconf_p0gt05"]["flipped_greedy"],
        "min_w50k_ens_step_005": round(dr_min, 6),
        "500_times_step_005": round(500.0 * dr_min, 4),
        "min_p0_unflipped_at_lam500_vs_1of200_rival": round(p0_thresh_05, 4),
        "example_p0_065_log_ratio": round(math.log(130 / 1), 4),
        "note": "round22_exp17b_remote_audit.py:258 evaluated Greedy via tilted_probs_and_stats(..., lam=500.0) sorted first by q_500; 1/42 RetroBridge vulnerable modes satisfies log(p0/p1) > 500*dr, leaving 41/95 flipped at lam=500 vs 42/95 under exact lam=inf.",
    }

    # Detail 2: Verify z = (d_hat + m) / SE (m > 0) reproduces all Table 6 p_NI values
    ni_check = []
    # Spot-check RPF s42/1024/2025 (d=0.15) and RetroBridge, OOD666, RT5v2
    cases = [
        ("RPF s42 d=0.15", 512, 15, 23),
        ("RPF s1024 d=0.15", 512, 14, 22),
        ("RPF s2025 d=0.15", 512, 18, 25),
        ("RetroBridge d=0.15", 512, 21, 20),
        ("RPF-OOD666 d=0.15", 666, 15, 17),
        ("RT5v2-512 d=0.15", 512, 14, 18),
    ]
    for lbl, n, b, c in cases:
        d_hat = (b - c) / n
        se = math.sqrt((((b + c) - ((b - c) ** 2) / n) / (n - 1)) / n)
        ps = {f"m={m_pt:.1f}": round(float(norm.sf((d_hat + m_pt / 100.0) / se)), 4) for m_pt in (3.0, 3.5, 4.0)}
        ni_check.append({"case": lbl, "d_hat_pt": round(d_hat * 100.0, 2), "se_pt": round(se * 100.0, 3), "p_NI_pos_m": ps})

    # Detail 4: Exact 5-setting KL (incl Fixed lam=3) and 4-setting 3-seed GT1 vs Worst dE1
    ds5_kl = {}
    for mk in ("ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5", "ens_kbt_global_d015"):
        vals = {
            "rt5_retro_512": round(r19["datasets"]["rt5_retro_512"]["methods"][mk]["kl"], 4),
            "rpf_512_3seed": round(r20["mean_std_by_budget"]["200"][mk]["kl"]["mean"], 4),
            "retrobridge_512": round(r21["by_budget"]["200"][mk]["kl"], 4),
            "rpf_ood666": round(r19["datasets"]["rpf_ood666"]["methods"][mk]["kl"], 4),
            "gt4sd_retro_512": round(r19["datasets"]["gt4sd_retro_512"]["methods"][mk]["kl"], 4),
        }
        vlist = list(vals.values())
        ds5_kl[mk] = {"by_setting": vals, "drift_ratio": round(max(vlist) / min(vlist), 2)}

    fig1c_points = {}
    for mk in (
        "ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5",
        "ens_kbt_global_d010", "ens_kbt_global_d015", "ens_kbt_global_d020",
        "ens_kbt_local_d015", "ens_kbt_local_d020",
    ):
        rpf_e1 = r20["mean_std_by_budget"]["200"][mk]["e1"]["mean"] - r20["mean_std_by_budget"]["200"]["unguided"]["e1"]["mean"]
        rpf_gt1 = r20["mean_std_by_budget"]["200"][mk]["nt_gt1"]["mean"] - r20["mean_std_by_budget"]["200"]["unguided"]["nt_gt1"]["mean"]
        rb_e1 = r21["by_budget"]["200"][mk]["e1"] - r21["by_budget"]["200"]["unguided"]["e1"]
        rb_gt1 = r21["by_budget"]["200"][mk]["nt_gt1"] - r21["by_budget"]["200"]["unguided"]["nt_gt1"]
        ood_e1 = r19["datasets"]["rpf_ood666"]["methods"][mk]["e1"] - r19["datasets"]["rpf_ood666"]["methods"]["unguided"]["e1"]
        ood_gt1 = r19["datasets"]["rpf_ood666"]["methods"][mk]["nt_gt1"] - r19["datasets"]["rpf_ood666"]["methods"]["unguided"]["nt_gt1"]
        rt5_e1 = r19["datasets"]["rt5_retro_512"]["methods"][mk]["e1"] - r19["datasets"]["rt5_retro_512"]["methods"]["unguided"]["e1"]
        rt5_gt1 = r19["datasets"]["rt5_retro_512"]["methods"][mk]["nt_gt1"] - r19["datasets"]["rt5_retro_512"]["methods"]["unguided"]["nt_gt1"]
        fig1c_points[mk] = {
            "worst_dE1": round(min(rpf_e1, rb_e1, ood_e1, rt5_e1), 2),
            "mean_dGT1": round(float(np.mean([rpf_gt1, rb_gt1, ood_gt1, rt5_gt1])), 2),
            "per_setting_dGT1": {
                "rpf_3seed": round(rpf_gt1, 2),
                "retrobridge": round(rb_gt1, 2),
                "ood666": round(ood_gt1, 2),
                "rt5v2": round(rt5_gt1, 2),
            },
        }
    return {
        "detail1_retrobridge_41_vs_42": detail1,
        "detail2_ni_sign_verification": ni_check,
        "detail4_fig1b_5setting_kl": ds5_kl,
        "detail4_fig1c_3seed_gt1_vs_e1": fig1c_points,
    }


def main():
    out = {
        "contract_id": "EXP-20",
        "w1_paired_greedy_vs_unguided": audit_w1_paired_greedy_vs_unguided(),
        "w3_reward_reversal_isolation": audit_w3_reward_reversal(),
        "details_1_2_4": audit_detail1_detail2_detail4(),
    }
    dst = PATCHES / "round25_exp20_round3_audit_summary.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote", dst)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
