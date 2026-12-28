"""Round 26 (EXP-21): Round-4 ICML review quantitative audit (zero-GPU, local frozen JSONs only).

Audits:
  - W1: Symmetric single-model vs. joint HO1 comparisons (RPF-512 s4_1 from R16; notes OOD666 seed4/het6L require offline GPU server).
  - W2: Precise Table 12 reward-reversal matrix (reversal vs. same-sign expansion), interaction effect
        I = (G_SA - K_SA) - (G_ORD - K_ORD), and OOD666 gated SV exact McNemar minimum-p check.
  - W3: Fréchet–Hoeffding bounds for the unmeasured 2x2 cross-tabulation (HO1 gained x Exact-1 lost) on OOD666.
  - W4: Explicit combined512 vs. OOD666 overlap accounting (73 shared, 593 disjoint pending offline IDs).
  - Technical details: Exact ORD+SA / delta_SA / invalid-molecule penalty definition and Table 7/8 (lam=500)
    vs. Tables 1/2/5/6/10/11/12 (exact lexicographic argmax) implementation audit.
"""
import json
import math
import os
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
PATCHES = Path(os.environ.get("BRTA_OUTPUT_DIR", str(ROOT / "outputs")))
OUT_JSON = PATCHES / "round26_exp21_round4_audit_summary.json"


def ci95_from_bc(n: int, b: int, c: int):
    d = (b - c) / n
    s2 = ((b + c) - ((b - c) ** 2) / n) / (n - 1)
    se = math.sqrt(max(s2, 0.0) / n)
    return {
        "n": n,
        "b_0to1": b,
        "c_1to0": c,
        "diff_pt": round(d * 100.0, 2),
        "se_pt": round(se * 100.0, 2),
        "ci95_pt": [round((d - 1.959964 * se) * 100.0, 2), round((d + 1.959964 * se) * 100.0, 2)],
    }


def main():
    r16 = json.loads((PATCHES / "round16_phase_b0_summary.json").read_text(encoding="utf-8"))
    r17 = json.loads((PATCHES / "round17_phase_b1_ood666_summary.json").read_text(encoding="utf-8"))
    r19 = json.loads((PATCHES / "round19_kbt_adaptive_tilting_summary.json").read_text(encoding="utf-8"))

    # --- W1: Single-model seed4 (s4_1) vs joint HO1 vs single-model ORD1/MIT1/GT1 on RPF-512 (R16) ---
    u = r16["results"]["200"]["unguided"]["ALL"]
    wa = r16["results"]["200"]["w50k_arg"]["ALL"]
    oa = r16["results"]["200"]["ord_arg_IG"]["ALL"]
    w1_rpf512_single_model = {
        "w50k_greedy_vs_voting_noIG": {
            "s4_1_single_raw": {"voting": u["s4_1"], "greedy": wa["s4_1"], "delta_pt": round(wa["s4_1"] - u["s4_1"], 2)},
            "both_ho_1_joint_raw": {"voting": u["both_ho_1"], "greedy": wa["both_ho_1"], "delta_pt": round(wa["both_ho_1"] - u["both_ho_1"], 2)},
            "both_ho_1_joint_nontriv": {"voting": u["nt_both_ho_1"], "greedy": wa["nt_both_ho_1"], "delta_pt": round(wa["nt_both_ho_1"] - u["nt_both_ho_1"], 2)},
            "ord_1_single_raw": {"voting": u["rt5_ord_1"], "greedy": wa["rt5_ord_1"], "delta_pt": round(wa["rt5_ord_1"] - u["rt5_ord_1"], 2)},
            "ord_1_single_nontriv": {"voting": u["nt_ord_1"], "greedy": wa["nt_ord_1"], "delta_pt": round(wa["nt_ord_1"] - u["nt_ord_1"], 2)},
            "mit_1_single_raw": {"voting": u["rt5_mit_1"], "greedy": wa["rt5_mit_1"], "delta_pt": round(wa["rt5_mit_1"] - u["rt5_mit_1"], 2)},
            "mit_1_single_nontriv": {"voting": u["nt_mit_1"], "greedy": wa["nt_mit_1"], "delta_pt": round(wa["nt_mit_1"] - u["nt_mit_1"], 2)},
            "gt4sd_1_single_raw": {"voting": u["gt4sd_1"], "greedy": wa["gt4sd_1"], "delta_pt": round(wa["gt4sd_1"] - u["gt4sd_1"], 2)},
            "gt4sd_1_single_nontriv": {"voting": u["nt_gt4sd_1"], "greedy": wa["nt_gt4sd_1"], "delta_pt": round(wa["nt_gt4sd_1"] - u["nt_gt4sd_1"], 2)},
            "e1": {"voting": u["e1"], "greedy": wa["e1"], "delta_pt": round(wa["e1"] - u["e1"], 2)},
            "id_hack": {"voting": u["id_hack"], "greedy": wa["id_hack"], "delta_pt": round(wa["id_hack"] - u["id_hack"], 2)},
        },
        "ord_greedy_IG_vs_voting": {
            "s4_1_single_raw": {"voting": u["s4_1"], "greedy": oa["s4_1"], "delta_pt": round(oa["s4_1"] - u["s4_1"], 2)},
            "both_ho_1_joint_nontriv": {"voting": u["nt_both_ho_1"], "greedy": oa["nt_both_ho_1"], "delta_pt": round(oa["nt_both_ho_1"] - u["nt_both_ho_1"], 2)},
            "ord_1_single_raw": {"voting": u["rt5_ord_1"], "greedy": oa["rt5_ord_1"], "delta_pt": round(oa["rt5_ord_1"] - u["rt5_ord_1"], 2)},
            "ord_1_single_nontriv": {"voting": u["nt_ord_1"], "greedy": oa["nt_ord_1"], "delta_pt": round(oa["nt_ord_1"] - u["nt_ord_1"], 2)},
            "mit_1_single_raw": {"voting": u["rt5_mit_1"], "greedy": oa["rt5_mit_1"], "delta_pt": round(oa["rt5_mit_1"] - u["rt5_mit_1"], 2)},
            "mit_1_single_nontriv": {"voting": u["nt_mit_1"], "greedy": oa["nt_mit_1"], "delta_pt": round(oa["nt_mit_1"] - u["nt_mit_1"], 2)},
            "gt4sd_1_single_raw": {"voting": u["gt4sd_1"], "greedy": oa["gt4sd_1"], "delta_pt": round(oa["gt4sd_1"] - u["gt4sd_1"], 2)},
            "gt4sd_1_single_nontriv": {"voting": u["nt_gt4sd_1"], "greedy": oa["nt_gt4sd_1"], "delta_pt": round(oa["nt_gt4sd_1"] - u["nt_gt4sd_1"], 2)},
            "e1": {"voting": u["e1"], "greedy": oa["e1"], "delta_pt": round(oa["e1"] - u["e1"], 2)},
        },
        "ood666_single_model_status": "seed4_alone and het6L_alone not saved in round17_phase_b1_ood666_summary.json; awaiting offline GPU server cache.",
    }

    # OOD666 Voting/Greedy/Delta/95%CI for Figure 2(c) & Main-Text Table
    r17_u = r17["results"]["200"]["unguided"]
    r17_g = r17["results"]["200"]["w50k_arg"]
    ood666_paired_rows = []
    for mk, label, role in [
        ("nt_ho1", "HO1 (seed4∧het6L)", "same_split_joint"),
        ("nt_gt1", "GT1 (Pistachio)", "non_guidance_single"),
        ("nt_ord1", "ORD1 (1.5M ORD)", "diff_source_single"),
        ("nt_mit1", "MIT1 (FT from ORD)", "diff_source_single"),
        ("sv", "SV (RDKit valence)", "chemistry_rule"),
        ("e1", "Exact-1 (patent)", "ground_truth"),
    ]:
        pr = r17["paired_N200"][mk]["w50k_arg__vs__unguided"]
        ci = ci95_from_bc(666, int(pr["b"]), int(pr["c"]))
        ood666_paired_rows.append({
            "metric": mk,
            "label": label,
            "role": role,
            "voting": r17_u[mk],
            "greedy": r17_g[mk],
            "p_raw": pr["p_raw"],
            "p_holm": pr["p_holm"],
            **ci,
        })

    # --- W2: Exact Table 12 matrix, Interaction I = (G_SA - K_SA) - (G_ORD - K_ORD), and OOD666 SV p-min ---
    w2_matrix = {}
    for ds in ("rpf_512", "rpf_ood666"):
        ms = r19["datasets"][ds]["methods"]
        n = int(r19["datasets"][ds]["n"])
        go, ko = ms["ord_arg_IG"], ms["ord_kbt_global_d020"]
        gs, ks = ms["ord_sa_arg_IG"], ms["ord_sa_kbt_global_d020"]
        ds_out = {"n": n, "metrics": {}}
        for mk, label, digits in [
            ("e1", "Exact-1", 2),
            ("nt_gt1", "GT1", 2),
            ("sv", "SV", 2),
            ("rxnm", "RXNM", 4),
            ("sa", "SAscore", 3),
        ]:
            d_ord = round(go[mk] - ko[mk], digits)
            d_sa = round(gs[mk] - ks[mk], digits)
            inter = round(d_sa - d_ord, digits)
            if d_ord * d_sa < 0:
                pattern = "sign_reversal"
            elif d_ord >= 0 and d_sa > d_ord:
                pattern = "same_sign_positive_expansion"
            elif d_ord <= 0 and d_sa < d_ord:
                pattern = "same_sign_negative_expansion"
            else:
                pattern = "same_sign"
            ds_out["metrics"][label] = {
                "ord_greedy": go[mk],
                "ord_kbt020": ko[mk],
                "sa_greedy": gs[mk],
                "sa_kbt020": ks[mk],
                "delta_ord_greedy_minus_kbt": d_ord,
                "delta_sa_greedy_minus_kbt": d_sa,
                "interaction_I": inter,
                "pattern": pattern,
            }
        w2_matrix[ds] = ds_out

    # Exact McNemar checks on OOD666 gated ORD+SA
    ood_sv_g = round(r19["datasets"]["rpf_ood666"]["methods"]["ord_sa_arg_IG"]["sv"] * 666 / 100)
    ood_sv_k = round(r19["datasets"]["rpf_ood666"]["methods"]["ord_sa_kbt_global_d020"]["sv"] * 666 / 100)
    ood_sv_net = ood_sv_g - ood_sv_k
    r17_sa_sv = r17["paired_N200"]["sv"]["ord_is_sa_clean_lam2__vs__ord_arg_sa_clean"]
    r17_sa_gt = r17["paired_N200"]["nt_gt1"]["ord_is_sa_clean_lam2__vs__ord_arg_sa_clean"]
    r17_sa_rx = r17["paired_N200"]["wilcoxon_rxnm"]["ord_is_sa_clean_lam2__vs__ord_arg_sa_clean"]
    r17_sa_e1 = r17["paired_N200"]["e1"]["ord_is_sa_clean_lam2__vs__ord_arg_sa_clean"]

    w2_ood_significance = {
        "sv_greedy_vs_kbt020": {
            "greedy_hits": f"{ood_sv_g}/666 ({r19['datasets']['rpf_ood666']['methods']['ord_sa_arg_IG']['sv']:.2f}%)",
            "kbt020_hits": f"{ood_sv_k}/666 ({r19['datasets']['rpf_ood666']['methods']['ord_sa_kbt_global_d020']['sv']:.2f}%)",
            "net_hits": ood_sv_net,
            "min_possible_exact_two_sided_mcnemar_p": float(binomtest(ood_sv_net, ood_sv_net, 0.5).pvalue),
            "note": "Exact p cannot be below 0.0625 even if all 5 discordant pairs favored Greedy; paired vectors unavailable for KBT(0.20) vs Greedy.",
        },
        "r17_logged_lam2_vs_greedy_sa_gated": {
            "e1": r17_sa_e1,
            "sv": r17_sa_sv,
            "sv_check_binom_p": round(float(binomtest(int(r17_sa_sv["b"]), int(r17_sa_sv["b"]) + int(r17_sa_sv["c"]), 0.5).pvalue), 6),
            "nt_gt1": r17_sa_gt,
            "wilcoxon_rxnm": r17_sa_rx,
        },
        "interaction_bootstrap_status": "Four-way paired bootstrap 95% CIs for I require per-product prediction vectors from the offline GPU server.",
    }

    # --- W3: Fréchet bounds on OOD666 2x2 cross-tabulation (HO1 gained x Exact-1 lost) ---
    ho1_b, e1_c, n_ood = 108, 99, 666
    w3_frechet = {
        "n": n_ood,
        "ho1_gained_0to1": ho1_b,
        "e1_lost_1to0": e1_c,
        "n11_min_frechet": max(0, ho1_b + e1_c - n_ood),
        "n11_max_frechet": min(ho1_b, e1_c),
        "status": "Joint 2x2 cell counts require per-product vectors from the offline GPU server.",
    }

    # --- W4: Independent product overlap accounting ---
    w4_overlap = {
        "combined512_total": 512,
        "combined512_id": 439,
        "combined512_ood_shared_with_ood666": 73,
        "ood666_total": 666,
        "ood666_disjoint_from_combined512": 593,
        "status": "Local JSONs lack per-product IDs to exclude the 73 shared products from OOD666; isolating n=593 requires the offline GPU server.",
    }

    # --- Technical details: Greedy implementation & delta_SA formula audit ---
    tech_audit = {
        "greedy_implementation_audit": {
            "exact_lexicographic_argmax_lambda_inf": [
                "Table 1 (Terminal Greedy, W50k, R14/R16)",
                "Table 2 (Greedy Arg+IG, R17/R19/R20/R21)",
                "Table 5 (EXP-15 3-seed RPF-512, R20)",
                "Table 10 / Main paired table (R15/R16/R17)",
                "Table 12 (ORD and ORD+SA Greedy, R16/R17/R19)",
            ],
            "finite_lambda_500_approximation_q500_before_r": [
                "Table 7 row D (Ens Greedy + IG, round22_exp17b_remote_audit.py:481)",
                "Table 8 (lam=500 Greedy column, round22_exp17b_remote_audit.py:258)",
            ],
            "source_verification": "round16_phase_b0_strong_proxy.py:328-338 sorts by (-r, -cnt, gen_rank); round22_exp17b_remote_audit.py:258,481 calls tilted_probs_and_stats(..., 500.0) then rank_from_q(..., is_inf_limit=True) which sorts by (-round(q_500, 14), -r, -cnt, gen_rank).",
        },
        "delta_sa_and_gating_formula": {
            "delta_sa": "max_{f in frags(x)} SAscore(f) - SAscore(y) (round16_phase_b0_strong_proxy.py:256-257)",
            "reward_formula": "r_ORD+SA(x,y) = r_ORD_smooth(x,y) - 0.15 * sa_pen(x,y)",
            "unguarded_R16": "sa_pen = max(0.0, delta_sa) if delta_sa is not None else 0.0 (zero penalty on sanitization failure; lines 558-564)",
            "validity_gated_R17_R19": "sa_pen = max(0.0, delta_sa) if (strict_valid and delta_sa is not None) else 5.0 (fixed -0.75 penalty on sanitization failure; R17:560-568, R19:388-396)",
            "sa_reporting": "RDKit SAscore averages omit invalid molecules; strict_valid checks Chem.MolFromSmiles(x, sanitize=True) is not None.",
        },
    }

    summary = {
        "contract_id": "EXP-21",
        "w1_rpf512_single_model_audit": w1_rpf512_single_model,
        "w1_ood666_paired_rows": ood666_paired_rows,
        "w2_table12_matrix_and_interaction": w2_matrix,
        "w2_ood666_significance": w2_ood_significance,
        "w3_ood666_frechet_bounds": w3_frechet,
        "w4_overlap_accounting": w4_overlap,
        "technical_audit": tech_audit,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print("RPF-512 single-model s4_1 (W50k Greedy - Voting):", w1_rpf512_single_model["w50k_greedy_vs_voting_noIG"]["s4_1_single_raw"])
    print("RPF-512 single-model s4_1 (ORD Greedy+IG - Voting):", w1_rpf512_single_model["ord_greedy_IG_vs_voting"]["s4_1_single_raw"])
    print("OOD666 gated SV min exact p (net=5):", w2_ood_significance["sv_greedy_vs_kbt020"]["min_possible_exact_two_sided_mcnemar_p"])
    print("OOD666 R17 lam2 vs Greedy gated SA SV:", r17_sa_sv)


if __name__ == "__main__":
    main()
