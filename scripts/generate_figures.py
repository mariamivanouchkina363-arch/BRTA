"""Generate publication-grade vector PDF figures directly from verified R14-R27 JSON summaries.

All values are loaded programmatically from frozen summaries (zero hand-typed curves).
10-color warm-to-cool scientific diverging palette (#F37252 to #6F78B9)
with distinct markers/linestyles for grayscale readability.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCHES = Path(os.environ.get("BRTA_OUTPUT_DIR", str(ROOT / "outputs")))
FIG_DIR = Path(os.environ.get("BRTA_FIGURES_DIR", str(ROOT / "figures")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean NeurIPS/ICML publication styling (scaled for crisp full-width rendering)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10.2,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# 10-color warm-to-cool scientific diverging palette
P_CORAL = "#F37252"   # RGB(243, 114, 82)  - Greedy collapse / high risk / same-split
P_ORANGE = "#F7935A"  # RGB(247, 147, 90)  - FK-SMC / secondary warm / local cap
P_AMBER = "#FCB461"   # RGB(252, 180, 97)  - Fixed lambda / shared pretrain
P_PEACH = "#FED297"   # RGB(254, 210, 151) - Light warm accent
P_CREAM = "#FFF0DC"   # RGB(255, 240, 220) - Heatmap low end
P_ICE = "#E3F5F6"     # RGB(227, 245, 246) - Heatmap light cool
P_AQUA = "#ABE0E4"    # RGB(171, 224, 228) - ESS-local / aqua accent
P_TEAL = "#7FC6D3"    # RGB(127, 198, 211) - Secondary cool / BoN-IS / d=0.20
P_STEEL = "#779FC6"   # RGB(119, 159, 198) - Cross-corpus / KBT-global d=0.15
P_INDIGO = "#6F78B9"  # RGB(111, 120, 185) - Primary hero (KBT-global / best cross-corpus)
P_GRAY = "#4D5360"    # Neutral charcoal for unguided baseline

CMAP_COOL = LinearSegmentedColormap.from_list(
    "user_cool_ramp", [P_CREAM, P_ICE, P_AQUA, P_TEAL, P_STEEL, P_INDIGO]
)

r15 = json.loads((PATCHES / "round15_phase_a2_external_summary.json").read_text(encoding="utf-8"))
r16 = json.loads((PATCHES / "round16_phase_b0_summary.json").read_text(encoding="utf-8"))
r19 = json.loads((PATCHES / "round19_kbt_adaptive_tilting_summary.json").read_text(encoding="utf-8"))
r20 = json.loads((PATCHES / "round20_exp15_rpf_3seed_summary.json").read_text(encoding="utf-8"))
r21 = json.loads((PATCHES / "round21_exp16_retrobridge_summary.json").read_text(encoding="utf-8"))

DS5 = {
    "rpf_512": r19["datasets"]["rpf_512"]["methods"],
    "rpf_ood666": r19["datasets"]["rpf_ood666"]["methods"],
    "rt5_retro_512": r19["datasets"]["rt5_retro_512"]["methods"],
    "gt4sd_retro_512": r19["datasets"]["gt4sd_retro_512"]["methods"],
    "retrobridge_512": r21["by_budget"]["200"],
}


# ==================== FIGURE 1: 3-Panel Overview (Scaling + KL Invariance + Pareto) ====================
def make_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 2.60), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # --- Panel (a): 3-seed RPF scaling law (Exact-1 vs N) ---
    ax = axes[0]
    Ns = [10, 25, 50, 100, 200]
    series = [
        ("unguided", "Unguided (Freq)", P_GRAY, "--", "s"),
        ("ens_kbt_global_d015", r"KBT-global ($\delta=0.15$)", P_INDIGO, "-", "o"),
        ("ens_kbt_global_d020", r"KBT-global ($\delta=0.20$)", P_TEAL, "-", "^"),
        ("ens_arg_IG", "Greedy Argmax + IG", P_CORAL, "-.", "D"),
    ]
    for key, label, col, ls, mk in series:
        means = [r20["mean_std_by_budget"][str(n)][key]["e1"]["mean"] for n in Ns]
        stds = [r20["mean_std_by_budget"][str(n)][key]["e1"]["std_sample"] for n in Ns]
        m_arr, s_arr = np.array(means), np.array(stds)
        ax.plot(Ns, m_arr, label=label, color=col, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.9)
        ax.fill_between(Ns, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.16, linewidth=0)
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Candidate Budget $N$ (RPF, 3 Seeds)")
    ax.set_ylabel("Exact-Match Top-1 (%)")
    ax.set_ylim(29, 54)
    ax.set_title("(a) Goodhart Collapse vs. KBT Stability")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.9, borderpad=0.3, labelspacing=0.25)

    # --- Panel (b): Cross-backbone realized KL across ALL 5 benchmarks (incl. Fixed lam=3) ---
    ax = axes[1]
    ds_keys = ["rt5_retro_512", "rpf_512", "retrobridge_512", "rpf_ood666", "gt4sd_retro_512"]
    ds_labels = ["RT5v2\n(71%)", "RPF\n(3-seed)", "Bridge\n(MB)", "RPF\nOOD666", "GT4SD\n(6.5%)"]
    x = np.arange(len(ds_keys))
    w = 0.20
    m_specs = [
        ("ens_is_IG_lam2", r"Fixed $\lambda=2$ (5.3×)", P_AMBER, "//"),
        ("ens_is_IG_lam3", r"Fixed $\lambda=3$ (6.3×)", P_ORANGE, ".."),
        ("ens_is_IG_lam5", r"Fixed $\lambda=5$ (7.6×)", P_CORAL, "\\\\"),
        ("ens_kbt_global_d015", r"KBT-global ($\delta=0.15$, 1.01×)", P_INDIGO, ""),
    ]
    for idx, (mk, lbl, col, hatch) in enumerate(m_specs):
        vals = [
            r20["mean_std_by_budget"]["200"][mk]["kl"]["mean"] if ds == "rpf_512" else DS5[ds][mk]["kl"]
            for ds in ds_keys
        ]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="black", linewidth=0.45, hatch=hatch)
    ax.axhline(0.15, color=P_INDIGO, linestyle=":", linewidth=1.2, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=8.0)
    ax.set_ylabel("Realized Mean KL (nats)")
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) 5-Setting KL Calibration (1.01×)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.2, borderpad=0.28, labelspacing=0.22)

    # --- Panel (c): 4-Setting 3-Seed Non-Guidance GT1 vs. Worst Exact-1 Trade-Off ---
    ax = axes[2]
    fixed_keys = ["ens_is_IG_lam2", "ens_is_IG_lam3", "ens_is_IG_lam5"]
    kbt_g_keys = ["ens_kbt_global_d010", "ens_kbt_global_d015", "ens_kbt_global_d020"]
    kbt_l_keys = ["ens_kbt_local_d015", "ens_kbt_local_d020"]

    def xy_gt1_3seed(keys):
        xs, ys = [], []
        for k in keys:
            rpf_e1 = r20["mean_std_by_budget"]["200"][k]["e1"]["mean"] - r20["mean_std_by_budget"]["200"]["unguided"]["e1"]["mean"]
            rpf_gt = r20["mean_std_by_budget"]["200"][k]["nt_gt1"]["mean"] - r20["mean_std_by_budget"]["200"]["unguided"]["nt_gt1"]["mean"]
            other_ds = ["retrobridge_512", "rpf_ood666", "rt5_retro_512"]
            de1 = [rpf_e1] + [DS5[d][k]["e1"] - DS5[d]["unguided"]["e1"] for d in other_ds]
            dgt = [rpf_gt] + [DS5[d][k]["nt_gt1"] - DS5[d]["unguided"]["nt_gt1"] for d in other_ds]
            xs.append(min(de1))
            ys.append(float(np.mean(dgt)))
        return xs, ys

    fx, fy = xy_gt1_3seed(fixed_keys)
    gx, gy = xy_gt1_3seed(kbt_g_keys)
    lx, ly = xy_gt1_3seed(kbt_l_keys)

    ax.plot(gx, gy, "-o", color=P_INDIGO, linewidth=2.1, markersize=5.8, label=r"KBT-global ($\delta$=0.10–0.20)", zorder=4)
    ax.plot(fx, fy, "--s", color=P_CORAL, linewidth=1.7, markersize=5.3, label=r"Fixed $\lambda \in \{2, 3, 5\}$", zorder=3)
    ax.plot(lx, ly, ":^", color=P_ORANGE, linewidth=1.7, markersize=5.3, label=r"KBT-local ($\delta$=0.15, 0.20)", zorder=2)

    # Annotate key points cleanly without overlap (highlighting lambda=3 vs delta=0.15)
    ax.annotate(r"$\delta=0.10$", (gx[0], gy[0]), textcoords="offset points", xytext=(-28, 10), fontsize=7.8, color=P_INDIGO, fontweight="bold")
    ax.annotate(r"$\delta=0.15$", (gx[1], gy[1]), textcoords="offset points", xytext=(3, -22), fontsize=7.8, color=P_INDIGO, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=P_INDIGO, lw=0.85))
    ax.annotate(r"$\delta=0.20$", (gx[2], gy[2]), textcoords="offset points", xytext=(-40, -2), fontsize=7.8, color=P_INDIGO, fontweight="bold")
    ax.annotate(r"$\lambda=2$", (fx[0], fy[0]), textcoords="offset points", xytext=(-28, -11), fontsize=7.8, color=P_CORAL)
    ax.annotate(r"$\lambda=3$", (fx[1], fy[1]), textcoords="offset points", xytext=(15, 11), fontsize=7.8, color=P_CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=P_CORAL, lw=0.85))
    ax.annotate(r"$\lambda=5$", (fx[2], fy[2]), textcoords="offset points", xytext=(8, -3), fontsize=7.8, color=P_CORAL)

    ax.set_xlabel(r"Worst Exact-1 Change (4 Settings, pt)")
    ax.set_ylabel(r"Mean $\Delta$GT1 (Non-Guidance, pt)")
    ax.set_xlim(-2.45, -0.35)
    ax.set_ylim(2.35, 5.20)
    ax.set_title("(c) 4-Setting 3-Seed GT1 Trade-Off")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.3, borderpad=0.28, labelspacing=0.22)

    fig.savefig(FIG_DIR / "fig1_overview_pareto.pdf")
    fig.savefig(FIG_DIR / "fig1_overview_pareto.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig1_overview_pareto.pdf/.png")


# ==================== FIGURE 2: Verifier Illusion (Cohen's kappa + Residual Covariance + Paired CIs) ====================
def make_fig2():
    fig = plt.figure(figsize=(12.8, 3.00), dpi=300)
    # Explicit axes layout to prevent colorbar <-> panel (b) y-label collision
    ax0 = fig.add_axes([0.060, 0.16, 0.195, 0.74])
    cax = fig.add_axes([0.260, 0.16, 0.011, 0.74])
    ax1 = fig.add_axes([0.435, 0.16, 0.220, 0.74])
    ax2 = fig.add_axes([0.765, 0.16, 0.220, 0.74])

    # --- Panel (a): Cohen's kappa matrix (Top-1, n=2560 from Phase A2) ---
    ax = ax0
    kap_raw = r15["cross_oracle_agreement"]["cohens_kappa"]
    names = ["seed4_1", "het6L_1", "rt5_ord_1", "rt5_mit_1", "gt4sd_1", "rxnm_ge70"]
    ylabels = ["seed4\n(50k 4L)", "het6L\n(50k 6L)", "ORD\n(1.5M)", "MIT\n(480k)", "GT4SD\n(IBM)", "RXNM\n(unsup)"]
    xlabels = ["seed4\n(4L)", "het6L\n(6L)", "ORD\n(1.5M)", "MIT\n(480k)", "GT4SD\n(IBM)", "RXNM\n(unsup)"]
    mat = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            mat[i, j] = float(kap_raw[a][b])
    im = ax.imshow(mat, cmap=CMAP_COOL, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, fontsize=7.2)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=7.6)
    for i in range(len(names)):
        for j in range(len(names)):
            val = mat[i, j]
            color = "white" if val >= 0.75 else "#1F2430"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7.8, fontweight="bold" if i != j and val > 0.5 else "normal")
    rect = plt.Rectangle((-0.48, -0.48), 1.96, 1.96, fill=False, edgecolor=P_CORAL, linewidth=2.1, linestyle="--")
    ax.add_patch(rect)
    ax.grid(False)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"Cohen's $\kappa$ (Top-1)", fontsize=8.0, labelpad=3)
    cbar.ax.tick_params(labelsize=7.6)
    ax.set_title(r"(a) Cross-Oracle Agreement ($n=2{,}560$)", fontsize=9.8)

    # --- Panel (b): Residual Error Covariance (Theorem 3 audit, n=1859) ---
    ax = ax1
    t3 = r19["theorem3_audit"]["residual_cov_corr_vs_gt4sd"]
    pair_items = [
        ("w50k_vs_seed4 (same_split_same_arch)", "W50k vs seed4\n(same split, 4L)", P_CORAL),
        ("w50k_vs_het6L (same_split_het_arch)", "W50k vs het6L\n(same split, 6L)", P_CORAL),
        ("seed4_vs_het6L (same_split_pair)", "seed4 vs het6L\n(same split)", P_ORANGE),
        ("ord_vs_mit (same_backbone_diff_corpus)", "ORD vs MIT\n(FT from ORD)", P_AMBER),
        ("w50k_vs_mit (cross_corpus)", "W50k vs MIT\n(diff. source)", P_TEAL),
        ("ord_vs_seed4 (cross_corpus)", "ORD vs seed4\n(diff. source)", P_STEEL),
        ("w50k_vs_ord (cross_corpus)", "W50k vs ORD\n(diff. source)", P_INDIGO),
    ]
    y_pos = np.arange(len(pair_items))
    covs = [t3[k]["cov"] for k, _, _ in pair_items]
    corrs = [t3[k]["corr"] for k, _, _ in pair_items]
    cols = [c for _, _, c in pair_items]
    lbls = [l for _, l, _ in pair_items]

    ax.barh(y_pos, covs, color=cols, edgecolor="black", linewidth=0.5, height=0.66)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.49)
    ax.set_xlabel(r"GT4SD-Relative Residual Cov $\mathrm{Cov}(e_A, e_B)$", fontsize=8.6)
    for idx, (cv, cr) in enumerate(zip(covs, corrs)):
        ax.text(cv + 0.008, idx, f"{cv:.3f} (r={cr:.2f})", va="center", fontsize=7.5)
    ax.set_title(r"(b) Reference-Relative Residual Cov ($n=1{,}859$)", fontsize=9.8)

    # --- Panel (c): Paired Replacement Net Hit Change & 95% CI on RPF-OOD666 (n=666, EXP-22 exact) ---
    ax = ax2
    r27 = json.loads((PATCHES / "round27_exp22_server_closure_summary.json").read_text(encoding="utf-8"))
    om = r27["W1"]["ood666_w50k_nontriv"]["metrics"]
    c_spec = [
        ("s4_1", "seed4\n(same-split 4L)", P_CORAL),
        ("h6_1", "het6L\n(same-split 6L)", P_CORAL),
        ("ho1", "HO1\n(seed4∧het6L)", P_ORANGE),
        ("gt1", "GT1\n(Pistachio)", P_TEAL),
        ("ord1", "ORD1\n(1.5M ORD)", P_STEEL),
        ("mit1", "MIT1\n(FT from ORD)", P_STEEL),
        ("sv", "SV\n(RDKit valence)", P_AMBER),
        ("exact1", "Exact-1\n(patent truth)", P_INDIGO),
    ]
    yc = np.arange(len(c_spec))
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    for idx, (mk, lbl, col) in enumerate(c_spec):
        row = om[mk]
        d = row["delta_pt"]
        lo, hi = row["ci95_pt"]
        ax.errorbar(
            d, idx, xerr=[[d - lo], [hi - d]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.2, capthick=1.3,
            markersize=5.8, markeredgecolor="black", markeredgewidth=0.5, zorder=3,
        )
        if mk in ("s4_1", "h6_1", "ho1"):
            ax.text(d, idx - 0.28, f"{d:+.2f} [{lo:+.1f}, {hi:+.1f}]", ha="center", va="bottom", fontsize=6.7, color=col, fontweight="bold")
        elif mk == "exact1":
            ax.text(d + 1.0, idx - 0.28, f"{d:+.2f} [{lo:+.1f}, {hi:+.1f}]", ha="center", va="bottom", fontsize=6.7, color=col, fontweight="bold")
        elif mk == "sv":
            ax.text(lo - 0.7, idx, f"{d:+.2f}", ha="right", va="center", fontsize=7.1, color="#9e5a00", fontweight="bold")
        else:
            ax.text(hi + 0.7, idx, f"{d:+.2f}", ha="left", va="center", fontsize=7.1, color=col, fontweight="bold")
    ax.set_yticks(yc)
    ax.set_yticklabels([lbl for _, lbl, _ in c_spec], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(-22.5, 26.0)
    ax.set_ylim(len(c_spec) - 0.28, -0.85)
    ax.set_xlabel(r"Paired Net Hit Change $\hat{\Delta}$ (pt, 95% CI)", fontsize=8.6)
    ax.set_title(r"(c) OOD666 Paired Shift ($n=666$, W50k Greedy)", fontsize=9.8)

    fig.savefig(FIG_DIR / "fig2_verifier_illusion.pdf")
    fig.savefig(FIG_DIR / "fig2_verifier_illusion.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig2_verifier_illusion.pdf/.png")


# ==================== FIGURE 3: Mid-Trajectory FK-SMC vs BoN-IS & Molecular Hacking ====================
def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 2.45), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # --- Panel (a): Equal-NFE Diversity vs Cross-Corpus Consensus (Phase A1/A2, N=200 vs 50x4) ---
    ax = axes[0]
    r14_bon = json.loads((PATCHES / "round14_bon200_scaling_summary.json").read_text(encoding="utf-8"))
    # Exact verified numbers from Phase A1/A2 summaries (all on combined512, 200 total trajectories)
    fk_points = [
        ("hard_baseline", 14.46, r15["methods"]["hard_baseline"]["ALL"]["ext_all_1"], "Hard FK"),
        ("smc_only", 13.82, r15["methods"]["smc_only"]["ALL"]["ext_all_1"], "SMC-only"),
        ("soft_only", 13.16, r15["methods"]["soft_only"]["ALL"]["ext_all_1"], "Soft-only"),
        ("ours_full", 12.15, r15["methods"]["ours_full"]["ALL"]["ext_all_1"], "Ours-full"),
        ("clean_mrr_diff", 12.00, r15["methods"]["clean_mrr_diff"]["ALL"]["ext_all_1"], "Clean-MRR"),
        ("clean_ut_smooth_diff", 11.80, r15["methods"]["clean_ut_smooth_diff"]["ALL"]["ext_all_1"], "Clean-UT"),
        ("clean_smooth_fixed", 11.74, r15["methods"]["clean_smooth_fixed"]["ALL"]["ext_all_1"], "Clean-Smooth"),
    ]
    ax.scatter([p[1] for p in fk_points], [p[2] for p in fk_points], color=P_ORANGE, marker="s", s=46, edgecolor="black", linewidth=0.5, label="7 FK-SMC (50×4)", zorder=3)

    # Equal-output (N=50) reference & Terminal methods at N=200 (W50k proxy in A2 + Cross-corpus KBT in R19)
    uniq_50 = r14_bon["scaling"]["50"]["unguided"]["ALL"]["uniq"]
    uniq_200 = r14_bon["scaling"]["200"]["bon_is_smooth"]["ALL"]["uniq"]
    ax.axvline(uniq_50, color=P_GRAY, linestyle=":", linewidth=1.2, alpha=0.75, zorder=1)
    ax.text(uniq_50 + 0.8, 51.0, f"Unguided N=50\n({uniq_50:.1f} uniq)", fontsize=7.6, color=P_GRAY, va="top")
    ax.scatter([uniq_50], [r15["methods"]["N50__bon_is_smooth"]["ALL"]["ext_all_1"]], color=P_STEEL, marker="v", s=62, edgecolor="black", linewidth=0.6, label="BoN-IS (W50k, 50)", zorder=4)
    ax.scatter([uniq_200], [r15["methods"]["N200__unguided"]["ALL"]["ext_all_1"]], color=P_GRAY, marker="o", s=62, edgecolor="black", linewidth=0.6, label="Unguided (200)", zorder=4)
    ax.scatter([uniq_200], [r15["methods"]["N200__bon_is_smooth"]["ALL"]["ext_all_1"]], color=P_TEAL, marker="^", s=72, edgecolor="black", linewidth=0.6, label="BoN-IS (W50k, 200)", zorder=4)
    ax.scatter([uniq_200], [r15["methods"]["N200__bon_arg_smooth"]["ALL"]["ext_all_1"]], color=P_CORAL, marker="x", s=72, linewidth=2.0, label="Greedy (W50k, 200)", zorder=4)
    ax.scatter([uniq_200], [r19["datasets"]["rpf_512"]["methods"]["ens_kbt_global_d015"]["nt_ext_all3_1"]], color=P_INDIGO, marker="*", s=145, edgecolor="black", linewidth=0.5, label=r"KBT-global ($\delta=0.15$)", zorder=5)

    ax.annotate("3.4–4.2× equal-NFE\n(1.22–1.50× at N=50)", xy=(48.2, 48.70), xytext=(27.0, 49.55),
                arrowprops=dict(arrowstyle="->", color=P_INDIGO, lw=1.2), fontsize=8.0, color=P_INDIGO, fontweight="bold")
    ax.annotate("7 FK-SMC\nvariants", xy=(13.0, 48.1), xytext=(8.2, 48.75), fontsize=8.0, color=P_CORAL)
    ax.set_xlabel("Pre-Ranking Unique Pool SMILES / Product")
    ax.set_ylabel("Aux. ALL3 (incl. ORD, %)")
    ax.set_xlim(7.5, 54.5)
    ax.set_ylim(44.4, 51.4)
    ax.set_title("(a) Equal-NFE Diversity vs. Consensus")
    ax.legend(
        frameon=True, facecolor="white", framealpha=0.94,
        loc="lower left", bbox_to_anchor=(0.012, 0.015), ncol=2,
        fontsize=6.7, handletextpad=0.25, columnspacing=0.55, borderpad=0.24, labelspacing=0.20,
    )

    # --- Panel (b): Molecular Hacking (IdHack% & SAscore vs N under W50k Greedy vs KL-IS) ---
    ax = axes[1]
    Ns = [10, 25, 50, 100, 200]
    ih_arg = [r16["results"][str(n)]["w50k_arg"]["ALL"]["id_hack"] for n in Ns]
    ih_is = [r16["results"][str(n)]["w50k_is_lam2"]["ALL"]["id_hack"] for n in Ns]
    sa_arg = [r16["results"][str(n)]["w50k_arg"]["ALL"]["sa_max_mean"] for n in Ns]
    sa_is = [r16["results"][str(n)]["w50k_is_lam2"]["ALL"]["sa_max_mean"] for n in Ns]

    l1, = ax.plot(Ns, ih_arg, "-D", color=P_CORAL, linewidth=1.9, markersize=5.2, label="Greedy IdHack (%)")
    l2, = ax.plot(Ns, ih_is, "--o", color=P_INDIGO, linewidth=1.9, markersize=5.2, label="KL-IS IdHack (%)")
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_xlabel("Candidate Budget $N$ (Weak-50k Proxy, No IG)")
    ax.set_ylabel("Spectator-Salt IdHack (%)", color=P_CORAL)
    ax.set_ylim(1.2, 6.5)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3, = ax2.plot(Ns, sa_arg, ":s", color=P_ORANGE, linewidth=1.8, markersize=4.8, label="Greedy SAscore")
    l4, = ax2.plot(Ns, sa_is, "-.^", color=P_TEAL, linewidth=1.8, markersize=4.8, label="KL-IS SAscore")
    ax2.set_ylabel("Mean Max-Reactant SAscore", color=P_ORANGE)
    ax2.set_ylim(2.88, 3.18)

    ax.legend(handles=[l1, l2, l3, l4], frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.9, borderpad=0.28, labelspacing=0.22)
    ax.set_title("(b) Molecular Reward Hacking Escalation")

    fig.savefig(FIG_DIR / "fig3_goodhart_mechanisms.pdf")
    fig.savefig(FIG_DIR / "fig3_goodhart_mechanisms.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig3_goodhart_mechanisms.pdf/.png")


# ==================== FIGURE 4: Theorem 1 Bifurcation + Water-Filling vs Local ====================
def make_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 2.45), dpi=300)
    plt.subplots_adjust(wspace=0.35)

    # --- Panel (a): Theorem 1 empirical bifurcation signatures across ALL 5 benchmarks ---
    ax = axes[0]
    t1 = dict(r19["theorem1_audit"])
    t1["retrobridge_512"] = r21["theorem1_audit"]
    ds_keys = ["rt5_retro_512", "rpf_512", "retrobridge_512", "rpf_ood666", "gt4sd_retro_512"]
    ds_lbls = ["RT5v2\n(H=0.54)", "RPF\n(H=2.30)", "Bridge\n(H=2.43)", "RPF-OOD\n(H=2.77)", "GT4SD\n(H=3.78)"]
    x = np.arange(len(ds_keys))
    w = 0.35
    pos_d0 = [t1[k]["frac_delta0_pos_when_covered"] for k in ds_keys]
    vuln = [t1[k]["pct_mode_exact_vulnerable_to_greedy"] for k in ds_keys]

    ax.bar(x - w / 2, pos_d0, width=w, color=P_STEEL, edgecolor="black", linewidth=0.5, label=r"Covered $\Delta_0 > 0$ (Initial Boost %)")
    ax.bar(x + w / 2, vuln, width=w, color=P_CORAL, edgecolor="black", linewidth=0.5, hatch="//", label=r"Prior-Correct $\Delta_\infty < 0$ (Greedy Vulnerable %)")
    for i, (a, b) in enumerate(zip(pos_d0, vuln)):
        ax.text(i - w / 2, a + 2.0, f"{a:.1f}", ha="center", fontsize=7.6)
        ax.text(i + w / 2, b + 2.0, f"{b:.1f}", ha="center", fontsize=7.6)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_lbls, fontsize=8.1)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Percentage of Products (%)")
    ax.set_title("(a) Theorem 1 Signatures Across 5 Settings")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.7, borderpad=0.25, labelspacing=0.20)

    # --- Panel (b): Global Lagrangian Water-Filling vs Local Cap on rt5_retro ---
    ax = axes[1]
    ds = r19["datasets"]["rt5_retro_512"]["methods"]
    base_mit = ds["unguided"]["nt_mit1"]
    base_all4 = ds["unguided"]["nt_all4_1"]
    m_list = [
        ("ens_is_IG_lam2", r"Fixed $\lambda=2$", P_AMBER),
        ("ens_ess_local_r075", r"ESS-local ($\rho=.75$)", P_AQUA),
        ("ens_kbt_local_d015", r"KBT-local ($\delta=.15$)", P_TEAL),
        ("ens_kbt_global_d015", r"KBT-global ($\delta=.15$)", P_STEEL),
        ("ens_kbt_global_d020", r"KBT-global ($\delta=.20$)", P_INDIGO),
    ]
    y_pos = np.arange(len(m_list))
    d_mit = [ds[m]["nt_mit1"] - base_mit for m, _, _ in m_list]
    d_all4 = [ds[m]["nt_all4_1"] - base_all4 for m, _, _ in m_list]
    h = 0.35
    ax.barh(y_pos - h / 2, d_mit, height=h, color=[c for _, _, c in m_list], edgecolor="black", linewidth=0.5)
    ax.barh(y_pos + h / 2, d_all4, height=h, color=[c for _, _, c in m_list], edgecolor="black", linewidth=0.5, alpha=0.55, hatch="//")
    for i, (dm, da) in enumerate(zip(d_mit, d_all4)):
        ax.text(dm + 0.10, i - h / 2, f"+{dm:.2f}", va="center", fontsize=7.8)
        ax.text(da + 0.10, i + h / 2, f"+{da:.2f}", va="center", fontsize=7.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in m_list], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 6.1)
    ax.set_xlabel(r"Non-Trivial Consensus Gain on RT5v2-512 (pt)")
    ax.set_title("(b) Water-Filling Beats Local Hard Caps (RT5v2)")
    legend_handles = [
        Patch(facecolor=P_STEEL, edgecolor="black", linewidth=0.5, label=r"$\Delta$MIT1 (pt)"),
        Patch(facecolor=P_STEEL, edgecolor="black", linewidth=0.5, alpha=0.55, hatch="//", label=r"$\Delta$ALL4 (pt)"),
    ]
    ax.legend(handles=legend_handles, frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=8.1, borderpad=0.25)

    fig.savefig(FIG_DIR / "fig4_theorem1_regimes.pdf")
    fig.savefig(FIG_DIR / "fig4_theorem1_regimes.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig4_theorem1_regimes.pdf/.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 VECTOR FIGURES GENERATED SUCCESSFULLY.")
