"""Final comprehensive analysis for Round 11 (512 products: 439 ID + 73 OOD).

Compares:
  - 4 formal steered variants: ours_full, soft_only, smc_only, hard_baseline
  - 512 unguided baseline (frequency-ranked top-1)
  - Terminal Best-of-50 reranking baselines on the same 50 unguided trajectories:
      * Terminal-IS (lambda=2.0) and Greedy Argmax for:
          - hard_s1 (seed1 fwd-top1 binary)
          - soft_alpha (3-seed fwd-top5 mean, alpha=1)
          - soft_ab (3-seed variance-penalized: mean + 0.5*(1-var))
          - ours_abg (3-seed mean + 0.5*(1-var) + 0.3*tanimoto_s1)
  - Unguided coverage upper bound (@50)

Reports BOTH forward top-5 (Round 11 native logged metric) and forward top-1
(strict RT@top1 metric matching Round 10 / RSF Table 4), plus Exact top-1/3/5,
diversity, Exact-1 seesaw migration matrices, and exact two-sided McNemar tests.
"""
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
VARIANTS = ("ours_full", "soft_only", "smc_only", "hard_baseline")


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def select_freq_ranked(cands):
    usable = [c for c in cands if c.get("smiles")]
    if not usable:
        return None, []
    cnt = Counter(c["smiles"] for c in usable)
    ordered = sorted(usable, key=lambda c: (-cnt[c["smiles"]], c["generation_rank"]))
    seen, ranked = set(), []
    for c in ordered:
        s = c["smiles"]
        if s not in seen:
            seen.add(s)
            ranked.append(s)
    return ordered[0], ranked


def rerank_terminal(cands, reward_fn, mode="is", lam=2.0):
    """Rerank 50 unguided candidates purely at t=1 (zero mid-trajectory SMC).

    mode='is': weight each particle by exp(lam * r), sum per unique SMILES.
    mode='argmax': rank unique SMILES by reward r desc, tie-break by count desc then rank asc.
    """
    usable = [c for c in cands if c.get("smiles")]
    if not usable:
        return None, []
    cnt = Counter(c["smiles"] for c in usable)
    first_cand = {}
    for c in sorted(usable, key=lambda x: x["generation_rank"]):
        if c["smiles"] not in first_cand:
            first_cand[c["smiles"]] = c

    if mode == "is":
        scores = defaultdict(float)
        for c in usable:
            scores[c["smiles"]] += math.exp(lam * reward_fn(c))
        ranked = sorted(
            first_cand.keys(),
            key=lambda s: (-scores[s], -cnt[s], first_cand[s]["generation_rank"]),
        )
    elif mode == "argmax":
        ranked = sorted(
            first_cand.keys(),
            key=lambda s: (-reward_fn(first_cand[s]), -cnt[s], first_cand[s]["generation_rank"]),
        )
    else:
        raise ValueError(mode)
    return first_cand[ranked[0]], ranked


def record_metrics(is_ood, top, ranked, exact_smi, h5_map=None, h1_map=None, uniq=0, uniq_strict=0):
    if h5_map is None:
        h5_map = (top.get("per_seed_hit") or {}) if top else {}
    if h1_map is None:
        h1_map = (top.get("per_seed_hit_top1") or {}) if top else {}
    s1_5, s2_5, s3_5 = bool(h5_map.get("s1")), bool(h5_map.get("s2")), bool(h5_map.get("s3"))
    s1_1, s2_1, s3_1 = bool(h1_map.get("s1")), bool(h1_map.get("s2")), bool(h1_map.get("s3"))
    rt5_v2 = (int(s1_5) + int(s2_5) + int(s3_5)) >= 2
    rt5_v3 = (int(s1_5) + int(s2_5) + int(s3_5)) == 3
    rt1_v2 = (int(s1_1) + int(s2_1) + int(s3_1)) >= 2
    rt1_v3 = (int(s1_1) + int(s2_1) + int(s3_1)) == 3
    return {
        "is_ood": bool(is_ood),
        "rt5": rt5_v2,
        "rt5_all3": rt5_v3,
        "s1_5": s1_5, "s2_5": s2_5, "s3_5": s3_5,
        "rt1": rt1_v2,
        "rt1_all3": rt1_v3,
        "s1_1": s1_1, "s2_1": s2_1, "s3_1": s3_1,
        "e1": exact_smi in ranked[:1],
        "e3": exact_smi in ranked[:3],
        "e5": exact_smi in ranked[:5],
        "e10": exact_smi in ranked[:10],
        "e50": exact_smi in ranked[:50],
        "uniq": uniq,
        "uniq_strict": uniq_strict,
        "top_strict": bool(top and top.get("strict_valid")),
    }


def summarize(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    pct = lambda k: round(100.0 * sum(r[k] for r in rows) / n, 2)
    return {
        "n": n,
        "rt5": pct("rt5"),
        "rt5_all3": pct("rt5_all3"),
        "s1_5": pct("s1_5"), "s2_5": pct("s2_5"), "s3_5": pct("s3_5"),
        "rt1": pct("rt1"),
        "rt1_all3": pct("rt1_all3"),
        "s1_1": pct("s1_1"), "s2_1": pct("s2_1"), "s3_1": pct("s3_1"),
        "e1": pct("e1"), "e3": pct("e3"), "e5": pct("e5"), "e10": pct("e10"), "e50": pct("e50"),
        "uniq": round(sum(r["uniq"] for r in rows) / n, 2),
        "uniq_strict": round(sum(r["uniq_strict"] for r in rows) / n, 2),
        "top_strict": pct("top_strict"),
    }


def paired(D, idxs, a, b, keys=("rt5", "rt1", "e1")):
    out = {}
    for split, sub in (
        ("ALL", idxs),
        ("ID", [i for i in idxs if not D[a][i]["is_ood"]]),
        ("OOD", [i for i in idxs if D[a][i]["is_ood"]]),
    ):
        out[split] = {"n": len(sub)}
        for k in keys:
            wa = sum(D[a][i][k] and not D[b][i][k] for i in sub)
            wb = sum(D[b][i][k] and not D[a][i][k] for i in sub)
            diff = 100.0 * (sum(D[a][i][k] for i in sub) - sum(D[b][i][k] for i in sub)) / len(sub)
            out[split][k] = {
                "diff_pt": round(diff, 2),
                "a_only": wa,
                "b_only": wb,
                "net": wa - wb,
                "p": mcnemar_p(wa, wb),
            }
    return out


def main():
    # Load fwd-top1 reeval map for steered variants
    reeval = {v: {} for v in VARIANTS}
    for line in (OUT / "round11_selected_top1_fwdtop1_reeval.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        reeval[r["variant"]][r["cache_index"]] = r

    methods = {}

    # 1) Load 4 formal steered variants
    for v in VARIANTS:
        rows = [
            json.loads(l)
            for l in (OUT / f"round11_formal_{v}.jsonl").read_text().splitlines()
            if l.strip()
        ]
        m = {}
        for r in rows:
            ci = r["cache_index"]
            usable = [c for c in r["candidates"] if c.get("smiles")]
            top, ranked = select_freq_ranked(r["candidates"])
            re = reeval[v][ci]
            uniq = len(set(c["smiles"] for c in usable))
            uniq_s = len(set(c["smiles"] for c in usable if c.get("strict_valid")))
            m[ci] = record_metrics(
                r["is_ood"], top, ranked, r["true_reactants"],
                h5_map=(top.get("per_seed_hit") if top else {}),
                h1_map=re["per_seed_hit_top1"],
                uniq=uniq, uniq_strict=uniq_s,
            )
        methods[v] = m

    # 2) Load scored unguided 512 & derive terminal BoN-50 baselines
    ung_rows = [
        json.loads(l)
        for l in (OUT / "round11_unguided512_3seed_scored.jsonl").read_text().splitlines()
        if l.strip()
    ]

    r_hard_s1 = lambda c: 1.0 if (c.get("per_seed_hit_top1") or {}).get("s1") else 0.0
    r_soft_alpha = lambda c: float(c.get("reward_3seed_mean", 0.0))
    r_soft_ab = lambda c: float(c.get("reward_3seed_mean", 0.0)) + 0.5 * (1.0 - float(c.get("reward_3seed_var", 0.0)))
    r_ours_abg = lambda c: r_soft_ab(c) + 0.3 * float(c.get("tanimoto_s1_top5", 0.0))

    bon_specs = [
        ("bon50_is_hard_s1", r_hard_s1, "is", 2.0),
        ("bon50_is_soft_alpha", r_soft_alpha, "is", 2.0),
        ("bon50_is_soft_ab", r_soft_ab, "is", 2.0),
        ("bon50_is_ours_abg", r_ours_abg, "is", 2.0),
        ("bon50_arg_hard_s1", r_hard_s1, "argmax", 2.0),
        ("bon50_arg_soft_alpha", r_soft_alpha, "argmax", 2.0),
        ("bon50_arg_soft_ab", r_soft_ab, "argmax", 2.0),
        ("bon50_arg_ours_abg", r_ours_abg, "argmax", 2.0),
    ]

    methods["unguided"] = {}
    for bname, _, _, _ in bon_specs:
        methods[bname] = {}

    cov50 = {"ALL": [], "ID": [], "OOD": []}
    for r in ung_rows:
        ci = r["cache_index"]
        usable = [c for c in r["candidates"] if c.get("smiles")]
        uniq = len(set(c["smiles"] for c in usable))
        uniq_s = len(set(c["smiles"] for c in usable if c.get("strict_valid")))
        top, ranked = select_freq_ranked(r["candidates"])
        methods["unguided"][ci] = record_metrics(
            r["is_ood"], top, ranked, r["true_reactants"], uniq=uniq, uniq_strict=uniq_s
        )
        for bname, rfn, mode, lam in bon_specs:
            btop, branked = rerank_terminal(r["candidates"], rfn, mode=mode, lam=lam)
            methods[bname][ci] = record_metrics(
                r["is_ood"], btop, branked, r["true_reactants"], uniq=uniq, uniq_strict=uniq_s
            )
        # Coverage upper bound among 50 unguided candidates
        any_rt5 = any(
            sum(1 for v in (c.get("per_seed_hit") or {}).values() if v) >= 2 for c in usable
        )
        any_rt1 = any(
            sum(1 for v in (c.get("per_seed_hit_top1") or {}).values() if v) >= 2 for c in usable
        )
        any_e50 = r["true_reactants"] in ranked[:50]
        rec_cov = (any_rt5, any_rt1, any_e50)
        cov50["ALL"].append(rec_cov)
        cov50["OOD" if r["is_ood"] else "ID"].append(rec_cov)

    idxs = sorted(set.intersection(*(set(m.keys()) for m in methods.values())))
    print(f"=== FINAL ALIGNED SAMPLE COUNT: {len(idxs)} ===")

    summary = {"n_aligned": len(idxs), "methods": {}, "coverage_unguided50": {}, "paired": {}}
    for split, vals in cov50.items():
        n = len(vals)
        summary["coverage_unguided50"][split] = {
            "n": n,
            "cov_rt5": round(100.0 * sum(x[0] for x in vals) / n, 2),
            "cov_rt1": round(100.0 * sum(x[1] for x in vals) / n, 2),
            "cov_exact50": round(100.0 * sum(x[2] for x in vals) / n, 2),
        }

    order = [
        "unguided",
        "bon50_is_hard_s1", "bon50_is_soft_alpha", "bon50_is_soft_ab", "bon50_is_ours_abg",
        "bon50_arg_hard_s1", "bon50_arg_soft_alpha", "bon50_arg_soft_ab", "bon50_arg_ours_abg",
        "hard_baseline", "smc_only", "soft_only", "ours_full",
    ]
    print("\n--- MAIN METRICS TABLE (ALL / ID / OOD) ---")
    for mname in order:
        xs = [methods[mname][i] for i in idxs]
        s_all = summarize(xs)
        s_id = summarize([x for x in xs if not x["is_ood"]])
        s_ood = summarize([x for x in xs if x["is_ood"]])
        summary["methods"][mname] = {"ALL": s_all, "ID": s_id, "OOD": s_ood}
        print(
            f"{mname:22s} | RT5={s_all['rt5']:5.2f} (ID {s_id['rt5']:5.2f} / OOD {s_ood['rt5']:5.2f})"
            f" | RT1={s_all['rt1']:5.2f} (ID {s_id['rt1']:5.2f} / OOD {s_ood['rt1']:5.2f})"
            f" | E1={s_all['e1']:5.2f} E3={s_all['e3']:5.2f} E5={s_all['e5']:5.2f}"
            f" | uniq={s_all['uniq']:5.2f}"
        )

    print("\n--- UNGUIDED @50 COVERAGE UPPER BOUND ---")
    print(json.dumps(summary["coverage_unguided50"], indent=2))

    pairs = [
        ("ours_full", "hard_baseline"),
        ("soft_only", "hard_baseline"),
        ("smc_only", "hard_baseline"),
        ("soft_only", "ours_full"),
        ("ours_full", "smc_only"),
        ("soft_only", "smc_only"),
        ("ours_full", "unguided"),
        ("soft_only", "unguided"),
        ("hard_baseline", "unguided"),
        ("smc_only", "unguided"),
        ("bon50_is_soft_alpha", "unguided"),
        ("bon50_arg_soft_alpha", "unguided"),
        ("soft_only", "bon50_is_soft_alpha"),
        ("soft_only", "bon50_arg_soft_alpha"),
        ("ours_full", "bon50_is_ours_abg"),
        ("ours_full", "bon50_arg_ours_abg"),
        ("hard_baseline", "bon50_is_hard_s1"),
        ("hard_baseline", "bon50_arg_hard_s1"),
    ]
    print("\n--- PAIRED MCNEMAR COMPARISONS (ALL / ID / OOD) ---")
    for a, b in pairs:
        res = paired(methods, idxs, a, b)
        summary["paired"][f"{a}_vs_{b}"] = res
        for sp in ("ALL", "ID", "OOD"):
            r5 = res[sp]["rt5"]
            r1 = res[sp]["rt1"]
            e1 = res[sp]["e1"]
            print(
                f"{a:20s} - {b:20s} [{sp:3s} n={res[sp]['n']:3d}]"
                f" | RT5 {r5['diff_pt']:+6.2f}pt ({r5['a_only']:2d}/{r5['b_only']:2d} p={r5['p']:.4g})"
                f" | RT1 {r1['diff_pt']:+6.2f}pt ({r1['a_only']:2d}/{r1['b_only']:2d} p={r1['p']:.4g})"
                f" | E1 {e1['diff_pt']:+6.2f}pt ({e1['a_only']:2d}/{e1['b_only']:2d} p={e1['p']:.4g})"
            )

    # Extra per-seed detail for key methods
    print("\n--- PER-SEED DETAIL (ALL 512) ---")
    for mname in ("unguided", "bon50_is_soft_alpha", "bon50_arg_soft_alpha", "hard_baseline", "smc_only", "soft_only", "ours_full"):
        s = summary["methods"][mname]["ALL"]
        print(
            f"{mname:22s} | fwd-top5 s1/s2/s3={s['s1_5']:5.2f}/{s['s2_5']:5.2f}/{s['s3_5']:5.2f} (3/3={s['rt5_all3']:5.2f})"
            f" | fwd-top1 s1/s2/s3={s['s1_1']:5.2f}/{s['s2_1']:5.2f}/{s['s3_1']:5.2f} (3/3={s['rt1_all3']:5.2f})"
        )

    out_json = OUT / "round11_final_512_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
