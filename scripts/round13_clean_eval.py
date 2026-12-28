"""Evaluate Round 13 Clean Combined Method (clean_mrr_diff) on BOTH:
  1) In-family 3-seed (s1/s2/s3 RT5 & RT1) + Exact-1/3/5/10/50 + Diversity
  2) Pure held-out external oracles (seed4 & heterogeneous het6L: s4_5, h6_5,
     both_ho_5, s4_1, h6_1, both_ho_1, plus 5-oracle vote5_5 & vote5_1)
and compute exact two-sided McNemar paired tests against all Round 11/12 baselines
(unguided, hard_baseline, smc_only, soft_only, ours_full, bon50_is_soft_alpha, bon50_arg_soft_alpha).
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from mt_forward.smi_utils import canonical_lenient  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from round11_unguided512_and_bon import (  # noqa: E402
    select_freq_top1,
    to_mt_input,
    translate_batch_fast,
)
from round11_final_analysis import mcnemar_p  # noqa: E402

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
MODS = Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models")))
HELDOUT = {
    "seed4": str(MODS / "mt_graphpath_seed4_best.pt"),
    "het6L": str(MODS / "mt_graphpath_het6L_seed11_best.pt"),
}
BASELINES = (
    "unguided",
    "hard_baseline",
    "smc_only",
    "soft_only",
    "ours_full",
    "bon50_is_hard_s1",
    "bon50_is_soft_alpha",
    "bon50_arg_soft_alpha",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(OUT / "round13_clean_mrr_diff.jsonl"))
    ap.add_argument("--variant", default="clean_mrr_diff")
    ap.add_argument("--out_summary", default=str(OUT / "round13_clean_mrr_diff_summary.json"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.jsonl).read_text().splitlines() if l.strip()]
    by_idx = {r["cache_index"]: r for r in rows}
    idxs = sorted(by_idx.keys())
    print(f"[round13_eval] variant={args.variant} n={len(idxs)}", flush=True)

    # Collect unique selected top-1 SMILES for held-out evaluation
    top_map = {}
    unique_mt = set()
    for ci in idxs:
        r = by_idx[ci]
        top, ranked = select_freq_top1(r["candidates"])
        top_map[ci] = (top, ranked)
        if top and top.get("smiles"):
            unique_mt.add(to_mt_input(top["smiles"]))

    ordered_mt = sorted(unique_mt, key=lambda s: (len(s), s))
    canon_preds = {}
    for name, ckpt in HELDOUT.items():
        t0 = time.time()
        m, voc = load_mt(ckpt, "cuda")
        w = MTWrapper(m, voc, "cuda")
        raw = translate_batch_fast(w, ordered_mt, n_best=5, beam_size=5, batch_size=256, max_len=220)
        canon_preds[name] = {
            inp: [canonical_lenient(x) for x in topk[:5]]
            for inp, topk in zip(ordered_mt, raw)
        }
        print(f"[round13_eval] {name}: {len(ordered_mt)} unique SMILES in {time.time()-t0:.1f}s", flush=True)

    # Build clean variant record map
    clean_D = {}
    ess_all, resamp_all, secs_all = [], [], []
    for ci in idxs:
        r = by_idx[ci]
        top, ranked = top_map[ci]
        usable = [c for c in r["candidates"] if c.get("smiles")]
        uniq = len(set(c["smiles"] for c in usable))
        uniq_s = len(set(c["smiles"] for c in usable if c.get("strict_valid")))
        tgt = canonical_lenient(r["product"])
        h5 = (top.get("per_seed_hit") or {}) if top else {}
        h1 = (top.get("per_seed_hit_top1") or {}) if top else {}
        s1_5, s2_5, s3_5 = bool(h5.get("s1")), bool(h5.get("s2")), bool(h5.get("s3"))
        s1_1, s2_1, s3_1 = bool(h1.get("s1")), bool(h1.get("s2")), bool(h1.get("s3"))

        if not top or not top.get("smiles") or tgt is None:
            s4_5 = s4_1 = h6_5 = h6_1 = False
        else:
            inp = to_mt_input(top["smiles"])
            cp4 = canon_preds["seed4"][inp]
            cp6 = canon_preds["het6L"][inp]
            s4_5 = tgt in cp4
            s4_1 = len(cp4) > 0 and cp4[0] == tgt
            h6_5 = tgt in cp6
            h6_1 = len(cp6) > 0 and cp6[0] == tgt

        ex = r["true_reactants"]
        clean_D[ci] = {
            "is_ood": bool(r["is_ood"]),
            "rt5": (int(s1_5) + int(s2_5) + int(s3_5)) >= 2,
            "rt1": (int(s1_1) + int(s2_1) + int(s3_1)) >= 2,
            "s1_5": s1_5, "s2_5": s2_5, "s3_5": s3_5,
            "s1_1": s1_1, "s2_1": s2_1, "s3_1": s3_1,
            "s4_5": s4_5, "h6_5": h6_5, "both_ho_5": s4_5 and h6_5,
            "s4_1": s4_1, "h6_1": h6_1, "both_ho_1": s4_1 and h6_1,
            "vote5_5": (int(s1_5) + int(s2_5) + int(s3_5) + int(s4_5) + int(h6_5)) >= 3,
            "vote5_1": (int(s1_1) + int(s2_1) + int(s3_1) + int(s4_1) + int(h6_1)) >= 3,
            "e1": ex in ranked[:1], "e3": ex in ranked[:3], "e5": ex in ranked[:5],
            "e10": ex in ranked[:10], "e50": ex in ranked[:50],
            "uniq": uniq, "uniq_strict": uniq_s,
            "top_strict": bool(top and top.get("strict_valid")),
        }
        ess_all.extend(r.get("smc_ess_history", []))
        resamp_all.extend(r.get("smc_resample_frac_history", []))
        secs_all.append(float(r.get("seconds", 0.0)))

    # Load Round 12 per-sample baseline records for exact paired McNemar
    base_D = {m: {} for m in BASELINES}
    for l in (OUT / "round12_heldout_eval_per_sample.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r["method"] in base_D:
            base_D[r["method"]][r["cache_index"]] = r

    # Also enrich base_D with s123 rt5/rt1 from Round 11 files
    reeval11 = {}
    for l in (OUT / "round11_selected_top1_fwdtop1_reeval.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            reeval11.setdefault(r["variant"], {})[r["cache_index"]] = r
    for v in ("ours_full", "soft_only", "smc_only", "hard_baseline"):
        for ci, re in reeval11[v].items():
            if ci in base_D[v]:
                base_D[v][ci]["rt5"] = bool(re["rt_fwdtop5_vote2of3"])
                base_D[v][ci]["rt1"] = bool(re["rt_fwdtop1_vote2of3"])
    for l in (OUT / "round11_unguided512_3seed_scored.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            ci = r["cache_index"]
            if ci in base_D["unguided"]:
                base_D["unguided"][ci]["rt5"] = bool(r["rt_vote2of3_selected_top1"])
                base_D["unguided"][ci]["rt1"] = bool(r["rt_fwdtop1_vote2of3_selected_top1"])

    def agg(xs):
        n = len(xs)
        if not n:
            return {"n": 0}
        pct = lambda k: round(100.0 * sum(x[k] for x in xs) / n, 2)
        return {
            "n": n,
            "rt5": pct("rt5"), "rt1": pct("rt1"),
            "s1_5": pct("s1_5"), "s2_5": pct("s2_5"), "s3_5": pct("s3_5"),
            "s1_1": pct("s1_1"), "s2_1": pct("s2_1"), "s3_1": pct("s3_1"),
            "s4_5": pct("s4_5"), "h6_5": pct("h6_5"), "both_ho_5": pct("both_ho_5"),
            "s4_1": pct("s4_1"), "h6_1": pct("h6_1"), "both_ho_1": pct("both_ho_1"),
            "vote5_5": pct("vote5_5"), "vote5_1": pct("vote5_1"),
            "e1": pct("e1"), "e3": pct("e3"), "e5": pct("e5"), "e10": pct("e10"), "e50": pct("e50"),
            "uniq": round(sum(x["uniq"] for x in xs) / n, 2),
            "uniq_strict": round(sum(x["uniq_strict"] for x in xs) / n, 2),
            "top_strict": pct("top_strict"),
        }

    vals = [clean_D[i] for i in idxs]
    s_all = agg(vals)
    s_id = agg([x for x in vals if not x["is_ood"]])
    s_ood = agg([x for x in vals if x["is_ood"]])

    print("\n=== CLEAN COMBINED METHOD SUMMARY ===")
    for lbl, s in (("ALL", s_all), ("ID ", s_id), ("OOD", s_ood)):
        if s["n"] == 0:
            print(f"{args.variant} {lbl} (n=  0) | skipped (empty split)")
            continue
        print(
            f"{args.variant} {lbl} (n={s['n']:3d}) | s123 RT5={s['rt5']:5.2f} RT1={s['rt1']:5.2f} "
            f"| HO-RT5 s4={s['s4_5']:5.2f} h6={s['h6_5']:5.2f} both={s['both_ho_5']:5.2f} "
            f"| HO-RT1 s4={s['s4_1']:5.2f} h6={s['h6_1']:5.2f} both={s['both_ho_1']:5.2f} "
            f"| E1={s['e1']:5.2f} E3={s['e3']:5.2f} E5={s['e5']:5.2f} E50={s['e50']:5.2f} uniq={s['uniq']:5.2f}"
        )
    print(
        f"Per-seed (ALL): top5 s1/s2/s3={s_all['s1_5']}/{s_all['s2_5']}/{s_all['s3_5']} | "
        f"top1 s1/s2/s3={s_all['s1_1']}/{s_all['s2_1']}/{s_all['s3_1']}"
    )
    print(
        f"SMC telemetry: mean_ess={sum(ess_all)/max(1,len(ess_all)):.3f}, "
        f"mean_resample_frac={100*sum(resamp_all)/max(1,len(resamp_all)):.2f}%, "
        f"mean_sec={sum(secs_all)/max(1,len(secs_all)):.1f}s, total_h={sum(secs_all)/3600:.2f}h"
    )

    # Paired comparisons vs all Round 11/12 baselines
    paired_out = {}
    keys_ho = ("s4_5", "h6_5", "both_ho_5", "s4_1", "h6_1", "both_ho_1", "vote5_5", "vote5_1", "e1")
    print("\n=== PAIRED MCNEMAR: CLEAN_MRR_DIFF - BASELINE ===")
    for bname in BASELINES:
        common = [i for i in idxs if i in base_D[bname]]
        res = {}
        for sp, sub in (
            ("ALL", common),
            ("ID", [i for i in common if not clean_D[i]["is_ood"]]),
            ("OOD", [i for i in common if clean_D[i]["is_ood"]]),
        ):
            res[sp] = {"n": len(sub)}
            if not sub:
                continue
            extra_keys = keys_ho + (("rt5", "rt1") if "rt5" in base_D[bname][common[0]] else ())
            for k in extra_keys:
                wa = sum(clean_D[i][k] and not base_D[bname][i][k] for i in sub)
                wb = sum(base_D[bname][i][k] and not clean_D[i][k] for i in sub)
                diff = 100.0 * (sum(clean_D[i][k] for i in sub) - sum(base_D[bname][i][k] for i in sub)) / len(sub)
                res[sp][k] = {"diff_pt": round(diff, 2), "a_only": wa, "b_only": wb, "p": mcnemar_p(wa, wb)}
        paired_out[bname] = res
        ra, ro = res["ALL"], res["OOD"]
        ood_str = (
            f"h6_5={ro['h6_5']['diff_pt']:+5.2f} b5={ro['both_ho_5']['diff_pt']:+5.2f} b1={ro['both_ho_1']['diff_pt']:+5.2f}"
            if ro["n"] > 0 else "n=0"
        )
        print(
            f"clean - {bname:20s} | ALL s4_5={ra['s4_5']['diff_pt']:+5.2f}({ra['s4_5']['p']:.3g}) "
            f"h6_5={ra['h6_5']['diff_pt']:+5.2f}({ra['h6_5']['p']:.3g}) "
            f"b5={ra['both_ho_5']['diff_pt']:+5.2f}({ra['both_ho_5']['p']:.3g}) "
            f"s4_1={ra['s4_1']['diff_pt']:+5.2f}({ra['s4_1']['p']:.3g}) "
            f"h6_1={ra['h6_1']['diff_pt']:+5.2f}({ra['h6_1']['p']:.3g}) "
            f"b1={ra['both_ho_1']['diff_pt']:+5.2f}({ra['both_ho_1']['p']:.3g}) "
            f"E1={ra['e1']['diff_pt']:+5.2f}({ra['e1']['p']:.3g}) "
            f"| OOD {ood_str}"
        )

    out_obj = {
        "variant": args.variant,
        "n": len(idxs),
        "metrics": {"ALL": s_all, "ID": s_id, "OOD": s_ood},
        "telemetry": {
            "mean_ess": round(sum(ess_all) / max(1, len(ess_all)), 3),
            "mean_resample_pct": round(100.0 * sum(resamp_all) / max(1, len(resamp_all)), 2),
            "mean_seconds": round(sum(secs_all) / max(1, len(secs_all)), 2),
            "total_hours": round(sum(secs_all) / 3600.0, 2),
        },
        "paired_vs_baselines": paired_out,
    }
    Path(args.out_summary).write_text(json.dumps(out_obj, indent=2, ensure_ascii=False))
    print(f"\nSaved -> {args.out_summary}", flush=True)


if __name__ == "__main__":
    main()
