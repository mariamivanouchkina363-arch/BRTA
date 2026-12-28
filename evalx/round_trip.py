"""Round-trip evaluation with ensemble oracle (addresses Choe et al. 2026 critique).

Reads a processed_*.csv from RSF evaluation, runs the MT ensemble over unique predicted
reactants, and reports:
  - EM top-k (unchanged)
  - RT top-k under: (a) single model (reproduces noisy protocol), (b) majority vote
    (>=50% members hit), (c) any-member union (optimistic bound)

Usage:
  python evalx/round_trip.py --csv processed_linear_100_reactants.csv \
      --ckpts mt_seed1_best.pt mt_seed2_best.pt mt_seed3_best.pt
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mt_forward.smi_utils import canonical  # noqa: E402
from mt_forward.translate import load_mt, MTWrapper  # noqa: E402


def topk_metric(df, k, match_col):
    df = df.sort_values(["confidence", "count"], ascending=False)
    topk = df.groupby("group").head(k)
    return float(topk.groupby("group")[match_col].any().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n_best", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["product"] = df["product"].apply(lambda x: canonical(x) if isinstance(x, str) else x)
    df["pred"] = df["pred"].apply(lambda x: canonical(x) if isinstance(x, str) else x)

    uniq = sorted(set(df["pred"].dropna()))
    print(f"[rt] {len(df)} rows, {len(uniq)} unique predicted reactants")

    # per-(model, reactant) top-n_best product sets
    K = len(args.ckpts)
    pair_hit = {}
    for k_i, ck in enumerate(args.ckpts):
        m, v = load_mt(ck, "cuda")
        w = MTWrapper(m, v, "cuda")
        preds = w.translate_batch(uniq, n_best=args.n_best, beam_size=5, batch_size=256)
        for i, smi in enumerate(uniq):
            cs = {canonical(s) for s in preds[i][: args.n_best]}
            cs.discard(None)
            pair_hit[(k_i, smi)] = cs
        del m, w
        torch_empty_cache()

    groups = df["group"].values
    prods = df["product"].values
    preds_col = df["pred"].values
    df["rt_single"] = [
        (preds_col[i] is not None and prods[i] is not None
         and prods[i] in pair_hit.get((0, preds_col[i]), set()))
        for i in range(len(df))
    ]
    any_hit, maj_hit = [], []
    for i in range(len(df)):
        p, r = prods[i], preds_col[i]
        if p is None or r is None:
            any_hit.append(False); maj_hit.append(False); continue
        hits = sum(1 for k_i in range(K) if p in pair_hit.get((k_i, r), set()))
        any_hit.append(hits >= 1)
        maj_hit.append(hits >= (K + 1) // 2)
    df["rt_any"] = any_hit
    df["rt_majority"] = maj_hit

    df["exact_match"] = (df["true"] == df["pred"]).astype(bool)

    report = {}
    for k in (1, 3, 5, 10):
        report[f"top-{k}"] = {
            "EM": topk_metric(df, k, "exact_match"),
            "RT_single": topk_metric(df, k, "rt_single"),
            "RT_majority": topk_metric(df, k, "rt_majority"),
            "RT_any": topk_metric(df, k, "rt_any"),
        }
        print(f"top-{k}: EM {report[f'top-{k}']['EM']*100:.2f} | "
              f"RT1 {report[f'top-{k}']['RT_single']*100:.2f} | "
              f"RTmaj {report[f'top-{k}']['RT_majority']*100:.2f} | "
              f"RTany {report[f'top-{k}']['RT_any']*100:.2f}")

    out = args.out or args.csv.replace(".csv", "_rt.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    df.to_csv(args.csv.replace(".csv", "_rt.csv"), index=False)
    print(f"-> {out}")


def torch_empty_cache():
    import torch
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
