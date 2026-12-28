"""Seesaw analysis: compare correct/incorrect migration between steering OFF vs ON runs.

Reads two processed_*.csv files (from RSF ExperimentEvaluator, same test set, same order):
  - baseline:  steering OFF (e.g. linear_100_reactants.csv)
  - steered:   steering ON  (e.g. fk_steering_*.csv)
Builds the 2x2 migration matrix on top-1 (and top-k) exact-match, reproducing RSF Table 7.

Usage:
  python audit/seesaw.py --baseline processed_linear_100_reactants.csv \
                         --steered processed_fk_steering.csv --out seesaw.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from mt_forward.smi_utils import canonical


def topk_correct(df: pd.DataFrame, k: int) -> np.ndarray:
    """Per-group: is any of top-k (by confidence) exact-match?"""
    df = df.copy()
    df["exact_match"] = df["true"] == df["pred"]
    df = df.sort_values(["confidence", "count"], ascending=False)
    topk = df.groupby("group").head(k)
    return topk.groupby("group")["exact_match"].any().sort_index().values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--steered", required=True)
    ap.add_argument("--out", default="seesaw.json")
    args = ap.parse_args()

    b = pd.read_csv(args.baseline)
    s = pd.read_csv(args.steered)
    for d in (b, s):
        d["true"] = d["true"].apply(lambda x: canonical(x) if isinstance(x, str) else x)
        d["pred"] = d["pred"].apply(lambda x: canonical(x) if isinstance(x, str) else x)

    report = {}
    for k in (1, 3, 5, 10):
        cb, cs = topk_correct(b, k), topk_correct(s, k)
        n = min(len(cb), len(cs))
        cb, cs = cb[:n], cs[:n]
        c2i = int(((~cb) & (cs)).sum())   # was correct -> now incorrect
        i2c = int((cb & (~cs)).sum())     # was incorrect -> now correct
        report[f"top-{k}"] = {
            "baseline_acc": float(cb.mean()),
            "steered_acc": float(cs.mean()),
            "correct_to_incorrect": c2i,
            "incorrect_to_correct": i2c,
            "net": i2c - c2i,
        }
        print(f"top-{k}: base {cb.mean()*100:.2f}% -> steered {cs.mean()*100:.2f}% "
              f"(C->I {c2i}, I->C {i2c}, net {i2c - c2i:+d})")

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
