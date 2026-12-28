"""Phase 1: Oracle audit — quantify forward-model false negatives on GROUND-TRUTH reactants.

Reproduces/extends RSF Appendix C (MT top-1 75.0% on USPTO-50k -> ~25% false negatives)
with our self-trained ensemble, plus stratified analysis:
  - per-model top-k accuracy on true reactants (k=1,3,5)
  - ensemble vote distribution (systematic vs random error)
  - stratified false-negative rate by product size (heavy atoms), reaction class (50k has none;
    use template identity), and reactant count
Outputs: audit_report.json + audit_summary.csv (motivation figure data)

Usage:
  python audit/audit_oracle.py --ckpts mt1.pt mt2.pt mt3.pt --split test
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mt_forward.smi_utils import canonical, split_reaction  # noqa: E402
from mt_forward.translate import MTEnsemble, load_mt  # noqa: E402


def heavy_atoms(smi):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    return 0 if m is None else m.GetNumAtoms()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--csv", required=True, help="uspto50k_test.csv")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--n_best", type=int, default=5)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    rxns = df["reactants>reagents>production"].values
    true_reactants, products = [], []
    for rxn in rxns:
        r, _, p = split_reaction(str(rxn))
        true_reactants.append(r.strip())
        products.append(p.strip())

    canon_prod = [canonical(p) for p in products]

    print(f"[audit] {len(products)} test reactions, {len(args.ckpts)} oracle members")
    ens = MTEnsemble(args.ckpts)

    # ---- per-model top-k accuracy on TRUE reactants ----
    per_model = ens.translate_batch(true_reactants, n_best=args.n_best)
    K = len(per_model)
    N = len(products)
    model_topk = []
    for k_model, preds in enumerate(per_model):
        hits = {1: [0] * N, 3: [0] * N, 5: [0] * N}
        for i, topk in enumerate(preds):
            canon_top = [canonical(s) for s in topk[: args.n_best]]
            canon_top = [c for c in canon_top if c is not None]
            for k in (1, 3, 5):
                if i < len(canon_top) and canon_prod[i] in canon_top[:k]:
                    hits[k][i] = 1
        model_topk.append({f"top{k}": sum(hits[k]) / N for k in (1, 3, 5)})
        model_topk[-1]["hit_vectors"] = hits  # keep for stratified analysis
        print(f"[audit] model {k_model}: "
              + " ".join(f"top{k}={model_topk[-1][f'top{k}']*100:.1f}%" for k in (1, 3, 5)))

    # ---- ensemble analysis: systematic vs random FN ----
    fn_counts = [sum(1 for m in model_topk if m["hit_vectors"][1][i] == 0) for i in range(N)]
    all_wrong = sum(1 for c in fn_counts if c == K)         # every model wrong -> systematic
    all_right = sum(1 for c in fn_counts if c == 0)
    vote_dist = defaultdict(int)
    for c in fn_counts:
        vote_dist[c] += 1

    # ---- stratified false-negative rate (top-1, model 0 as representative) ----
    hv = [heavy_atoms(p) for p in products]
    strata = [(0, 15), (15, 25), (25, 35), (35, 10**9)]
    stratified = []
    for lo, hi in strata:
        ids = [i for i in range(N) if lo <= hv[i] < hi]
        if not ids:
            continue
        fnr = sum(1 for i in ids if model_topk[0]["hit_vectors"][1][i] == 0) / len(ids)
        stratified.append({"heavy_atoms": f"[{lo},{hi})", "n": len(ids), "fnr_top1": fnr})

    report = {
        "n_test": N,
        "n_models": K,
        "per_model_topk": [{k: v for k, v in m.items() if k != "hit_vectors"} for m in model_topk],
        "ensemble_all_models_wrong_top1": all_wrong / N,
        "ensemble_all_models_right_top1": all_right / N,
        "vote_distribution_top1": {str(k): v for k, v in sorted(vote_dist.items())},
        "stratified_fnr_by_product_size": stratified,
    }
    with open(os.path.join(out_dir, "audit_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # per-example table for the seesaw / case study
    rows = []
    for i in range(N):
        rows.append({
            "idx": i,
            "product": products[i],
            "true_reactants": true_reactants[i],
            "fn_count_top1": fn_counts[i],
            "fn_count_top5": sum(
                1 for m in model_topk if m["hit_vectors"][5][i] == 0),
        })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "audit_per_example.csv"), index=False)

    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("per_model_topk",)}, indent=2))
    print(f"[audit] report -> {out_dir}/audit_report.json")


if __name__ == "__main__":
    main()
