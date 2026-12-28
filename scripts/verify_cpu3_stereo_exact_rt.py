"""Recompute exact x RT with stereochemistry removed from both decisions."""
import argparse
import json
from pathlib import Path

from rdkit import Chem


def no_stereo(smi):
    if smi is None:
        return None
    try:
        mol = Chem.MolFromSmiles(str(smi), sanitize=False)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    samples = {r["cache_index"]: r for r in map(json.loads, Path(args.samples).read_text().splitlines())}
    rows = [json.loads(x) for x in Path(args.input).read_text().splitlines() if x.strip()]
    with Path(args.out).open("w") as f:
        for r in rows:
            sample = samples[r["cache_index"]]
            r["exact_nostereo"] = no_stereo(r["rpf_candidate"]) == no_stereo(sample["true_reactants"])
            r["target_product_nostereo"] = no_stereo(r["target_product"])
            r["pred_product_nostereo"] = no_stereo(r["pred_product_top1"])
            r["rt_nostereo"] = r["pred_product_nostereo"] is not None and r["pred_product_nostereo"] == r["target_product_nostereo"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    valid = [r for r in rows if r["lenient_valid"]]
    tp = sum(r["exact_nostereo"] and r["rt_nostereo"] for r in valid)
    fn = sum(r["exact_nostereo"] and not r["rt_nostereo"] for r in valid)
    fp = sum(not r["exact_nostereo"] and r["rt_nostereo"] for r in valid)
    tn = sum(not r["exact_nostereo"] and not r["rt_nostereo"] for r in valid)
    summary = {"products": len(samples), "candidates": len(rows), "lenient_valid_candidates": len(valid),
               "confusion_nostereo": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
               "TPR_nostereo": tp/(tp+fn) if tp+fn else None,
               "FPR_nostereo": fp/(fp+tn) if fp+tn else None,
               "protocol": "Chem.RemoveStereochemistry on both exact reactants and RT products; same sanitize=False-valid cohort"}
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("STEREO_EXACT_RT_SUMMARY " + json.dumps(summary))
    print("PREDICTIONS " + args.out)


if __name__ == "__main__":
    main()
