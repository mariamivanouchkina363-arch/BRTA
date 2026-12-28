"""All-candidate exact x round-trip confusion, TPR and FPR on the random128 pilot."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from rdkit import Chem

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from mt_forward.smi_utils import canonical_lenient, schwallerize  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402


def lenient_valid(smi):
    if not smi:
        return False
    try:
        return Chem.MolFromSmiles(smi, sanitize=False) is not None
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()
    samples = [json.loads(x) for x in Path(args.samples).read_text().splitlines() if x.strip()]
    tasks = []
    for r in samples:
        true_can = canonical_lenient(r["true_reactants"])
        target = canonical_lenient(r["product"])
        for c in r["candidates"]:
            smi = c["smiles"]
            tasks.append({"cache_index": r["cache_index"], "dataset_idx": r.get("dataset_idx"),
                          "generation_rank": c["generation_rank"], "rpf_candidate": smi,
                          "lenient_valid": lenient_valid(smi),
                          "exact": smi is not None and canonical_lenient(smi) == true_can,
                          "target_product": target,
                          "mt_input": schwallerize(smi) if smi is not None else None})
    model, vocab = load_mt(args.ckpt, "cuda")
    wrapper = MTWrapper(model, vocab, "cuda")
    out = Path(args.out)
    started = time.time()
    with out.open("w") as fout:
        for start in range(0, len(tasks), args.batch_size):
            chunk = tasks[start:start+args.batch_size]
            valid_input = [r["mt_input"] is not None for r in chunk]
            topks = [[] for _ in chunk]
            if any(valid_input):
                pred = wrapper.translate_batch([r["mt_input"] for r in chunk if valid_input],
                                               n_best=5, beam_size=5,
                                               batch_size=sum(valid_input), max_len=220)
                iterator = iter(pred)
                for j, ok in enumerate(valid_input):
                    if ok:
                        topks[j] = next(iterator)
            for r, raw in zip(chunk, topks):
                canonical_candidates = []
                for text in raw:
                    can = canonical_lenient(text) if text else None
                    if can is not None and can not in canonical_candidates:
                        canonical_candidates.append(can)
                r["raw_forward_candidates"] = raw
                r["canonical_forward_candidates"] = canonical_candidates
                r["pred_product_top1"] = canonical_candidates[0] if canonical_candidates else None
                r["rt"] = r["pred_product_top1"] == r["target_product"] if canonical_candidates else False
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"PROGRESS {start+len(chunk)}/{len(tasks)} elapsed_s={time.time()-started:.1f}", flush=True)

    valid = [r for r in tasks if r["lenient_valid"]]
    tp = sum(r["exact"] and r["rt"] for r in valid)
    fn = sum(r["exact"] and not r["rt"] for r in valid)
    fp = sum(not r["exact"] and r["rt"] for r in valid)
    tn = sum(not r["exact"] and not r["rt"] for r in valid)
    summary = {
        "products": len(samples), "candidates": len(tasks), "lenient_valid_candidates": len(valid),
        "ckpt_sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest(),
        "confusion": {"TP": tp, "FN": fn, "FP": fp, "TN": tn},
        "TPR": tp/(tp+fn) if tp+fn else None,
        "FPR": fp/(fp+tn) if fp+tn else None,
        "TP_share_of_all_lenient_valid": tp/len(valid) if valid else None,
        "FP_share_of_all_lenient_valid": fp/len(valid) if valid else None,
        "protocol": "all seed42 random128x50 candidates; exact vs RT top1; cohort=all sanitize=False-valid candidates; TPR=TP/(TP+FN), FPR=FP/(FP+TN)",
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("EXACT_RT_SUMMARY " + json.dumps(summary), flush=True)
    print("PREDICTIONS " + str(out), flush=True)


if __name__ == "__main__":
    main()
