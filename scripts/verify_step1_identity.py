"""Identity test: chemically gold-equal RPF candidates must reproduce gold MT outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

import sys
import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from mt_forward.smi_utils import canonical_lenient, remove_atom_mapping, schwallerize  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402


def lenient_unique(raw_candidates):
    unique = []
    for text in raw_candidates:
        can = canonical_lenient(text) if text else None
        if can is not None and can not in unique:
            unique.append(can)
    return unique


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--gold_beam", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    samples = [json.loads(x) for x in Path(args.samples).read_text().splitlines() if x.strip()]
    gold = {r["index"]: r for r in map(json.loads, Path(args.gold_beam).read_text().splitlines())}
    ckpt_hash = hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest()

    occurrences, unique_tasks = [], {}
    for r in samples:
        idx = r["cache_index"]
        gold_reactants = canonical_lenient(remove_atom_mapping(r["cached_r_smiles"]))
        for c in r["candidates"]:
            smi = c["smiles"]
            if smi is not None and canonical_lenient(smi) == gold_reactants:
                key = (idx, smi)
                if key not in unique_tasks:
                    unique_tasks[key] = schwallerize(smi)
                occurrences.append((r, c, key))

    tasks = list(unique_tasks.items())
    model, vocab = load_mt(args.ckpt, "cuda")
    wrapper = MTWrapper(model, vocab, "cuda")
    predictions = {}
    for start in range(0, len(tasks), args.batch_size):
        chunk = tasks[start:start+args.batch_size]
        topks = wrapper.translate_batch([unique_tasks[key] for key, _ in chunk],
                                        n_best=5, beam_size=5, batch_size=len(chunk), max_len=220)
        for (key, mt_input), topk in zip(chunk, topks):
            predictions[key] = {"mt_input": mt_input, "raw_candidates": topk,
                                "canonical_candidates": lenient_unique(topk)}
        print(f"IDENTITY_FORWARD {min(start+args.batch_size,len(tasks))}/{len(tasks)}", flush=True)

    records = []
    for r, c, key in occurrences:
        idx = r["cache_index"]
        g = gold[idx]
        target = canonical_lenient(g["gold_raw"])
        gold_raw = [e["raw"] for e in g["candidates"]]
        gold_unique = lenient_unique(gold_raw)
        pred = predictions[key]
        rt_unique = pred["canonical_candidates"]
        gold_hits = {str(k): target in gold_unique[:k] for k in (1, 3, 5)}
        rt_hits = {str(k): target in rt_unique[:k] for k in (1, 3, 5)}
        hit_mismatch = {k: gold_hits[k] != rt_hits[k] for k in ("1", "3", "5")}
        records.append({
            "cache_index": idx, "dataset_idx": r.get("dataset_idx"),
            "generation_rank": c["generation_rank"], "rpf_candidate": c["smiles"],
            "gold_reactants_canonical": canonical_lenient(remove_atom_mapping(r["cached_r_smiles"])),
            "gold_product_canonical": target, "mt_input": pred["mt_input"],
            "gold_raw_candidates": gold_raw, "gold_canonical_candidates": gold_unique,
            "rt_raw_candidates": pred["raw_candidates"], "rt_canonical_candidates": rt_unique,
            "gold_hits": gold_hits, "rt_hits": rt_hits, "hit_mismatch": hit_mismatch,
            "any_hit_mismatch": any(hit_mismatch.values()),
            "top5_prediction_list_mismatch": gold_unique != rt_unique,
        })

    out = Path(args.out)
    with out.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    mismatch = [r for r in records if r["any_hit_mismatch"]]
    pd.DataFrame(mismatch[:20]).to_csv(out.with_suffix(".top20_mismatch.csv"), index=False)
    summary = {
        "coverage": "existing seed42 random128 N=50 RPF predictions",
        "ckpt_sha256": ckpt_hash,
        "exact_candidate_occurrences": len(records),
        "unique_product_candidate_pairs": len(tasks),
        "products_with_exact_candidate": len(set(r["cache_index"] for r in records)),
        "hit_inconsistent_occurrences": len(mismatch),
        "top5_list_inconsistent_occurrences": sum(r["top5_prediction_list_mismatch"] for r in records),
        "topk_hit_mismatch": {str(k): sum(r["hit_mismatch"][str(k)] for r in records) for k in (1, 3, 5)},
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("IDENTITY_SUMMARY " + json.dumps(summary), flush=True)
    print("PREDICTIONS " + str(out), flush=True)
    print("TOP20 " + str(out.with_suffix(".top20_mismatch.csv")), flush=True)


if __name__ == "__main__":
    main()
