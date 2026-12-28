"""Gold-input forward-MT beam=5 evaluation with explicit canonical de-duplication.

Protocol (frozen for verification):
  1. Run beam_size=5, n_best=5; the decoder removes raw-string duplicates.
  2. Canonicalize every returned candidate with RDKit; invalid candidates are retained
     in the JSONL record but removed from the ranked canonical list.
  3. Stable-order canonical de-duplication within these five raw candidates.
  4. No backfilling from a larger beam. top-k uses the first k canonical-unique candidates.

The script never writes a checkpoint. Predictions are flushed after every batch and
can be resumed when the metadata (including checkpoint SHA256) matches.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from mt_forward.smi_utils import canonical, split_reaction  # noqa: E402
from mt_forward.translate import load_mt  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    csv = Path(args.csv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_suffix(".meta.json")
    summary_path = out.with_suffix(".summary.json")
    meta = {
        "ckpt": str(ckpt), "ckpt_sha256": sha256(ckpt), "csv": str(csv),
        "beam_size": 5, "n_best": 5, "max_len": 220,
        "protocol": "raw beam5 -> RDKit canonical -> drop invalid -> stable canonical dedup -> no backfill",
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old != meta:
            raise RuntimeError(f"Metadata mismatch; refusing to resume {out}")
    else:
        meta_path.write_text(json.dumps(meta, indent=2))

    df = pd.read_csv(csv)
    if args.limit is not None:
        df = df.head(args.limit)
    src, gold_raw, gold_can = [], [], []
    for rxn in df["reactants>reagents>production"].values:
        r, _, p = split_reaction(str(rxn))
        src.append(r.strip())
        gold_raw.append(p.strip())
        gold_can.append(canonical(p.strip()))
    if any(g is None for g in gold_can):
        raise RuntimeError("Invalid gold product encountered")

    completed = set()
    if out.exists():
        with out.open() as f:
            for line in f:
                if line.strip():
                    completed.add(json.loads(line)["index"])
        print(f"RESUME completed={len(completed)}", flush=True)

    model, vocab = load_mt(str(ckpt), "cuda")
    started = time.time()
    newly_done = 0
    with out.open("a") as fout:
        for start in range(0, len(src), args.batch_size):
            indices = list(range(start, min(start + args.batch_size, len(src))))
            if all(i in completed for i in indices):
                continue
            chunk = [src[i] for i in indices]
            from mt_forward.smi_utils import PAD, smi_tokenizer
            encoded = [vocab.encode(smi_tokenizer(s).split()) for s in chunk]
            pad = vocab.stoi[PAD]
            tensor = torch.full((len(encoded), max(map(len, encoded))), pad, dtype=torch.long)
            for j, ids in enumerate(encoded):
                tensor[j, :len(ids)] = torch.tensor(ids)
            tensor = tensor.cuda()
            predictions = model.beam_search(tensor, vocab, beam_size=5, n_best=5,
                                            max_len=220, device="cuda")
            for i, topk in zip(indices, predictions):
                entries, unique = [], []
                for rank, text in enumerate(topk, 1):
                    can = canonical(text) if text else None
                    canonical_rank, duplicate_of = None, None
                    if can is not None:
                        if can not in unique:
                            unique.append(can)
                            canonical_rank = len(unique)
                        else:
                            duplicate_of = unique.index(can) + 1
                    entries.append({"beam_rank": rank, "raw": text, "canonical": can,
                                    "valid": can is not None,
                                    "canonical_rank": canonical_rank,
                                    "duplicate_of": duplicate_of})
                hits = {str(k): gold_can[i] in unique[:k] for k in (1, 3, 5)}
                record = {
                    "index": i, "src": src[i], "gold_raw": gold_raw[i],
                    "gold_canonical": gold_can[i], "candidates": entries,
                    "canonical_candidates": unique,
                    "n_canonical_unique": len(unique), "hits": hits,
                    "miss": {k: not v for k, v in hits.items()},
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                newly_done += 1
            fout.flush()
            done = len(completed) + newly_done
            elapsed = time.time() - started
            print(f"PROGRESS {done}/{len(src)} elapsed_s={elapsed:.1f} "
                  f"new_reactions_per_s={newly_done/max(elapsed, 1e-9):.3f}", flush=True)

    records = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    by_id = {r["index"]: r for r in records}
    n = len(src)
    missing = [i for i in range(n) if i not in by_id]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} records; rerun to resume")
    summary = {"n": n, "protocol": meta["protocol"], "ckpt_sha256": meta["ckpt_sha256"]}
    for k in (1, 3, 5):
        hits = sum(by_id[i]["hits"][str(k)] for i in range(n))
        summary[f"top{k}_hits"] = hits
        summary[f"top{k}_accuracy"] = hits / n
        summary[f"top{k}_miss"] = 1 - hits / n
    summary["mean_canonical_unique"] = sum(by_id[i]["n_canonical_unique"] for i in range(n)) / n
    summary["total_raw_candidates"] = sum(len(by_id[i]["candidates"]) for i in range(n))
    summary["invalid_raw_candidates"] = sum(
        not e["valid"] for i in range(n) for e in by_id[i]["candidates"])
    summary_path.write_text(json.dumps(summary, indent=2))
    print("SUMMARY " + json.dumps(summary), flush=True)
    print(f"PREDICTIONS {out}", flush=True)
    print(f"SUMMARY_FILE {summary_path}", flush=True)


if __name__ == "__main__":
    main()
