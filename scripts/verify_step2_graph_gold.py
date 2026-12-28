"""Full aligned-test gold round-trip through graph -> SMILES -> Schwaller -> MT."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from brta_flow.datasets.data.uspto import USPTO  # noqa: E402
from brta_flow.datasets.info import RetrosynthesisInfo  # noqa: E402
from brta_flow.utils import get_molecule_smi_list, to_dense  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402
from mt_forward.smi_utils import (canonical, canonical_lenient, remove_atom_mapping,  # noqa: E402
                                  schwallerize, smi_tokenizer)
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402


def unique_lenient(raw):
    out = []
    for text in raw:
        can = canonical_lenient(text) if text else None
        if can is not None and can not in out:
            out.append(can)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    dataset = USPTO(split="test", root=str(Path(os.environ.get("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))) / "datasets" / "USPTO"))
    training_src = (_REPO_ROOT / "mt_forward" / "data_rsf_aligned" / "src-test.txt").read_text().splitlines()
    assert len(dataset) == len(training_src) == 5007
    ckpt_hash = hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest()

    prepared = []
    for i, data in enumerate(DataLoader(dataset, batch_size=1)):
        reactant, rmask = to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        product, pmask = to_dense(data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        graph_r = get_molecule_smi_list(reactant.X, reactant.E, rmask,
                                        RetrosynthesisInfo.atom_decoder, onehot=True)[0]
        graph_p = get_molecule_smi_list(product.X, product.E, pmask,
                                        RetrosynthesisInfo.atom_decoder, onehot=True)[0]
        mt_input = schwallerize(graph_r)
        cached_r = data.r_smiles[0] if isinstance(data.r_smiles, (list, tuple)) else data.r_smiles
        cached_p = data.p_smiles[0] if isinstance(data.p_smiles, (list, tuple)) else data.p_smiles
        train_tokens = training_src[i].split()
        inference_tokens = smi_tokenizer(mt_input).split()
        prepared.append({"cache_index": i, "dataset_idx": int(data.idx),
                         "cached_r_smiles": str(cached_r), "cached_p_smiles": str(cached_p),
                         "graph_reactants": graph_r, "graph_product": graph_p,
                         "mt_input": mt_input, "train_tokens": train_tokens,
                         "inference_tokens": inference_tokens,
                         "token_exact": train_tokens == inference_tokens,
                         "graph_gold_equals_raw_canonical": canonical_lenient(remove_atom_mapping(str(cached_r))) == canonical_lenient(graph_r),
                         "target_strict": canonical(graph_p), "target_lenient": canonical_lenient(graph_p)})
        if (i+1) % 500 == 0:
            print(f"GRAPH_PREP {i+1}/5007", flush=True)

    model, vocab = load_mt(args.ckpt, "cuda")
    wrapper = MTWrapper(model, vocab, "cuda")
    out = Path(args.out)
    started = time.time()
    hits = {1: 0, 3: 0, 5: 0}
    strict_hits = {1: 0, 3: 0, 5: 0}
    token_exact = 0
    graph_raw_equal = 0
    with out.open("w") as fout:
        for start in range(0, len(prepared), args.batch_size):
            chunk = prepared[start:start+args.batch_size]
            topks = wrapper.translate_batch([r["mt_input"] for r in chunk], n_best=5,
                                            beam_size=5, batch_size=len(chunk), max_len=220)
            for r, raw in zip(chunk, topks):
                candidates = unique_lenient(raw)
                strict_candidates = []
                for text in raw:
                    can = canonical(text) if text else None
                    if can is not None and can not in strict_candidates:
                        strict_candidates.append(can)
                hit = {str(k): r["target_lenient"] in candidates[:k] for k in (1, 3, 5)}
                strict_hit = {str(k): r["target_strict"] is not None and r["target_strict"] in strict_candidates[:k]
                              for k in (1, 3, 5)}
                r.update({"raw_candidates": raw, "canonical_candidates": candidates,
                          "strict_canonical_candidates": strict_candidates,
                          "hits": hit, "strict_hits": strict_hit})
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                for k in (1, 3, 5):
                    hits[k] += hit[str(k)]
                    strict_hits[k] += strict_hit[str(k)]
                token_exact += r["token_exact"]
                graph_raw_equal += r["graph_gold_equals_raw_canonical"]
            fout.flush()
            print(f"PROGRESS {start+len(chunk)}/5007 elapsed_s={time.time()-started:.1f}", flush=True)

    summary = {"n": 5007, "ckpt_sha256": ckpt_hash,
               "protocol": "gold graph -> RDKit SMILES -> schwallerize -> aligned noaug240 MT beam5; lenient canonical hit",
               "top1_accuracy": hits[1]/5007, "top3_accuracy": hits[3]/5007, "top5_accuracy": hits[5]/5007,
               "strict_top1_accuracy": strict_hits[1]/5007,
               "strict_top3_accuracy": strict_hits[3]/5007,
               "strict_top5_accuracy": strict_hits[5]/5007,
               "token_exact": token_exact, "token_exact_ratio": token_exact/5007,
               "graph_gold_equals_raw_canonical": graph_raw_equal,
               "graph_gold_equals_raw_canonical_ratio": graph_raw_equal/5007}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print("GRAPH_GOLD_SUMMARY " + json.dumps(summary), flush=True)
    print("PREDICTIONS " + str(out), flush=True)


if __name__ == "__main__":
    main()
