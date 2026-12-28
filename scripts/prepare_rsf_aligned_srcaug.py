"""Prepare RSF-cache-aligned MT data with source/reactant-side augmentation only.

Each training reaction contributes the original source plus five random equivalent
source SMILES; the target product remains unchanged. This isolates input-order
robustness without diluting the target distribution.
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from brta_flow.datasets.data.uspto import USPTO  # noqa: E402
from mt_forward.smi_utils import (Vocab, remove_atom_mapping, schwallerize,  # noqa: E402
                                  smi_tokenizer)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def random_source(smi, rng):
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return smi
    try:
        return schwallerize(Chem.MolToSmiles(mol, doRandom=True, canonical=False))
    except Exception:
        return smi


def main():
    n_aug = 5
    seed = 1
    root = Path(os.environ.get("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))) / "datasets" / "USPTO"
    out = _REPO_ROOT / "mt_forward" / "data_rsf_aligned_srcaug"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest = {"n_aug_per_source": n_aug, "seed": seed, "splits": {}}
    for split in ("train", "val", "test"):
        dataset = USPTO(split=split, root=str(root))
        src, tgt, reactions, cache_indices, cached_ids = [], [], [], [], []
        for i, data in enumerate(dataset):
            cached_r = str(data.r_smiles).strip()
            cached_p = str(data.p_smiles).strip()
            base_r = remove_atom_mapping(cached_r)
            base_p = remove_atom_mapping(cached_p)
            variants = [base_r]
            if split == "train":
                variants.extend(random_source(base_r, rng) for _ in range(n_aug))
            for r in variants:
                src.append(smi_tokenizer(r))
                tgt.append(smi_tokenizer(base_p))
            reactions.append(f"{cached_r}>>{cached_p}")
            cache_indices.append(i)
            cached_ids.append(int(data.idx))
        (out / f"src-{split}.txt").write_text("\n".join(src) + "\n")
        (out / f"tgt-{split}.txt").write_text("\n".join(tgt) + "\n")
        pd.DataFrame({"cache_index": cache_indices, "cached_idx": cached_ids,
                      "reactants>reagents>production": reactions}).to_csv(
            out / f"uspto50k_{split}.csv", index=False)
        manifest["splits"][split] = {
            "base_reactions": len(reactions), "training_rows": len(src),
            "src_sha256": sha256(out / f"src-{split}.txt"),
            "tgt_sha256": sha256(out / f"tgt-{split}.txt")}
        print(f"{split}: base={len(reactions)} rows={len(src)}", flush=True)
    vocab = Vocab()
    vocab.add_file(str(out / "src-train.txt"))
    vocab.add_file(str(out / "tgt-train.txt"))
    vocab.save(str(out / "vocab.share"))
    manifest["vocab_size"] = len(vocab)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"MANIFEST {out / 'manifest.json'}", flush=True)
    print(f"VOCAB_SIZE {len(vocab)}", flush=True)


if __name__ == "__main__":
    main()
