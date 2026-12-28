"""Extract MT forward-training pairs directly from the cached RSF/RPF datasets.

This guarantees that RPF reactants/products and the forward oracle use exactly the
same reaction collection and order. Existing CSVs, caches and checkpoints are read-only.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from brta_flow.datasets.data.uspto import USPTO  # noqa: E402
from mt_forward.smi_utils import Vocab, remove_atom_mapping, smi_tokenizer  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    workspace = Path(os.environ.get("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace")))
    root = workspace / "datasets" / "USPTO"
    out = _REPO_ROOT / "mt_forward" / "data_rsf_aligned"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source_root": str(root), "splits": {}}
    for split in ("train", "val", "test"):
        dataset = USPTO(split=split, root=str(root))
        src, tgt, reactions, cache_indices, cached_ids = [], [], [], [], []
        for i, data in enumerate(dataset):
            cached_r = str(data.r_smiles).strip()
            cached_p = str(data.p_smiles).strip()
            r = remove_atom_mapping(cached_r)
            p = remove_atom_mapping(cached_p)
            src.append(smi_tokenizer(r))
            tgt.append(smi_tokenizer(p))
            # Keep atom mapping in the aligned CSV for reaction-center/OOD analysis.
            reactions.append(f"{cached_r}>>{cached_p}")
            cache_indices.append(i)
            cached_ids.append(int(data.idx))
        (out / f"src-{split}.txt").write_text("\n".join(src) + "\n")
        (out / f"tgt-{split}.txt").write_text("\n".join(tgt) + "\n")
        pd.DataFrame({"cache_index": cache_indices, "cached_idx": cached_ids,
                      "reactants>reagents>production": reactions}).to_csv(
            out / f"uspto50k_{split}.csv", index=False)
        processed = root / "processed" / f"{split}.pt"
        manifest["splits"][split] = {
            "n": len(src), "processed_sha256": sha256(processed),
            "src_sha256": sha256(out / f"src-{split}.txt"),
            "tgt_sha256": sha256(out / f"tgt-{split}.txt"),
        }
        print(f"{split}: {len(src)} aligned pairs", flush=True)
    vocab = Vocab()
    vocab.add_file(str(out / "src-train.txt"))
    vocab.add_file(str(out / "tgt-train.txt"))
    vocab.save(str(out / "vocab.share"))
    manifest["vocab_size"] = len(vocab)
    manifest["protocol"] = (
        "cached RSF r_smiles/p_smiles; MT src/tgt strip atom mapping and tokenize; "
        "aligned CSV retains atom mapping for reaction-center analysis; no augmentation")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"MANIFEST {out / 'manifest.json'}", flush=True)
    print(f"VOCAB_SIZE {len(vocab)}", flush=True)


if __name__ == "__main__":
    main()
