"""Generate MT train/val/test with both source and target on graph->SMILES->Schwaller path."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd
from torch_geometric.loader import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
from brta_flow.datasets.data.uspto import USPTO  # noqa: E402
from brta_flow.datasets.info import RetrosynthesisInfo  # noqa: E402
from brta_flow.utils import get_molecule_smi_list, to_dense  # noqa: E402
from mt_forward.smi_utils import Vocab, schwallerize, smi_tokenizer  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def one(value):
    return value[0] if isinstance(value, (list, tuple)) else value


def main():
    root = Path(os.environ.get("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))) / "datasets" / "USPTO"
    out = _REPO_ROOT / "mt_forward" / "data_graphpath_aligned"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": "cached graph -> RDKit SMILES -> schwallerize -> tokens for BOTH source and target",
                "splits": {}}
    expected = {"train": 39489, "val": 4937, "test": 5007}
    for split in ("train", "val", "test"):
        dataset = USPTO(split=split, root=str(root))
        src, tgt, metadata = [], [], []
        for i, data in enumerate(DataLoader(dataset, batch_size=1)):
            reactant, rmask = to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
            product, pmask = to_dense(data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
            graph_r = get_molecule_smi_list(reactant.X, reactant.E, rmask,
                                            RetrosynthesisInfo.atom_decoder, onehot=True)[0]
            graph_p = get_molecule_smi_list(product.X, product.E, pmask,
                                            RetrosynthesisInfo.atom_decoder, onehot=True)[0]
            mt_src, mt_tgt = schwallerize(graph_r), schwallerize(graph_p)
            src.append(smi_tokenizer(mt_src))
            tgt.append(smi_tokenizer(mt_tgt))
            metadata.append({"cache_index": i, "dataset_idx": int(data.idx),
                             "cached_r_smiles": str(one(data.r_smiles)),
                             "cached_p_smiles": str(one(data.p_smiles)),
                             "graph_reactants": graph_r, "graph_product": graph_p,
                             "mt_source": mt_src, "mt_target": mt_tgt,
                             "reactants>reagents>production": f"{one(data.r_smiles)}>>{one(data.p_smiles)}"})
        assert len(src) == expected[split]
        (out / f"src-{split}.txt").write_text("\n".join(src) + "\n")
        (out / f"tgt-{split}.txt").write_text("\n".join(tgt) + "\n")
        pd.DataFrame(metadata).to_csv(out / f"graphpath_{split}_samples.csv", index=False)
        pd.DataFrame(metadata).to_csv(out / f"uspto50k_{split}.csv", index=False)
        manifest["splits"][split] = {
            "n": len(src), "source_processed_file": str(root / "processed" / f"{split}.pt"),
            "source_sha256": sha256(root / "processed" / f"{split}.pt"),
            "src_sha256": sha256(out / f"src-{split}.txt"),
            "tgt_sha256": sha256(out / f"tgt-{split}.txt"),
            "samples_csv_sha256": sha256(out / f"graphpath_{split}_samples.csv")}
        print(f"{split}: {len(src)} graphpath pairs", flush=True)
    vocab = Vocab()
    vocab.add_file(str(out / "src-train.txt"))
    vocab.add_file(str(out / "tgt-train.txt"))
    vocab.save(str(out / "vocab.share"))
    manifest["vocab_size"] = len(vocab)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"MANIFEST {out / 'manifest.json'}")
    print(f"VOCAB_SIZE {len(vocab)}")


if __name__ == "__main__":
    main()
