"""Data prep: uspto50k_*.csv -> parallel src/tgt txt for forward training.

Forward direction: reactants (src) -> product (tgt). Reagents (>middle<) are dropped,
matching the RSF reward convention (their oracle predicts the product from reactants only).
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mt_forward.smi_utils import smi_tokenizer, split_reaction  # noqa: E402


def prep(csv_path: str, out_dir: str, split: str):
    df = pd.read_csv(csv_path)
    src_lines, tgt_lines = [], []
    for rxn in df["reactants>reagents>production"].values:
        r, _, p = split_reaction(str(rxn))
        src_lines.append(smi_tokenizer(r.strip()))
        tgt_lines.append(smi_tokenizer(p.strip()))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{out_dir}/src-{split}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(src_lines) + "\n")
    with open(f"{out_dir}/tgt-{split}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(tgt_lines) + "\n")
    print(f"{split}: {len(src_lines)} pairs -> {out_dir}")


def build_vocab(data_dir: str):
    """Shared BPE-free char-level-token vocab over train src+tgt (Schwaller style tokens)."""
    from mt_forward.smi_utils import Vocab

    v = Vocab()
    v.add_file(f"{data_dir}/src-train.txt")
    v.add_file(f"{data_dir}/tgt-train.txt")
    v.save(f"{data_dir}/vocab.share")
    print(f"vocab size: {len(v)}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="dir containing uspto50k_*.csv")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    out = args.out_dir or (Path(__file__).parent / "data").resolve()
    for split in ["train", "val", "test"]:
        prep(f"{args.raw_dir}/uspto50k_{split}.csv", str(out), split)
    build_vocab(str(out))
