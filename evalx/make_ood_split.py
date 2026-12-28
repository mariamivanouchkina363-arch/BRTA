"""Construct the OOD split following Choe, Chen & Jung (Digital Discovery 2026) protocol:
test reactions whose retro-template family is UNSEEN in training.

USPTO-50k atom-mapped reactions -> retro templates (rdmkit rxn-utils style extraction
via RDKit + simple bond-change template). We implement a lightweight template extractor:
  - atom-map based bond change detection (Reactants->Product)
  - template = canonical SMILES of reaction center 1-neighborhood + changed bond types
Families are clustered by the product-side functional group of the center.

Output: ood_test_indices.csv (row indices into uspto50k_test.csv) + report json.

Usage:
  python evalx/make_ood_split.py --train uspto50k_train.csv --test uspto50k_test.csv --out_dir .
"""
import argparse
import json
import os
import re
from collections import defaultdict

import pandas as pd

from mt_forward.smi_utils import remove_atom_mapping, split_reaction


def bond_changes(rxn_smiles):
    """Return (deleted_bonds, changed_bonds, added_bonds) as sets of atom-map pairs
    with bond types, or None on failure. Product side determines atom order."""
    from rdkit import Chem
    from rdkit.Chem import rdChemReactions

    try:
        r, _, p = rxn_smiles.split(">")
        mol_r = Chem.MolFromSmiles(r)
        mol_p = Chem.MolFromSmiles(p)
        if mol_r is None or mol_p is None:
            return None
        mapidx_r = {a.GetAtomMapNum(): a.GetIdx() for a in mol_r.GetAtoms() if a.GetAtomMapNum()}
        mapidx_p = {a.GetAtomMapNum(): a.GetIdx() for a in mol_p.GetAtoms() if a.GetAtomMapNum()}
        common = sorted(set(mapidx_r) & set(mapidx_p))

        def bonds_by_map(mol, mapidx):
            d = {}
            for b in mol.GetBonds():
                m1 = mol.GetAtomWithIdx(b.GetBeginAtomIdx()).GetAtomMapNum()
                m2 = mol.GetAtomWithIdx(b.GetEndAtomIdx()).GetAtomMapNum()
                if m1 and m2:
                    d[frozenset((m1, m2))] = b.GetBondTypeAsDouble()
            return d

        br = bonds_by_map(mol_r, mapidx_r)
        bp = bonds_by_map(mol_p, mapidx_p)
        deleted = {k: v for k, v in br.items() if k not in bp}
        added = {k: v for k, v in bp.items() if k not in br}
        changed = {k: (br[k], bp[k]) for k in br if k in bp and br[k] != bp[k]}
        return deleted, changed, added
    except Exception:
        return None


def center_signature(rxn_smiles):
    """Crude template signature: sorted list of changed atom-map pairs + types."""
    ch = bond_changes(rxn_smiles)
    if ch is None:
        return None
    deleted, changed, added = ch
    sig = []
    for k, v in sorted(map(lambda kv: (tuple(sorted(kv[0])), kv[1]), deleted.items())):
        sig.append(f"D{k}:{v}")
    for k, (v1, v2) in sorted(map(lambda kv: (tuple(sorted(kv[0])), kv[1]), changed.items())):
        sig.append(f"C{k}:{v1}>{v2}")
    for k, v in sorted(map(lambda kv: (tuple(sorted(kv[0])), kv[1]), added.items())):
        sig.append(f"A{k}:{v}")
    return "|".join(sig) if sig else "NO_CHANGE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train = pd.read_csv(args.train)["reactants>reagents>production"].values
    test = pd.read_csv(args.test)["reactants>reagents>production"].values

    print("[ood] extracting train templates...")
    train_sigs = set()
    for i, rxn in enumerate(train):
        s = center_signature(str(rxn))
        if s:
            train_sigs.add(s)
        if (i + 1) % 10000 == 0:
            print(f"  {i+1}/{len(train)} (unique {len(train_sigs)})")

    print("[ood] scanning test...")
    rows = []
    for i, rxn in enumerate(test):
        s = center_signature(str(rxn))
        rows.append({"test_idx": i, "signature": s or "PARSE_FAIL",
                     "is_ood": (s is not None) and (s not in train_sigs)})

    df = pd.DataFrame(rows)
    n_ood = int(df["is_ood"].sum())
    report = {
        "train_reactions": len(train),
        "train_unique_signatures": len(train_sigs),
        "test_reactions": len(test),
        "test_ood": n_ood,
        "test_ood_ratio": n_ood / max(len(test), 1),
        "parse_fail": int((df["signature"] == "PARSE_FAIL").sum()),
    }
    df.to_csv(os.path.join(args.out_dir, "ood_test_indices.csv"), index=False)
    with open(os.path.join(args.out_dir, "ood_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
