"""SMILES utilities shared across the experiment kit (no RDKit-hard deps in hot paths)."""
import re
from typing import List, Optional

# Molecular Transformer style tokenizer (Schwaller et al. 2019)
_SMI_PATTERN = (
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
_REGEX = re.compile(_SMI_PATTERN)

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<s>", "</s>"


def smi_tokenizer(smi: str) -> str:
    tokens = _REGEX.findall(smi)
    return " ".join(tokens)


def tokenize(smi: str) -> List[str]:
    return _REGEX.findall(smi)


def remove_atom_mapping(smi: str) -> str:
    """Strip atom map numbers: [CH3:12] -> [CH3]; C:1 -> C."""
    return re.sub(r":\d+", "", smi)


def schwallerize(smi: str) -> str:
    """Convert plain RDKit SMILES to Schwaller/MT bracket-token style.

    RSF-cached MT training data uses bracketed atom tokens after atom-map
    removal (for example ``[CH3][O][c]...``), while RPF graph decoding emits
    plain RDKit SMILES (``COc...``). Assigning temporary atom maps and then
    stripping them reconstructs the training-time token style.
    """
    from rdkit import Chem

    text = str(smi).strip()
    mol = Chem.MolFromSmiles(text, sanitize=False)
    if mol is None:
        return text
    try:
        for i, atom in enumerate(mol.GetAtoms(), 1):
            atom.SetAtomMapNum(i)
        return remove_atom_mapping(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    except Exception:
        return text


def canonical(smi: str):
    """Canonical SMILES or None. Lazy import to keep module import cheap."""
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return Chem.MolToSmiles(m)


def canonical_lenient(smi: str):
    """RSF-style canonicalization without sanitization; fall back to the input string.

    RPF graph conversion can produce non-sanitizable but syntactically parseable
    molecules. Strict validity metrics use `canonical`; steering rewards use this
    lenient form so such targets are not automatically assigned zero reward.
    """
    from rdkit import Chem

    text = str(smi).strip()
    m = Chem.MolFromSmiles(text, sanitize=False)
    if m is None:
        return text
    try:
        return Chem.MolToSmiles(m, canonical=True)
    except Exception:
        return text


def split_reaction(rxn: str):
    """'reactants>reagents>product' -> (reactants, reagents, product) with mapping stripped."""
    r, g, p = rxn.split(">")
    return remove_atom_mapping(r), remove_atom_mapping(g), remove_atom_mapping(p)


class Vocab:
    """Simple SMILES-token vocabulary shared by train/translate."""

    def __init__(self, specials=(PAD, UNK, BOS, EOS)):
        self.itos: List[str] = list(specials)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def add_file(self, path: str):
        with open(path, encoding="utf-8") as f:
            for line in f:
                for tok in line.split():
                    if tok not in self.stoi:
                        self.itos.append(tok)
                        self.stoi[tok] = len(self.itos) - 1

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.itos))

    @classmethod
    def load(cls, path: str):
        v = cls()
        with open(path, encoding="utf-8") as f:
            v.itos = [l.rstrip("\n") for l in f]
        v.itos = v.itos[:4] + [t for t in v.itos[4:]]  # keep order
        v.stoi = {s: i for i, s in enumerate(v.itos)}
        return v

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    def decode(self, ids: List[int]) -> str:
        return "".join(
            self.itos[i] for i in ids if self.itos[i] not in (PAD, BOS, EOS, UNK)
        )
