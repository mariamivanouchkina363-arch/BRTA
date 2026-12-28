"""Noise-robust ensemble soft reward for RSF FK-steering (core contribution #1).

Plugs into the `Reward` interface (`brta_flow.methods.discrete_fm.rewards.Reward`):
    compute_reward(x1_smiles, prod_smiles, device) -> torch.Tensor of shape (N,)

Design (see proposal):
    r = alpha * E_k[match_k]            ensemble expected soft reward (kills random FN)
        + beta  * (1 - var_k[match_k])  uncertainty discount (don't trust disagreements)
        + gamma * max_j Tanimoto(pred_j, Gp)   structural soft fallback (systematic FN)

match_k = fraction-style hit of product in member k's top-n_best predictions (in {0,1} here,
but averaged over K members gives soft values 0, 1/K, ..., 1).
"""
from dataclasses import dataclass, field
from typing import List

import torch

from brta_flow.methods.discrete_fm.rewards import Reward
from mt_forward.smi_utils import canonical_lenient, schwallerize
from mt_forward.smi_utils import canonical as _canonical


def canonical_then_schwallerize(smi):
    """Inference-side normalization: canonical(sanitize=False) BEFORE schwallerize.

    Round6-3: RPF candidate SMILES arrive in sampler order; canonicalizing first
    aligns the atom traversal with the graphpath training distribution.
    Falls back to raw input when canonicalization fails.
    """
    text = str(smi)
    try:
        can = _canonical(text)
        return schwallerize(can if can is not None else text)
    except Exception:
        return schwallerize(text)
from mt_forward.translate import load_mt, MTWrapper


def tanimoto(a, b):
    """Morgan-bit Tanimoto; returns 0.0 on invalid input."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs

    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return 0.0
    try:
        fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, nBits=2048)
        fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, nBits=2048)
        return DataStructs.TanimotoSimilarity(fa, fb)
    except Exception:
        return 0.0


@dataclass
class MTForwardBinaryReward(Reward):
    """Hard top-k round-trip reward using our checkpoint-compatible MT wrapper.

    With n_best=1 this is the hard top-1 reward used for the steering baseline.
    Canonical comparison is applied to both predicted and target products.
    """
    ckpt_path: str = ""
    n_best: int = 1
    beam_size: int = 5
    batch_size: int = 32
    device: str = "cuda"

    def initialize_reward(self):
        if not self.ckpt_path:
            raise ValueError("MTForwardBinaryReward requires ckpt_path")
        model, vocab = load_mt(self.ckpt_path, self.device)
        self.wrapper = MTWrapper(model, vocab, self.device)

    def compute_reward(self, x1_smiles, prod_smiles, device):
        predictions = self.wrapper.translate_batch(
            [canonical_then_schwallerize(s) for s in x1_smiles], n_best=self.n_best,
            beam_size=self.beam_size, batch_size=self.batch_size)
        rewards = []
        for topk, target in zip(predictions, prod_smiles):
            target_can = canonical_lenient(target)
            pred_can = [canonical_lenient(s) for s in topk[:self.n_best]]
            hit = target_can is not None and target_can in pred_can
            rewards.append(float(hit) / self.n_best)
        return torch.tensor(rewards, dtype=torch.float, device=device)


@dataclass
class EnsembleSoftReward(Reward):
    # paths of K self-trained MT checkpoints
    ckpt_paths: List[str] = field(default_factory=list)
    n_best: int = 5
    beam_size: int = 5
    alpha: float = 1.0     # weight: ensemble expected reward
    beta: float = 0.5      # weight: uncertainty (disagreement) discount
    gamma: float = 0.3     # weight: Tanimoto soft fallback
    use_tanimoto: bool = True
    device: str = "cuda"
    batch_size: int = 256

    def initialize_reward(self):
        assert self.ckpt_paths, "EnsembleSoftReward requires ckpt_paths"
        self.members = []
        for c in self.ckpt_paths:
            m, v = load_mt(c, self.device)
            self.members.append(MTWrapper(m, v, self.device))
        self.K = len(self.members)

    def compute_reward(self, x1_smiles, prod_smiles, device):
        N = len(x1_smiles)
        canon_prod = [canonical_lenient(p) for p in prod_smiles]

        # per-member binary hit vector (top-n_best contains canonical product)
        hits = torch.zeros((self.K, N))
        top_preds = [[] for _ in range(N)]  # cache member-0 preds for Tanimoto
        for k, mt in enumerate(self.members):
            preds = mt.translate_batch(
                [canonical_then_schwallerize(s) for s in x1_smiles],
                n_best=self.n_best, beam_size=self.beam_size,
                batch_size=self.batch_size,
            )
            for i, topk in enumerate(preds):
                if k == 0:
                    top_preds[i] = topk
                cp = [canonical_lenient(s) for s in topk[: self.n_best]]
                if canon_prod[i] is not None and canon_prod[i] in cp:
                    hits[k, i] = 1.0

        exp_reward = hits.mean(dim=0)                    # E_k[match]
        disagreement = hits.var(dim=0, unbiased=False)   # var_k[match]

        reward = self.alpha * exp_reward + self.beta * (1.0 - disagreement)
        if self.use_tanimoto and self.gamma > 0:
            tans = []
            for i in range(N):
                if canon_prod[i] is None:
                    tans.append(0.0)
                    continue
                tans.append(max(
                    (tanimoto(s, canon_prod[i]) for s in top_preds[i][: self.n_best]),
                    default=0.0,
                ))
            reward = reward + self.gamma * torch.tensor(tans)

        return reward.to(device)

    # convenience presets used in ablations --------------------------------
    @staticmethod
    def ablation_variants(base_ckpts, n_best=5):
        """(name -> config) ladder for the ablation table."""
        return {
            "hard_top1": dict(ckpt_paths=base_ckpts[:1], n_best=1, alpha=1.0,
                              beta=0.0, gamma=0.0, use_tanimoto=False),
            "soft_top5_single": dict(ckpt_paths=base_ckpts[:1], n_best=5, alpha=1.0,
                                     beta=0.0, gamma=0.0, use_tanimoto=False),
            "ensemble_expect": dict(ckpt_paths=base_ckpts, n_best=5, alpha=1.0,
                                    beta=0.0, gamma=0.0, use_tanimoto=False),
            "ensemble_uncert": dict(ckpt_paths=base_ckpts, n_best=5, alpha=1.0,
                                    beta=0.5, gamma=0.0, use_tanimoto=False),
            "full": dict(ckpt_paths=base_ckpts, n_best=5, alpha=1.0,
                         beta=0.5, gamma=0.3, use_tanimoto=True),
        }
