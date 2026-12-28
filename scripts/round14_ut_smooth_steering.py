"""Phase A1 (Round 14): Uncertainty-Tempered Smooth-Rank Ensemble Steering
with Exact Telescoping Diff-Potential SMC.

Supports two controlled configurations via CLI:
  1. clean_ut_smooth_diff: smooth rank weights [1.0, 0.80, 0.65, 0.55, 0.45],
     uncertainty-tempered inverse temperature lambda_eff = lambda_0 / (1 + kappa * var_bar)
     with lambda_0=2.5, kappa=6.0, ess_tau=0.55, potential_type='diff'.
  2. clean_smooth_fixed: identical smooth rank weights and diff-SMC (ess_tau=0.55),
     fixed temperature (lambda_0=2.0, kappa=0.0) to isolate uncertainty tempering.

Uses ONLY s1/s2/s3 during steering (seed4 & het6L remain strictly held-out).
Uses verified 32/32 bit-exact KV-cached beam_search_fast + per-product caching
+ batch_size=64 VRAM safeguard + --resume append mode.
"""
import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from brta_flow.configs.product_baseline import experiment  # noqa: E402
from brta_flow.methods import LinearTimeScheduler, UniformTimeSampler  # noqa: E402
from brta_flow.methods.discrete_fm.fk_steering import FKSteeringDiscreteFM  # noqa: E402
from brta_flow.methods.discrete_fm.rewards import Reward  # noqa: E402
from brta_flow.utils import get_molecule_list, get_molecule_smi_list, to_dense  # noqa: E402
from brta_flow.steering.corrected_smc import systematic_resample  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from mt_forward.smi_utils import canonical_lenient  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from round11_unguided512_and_bon import (  # noqa: E402
    translate_batch_fast,
    verify_fast_equivalence,
)

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
SEED1 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_noaug240_graphpath_seed1_best.pt")
SEED2 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_graphpath_seed2_best.pt")
SEED3 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_graphpath_seed3_best.pt")


def strict_ok(smi):
    if not smi:
        return False
    try:
        return Chem.MolFromSmiles(smi, sanitize=True) is not None
    except Exception:
        return False


@dataclass
class SmoothRankEnsembleReward(Reward):
    """K-member smooth-rank soft reward with per-particle variance telemetry.

    For member k, m_k = rank_weights[rank_idx] if target product is found at
    0-indexed position rank_idx < n_best, else 0.0.
    Returns mean_k(m_k) and caches var_k(m_k) in self.last_var (shape (N,)).
    """
    ckpt_paths: List[str] = field(default_factory=list)
    rank_weights: Tuple[float, ...] = (1.0, 0.80, 0.65, 0.55, 0.45)
    n_best: int = 5
    beam_size: int = 5
    batch_size: int = 64
    device: str = "cuda"

    def initialize_reward(self):
        assert self.ckpt_paths, "SmoothRankEnsembleReward requires ckpt_paths"
        assert len(self.rank_weights) >= self.n_best
        self.members = []
        for c in self.ckpt_paths:
            m, v = load_mt(c, self.device)
            self.members.append(MTWrapper(m, v, self.device))
        self.K = len(self.members)
        self._cache = {}
        self._stats = {"total_queries": 0, "unique_translated": 0}
        self.last_var = None

    def reset_product_cache(self):
        self._cache.clear()
        self._stats = {"total_queries": 0, "unique_translated": 0}
        self.last_var = None

    def translate_cached(self, mt_inputs):
        unique_in = list(dict.fromkeys(mt_inputs))
        self._stats["total_queries"] += len(mt_inputs)
        for k, mt in enumerate(self.members):
            missing = [s for s in unique_in if (k, s) not in self._cache]
            if missing:
                valid_missing = []
                for s in missing:
                    if not s or not s.strip():
                        self._cache[(k, s)] = []
                    else:
                        valid_missing.append(s)
                if not valid_missing:
                    continue
                self._stats["unique_translated"] += len(valid_missing)
                ordered = sorted(valid_missing, key=lambda s: (len(s), s))
                preds = translate_batch_fast(
                    mt, ordered, n_best=self.n_best, beam_size=self.beam_size,
                    batch_size=self.batch_size, max_len=220,
                )
                for s, topk in zip(ordered, preds):
                    self._cache[(k, s)] = [canonical_lenient(x) for x in topk[: self.n_best]]
        return self._cache

    def compute_reward(self, x1_smiles, prod_smiles, device):
        N = len(x1_smiles)
        mt_inputs = [canonical_then_schwallerize(s) for s in x1_smiles]
        canon_prod = [canonical_lenient(p) for p in prod_smiles]
        cache = self.translate_cached(mt_inputs)

        scores = torch.zeros((self.K, N), dtype=torch.float32)
        rw = self.rank_weights
        for k in range(self.K):
            for i in range(N):
                tgt = canon_prod[i]
                if tgt is None:
                    continue
                cp = cache[(k, mt_inputs[i])]
                for ridx, p in enumerate(cp):
                    if p == tgt:
                        scores[k, i] = rw[ridx]
                        break

        mean_s = scores.mean(dim=0).to(device)
        self.last_var = scores.var(dim=0, unbiased=False).to(device)
        return mean_s


@dataclass
class UncertaintyTemperedDiffSMC(FKSteeringDiscreteFM):
    """Exact telescoping diff-potential SMC with group-level uncertainty tempering.

    lambda_eff(b, t) = lmbda / (1 + kappa * mean_j Var_k[m_k(x_t^(b,j))]).
    When ensemble members agree (ID confident regime), lambda_eff ~= lmbda;
    when members disagree (OOD / ambiguous regime), lambda_eff cools automatically,
    preventing over-pruning of plausible alternatives and preserving Exact-Match.
    """
    ess_tau: float = 0.55
    kappa: float = 6.0
    potential_type: str = "diff"

    def sample(self, initial_graph, node_mask, context, predictor):
        self.log_weights = None
        self.ess_history = []
        self.resample_frac_history = []
        self.lam_eff_history = []
        self.var_bar_history = []
        return super().sample(initial_graph, node_mask, context, predictor)

    def resample(self, Xt, Et, rewards, original_bs, end_step):
        K = self.num_particles
        rs_candidates = rewards.reshape((original_bs, K))
        Xt4 = Xt.reshape((original_bs, K, *Xt.shape[1:]))
        Et4 = Et.reshape((original_bs, K, *Et.shape[1:]))

        if self.log_weights is None:
            self.log_weights = torch.zeros((original_bs, K), device=rewards.device)

        if self.kappa > 0.0 and getattr(self.reward_fn, "last_var", None) is not None:
            var_mat = self.reward_fn.last_var.reshape((original_bs, K))
            v_bar = var_mat.mean(dim=-1, keepdim=True)  # (B, 1)
            lam_eff = self.lmbda / (1.0 + self.kappa * v_bar)
        else:
            v_bar = torch.zeros((original_bs, 1), device=rewards.device)
            lam_eff = torch.full((original_bs, 1), float(self.lmbda), device=rewards.device)

        self.var_bar_history.append(float(v_bar.mean().item()))
        self.lam_eff_history.append(float(lam_eff.mean().item()))

        if self.potential_type == "diff":
            delta_log_w = lam_eff * (rs_candidates - self.population_rs)
            log_w = self.log_weights + delta_log_w
            log_w_stable = log_w - log_w.max(dim=-1, keepdim=True).values
            w_norm = torch.softmax(log_w_stable, dim=-1)
            new_pop_rs = rs_candidates
        else:
            raise ValueError(f"Unsupported potential_type={self.potential_type}")

        ess = 1.0 / w_norm.pow(2).sum(dim=-1).clamp_min(1e-30)
        need = ess < (self.ess_tau * K)
        self.ess_history.append(float(ess.mean().item()))
        self.resample_frac_history.append(float(need.float().mean().item()))

        if not need.any():
            self.population_rs = new_pop_rs
            self.log_weights = log_w_stable
            return (
                Xt4.reshape(original_bs * K, *Xt.shape[1:]),
                Et4.reshape(original_bs * K, *Et.shape[1:]),
            )

        idx = systematic_resample(w_norm)
        ident = torch.arange(K, device=rewards.device).unsqueeze(0).expand(original_bs, K)
        idx = torch.where(need.unsqueeze(-1), idx, ident)
        batch_idx = torch.arange(original_bs, device=rewards.device).unsqueeze(-1).repeat(1, K)

        self.population_rs = new_pop_rs[batch_idx, idx]
        Xt_r = Xt4[batch_idx, idx]
        Et_r = Et4[batch_idx, idx]

        zeros = torch.zeros_like(log_w_stable)
        self.log_weights = torch.where(need.unsqueeze(-1), zeros, log_w_stable)

        return (
            Xt_r.reshape(original_bs * K, *Xt.shape[1:]),
            Et_r.reshape(original_bs * K, *Et.shape[1:]),
        )


def make_method(rank_weights, lmbda, kappa, ess_tau):
    reward = SmoothRankEnsembleReward(
        ckpt_paths=[SEED1, SEED2, SEED3],
        rank_weights=tuple(rank_weights),
        n_best=5,
        beam_size=5,
        batch_size=64,
        device="cuda",
    )
    return UncertaintyTemperedDiffSMC(
        reward_fn=reward,
        potential_type="diff",
        ess_tau=ess_tau,
        kappa=kappa,
        steps=50,
        edge_time_sched=LinearTimeScheduler(),
        node_time_sched=LinearTimeScheduler(),
        time_sampler=UniformTimeSampler(),
        edge_weight_loss=5.0,
        resample_freq=10,
        num_particles=4,
        initial_temperature=1.2,
        lmbda=lmbda,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--rank_weights", default="1.0,0.80,0.65,0.55,0.45")
    ap.add_argument("--lmbda", type=float, default=2.5)
    ap.add_argument("--kappa", type=float, default=6.0)
    ap.add_argument("--ess_tau", type=float, default=0.55)
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--examples", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip_equiv_test", action="store_true")
    args = ap.parse_args()

    rw = [float(x.strip()) for x in args.rank_weights.split(",")]
    rows512 = [json.loads(x) for x in (OUT / "rpf_ep300_combined512_n50.jsonl").read_text().splitlines() if x.strip()]
    selected = sorted(r["cache_index"] for r in rows512)[: args.limit]
    selected_set = set(selected)

    done_set = set()
    out = Path(args.out)
    if args.resume and out.exists():
        for x in out.read_text().splitlines():
            if x.strip():
                done_set.add(json.loads(x)["cache_index"])
    print(
        f"[round14] variant={args.variant} rw={rw} lmbda={args.lmbda} kappa={args.kappa} "
        f"ess_tau={args.ess_tau} target={len(selected)} already_done={len(done_set)}",
        flush=True,
    )

    method = make_method(rw, args.lmbda, args.kappa, args.ess_tau)
    ood_df = pd.read_csv(os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv"))).set_index("test_idx")["is_ood"]

    experiment.set_seed()
    problem = experiment.problem
    problem.method = method
    problem.dataset.batch_size = 1
    ckpt_rs = experiment.save_directory() / "model_epoch_300.pt"
    problem.setup_problem_eval(ckpt_rs, on_valid=False)
    problem.torch_model.eval()

    reward_fn = problem.method.reward_fn

    if not args.skip_equiv_test:
        sample_inputs = sorted(
            {
                canonical_then_schwallerize(c["smiles"])
                for r in rows512[:16]
                for c in r["candidates"]
                if c.get("smiles")
            },
            key=lambda s: (len(s), s),
        )
        verify_fast_equivalence(reward_fn.members[0], sample_inputs)

    started = time.time()
    done = len(done_set)
    mode = "a" if args.resume else "w"
    with out.open(mode) as fout:
        for i, data in enumerate(problem.test_loader):
            if i not in selected_set or i in done_set:
                continue
            if done >= args.limit:
                break
            data = data.cuda()
            product, node_mask = to_dense(data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
            product = product.mask(node_mask)
            reactant, rmask = to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
            reactant = reactant.mask(rmask)
            true_smiles = get_molecule_smi_list(
                reactant.X, reactant.E, rmask, problem.info.atom_decoder, onehot=True
            )
            prod_smiles = get_molecule_smi_list(
                product.X, product.E, node_mask, problem.info.atom_decoder, onehot=True
            )
            work = product.clone()
            work.X = work.X.repeat((args.examples, 1, 1))
            work.E = work.E.repeat((args.examples, 1, 1, 1))
            wmask = node_mask.repeat((args.examples, 1))

            reward_fn.reset_product_cache()
            t0 = time.time()
            with torch.no_grad():
                X, E = problem.method.sample(
                    initial_graph=work, node_mask=wmask,
                    context=work.clone(), predictor=problem.model_wrapper,
                )
            mols = get_molecule_list(X, E, wmask, problem.info.atom_decoder)
            smis = []
            for mol in mols:
                try:
                    smis.append(Chem.MolToSmiles(mol, canonical=True))
                except Exception:
                    smis.append(None)
            strict_flags = [strict_ok(s) for s in smis]

            valid_idx = [j for j, s in enumerate(smis) if s]
            rew_mean = [0.0] * len(smis)
            rew_var = [0.0] * len(smis)
            smooth_mean = [0.0] * len(smis)
            per_seed_hit = [None] * len(smis)
            per_seed_hit_top1 = [None] * len(smis)
            if valid_idx:
                mt_in = [canonical_then_schwallerize(smis[j]) for j in valid_idx]
                tgt = canonical_lenient(prod_smiles[0])
                cache = reward_fn.translate_cached(mt_in)
                for j, inp in zip(valid_idx, mt_in):
                    h5 = {}
                    h1 = {}
                    sms = []
                    for k, sname in enumerate(("s1", "s2", "s3")):
                        cp = cache[(k, inp)]
                        h5[sname] = bool(tgt is not None and tgt in cp)
                        h1[sname] = bool(tgt is not None and len(cp) > 0 and cp[0] == tgt)
                        sc = 0.0
                        if tgt is not None:
                            for ridx, p in enumerate(cp):
                                if p == tgt:
                                    sc = rw[ridx]
                                    break
                        sms.append(sc)
                    arr5 = np.array([h5["s1"], h5["s2"], h5["s3"]], dtype=float)
                    rew_mean[j] = float(arr5.mean())
                    rew_var[j] = float(arr5.var())
                    smooth_mean[j] = float(np.mean(sms))
                    per_seed_hit[j] = h5
                    per_seed_hit_top1[j] = h1

            cands = []
            for j in range(len(smis)):
                cands.append({
                    "generation_rank": j + 1,
                    "smiles": smis[j],
                    "strict_valid": strict_flags[j],
                    "reward_3seed_mean": rew_mean[j],
                    "reward_3seed_var": rew_var[j],
                    "reward_3seed_smooth": smooth_mean[j],
                    "per_seed_hit": per_seed_hit[j],
                    "per_seed_hit_top1": per_seed_hit_top1[j],
                })
            usable = [c for c in cands if c["smiles"]]
            cnt = Counter(c["smiles"] for c in usable)
            ordered = sorted(usable, key=lambda c: (-cnt[c["smiles"]], c["generation_rank"]))
            seen, ranked = set(), []
            for c in ordered:
                if c["smiles"] not in seen:
                    seen.add(c["smiles"])
                    ranked.append(c["smiles"])
            exact = true_smiles[0]
            hits = {str(k): exact in ranked[:k] for k in (1, 3, 5, 10, 50)}
            top = ordered[0] if ordered else None
            rt5_v2 = bool(top and sum(1 for v in (top["per_seed_hit"] or {}).values() if v) >= 2)
            rt1_v2 = bool(top and sum(1 for v in (top["per_seed_hit_top1"] or {}).values() if v) >= 2)

            rec = {
                "cache_index": i,
                "dataset_idx": int(data.idx.item()),
                "is_ood": bool(ood_df.get(i, False)),
                "variant": args.variant,
                "seconds": time.time() - t0,
                "product": prod_smiles[0],
                "true_reactants": exact,
                "candidates": cands,
                "exact_hits": hits,
                "rt_vote2of3_selected_top1": rt5_v2,
                "rt_fwdtop1_vote2of3_selected_top1": rt1_v2,
                "smc_ess_history": list(problem.method.ess_history),
                "smc_resample_frac_history": list(problem.method.resample_frac_history),
                "smc_lam_eff_history": list(problem.method.lam_eff_history),
                "smc_var_bar_history": list(problem.method.var_bar_history),
                "cache_stats": dict(reward_fn._stats),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            if done <= 4 or done % 16 == 0 or done == args.limit:
                el = time.time() - started
                avg = el / max(1, done - len(done_set))
                rem_h = max(0, args.limit - done) * avg / 3600.0
                print(
                    f"[round14:{args.variant}] {done}/{args.limit} last={rec['seconds']:.1f}s "
                    f"avg={avg:.1f}s eta={rem_h:.2f}h ess={np.mean(rec['smc_ess_history']):.2f} "
                    f"resamp={np.mean(rec['smc_resample_frac_history'])*100:.1f}% "
                    f"lam_eff={np.mean(rec['smc_lam_eff_history']):.2f}",
                    flush=True,
                )
    print(f"ROUND14_DONE variant={args.variant} n={done} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
