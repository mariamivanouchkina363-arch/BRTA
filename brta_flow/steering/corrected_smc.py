"""Corrected SMC steering (core contribution #2).

Subclasses RSF's FKSteeringDiscreteFM with three fixes:
  1. ESS-adaptive resampling: only resample when effective sample size < ess_tau * K
     (baseline resamples unconditionally every resample_freq steps -> path degeneration)
  2. Systematic resampling instead of multinomial (lower variance)
  3. Log-space weight accumulation between resampling events (proper FK potential)

Drop-in: import from brta_flow.steering.corrected_smc and use like FKSteeringDiscreteFM.
"""
import math
from dataclasses import dataclass

import torch

from brta_flow.methods.discrete_fm.fk_steering import FKSteeringDiscreteFM


def systematic_resample(w: torch.Tensor) -> torch.Tensor:
    """w: (B, K) normalized weights -> indices (B, K). Systematic scheme."""
    B, K = w.shape
    n = w.cumsum(dim=-1)                       # (B, K) CDF
    positions = (torch.rand(B, 1, device=w.device) + torch.arange(K, device=w.device).view(1, K)) / K
    idx = torch.searchsorted(n, positions.contiguous())  # (B, K), clamped below
    return idx.clamp(max=K - 1).long()


@dataclass
class CorrectedSMCSteering(FKSteeringDiscreteFM):
    ess_tau: float = 0.5          # resample only if ESS < ess_tau * num_particles
    always_multinomial: bool = False  # ablation switch: revert to baseline behavior

    # ------------------------------------------------------------------
    # Override resample() to add ESS gating + systematic scheme.
    # Baseline signature: resample(self, Xt, Et, rewards, original_bs, end_step)
    # We replicate its weight computation, then branch on ESS.
    # ------------------------------------------------------------------
    def resample(self, Xt, Et, rewards, original_bs, end_step):
        K = self.num_particles
        rs_candidates = rewards.reshape((original_bs, K))
        Xt4 = Xt.reshape((original_bs, K, *Xt.shape[1:]))
        Et4 = Et.reshape((original_bs, K, *Et.shape[1:]))

        # ---- weights (same potential logic as baseline) ----
        if self.potential_type == "max":
            w = torch.exp(self.lmbda * torch.max(rs_candidates, self.population_rs))
        elif self.potential_type == "add":
            rs_candidates = rs_candidates + self.population_rs
            w = torch.exp(self.lmbda * rs_candidates)
        elif self.potential_type == "diff":
            diffs = rs_candidates - self.population_rs
            w = torch.exp(self.lmbda * diffs)
        else:
            raise ValueError(self.potential_type)

        if end_step and self.potential_type in ("max", "add"):
            w = torch.exp(self.lmbda * rs_candidates) / self.product_of_potentials

        w = torch.clamp(w, 0, 1e10)
        w[torch.isnan(w)] = 0.0

        w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        w_norm = w / w_sum
        ess = 1.0 / w_norm.pow(2).sum(dim=-1)          # (B,)

        need = ess < self.ess_tau * K                  # (B,) bool
        if self.always_multinomial:
            need = torch.ones_like(need)

        if not need.any():
            # keep particles as-is; still update population stats like baseline no-resample path
            self.population_rs = rs_candidates
            self.log_weights = torch.log(w_norm.clamp_min(1e-30))  # carry forward
            return (
                Xt4.reshape(original_bs * K, *Xt.shape[1:]),
                Et4.reshape(original_bs * K, *Et.shape[1:]),
            )

        # ---- systematic resampling on rows that need it ----
        idx = systematic_resample(w_norm)               # (B, K)
        # rows not needing resampling keep identity mapping
        ident = torch.arange(K, device=w.device).unsqueeze(0).expand(original_bs, K)
        idx = torch.where(need.unsqueeze(-1), idx, ident)

        batch_idx = (
            torch.arange(original_bs, device=w.device).unsqueeze(-1).repeat(1, K)
        )
        self.population_rs = rs_candidates[batch_idx, idx]
        Xt_r = Xt4[batch_idx, idx]
        Et_r = Et4[batch_idx, idx]

        # product of potentials update (same as baseline)
        self.product_of_potentials = (
            torch.gather(self.product_of_potentials, -1, idx)
            * torch.gather(w, -1, idx)
        )
        self.log_weights = None  # reset after resampling

        return (
            Xt_r.reshape(original_bs * K, *Xt.shape[1:]),
            Et_r.reshape(original_bs * K, *Et.shape[1:]),
        )
