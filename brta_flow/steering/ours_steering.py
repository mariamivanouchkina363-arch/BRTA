"""Steering experiment entry: baseline vs ours (soft reward + corrected SMC).

Usage (after RPF baseline training + MT ensemble training):
  PYTHONPATH=. python -m brta_flow.steering.ours_steering --local --variant full

Variants (ablation ladder):
  hard_baseline    ForwardSynthesisReward(n_best=1) + FK steering (reproduces paper)
  soft_only        EnsembleSoftReward(alpha=1,beta=0,gamma=0) + baseline SMC
  smc_only         hard reward + CorrectedSMC
  ours_full        EnsembleSoftReward(full) + CorrectedSMC
"""
import copy
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from brta_flow.experiment_eval import ExperimentEvaluator
from brta_flow.configs.product_baseline import experiment
from brta_flow.methods import (FKSteeringDiscreteFM, LinearTimeScheduler,
                             UniformTimeSampler)
from brta_flow.runner import cli_runner, slurm_config

from brta_flow.steering import CorrectedSMCSteering, EnsembleSoftReward, MTForwardBinaryReward

BRTA_ROOT = Path(os.environ.get("BRTA_ROOT", str(_REPO_ROOT)))
MT_DIR = os.environ.get("BRTA_MT_MODELS_DIR", str(BRTA_ROOT / "mt_forward" / "models"))
# Every variant must use the same RSF-cache-aligned oracle. This file is expected
# to be produced by the aligned noaugmentation training run; no legacy ONMT model.
CKPTS = [f"{MT_DIR}/mt_noaug240_rsf_aligned_seed1_best.pt"]


def make_method(variant: str):
    common = dict(
        steps=50,
        edge_time_sched=LinearTimeScheduler(),
        node_time_sched=LinearTimeScheduler(),
        time_sampler=UniformTimeSampler(),
        edge_weight_loss=5.0,
        resample_freq=10,
        num_particles=4,
        initial_temperature=1.2,
        lmbda=2.0,
    )
    if variant == "hard_baseline":
        return FKSteeringDiscreteFM(
            reward_fn=MTForwardBinaryReward(ckpt_path=CKPTS[0], n_best=1), **common)
    if variant == "soft_only":
        return FKSteeringDiscreteFM(
            reward_fn=EnsembleSoftReward(ckpt_paths=CKPTS, n_best=5,
                                         alpha=1.0, beta=0.0, gamma=0.0,
                                         use_tanimoto=False, batch_size=32),
            **common)
    if variant == "smc_only":
        return CorrectedSMCSteering(
            reward_fn=MTForwardBinaryReward(ckpt_path=CKPTS[0], n_best=1),
            ess_tau=0.5, **common)
    if variant == "ours_full":
        # Single-member uncertainty is constant and behaviorally neutral; a real
        # ensemble uncertainty ablation requires additional aligned MT seeds.
        return CorrectedSMCSteering(
            reward_fn=EnsembleSoftReward(ckpt_paths=CKPTS, n_best=5,
                                         alpha=1.0, beta=0.5, gamma=0.3,
                                         use_tanimoto=True, batch_size=32),
            ess_tau=0.5, **common)
    raise ValueError(variant)


VARIANTS = ["hard_baseline", "soft_only", "smc_only", "ours_full"]

if __name__ == "__main__":
    variant = "ours_full"
    for i, a in enumerate(sys.argv):
        if a == "--variant" and i + 1 < len(sys.argv):
            variant = sys.argv[i + 1]
    method = make_method(variant)
    experiments_evals = [
        ExperimentEvaluator(
            experiment=experiment,
            test_method=method,
            examples_per_sample=100,
            checkpoint_name="model_epoch_300.pt",
            output_name=f"steering_{variant}",
        )
    ]
    cli_runner(experiments_evals, slurm_config.DEFAULT_GPU_72H)
