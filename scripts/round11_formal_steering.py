"""Formal steering experiment (Round 11): 512 products, 4 variants, 3-seed ensemble reward.

Reward (EnsembleSoftReward, now with 3 real members):
  alpha * E_k[hit] + beta * (1 - var_k[hit]) + gamma * Tanimoto(member-0 top5, product)
  -> alpha=1.0, beta=0.5, gamma=0.3 for ours_full (uncertainty term FIRST TIME effective)
hard uses seed1 binary top-1 (paper baseline); soft_only alpha-only + baseline FK;
smc_only hard + CorrectedSMC; ours_full full soft + CorrectedSMC.

Logging per product: exact_hits{1,3,5}, per-candidate rewards (3-member mean + var),
frequency-ranked top-1, seeds of base sampling identical across variants.
Run serially (GPU contention), ~5.1 min/product x 512 x 4 variants ≈ 7.3 days.
NOTE: writes to $BRTA_OUTPUT_DIR/ with prefix round11_formal_*.
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch
from rdkit import Chem

import sys
import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
import brta_flow.steering.ours_steering as steering  # noqa: E402
from brta_flow.configs.product_baseline import experiment  # noqa: E402
from brta_flow.utils import get_molecule_list, get_molecule_smi_list, to_dense  # noqa: E402
from mt_forward.smi_utils import canonical, canonical_lenient, schwallerize  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--examples", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rows512 = [json.loads(x) for x in (OUT / "rpf_ep300_combined512_n50.jsonl").read_text().splitlines()]
    selected = sorted(r["cache_index"] for r in rows512)[: args.limit]
    selected_set = set(selected)
    done_set = set()
    out = Path(args.out)
    if args.resume and out.exists():
        for x in out.read_text().splitlines():
            done_set.add(json.loads(x)["cache_index"])

    # 3-member ensemble reward for ours_full / soft_only
    steering.CKPTS[:] = [SEED1, SEED2, SEED3]
    method = steering.make_method(args.variant)

    # logging oracles (same 3 seeds) for per-candidate reward records
    wrappers = {}
    for name, p in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        m, v = load_mt(p, "cuda")
        wrappers[name] = MTWrapper(m, v, "cuda")

    import pandas as pd
    ood_df = pd.read_csv(os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv"))).set_index("test_idx")["is_ood"]

    experiment.set_seed()
    problem = experiment.problem
    problem.method = method
    problem.dataset.batch_size = 1
    ckpt_rs = experiment.save_directory() / "model_epoch_300.pt"
    problem.setup_problem_eval(ckpt_rs, on_valid=False)
    problem.torch_model.eval()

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
            true_smiles = get_molecule_smi_list(reactant.X, reactant.E, rmask,
                                                problem.info.atom_decoder, onehot=True)
            prod_smiles = get_molecule_smi_list(product.X, product.E, node_mask,
                                                problem.info.atom_decoder, onehot=True)
            work = product.clone()
            work.X = work.X.repeat((args.examples, 1, 1))
            work.E = work.E.repeat((args.examples, 1, 1, 1))
            wmask = node_mask.repeat((args.examples, 1))
            t0 = time.time()
            with torch.no_grad():
                X, E = problem.method.sample(initial_graph=work, node_mask=wmask,
                                             context=work.clone(), predictor=problem.model_wrapper)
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
            per_seed_hit = [None] * len(smis)
            if valid_idx:
                mt_in = [schwallerize(canonical(smis[j]) or smis[j]) for j in valid_idx]
                tgt = canonical_lenient(prod_smiles[0])
                seed_hits = {n: [] for n in wrappers}
                for n, w in wrappers.items():
                    preds = w.translate_batch(mt_in, n_best=5, beam_size=5,
                                              batch_size=len(mt_in), max_len=220)
                    for j, pred in zip(valid_idx, preds):
                        cp = [canonical_lenient(x) for x in pred[:5]]
                        seed_hits[n].append(bool(tgt is not None and tgt in cp))
                import numpy as np
                H = np.array([seed_hits[n] for n in ("s1", "s2", "s3")], dtype=float)  # 3 x N
                mean = H.mean(axis=0)
                var = H.var(axis=0)
                for k, j in enumerate(valid_idx):
                    rew_mean[j] = float(mean[k])
                    rew_var[j] = float(var[k])
                    per_seed_hit[j] = {n: bool(seed_hits[n][k]) for n in ("s1", "s2", "s3")}

            cands = []
            for j in range(len(smis)):
                cands.append({"generation_rank": j + 1, "smiles": smis[j],
                              "strict_valid": strict_flags[j],
                              "reward_3seed_mean": rew_mean[j], "reward_3seed_var": rew_var[j],
                              "per_seed_hit": per_seed_hit[j]})
            usable = [c for c in cands if c["smiles"]]
            cnt = Counter(c["smiles"] for c in usable)
            ordered = sorted(usable, key=lambda c: (-cnt[c["smiles"]], c["generation_rank"]))
            seen, ranked = set(), []
            for c in ordered:
                if c["smiles"] not in seen:
                    seen.add(c["smiles"])
                    ranked.append(c["smiles"])
            exact = true_smiles[0]
            hits = {str(k): exact in ranked[:k] for k in (1, 3, 5)}
            top = ordered[0] if ordered else None
            rec = {"cache_index": i, "dataset_idx": int(data.idx.item()),
                   "is_ood": bool(ood_df.get(i, False)),
                   "variant": args.variant, "seconds": time.time() - t0,
                   "product": prod_smiles[0], "true_reactants": exact,
                   "candidates": cands, "exact_hits": hits,
                   "rt_vote2of3_selected_top1": bool(top and (
                       sum(1 for v in (top["per_seed_hit"] or {}).values() if v) >= 2))}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            if done % 16 == 0:
                print(f"FORMAL {done}/{args.limit} elapsed={time.time()-started:.0f}s", flush=True)
    print(f"FORMAL_DONE variant={args.variant} n={done} elapsed={time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
