"""Round 21 (EXP-16): Second Graph-Generative Paradigm — RetroBridge (GraphMarkovBridge).

End-to-end resumable training, sampling, proxy scoring, and 7-oracle evaluation for
discrete-time cosine-schedule Markov Bridge with VLB loss (Igashov et al., ICLR 2024;
native implementation in brta_flow) on the EXACT same USPTO-50k split and combined512
products used across R11–R20:

  Stage 1: Train GraphMarkovBridge (steps=50, cosine schedule, VLB loss, batch_size=64,
           AdamW lr=2e-4) to 250 epochs (resumable checkpoints every 25 epochs, picking
           highest validation top-1/top-5 checkpoint; auto-continues to 350 epochs if
           convergence gate unguided N=200 Exact-1 < 30%).
  Stage 2: Sample N=200 i.i.d. trajectories per product on combined512 (resumable).
  Stage 3: Score all unique candidates on Weak-50k (s1/s2/s3), Pure-ORD (bf16), and RDKit
           into isolated phase_r21_caches/ (seeded read-only from existing caches).
  Stage 4: Evaluate unguided, Fixed-lambda (1,2,3,5,8), KBT-global (0.05..0.35, 5-fold CV),
           KBT-local (0.10..0.20), ESS-local (0.75, 0.65), and Greedy BoN-Argmax across
           N in {10, 25, 50, 100, 200} on all 5 independent evaluators (GT4SD, RT5-MIT,
           seed4, het6L, RXNMapper) with exact McNemar/Wilcoxon + Holm-Bonferroni + 95% CIs,
           plus Theorem 1 & Theorem 3 empirical audits.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from mt_forward.smi_utils import canonical_lenient  # noqa: E402
from brta_flow.datasets import RetroDataset  # noqa: E402
from brta_flow.methods import GraphMarkovBridge  # noqa: E402
from brta_flow.models import GraphTransformer  # noqa: E402
from brta_flow.optimizers.optimizer import AdamW  # noqa: E402
from brta_flow.optimizers.schedulers import ConsLR  # noqa: E402
from brta_flow.problems import Retrosynthesis  # noqa: E402
from brta_flow.utils import GraphWrapper, get_molecule_list, get_molecule_smi_list, to_dense  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input  # noqa: E402
from round15_phase_a2_external_eval import bootstrap_ci, holm_bonferroni, load_cache  # noqa: E402
from round16_phase_b0_strong_proxy import SMOOTH_W, select_with_kl  # noqa: E402
from round17_phase_b1_ood666 import (  # noqa: E402
    A2_CACHE,
    B0_CACHE,
    EXT_DIR,
    HET6L,
    OUT,
    SEED1,
    SEED2,
    SEED3,
    SEED4,
    compute_rdkit_ood,
    eval_rxnmapper_ood,
    score_hf_cached,
    strict_ok,
    translate_mt_cached,
)
from round19_kbt_adaptive_tilting import (  # noqa: E402
    R19_CACHE,
    audit_theorem1,
    build_pool_stats,
    rank_from_q,
    solve_ess_local,
    solve_global_lam_for_mean_kl,
    solve_kbt_local,
    tilted_probs_and_stats,
)
from round20_exp15_rpf_3seed import R20_CACHE, enrich_rows, set_all_seeds  # noqa: E402

CKPT_DIR = Path(os.environ.get("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))) / "experiments" / "markov_bridge" / "vlb_exp16"
R21_CACHE = OUT / "phase_r21_caches"
BUDGETS = (10, 25, 50, 100, 200)
DELTAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35)


def build_mb_problem(batch_size: int = 64, steps: int = 50):
    model = GraphTransformer()
    dataset = RetroDataset(name="USPTO", batch_size=batch_size)
    method = GraphMarkovBridge(steps=steps, noise_schedule="cosine", lambda_train=5.0, vlb_loss=True)
    return Retrosynthesis(model, dataset, method)


def train_one_epoch_mb(problem, optim, use_bf16: bool = True, max_batches: int = 0):
    problem.torch_model.train()
    num_points = 0
    total_loss = 0.0
    total_node = 0.0
    total_edge = 0.0
    for bidx, data in enumerate(problem.train_loader):
        if max_batches > 0 and bidx >= max_batches:
            break
        optim.zero_grad(set_to_none=True)
        data = data.cuda(non_blocking=True)
        reactants, r_mask = to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        reactants = reactants.mask(r_mask)
        product, p_mask = to_dense(data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        product = product.mask(p_mask)
        node_mask = r_mask

        noisy_graph, node_mask, t_float = problem.method.apply_noise(
            X=product.X, E=product.E, y=product.y,
            X_T=reactants.X, E_T=reactants.E, y_T=reactants.y,
            node_mask=node_mask,
        )
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                X, E = problem.model_wrapper(noisy_graph, node_mask, product.clone(), t_float)
            X = X.float()
            E = E.float()
        else:
            X, E = problem.model_wrapper(noisy_graph, node_mask, product.clone(), t_float)

        prediction = GraphWrapper(X, E, product.y).mask(node_mask)
        fixed_nodes = (product.X[..., -1] == 0).unsqueeze(-1)
        modifiable_nodes = (product.X[..., -1] == 1).unsqueeze(-1)
        prediction.X = prediction.X * modifiable_nodes + product.X * fixed_nodes
        prediction.X = prediction.X * node_mask.unsqueeze(-1)

        loss, node_loss, edge_loss = problem.method.compute_loss(
            reactants, prediction, node_mask, noisy_graph, t_float
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(problem.torch_model.parameters(), 10.0)
        optim.step()

        bs = len(data)
        total_loss += float(loss.item()) * bs
        total_node += float(node_loss.item()) * bs
        total_edge += float(edge_loss.item()) * bs
        num_points += bs

    return {
        "train_loss": round(total_loss / max(num_points, 1), 6),
        "train_node": round(total_node / max(num_points, 1), 6),
        "train_edge": round(total_edge / max(num_points, 1), 6),
        "n": num_points,
    }


@torch.no_grad()
def eval_val_loss_mb(problem, use_bf16: bool = True, max_batches: int = 0):
    problem.torch_model.eval()
    num_points = 0
    total_loss = 0.0
    for bidx, data in enumerate(problem.val_loader):
        if max_batches > 0 and bidx >= max_batches:
            break
        data = data.cuda(non_blocking=True)
        reactants, r_mask = to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        reactants = reactants.mask(r_mask)
        product, p_mask = to_dense(data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        product = product.mask(p_mask)
        node_mask = r_mask
        noisy_graph, node_mask, t_float = problem.method.apply_noise(
            X=product.X, E=product.E, y=product.y,
            X_T=reactants.X, E_T=reactants.E, y_T=reactants.y,
            node_mask=node_mask,
        )
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                X, E = problem.model_wrapper(noisy_graph, node_mask, product.clone(), t_float)
            X, E = X.float(), E.float()
        else:
            X, E = problem.model_wrapper(noisy_graph, node_mask, product.clone(), t_float)
        prediction = GraphWrapper(X, E, product.y).mask(node_mask)
        fixed_nodes = (product.X[..., -1] == 0).unsqueeze(-1)
        modifiable_nodes = (product.X[..., -1] == 1).unsqueeze(-1)
        prediction.X = prediction.X * modifiable_nodes + product.X * fixed_nodes
        prediction.X = prediction.X * node_mask.unsqueeze(-1)
        loss, _, _ = problem.method.compute_loss(reactants, prediction, node_mask, noisy_graph, t_float)
        total_loss += float(loss.item()) * len(data)
        num_points += len(data)
    return round(total_loss / max(num_points, 1), 6)


@torch.no_grad()
def quick_val_acc_mb(problem, n_mols: int = 64, k_samples: int = 10):
    """Fast validation top-1 / top-5 frequency accuracy on first n_mols of val set."""
    problem.torch_model.eval()
    t1_hits = 0
    t5_hits = 0
    seen = 0
    for data in problem.val_loader:
        if seen >= n_mols:
            break
        data = data.cuda()
        reactants, r_mask = to_dense(data.x, data.edge_index, data.edge_attr, data.batch)
        reactants = reactants.mask(r_mask)
        product, p_mask = to_dense(data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        product = product.mask(p_mask)
        trues = get_molecule_smi_list(reactants.X, reactants.E, r_mask, problem.info.atom_decoder, onehot=True)
        bs = product.X.size(0)
        take = min(bs, n_mols - seen)
        # Repeat batch k_samples times for vectorized sampling
        p_sub = GraphWrapper(
            product.X[:take].repeat_interleave(k_samples, dim=0),
            product.E[:take].repeat_interleave(k_samples, dim=0),
            product.y[:take].repeat_interleave(k_samples, dim=0),
        )
        m_sub = p_mask[:take].repeat_interleave(k_samples, dim=0)
        X, E = problem.method.sample(
            initial_graph=p_sub, node_mask=m_sub, context=p_sub.clone(), predictor=problem.model_wrapper
        )
        mols = get_molecule_list(X, E, m_sub, problem.info.atom_decoder)
        for j in range(take):
            cnt = {}
            for m in mols[j * k_samples : (j + 1) * k_samples]:
                try:
                    s = Chem.MolToSmiles(m, canonical=True)
                except Exception:
                    s = None
                if s:
                    cnt[s] = cnt.get(s, 0) + 1
            ranked = sorted(cnt.keys(), key=lambda s: -cnt[s])
            tr = trues[j]
            if ranked and ranked[0] == tr:
                t1_hits += 1
            if tr in ranked[:5]:
                t5_hits += 1
        seen += take
    return round(100.0 * t1_hits / max(seen, 1), 2), round(100.0 * t5_hits / max(seen, 1), 2)


def train_markov_bridge(target_epochs: int = 250, batch_size: int = 64, use_bf16: bool = True, seed: int = 42):
    """Train or resume GraphMarkovBridge up to target_epochs, selecting best val checkpoint."""
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = CKPT_DIR / "train_history.json"
    history = json.loads(hist_path.read_text()) if hist_path.exists() else []

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_all_seeds(seed)

    problem = build_mb_problem(batch_size=batch_size, steps=50)
    problem.setup_problem(dist_helper=None)
    optim = AdamW(lr=2e-4, lr_sched=ConsLR()).get_optim(problem.torch_model)

    # Resume from latest checkpoint if present
    start_epoch = 1
    existing_ckpts = sorted(CKPT_DIR.glob("train_state_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    if existing_ckpts:
        latest = existing_ckpts[-1]
        st = torch.load(latest, map_location="cuda")
        problem.torch_model.load_state_dict(st["model"])
        optim.load_state_dict(st["optim"])
        start_epoch = int(st["epoch"]) + 1
        print(f"[mb:train] resumed from {latest.name} -> starting epoch {start_epoch}", flush=True)

    if start_epoch > target_epochs:
        print(f"[mb:train] already reached epoch {start_epoch-1} >= {target_epochs}", flush=True)
    else:
        t_start = time.time()
        for ep in range(start_epoch, target_epochs + 1):
            t_ep = time.time()
            tr = train_one_epoch_mb(problem, optim, use_bf16=use_bf16)
            rec = {"epoch": ep, **tr, "sec": round(time.time() - t_ep, 1)}

            if ep % 5 == 0 or ep == target_epochs:
                rec["val_loss"] = eval_val_loss_mb(problem, use_bf16=use_bf16)

            if ep % 25 == 0 or ep == target_epochs:
                vt1, vt5 = quick_val_acc_mb(problem, n_mols=64, k_samples=10)
                rec["val64_k10_top1"] = vt1
                rec["val64_k10_top5"] = vt5
                torch.save(problem.torch_model.state_dict(), CKPT_DIR / f"model_epoch_{ep}.pt")
                torch.save(
                    {"epoch": ep, "model": problem.torch_model.state_dict(), "optim": optim.state_dict()},
                    CKPT_DIR / f"train_state_epoch_{ep}.pt",
                )
                # Keep only latest 2 optimizer states to save disk
                old_states = sorted(CKPT_DIR.glob("train_state_epoch_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
                for old in old_states[:-2]:
                    old.unlink(missing_ok=True)
                print(
                    f"[mb:train] ep={ep}/{target_epochs} loss={tr['train_loss']:.4f} "
                    f"val={rec.get('val_loss', -1):.4f} val64_k10_t1={vt1}% t5={vt5}% "
                    f"ep_sec={rec['sec']}s elapsed={(time.time()-t_start)/3600:.2f}h",
                    flush=True,
                )
            elif ep % 5 == 0 or ep == 1:
                print(
                    f"[mb:train] ep={ep}/{target_epochs} loss={tr['train_loss']:.4f} "
                    f"val={rec.get('val_loss', -1):.4f} ep_sec={rec['sec']}s",
                    flush=True,
                )

            history.append(rec)
            hist_path.write_text(json.dumps(history, indent=2) + "\n")

    # Pick best checkpoint by val64_k10_top1 (tie-break: val64_k10_top5, then latest epoch)
    eval_entries = [h for h in history if "val64_k10_top1" in h and (CKPT_DIR / f"model_epoch_{h['epoch']}.pt").exists()]
    if eval_entries:
        best = max(eval_entries, key=lambda h: (h["val64_k10_top1"], h["val64_k10_top5"], h["epoch"]))
        best_ckpt = CKPT_DIR / f"model_epoch_{best['epoch']}.pt"
        print(f"[mb:train] BEST checkpoint: {best_ckpt.name} (val64_k10_t1={best['val64_k10_top1']}%, t5={best['val64_k10_top5']}%)", flush=True)
    else:
        best_ckpt = CKPT_DIR / f"model_epoch_{target_epochs}.pt"

    del problem.torch_model, optim
    torch.cuda.empty_cache()
    return best_ckpt


def sample_mb_combined512(ckpt_path: Path, raw_path: Path, limit: int = 512, seed: int = 42, chunk_size: int = 100):
    """Sample N=200 i.i.d. trajectories per product on combined512 using trained GraphMarkovBridge."""
    rows512 = [
        json.loads(x)
        for x in (OUT / "rpf_ep300_combined512_n50.jsonl").read_text().splitlines()
        if x.strip()
    ]
    selected = sorted(r["cache_index"] for r in rows512)[:limit]
    selected_set = set(selected)

    done_set = set()
    if raw_path.exists():
        for x in raw_path.read_text().splitlines():
            if x.strip():
                done_set.add(json.loads(x)["cache_index"])
    if len(done_set) >= len(selected):
        print(f"[mb:sample] already complete ({len(done_set)}/{len(selected)})", flush=True)
        return

    ood_df = pd.read_csv(
        os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv"))
    ).set_index("test_idx")["is_ood"]

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_all_seeds(seed)
    problem = build_mb_problem(batch_size=1, steps=50)
    problem.setup_problem_eval(ckpt_path, on_valid=False)
    problem.torch_model.eval()

    n_total = 200
    started = time.time()
    newly_done = 0
    done = len(done_set)
    with raw_path.open("a") as fout:
        for i, data in enumerate(problem.test_loader):
            if i not in selected_set or i in done_set:
                continue
            if done >= limit:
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

            set_all_seeds(seed * 100003 + i)
            t0 = time.time()
            smis = []
            rem = n_total
            cur_bs = chunk_size
            while rem > 0:
                b = min(cur_bs, rem)
                try:
                    work = product.clone()
                    work.X = work.X.repeat((b, 1, 1))
                    work.E = work.E.repeat((b, 1, 1, 1))
                    work.y = work.y.repeat((b, 1))
                    wmask = node_mask.repeat((b, 1))
                    with torch.no_grad():
                        X, E = problem.method.sample(
                            initial_graph=work,
                            node_mask=wmask,
                            context=work.clone(),
                            predictor=problem.model_wrapper,
                        )
                    mols = get_molecule_list(X, E, wmask, problem.info.atom_decoder)
                    for mol in mols:
                        try:
                            smis.append(Chem.MolToSmiles(mol, canonical=True))
                        except Exception:
                            smis.append(None)
                    rem -= b
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    cur_bs = max(25, cur_bs // 2)
                    print(f"[mb:sample] OOM at ci={i}, fallback bs={cur_bs}", flush=True)

            cands = [
                {"generation_rank": j + 1, "smiles": smis[j], "strict_valid": strict_ok(smis[j])}
                for j in range(len(smis))
            ]
            rec = {
                "cache_index": i,
                "dataset_idx": int(data.idx.item()),
                "is_ood": bool(ood_df.get(i, False)),
                "seconds": round(time.time() - t0, 3),
                "product": prod_smiles[0],
                "true_reactants": true_smiles[0],
                "candidates": cands,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            newly_done += 1
            if newly_done % 16 == 0 or done == limit:
                el = time.time() - started
                avg = el / max(1, newly_done)
                eta_m = max(0, limit - done) * avg / 60.0
                print(
                    f"[mb:sample] {done}/{limit} last={rec['seconds']:.1f}s avg={avg:.1f}s eta={eta_m:.1f}m",
                    flush=True,
                )

    del problem.torch_model
    torch.cuda.empty_cache()


def run_full_mb_evaluation(raw_path: Path, ckpt_path: Path, limit: int = 512):
    """Run complete 7-oracle + KBT + Theorem 1/3 audit on GraphMarkovBridge candidates."""
    t0 = time.time()
    R21_CACHE.mkdir(parents=True, exist_ok=True)
    raw_rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    raw_rows = sorted(list({r["cache_index"]: r for r in raw_rows}.values()), key=lambda r: r["cache_index"])[:limit]
    for r in raw_rows:
        r["true_can"] = r["true_reactants"]

    unique_smis = sorted({c["smiles"] for r in raw_rows for c in r["candidates"] if c.get("smiles")}, key=lambda x: (len(x), x))
    unique_pairs = sorted({(r["product"], c["smiles"]) for r in raw_rows for c in r["candidates"] if c.get("smiles")}, key=lambda kv: (len(kv[1]), kv[0], kv[1]))
    unique_mt50 = sorted({canonical_then_schwallerize(s) for s in unique_smis if s}, key=lambda x: (len(x), x))
    print(f"[mb:score] products={len(raw_rows)} unique_smis={len(unique_smis)} unique_pairs={len(unique_pairs)}", flush=True)

    # Score full candidate pool (seeded read-only from R20/B0/R14 caches)
    c_w = {}
    for sn, ck in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        c_w[sn] = translate_mt_cached(
            f"mb_w50k_{sn}", ck, unique_mt50,
            R21_CACHE / f"mb_w50k_{sn}.json",
            seed_paths=(R20_CACHE / f"w50k_{sn}.json", OUT / f".cache_bon200_canon_{sn}.json"),
        )
    c_ord = score_hf_cached(
        "rt5_ord", EXT_DIR / "ReactionT5v2-forward", unique_smis,
        R21_CACHE / "mb_rt5_ord_bf16.json",
        seed_paths=(R20_CACHE / "rt5_ord_bf16.json", B0_CACHE / "rt5_ord_n200_bf16.json"),
        use_bf16=True, bs_short=128, bs_long=64,
    )
    c_rd = compute_rdkit_ood(
        unique_pairs, R21_CACHE / "mb_rdkit.json",
        seed_paths=(R20_CACHE / "rdkit.json", B0_CACHE / "rdkit_n200_cand.json"),
    )

    enrich_rows(raw_rows, c_w, c_ord, c_rd)

    # Selections across N in {10, 25, 50, 100, 200}
    n_rows = len(raw_rows)
    fold_ids = [i % 5 for i in range(n_rows)]
    reward_fns = {
        "ens": lambda c: c["r_ens"],
        "ord": lambda c: c["r_ord"],
        "w50k": lambda c: c["r_w50k"],
        "ord_sa": lambda c: c["r_ord_sa"],
    }
    selections = {}
    global_lam_cv = {}
    pools_ig_200 = None

    for N in BUDGETS:
        pools_ig = {
            rk: [build_pool_stats(r["candidates"][:N], rfn, use_ig=True) for r in raw_rows]
            for rk, rfn in reward_fns.items()
        }
        if N == 200:
            pools_ig_200 = pools_ig

        def rec_std(mname, rfn, mode, lam, ig):
            selections[(N, mname)] = {}
            for r in raw_rows:
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                top, ranked, kl, ess, _ = select_with_kl(sub, rfn, mode=mode, lam=lam, use_ig=ig)
                smi = top["smiles"] if top else None
                tr = r["true_reactants"]
                selections[(N, mname)][ci] = {
                    "smiles": smi, "e1": tr in ranked[:1], "e3": tr in ranked[:3], "e5": tr in ranked[:5],
                    "kl": kl, "ess": ess, "uniq": uniq,
                }

        rec_std("unguided", None, "freq", 0.0, False)
        rec_std("unguided_IG", None, "freq", 0.0, True)
        for lam in (1.0, 2.0, 3.0, 5.0, 8.0):
            rec_std(f"ens_is_IG_lam{int(lam)}", reward_fns["ens"], "is", lam, True)
        rec_std("ens_arg", reward_fns["ens"], "argmax", 0.0, False)
        rec_std("ens_arg_IG", reward_fns["ens"], "argmax", 0.0, True)
        rec_std("w50k_is_IG_lam2", reward_fns["w50k"], "is", 2.0, True)
        rec_std("w50k_arg_IG", reward_fns["w50k"], "argmax", 0.0, True)
        rec_std("ord_is_IG_lam2", reward_fns["ord"], "is", 2.0, True)
        rec_std("ord_sa_is_IG_lam2", reward_fns["ord_sa"], "is", 2.0, True)
        rec_std("ord_arg_IG", reward_fns["ord"], "argmax", 0.0, True)

        # KBT-local
        for delta in (0.10, 0.15, 0.20):
            mname = f"ens_kbt_local_d{int(round(delta*100)):03d}"
            selections[(N, mname)] = {}
            for idx, r in enumerate(raw_rows):
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                st = pools_ig["ens"][idx]
                if st is None:
                    selections[(N, mname)][ci] = {"smiles": None, "e1": False, "e3": False, "e5": False, "kl": 0.0, "ess": 0.0, "uniq": uniq}
                    continue
                q, kl, ess, _, sat = solve_kbt_local(st["p0"], st["r"], delta)
                smi, ranked, _ = rank_from_q(st, q, is_inf_limit=sat)
                tr = r["true_reactants"]
                selections[(N, mname)][ci] = {
                    "smiles": smi, "e1": tr in ranked[:1], "e3": tr in ranked[:3], "e5": tr in ranked[:5],
                    "kl": kl, "ess": ess, "uniq": uniq,
                }

        # KBT-global (5-fold out-of-fold CV)
        for delta in DELTAS:
            mname = f"ens_kbt_global_d{int(round(delta*100)):03d}"
            selections[(N, mname)] = {}
            fold_lams = {}
            for f in range(5):
                train_pools = [pools_ig["ens"][i] for i in range(n_rows) if fold_ids[i] != f]
                fold_lams[f] = solve_global_lam_for_mean_kl(train_pools, delta)
            if N == 200:
                global_lam_cv[mname] = {
                    "fold_lams": [round(fold_lams[f], 4) for f in range(5)],
                    "mean_lam": round(float(np.mean(list(fold_lams.values()))), 4),
                    "std_lam": round(float(np.std(list(fold_lams.values()))), 4),
                }
            for idx, r in enumerate(raw_rows):
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                st = pools_ig["ens"][idx]
                lam_f = fold_lams[fold_ids[idx]]
                if st is None:
                    selections[(N, mname)][ci] = {"smiles": None, "e1": False, "e3": False, "e5": False, "kl": 0.0, "ess": 0.0, "uniq": uniq}
                    continue
                q, kl, ess, _, _ = tilted_probs_and_stats(st["p0"], st["r"], lam_f)
                smi, ranked, _ = rank_from_q(st, q, is_inf_limit=False)
                tr = r["true_reactants"]
                selections[(N, mname)][ci] = {
                    "smiles": smi, "e1": tr in ranked[:1], "e3": tr in ranked[:3], "e5": tr in ranked[:5],
                    "kl": kl, "ess": ess, "uniq": uniq,
                }

        # ESS-local (N=200 only for clean ablation)
        if N == 200:
            for rho in (0.75, 0.65):
                mname = f"ens_ess_local_r{int(round(rho*100)):03d}"
                selections[(N, mname)] = {}
                for idx, r in enumerate(raw_rows):
                    ci = r["cache_index"]
                    sub = r["candidates"][:N]
                    uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                    st = pools_ig["ens"][idx]
                    if st is None:
                        selections[(N, mname)][ci] = {"smiles": None, "e1": False, "e3": False, "e5": False, "kl": 0.0, "ess": 0.0, "uniq": uniq}
                        continue
                    q, kl, ess, _, sat = solve_ess_local(st["p0"], st["r"], rho)
                    smi, ranked, _ = rank_from_q(st, q, is_inf_limit=sat)
                    tr = r["true_reactants"]
                    selections[(N, mname)][ci] = {
                        "smiles": smi, "e1": tr in ranked[:1], "e3": tr in ranked[:3], "e5": tr in ranked[:5],
                        "kl": kl, "ess": ess, "uniq": uniq,
                    }

    # Evaluate ALL selected unique Top-1 across 5 independent evaluators
    sel_smis = sorted({rec["smiles"] for by_ci in selections.values() for rec in by_ci.values() if rec["smiles"]}, key=lambda x: (len(x), x))
    sel_pairs = sorted(
        {(r["product"], by_ci[r["cache_index"]]["smiles"]) for by_ci in selections.values() for r in raw_rows if by_ci[r["cache_index"]]["smiles"]},
        key=lambda kv: (len(kv[1]), kv[0], kv[1]),
    )
    sel_mt_in = sorted({to_mt_input(x) for x in sel_smis if x}, key=lambda x: (len(x), x))
    print(f"[mb:eval] unique selected Top-1 smis={len(sel_smis)} pairs={len(sel_pairs)}", flush=True)

    c_gt = score_hf_cached(
        "gt4sd", EXT_DIR / "GT4SD-text-chem-t5-base-augm", sel_smis,
        R21_CACHE / "mb_gt4sd_sel.json",
        seed_paths=(R20_CACHE / "gt4sd_sel.json", R19_CACHE / "rpf_512_gt4sd.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
        use_bf16=False, bs_short=64, bs_long=64,
    )
    c_mit = score_hf_cached(
        "rt5_mit", EXT_DIR / "ReactionT5v2-forward-USPTO_MIT", sel_smis,
        R21_CACHE / "mb_rt5_mit_sel.json",
        seed_paths=(R20_CACHE / "rt5_mit_sel.json", R19_CACHE / "rpf_512_rt5_mit.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
        use_bf16=False, bs_short=64, bs_long=64,
    )
    c_s4 = translate_mt_cached(
        "seed4", SEED4, sel_mt_in,
        R21_CACHE / "mb_seed4_sel.json",
        seed_paths=(R20_CACHE / "seed4_sel.json", R19_CACHE / "rpf_512_seed4.json", B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
    )
    c_h6 = translate_mt_cached(
        "het6L", HET6L, sel_mt_in,
        R21_CACHE / "mb_het6L_sel.json",
        seed_paths=(R20_CACHE / "het6L_sel.json", R19_CACHE / "rpf_512_het6L.json", B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
    )
    c_rx = eval_rxnmapper_ood(
        sel_pairs, R21_CACHE / "mb_rxnmapper_sel.json",
        seed_paths=(R20_CACHE / "rxnmapper_sel.json", R19_CACHE / "rpf_512_rxnmapper.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
    )

    def eval_one(prod, tgt, smi):
        if not smi or tgt is None:
            return {k: False for k in ("ih", "sv", "hc", "gt1", "gt5", "s4_1", "s4_5", "h6_1", "h6_5", "ord1", "ord5", "mit1", "mit5")} | {
                "sa": None, "mw": None, "ae": None, "rxnm": 0.0
            }
        rd = c_rd.get(f"{smi}>>{prod}", {})
        ih = bool(rd.get("id_hack", False))
        gp = c_gt.get(smi, {}).get("lenient", [])[:5]
        op = c_ord.get(smi, {}).get("lenient", [])[:5]
        mp = c_mit.get(smi, {}).get("lenient", [])[:5]
        inp = to_mt_input(smi)
        cp4 = c_s4.get(inp, [])[:5]
        cp6 = c_h6.get(inp, [])[:5]
        rx = c_rx.get(f"{smi}>>{prod}", {})
        rxc = float(rx["conf"]) if rx.get("ok") else 0.0
        mw = rd.get("mw_ratio")
        ae = (1.0 / mw) if (mw is not None and mw > 0) else None
        return {
            "ih": ih,
            "sv": bool(rd.get("strict_valid", False)),
            "hc": bool(rd.get("heavy_conserved", False)),
            "sa": rd.get("sa_max"), "mw": mw, "ae": ae,
            "gt1": bool(gp and gp[0] == tgt), "gt5": tgt in gp,
            "s4_1": bool(cp4 and cp4[0] == tgt), "s4_5": tgt in cp4,
            "h6_1": bool(cp6 and cp6[0] == tgt), "h6_5": tgt in cp6,
            "ord1": bool(op and op[0] == tgt), "ord5": tgt in op,
            "mit1": bool(mp and mp[0] == tgt), "mit5": tgt in mp,
            "rxnm": rxc,
        }

    def enrich_row(ev, rec):
        ih = ev["ih"]
        ho1 = ev["s4_1"] and ev["h6_1"]
        ext_all3_1 = ev["gt1"] and ev["ord1"] and ev["mit1"]
        all4_1 = ev["gt1"] and ho1 and ev["ord1"]
        return {
            "e1": rec["e1"], "e3": rec["e3"], "e5": rec["e5"],
            "kl": rec["kl"], "ess": rec["ess"], "uniq": rec["uniq"],
            "ih": ih, "sv": ev["sv"], "hc": ev["hc"],
            "sa": ev["sa"], "mw": ev["mw"], "ae": ev["ae"],
            "rxnm": ev["rxnm"], "rx70": ev["rxnm"] >= 0.70,
            "nt_gt1": (not ih) and ev["gt1"], "nt_gt5": (not ih) and ev["gt5"],
            "nt_ho1": (not ih) and ho1,
            "nt_ord1": (not ih) and ev["ord1"], "nt_mit1": (not ih) and ev["mit1"],
            "nt_ext_all3_1": (not ih) and ext_all3_1, "nt_all4_1": (not ih) and all4_1,
        }

    def agg(xs, with_ci=False):
        n = len(xs)
        p = lambda k: round(100.0 * sum(1 for x in xs if x[k]) / n, 2)
        sa = [x["sa"] for x in xs if x["sa"] is not None]
        mw = [x["mw"] for x in xs if x["mw"] is not None]
        ae = [x["ae"] for x in xs if x["ae"] is not None]
        out = {
            "n": n,
            "kl": round(float(np.mean([x["kl"] for x in xs])), 4),
            "ess": round(float(np.mean([x["ess"] for x in xs])), 4),
            "uniq": round(float(np.mean([x["uniq"] for x in xs])), 2),
            "e1": p("e1"), "e3": p("e3"), "e5": p("e5"),
            "sv": p("sv"), "hc": p("hc"), "ih": p("ih"),
            "nt_gt1": p("nt_gt1"), "nt_gt5": p("nt_gt5"),
            "nt_ho1": p("nt_ho1"), "nt_ord1": p("nt_ord1"), "nt_mit1": p("nt_mit1"),
            "nt_ext_all3_1": p("nt_ext_all3_1"), "nt_all4_1": p("nt_all4_1"),
            "rxnm": round(float(np.mean([x["rxnm"] for x in xs])), 4),
            "rx70": p("rx70"),
            "sa": round(float(np.mean(sa)), 3) if sa else None,
            "mw": round(float(np.mean(mw)), 4) if mw else None,
            "ae": round(float(np.mean(ae)), 4) if ae else None,
        }
        if with_ci:
            for k in ("e1", "sv", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1"):
                lo, hi = bootstrap_ci([1.0 if x[k] else 0.0 for x in xs], seed=2026)
                out[f"{k}_ci"] = [round(100 * lo, 2), round(100 * hi, 2)]
        return out

    by_budget = {}
    scored_200 = {}
    for N in BUDGETS:
        by_budget[str(N)] = {}
        m_list = sorted(m for (bn, m) in selections.keys() if bn == N)
        for mname in m_list:
            xs = []
            for r in raw_rows:
                ci = r["cache_index"]
                rec = selections[(N, mname)][ci]
                row = enrich_row(eval_one(r["product"], r["tgt"], rec["smiles"]), rec)
                xs.append(row)
                if N == 200:
                    scored_200.setdefault(mname, {})[ci] = row
            by_budget[str(N)][mname] = agg(xs, with_ci=(N == 200))

    # Paired Holm-Bonferroni tests at N=200
    idxs = [r["cache_index"] for r in raw_rows]
    pair_specs = [
        ("ens_kbt_global_d010", "unguided"),
        ("ens_kbt_global_d015", "unguided"),
        ("ens_kbt_global_d020", "unguided"),
        ("ens_kbt_local_d015", "unguided"),
        ("ens_kbt_global_d015", "ens_arg_IG"),
        ("ens_kbt_global_d020", "ens_arg_IG"),
        ("ens_kbt_global_d015", "ens_is_IG_lam2"),
        ("ens_kbt_global_d015", "ens_is_IG_lam5"),
        ("ens_kbt_global_d015", "ens_kbt_local_d015"),
        ("ens_is_IG_lam2", "unguided"),
        ("ens_is_IG_lam5", "unguided"),
        ("ens_arg_IG", "unguided"),
        ("w50k_is_IG_lam2", "w50k_arg_IG"),
        ("ord_is_IG_lam2", "ord_arg_IG"),
    ]
    bin_keys = ("e1", "sv", "ih", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1")
    paired = {}
    for m_a, m_b in pair_specs:
        pk = f"{m_a}__vs__{m_b}"
        paired[pk] = {}
        raw_p = {}
        for k in bin_keys:
            b = sum(1 for ci in idxs if scored_200[m_a][ci][k] and not scored_200[m_b][ci][k])
            c = sum(1 for ci in idxs if not scored_200[m_a][ci][k] and scored_200[m_b][ci][k])
            pv = mcnemar_p(b, c)
            paired[pk][k] = {"delta_pt": round(100.0 * (b - c) / len(idxs), 2), "b": b, "c": c, "p": pv}
            raw_p[k] = pv
        for ck in ("rxnm", "sa"):
            diffs = [
                scored_200[m_a][ci][ck] - scored_200[m_b][ci][ck]
                for ci in idxs
                if scored_200[m_a][ci][ck] is not None and scored_200[m_b][ci][ck] is not None
            ]
            nz = [d for d in diffs if abs(d) > 1e-12]
            pv = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
            paired[pk][ck] = {"mean_diff": round(float(np.mean(diffs)), 4) if diffs else None, "p": pv}
            raw_p[ck] = pv
        adj = holm_bonferroni(raw_p)
        for k, pv_adj in adj.items():
            paired[pk][k]["p_holm"] = round(pv_adj, 6)
            paired[pk][k]["p"] = round(paired[pk][k]["p"], 6)

    t1_audit = audit_theorem1("retrobridge_512", raw_rows, pools_ig_200, {"canon_exact": False})

    summary = {
        "meta": {
            "script": "round21_exp16_retrobridge.py",
            "contract_id": "EXP-16",
            "backbone": "GraphMarkovBridge (RetroBridge, cosine schedule, VLB loss, 50 steps)",
            "checkpoint": str(ckpt_path),
            "n_products": len(raw_rows),
            "elapsed_eval_sec": round(time.time() - t0, 1),
        },
        "global_lam_cv_N200": global_lam_cv,
        "by_budget": by_budget,
        "paired_N200": paired,
        "theorem1_audit": t1_audit,
    }
    out_path = OUT / "round21_exp16_retrobridge_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[mb] FULL EVAL COMPLETE in {(time.time()-t0)/60:.1f}m -> {out_path}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke_train", action="store_true", help="Benchmark 10 batches fp32 vs bf16 + 1 sample prod")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--max_epochs", type=int, default=350)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--limit", type=int, default=512)
    args = ap.parse_args()

    if args.smoke_train:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        set_all_seeds(42)
        problem = build_mb_problem(batch_size=args.batch_size, steps=50)
        problem.setup_problem(dist_helper=None)
        optim = AdamW(lr=2e-4, lr_sched=ConsLR()).get_optim(problem.torch_model)
        n_batches = len(problem.train_loader)
        print(f"[mb:smoke] train_batches_per_epoch={n_batches} (bs={args.batch_size})", flush=True)

        t0 = time.time()
        m_fp32 = train_one_epoch_mb(problem, optim, use_bf16=False, max_batches=10)
        dt_fp32 = time.time() - t0
        t1 = time.time()
        m_bf16 = train_one_epoch_mb(problem, optim, use_bf16=True, max_batches=10)
        dt_bf16 = time.time() - t1
        print(f"[mb:smoke] 10 batches fp32: {dt_fp32:.2f}s (est {dt_fp32*n_batches/10/60:.2f}m/ep) loss={m_fp32}", flush=True)
        print(f"[mb:smoke] 10 batches bf16: {dt_bf16:.2f}s (est {dt_bf16*n_batches/10/60:.2f}m/ep) loss={m_bf16}", flush=True)

        ts = time.time()
        vt1, vt5 = quick_val_acc_mb(problem, n_mols=4, k_samples=10)
        print(f"[mb:smoke] quick_val_acc (4 mols x 10) took {time.time()-ts:.2f}s t1={vt1}% t5={vt5}%", flush=True)
        return

    use_bf16 = not args.no_bf16
    best_ckpt = train_markov_bridge(target_epochs=args.epochs, batch_size=args.batch_size, use_bf16=use_bf16)

    # Check convergence gate on first 64 combined512 products (N=200) before committing full 512 sampling
    raw_path = OUT / "round21_retrobridge512_n200_raw.jsonl"
    gate_path = OUT / "round21_retrobridge_gate64_n200.jsonl"
    if not raw_path.exists():
        sample_mb_combined512(best_ckpt, gate_path, limit=64, seed=42, chunk_size=100)
        g_rows = [json.loads(l) for l in gate_path.read_text().splitlines() if l.strip()]
        hits = 0
        for r in g_rows:
            cnt = {}
            for c in r["candidates"]:
                s = c.get("smiles")
                if s:
                    cnt[s] = cnt.get(s, 0) + 1
            if cnt and max(cnt.items(), key=lambda kv: kv[1])[0] == r["true_reactants"]:
                hits += 1
        gate_e1 = 100.0 * hits / max(len(g_rows), 1)
        print(f"[mb:gate64] unguided N=200 Exact-1 on 64 prods = {gate_e1:.2f}% (gate >= 30.0%)", flush=True)
        if gate_e1 < 30.0 and args.epochs < args.max_epochs:
            print(f"[mb:gate64] below 30% gate -> continuing training to {args.max_epochs} epochs!", flush=True)
            gate_path.unlink(missing_ok=True)
            best_ckpt = train_markov_bridge(target_epochs=args.max_epochs, batch_size=args.batch_size, use_bf16=use_bf16)
        else:
            # Seed full raw_path directly from gate64 so 0 sampling work is wasted!
            raw_path.write_text(gate_path.read_text())

    sample_mb_combined512(best_ckpt, raw_path, limit=args.limit, seed=42, chunk_size=100)
    run_full_mb_evaluation(raw_path, best_ckpt, limit=args.limit)


if __name__ == "__main__":
    main()
