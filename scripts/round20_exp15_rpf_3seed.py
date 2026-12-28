"""Round 20 (EXP-15): RPF 3-Seed Independent Sampling Variance & Scaling Error-Band Audit.

Runs 3 completely independent stochastic sampling seeds on combined512 (N=200 each)
using the exact RPF GraphDiscreteFM(steps=50) model_epoch_300.pt:
  - seed1 = 42   : reuses existing round14_unguided512_n200_raw.jsonl (zero redundant GPU work)
  - seed2 = 1024 : fresh independent sampling -> round20_rpf512_n200_seed1024_raw.jsonl
  - seed3 = 2025 : fresh independent sampling -> round20_rpf512_n200_seed2025_raw.jsonl

Scores all newly encountered unique candidates on Weak-50k (s1/s2/s3), Pure-ORD (bf16),
and RDKit chemistry (seeded read-only from B0/R14 caches into isolated phase_r20_caches/).
Evaluates all selected Top-1 SMILES across N in {10, 25, 50, 100, 200} on all 5 strictly
independent evaluators (GT4SD, RT5-MIT, seed4, het6L, RXNMapper) with per-seed Holm-Bonferroni
paired tests and 3-seed mean ± std across every metric.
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
from brta_flow.configs.product_baseline import experiment  # noqa: E402
from brta_flow.methods import LinearTimeScheduler, UniformTimeSampler  # noqa: E402
from brta_flow.methods.discrete_fm.basic import GraphDiscreteFM  # noqa: E402
from brta_flow.utils import get_molecule_list, get_molecule_smi_list, to_dense  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input  # noqa: E402
from round15_phase_a2_external_eval import holm_bonferroni, load_cache  # noqa: E402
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
    build_pool_stats,
    rank_from_q,
    solve_global_lam_for_mean_kl,
    solve_kbt_local,
    tilted_probs_and_stats,
)

R20_CACHE = OUT / "phase_r20_caches"
BUDGETS = (10, 25, 50, 100, 200)
SEEDS = (42, 1024, 2025)


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_rpf_seed(seed: int, raw_path: Path, limit: int = 512, chunk_size: int = 100):
    """Sample N=200 i.i.d. unguided trajectories per product on combined512 with given seed."""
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
        print(f"[r20:sample seed={seed}] already complete ({len(done_set)}/{len(selected)})", flush=True)
        return

    ood_df = pd.read_csv(
        os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv"))
    ).set_index("test_idx")["is_ood"]

    set_all_seeds(seed)
    problem = experiment.problem
    problem.dataset.batch_size = 1
    problem.method = GraphDiscreteFM(
        steps=50,
        edge_time_sched=LinearTimeScheduler(),
        node_time_sched=LinearTimeScheduler(),
        time_sampler=UniformTimeSampler(),
        edge_weight_loss=5.0,
    )
    ckpt_rs = experiment.save_directory() / "model_epoch_300.pt"
    problem.setup_problem_eval(ckpt_rs, on_valid=False)
    problem.torch_model.eval()
    # Re-seed right before sampling loop so sampling stream is uniquely determined by seed
    set_all_seeds(seed)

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

            # Per-product deterministic sub-seed ensures resumability yields identical stream!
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
                    print(f"[r20:sample seed={seed}] OOM at ci={i}, fallback bs={cur_bs}", flush=True)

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
                    f"[r20:sample seed={seed}] {done}/{limit} last={rec['seconds']:.1f}s "
                    f"avg={avg:.1f}s eta={eta_m:.1f}m",
                    flush=True,
                )

    del problem.torch_model
    torch.cuda.empty_cache()


def enrich_rows(raw_rows, c_w, c_ord, c_rd):
    for r in raw_rows:
        prod = r["product"]
        tgt = canonical_lenient(prod)
        r["tgt"] = tgt
        for c in r["candidates"]:
            smi = c.get("smiles")
            if not smi or tgt is None:
                c["r_w50k"] = c["r_ord"] = c["r_ord_sa"] = c["r_ens"] = 0.0
                c["id_hack"] = False
                continue
            inp50 = canonical_then_schwallerize(smi)
            wv = []
            for sn in ("s1", "s2", "s3"):
                cp = c_w[sn].get(inp50, [])
                sv = 0.0
                for ri, p in enumerate(cp[:5]):
                    if p == tgt:
                        sv = SMOOTH_W[ri]
                        break
                wv.append(sv)
            w50 = sum(wv) / 3.0

            op = c_ord.get(smi, {}).get("lenient", [])
            ord_sm = 0.0
            for ri, p in enumerate(op[:5]):
                if p == tgt:
                    ord_sm = SMOOTH_W[ri]
                    break

            rd = c_rd.get(f"{smi}>>{prod}", {})
            sv_ok = bool(rd.get("strict_valid", False))
            ih = bool(rd.get("id_hack", False))
            dsa = rd.get("delta_sa")
            sa_pen = max(0.0, float(dsa)) if (sv_ok and dsa is not None) else 5.0

            c["r_w50k"] = w50
            c["r_ord"] = ord_sm
            c["r_ord_sa"] = ord_sm - 0.15 * sa_pen
            c["r_ens"] = 0.5 * ord_sm + 0.5 * w50
            c["id_hack"] = ih


def run_seed_selections(raw_rows, budgets=BUDGETS):
    n_rows = len(raw_rows)
    fold_ids = [i % 5 for i in range(n_rows)]
    reward_fns = {
        "ens": lambda c: c["r_ens"],
        "ord": lambda c: c["r_ord"],
        "w50k": lambda c: c["r_w50k"],
        "ord_sa": lambda c: c["r_ord_sa"],
    }

    selections = {}  # (N, mname) -> dict[ci -> rec]
    global_lam_cv = {}

    for N in budgets:
        pools_ig = {
            rk: [build_pool_stats(r["candidates"][:N], rfn, use_ig=True) for r in raw_rows]
            for rk, rfn in reward_fns.items()
        }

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
                    "smiles": smi,
                    "e1": tr in ranked[:1],
                    "e3": tr in ranked[:3],
                    "e5": tr in ranked[:5],
                    "kl": kl,
                    "ess": ess,
                    "uniq": uniq,
                }

        rec_std("unguided", None, "freq", 0.0, False)
        rec_std("unguided_IG", None, "freq", 0.0, True)
        for lam in (2.0, 3.0, 5.0):
            rec_std(f"ens_is_IG_lam{int(lam)}", reward_fns["ens"], "is", lam, True)
        rec_std("ens_arg", reward_fns["ens"], "argmax", 0.0, False)
        rec_std("ens_arg_IG", reward_fns["ens"], "argmax", 0.0, True)
        rec_std("w50k_is_IG_lam2", reward_fns["w50k"], "is", 2.0, True)
        rec_std("w50k_arg_IG", reward_fns["w50k"], "argmax", 0.0, True)
        rec_std("ord_is_IG_lam2", reward_fns["ord"], "is", 2.0, True)
        rec_std("ord_sa_is_IG_lam2", reward_fns["ord_sa"], "is", 2.0, True)
        rec_std("ord_arg_IG", reward_fns["ord"], "argmax", 0.0, True)

        # KBT-local (delta in {0.15, 0.20})
        for delta in (0.15, 0.20):
            mname = f"ens_kbt_local_d{int(round(delta*100)):03d}"
            selections[(N, mname)] = {}
            for idx, r in enumerate(raw_rows):
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                st = pools_ig["ens"][idx]
                if st is None:
                    selections[(N, mname)][ci] = {
                        "smiles": None, "e1": False, "e3": False, "e5": False,
                        "kl": 0.0, "ess": 0.0, "uniq": uniq,
                    }
                    continue
                q, kl, ess, _, sat = solve_kbt_local(st["p0"], st["r"], delta)
                smi, ranked, _ = rank_from_q(st, q, is_inf_limit=sat)
                tr = r["true_reactants"]
                selections[(N, mname)][ci] = {
                    "smiles": smi,
                    "e1": tr in ranked[:1],
                    "e3": tr in ranked[:3],
                    "e5": tr in ranked[:5],
                    "kl": kl,
                    "ess": ess,
                    "uniq": uniq,
                }

        # KBT-global (5-fold out-of-fold CV, delta in {0.10, 0.15, 0.20})
        for delta in (0.10, 0.15, 0.20):
            mname = f"ens_kbt_global_d{int(round(delta*100)):03d}"
            selections[(N, mname)] = {}
            fold_lams = {}
            for f in range(5):
                train_pools = [pools_ig["ens"][i] for i in range(n_rows) if fold_ids[i] != f]
                fold_lams[f] = solve_global_lam_for_mean_kl(train_pools, delta)
            if N == 200:
                global_lam_cv[mname] = {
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
                    selections[(N, mname)][ci] = {
                        "smiles": None, "e1": False, "e3": False, "e5": False,
                        "kl": 0.0, "ess": 0.0, "uniq": uniq,
                    }
                    continue
                q, kl, ess, _, _ = tilted_probs_and_stats(st["p0"], st["r"], lam_f)
                smi, ranked, _ = rank_from_q(st, q, is_inf_limit=False)
                tr = r["true_reactants"]
                selections[(N, mname)][ci] = {
                    "smiles": smi,
                    "e1": tr in ranked[:1],
                    "e3": tr in ranked[:3],
                    "e5": tr in ranked[:5],
                    "kl": kl,
                    "ess": ess,
                    "uniq": uniq,
                }

    return selections, global_lam_cv


def evaluate_seed(raw_rows, selections, c_ord, c_rd, eval_caches, budgets=BUDGETS):
    c_gt = eval_caches["gt4sd"]
    c_mit = eval_caches["rt5_mit"]
    c_s4 = eval_caches["seed4"]
    c_h6 = eval_caches["het6L"]
    c_rx = eval_caches["rxnmapper"]

    def eval_one(prod, tgt, smi):
        if not smi or tgt is None:
            return {k: False for k in ("ih", "sv", "hc", "gt1", "s4_1", "h6_1", "ord1", "mit1")} | {
                "sa": None, "mw": None, "ae": None, "rxnm": 0.0
            }
        rd = c_rd.get(f"{smi}>>{prod}", {})
        ih = bool(rd.get("id_hack", False))
        gp = c_gt.get(smi, {}).get("lenient", [])[:1]
        op = c_ord.get(smi, {}).get("lenient", [])[:1]
        mp = c_mit.get(smi, {}).get("lenient", [])[:1]
        inp = to_mt_input(smi)
        cp4 = c_s4.get(inp, [])[:1]
        cp6 = c_h6.get(inp, [])[:1]
        rx = c_rx.get(f"{smi}>>{prod}", {})
        rxc = float(rx["conf"]) if rx.get("ok") else 0.0
        mw = rd.get("mw_ratio")
        ae = (1.0 / mw) if (mw is not None and mw > 0) else None
        return {
            "ih": ih,
            "sv": bool(rd.get("strict_valid", False)),
            "hc": bool(rd.get("heavy_conserved", False)),
            "sa": rd.get("sa_max"),
            "mw": mw,
            "ae": ae,
            "gt1": bool(gp and gp[0] == tgt),
            "s4_1": bool(cp4 and cp4[0] == tgt),
            "h6_1": bool(cp6 and cp6[0] == tgt),
            "ord1": bool(op and op[0] == tgt),
            "mit1": bool(mp and mp[0] == tgt),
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
            "nt_gt1": (not ih) and ev["gt1"],
            "nt_ho1": (not ih) and ho1,
            "nt_ord1": (not ih) and ev["ord1"],
            "nt_mit1": (not ih) and ev["mit1"],
            "nt_ext_all3_1": (not ih) and ext_all3_1,
            "nt_all4_1": (not ih) and all4_1,
        }

    def agg(xs):
        n = len(xs)
        p = lambda k: round(100.0 * sum(1 for x in xs if x[k]) / n, 2)
        sa = [x["sa"] for x in xs if x["sa"] is not None]
        mw = [x["mw"] for x in xs if x["mw"] is not None]
        ae = [x["ae"] for x in xs if x["ae"] is not None]
        return {
            "n": n,
            "kl": round(float(np.mean([x["kl"] for x in xs])), 4),
            "ess": round(float(np.mean([x["ess"] for x in xs])), 4),
            "uniq": round(float(np.mean([x["uniq"] for x in xs])), 2),
            "e1": p("e1"), "e3": p("e3"), "e5": p("e5"),
            "sv": p("sv"), "hc": p("hc"), "ih": p("ih"),
            "nt_gt1": p("nt_gt1"), "nt_ho1": p("nt_ho1"),
            "nt_ord1": p("nt_ord1"), "nt_mit1": p("nt_mit1"),
            "nt_ext_all3_1": p("nt_ext_all3_1"), "nt_all4_1": p("nt_all4_1"),
            "rxnm": round(float(np.mean([x["rxnm"] for x in xs])), 4),
            "rx70": p("rx70"),
            "sa": round(float(np.mean(sa)), 3) if sa else None,
            "mw": round(float(np.mean(mw)), 4) if mw else None,
            "ae": round(float(np.mean(ae)), 4) if ae else None,
        }

    by_budget = {}
    scored_200 = {}
    methods = sorted({m for (_, m) in selections.keys()})
    for N in budgets:
        by_budget[str(N)] = {}
        for mname in methods:
            xs = []
            for r in raw_rows:
                ci = r["cache_index"]
                rec = selections[(N, mname)][ci]
                row = enrich_row(eval_one(r["product"], r["tgt"], rec["smiles"]), rec)
                xs.append(row)
                if N == 200:
                    scored_200.setdefault(mname, {})[ci] = row
            by_budget[str(N)][mname] = agg(xs)

    # Paired Holm-Bonferroni tests at N=200
    idxs = [r["cache_index"] for r in raw_rows]
    pair_specs = [
        ("ens_kbt_global_d010", "unguided"),
        ("ens_kbt_global_d015", "unguided"),
        ("ens_kbt_global_d020", "unguided"),
        ("ens_kbt_local_d015", "unguided"),
        ("ens_kbt_global_d015", "ens_arg_IG"),
        ("ens_kbt_global_d020", "ens_arg_IG"),
        ("ens_is_IG_lam2", "unguided"),
        ("ens_is_IG_lam5", "unguided"),
        ("ens_arg_IG", "unguided"),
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

    return {"by_budget": by_budget, "paired_N200": paired}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=512, help="Number of products (512 = full combined512)")
    ap.add_argument("--seeds", type=str, default="42,1024,2025", help="Comma-separated sampling seeds")
    ap.add_argument("--chunk_size", type=int, default=100, help="Trajectories per forward pass")
    args = ap.parse_args()

    t_all = time.time()
    R20_CACHE.mkdir(parents=True, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    seed_raw_paths = {}
    for s in seeds:
        if s == 42:
            seed_raw_paths[s] = OUT / "round14_unguided512_n200_raw.jsonl"
        else:
            tag = f"smoke{args.limit}_" if args.limit < 512 else ""
            rp = OUT / f"round20_{tag}rpf512_n200_seed{s}_raw.jsonl"
            sample_rpf_seed(s, rp, limit=args.limit, chunk_size=args.chunk_size)
            seed_raw_paths[s] = rp

    # Load all seeds
    seed_rows = {}
    all_smis = set()
    all_pairs = set()
    for s in seeds:
        rows = [json.loads(l) for l in seed_raw_paths[s].read_text().splitlines() if l.strip()]
        rows = sorted(list({r["cache_index"]: r for r in rows}.values()), key=lambda r: r["cache_index"])[: args.limit]
        seed_rows[s] = rows
        for r in rows:
            for c in r["candidates"]:
                if c.get("smiles"):
                    all_smis.add(c["smiles"])
                    all_pairs.add((r["product"], c["smiles"]))

    unique_smis = sorted(all_smis, key=lambda x: (len(x), x))
    unique_pairs = sorted(all_pairs, key=lambda kv: (len(kv[1]), kv[0], kv[1]))
    unique_mt50 = sorted({canonical_then_schwallerize(s) for s in unique_smis if s}, key=lambda x: (len(x), x))
    print(f"[r20:union] seeds={seeds} unique_smis={len(unique_smis)} unique_pairs={len(unique_pairs)}", flush=True)

    # Stage 2: Score union of all candidates on Weak-50k (s1/s2/s3), Pure-ORD (bf16), RDKit (isolated R20 caches)
    c_w = {}
    for sn, ck in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        c_w[sn] = translate_mt_cached(
            f"r20_w50k_{sn}", ck, unique_mt50,
            R20_CACHE / f"w50k_{sn}.json",
            seed_paths=(OUT / f".cache_bon200_canon_{sn}.json",),
        )
    c_ord = score_hf_cached(
        "rt5_ord", EXT_DIR / "ReactionT5v2-forward", unique_smis,
        R20_CACHE / "rt5_ord_bf16.json",
        seed_paths=(B0_CACHE / "rt5_ord_n200_bf16.json",),
        use_bf16=True, bs_short=128, bs_long=64,
    )
    c_rd = compute_rdkit_ood(
        unique_pairs, R20_CACHE / "rdkit.json",
        seed_paths=(B0_CACHE / "rdkit_n200_cand.json",),
    )

    # Stage 3: Selections across all seeds & all budgets
    seed_selections = {}
    seed_global_cv = {}
    sel_smis, sel_pairs = set(), set()
    for s in seeds:
        enrich_rows(seed_rows[s], c_w, c_ord, c_rd)
        sels, gcv = run_seed_selections(seed_rows[s], budgets=BUDGETS)
        seed_selections[s] = sels
        seed_global_cv[s] = gcv
        for (_, _), by_ci in sels.items():
            for r in seed_rows[s]:
                smi = by_ci[r["cache_index"]]["smiles"]
                if smi:
                    sel_smis.add(smi)
                    sel_pairs.add((r["product"], smi))

    sel_smis_ord = sorted(sel_smis, key=lambda x: (len(x), x))
    sel_pairs_ord = sorted(sel_pairs, key=lambda kv: (len(kv[1]), kv[0], kv[1]))
    sel_mt_in = sorted({to_mt_input(x) for x in sel_smis_ord if x}, key=lambda x: (len(x), x))
    print(f"[r20:eval] unique selected Top-1 smis={len(sel_smis_ord)} pairs={len(sel_pairs_ord)}", flush=True)

    # Stage 4: Score ALL unique selected Top-1 on all 5 independent evaluators (isolated R20 caches)
    eval_caches = {
        "gt4sd": score_hf_cached(
            "gt4sd", EXT_DIR / "GT4SD-text-chem-t5-base-augm", sel_smis_ord,
            R20_CACHE / "gt4sd_sel.json",
            seed_paths=(R19_CACHE / "rpf_512_gt4sd.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
            use_bf16=False, bs_short=64, bs_long=64,
        ),
        "rt5_mit": score_hf_cached(
            "rt5_mit", EXT_DIR / "ReactionT5v2-forward-USPTO_MIT", sel_smis_ord,
            R20_CACHE / "rt5_mit_sel.json",
            seed_paths=(R19_CACHE / "rpf_512_rt5_mit.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
            use_bf16=False, bs_short=64, bs_long=64,
        ),
        "seed4": translate_mt_cached(
            "seed4", SEED4, sel_mt_in,
            R20_CACHE / "seed4_sel.json",
            seed_paths=(R19_CACHE / "rpf_512_seed4.json", B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
        ),
        "het6L": translate_mt_cached(
            "het6L", HET6L, sel_mt_in,
            R20_CACHE / "het6L_sel.json",
            seed_paths=(R19_CACHE / "rpf_512_het6L.json", B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
        ),
        "rxnmapper": eval_rxnmapper_ood(
            sel_pairs_ord, R20_CACHE / "rxnmapper_sel.json",
            seed_paths=(R19_CACHE / "rpf_512_rxnmapper.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
        ),
    }

    # Stage 5: Aggregate per-seed & 3-seed mean ± std across every budget & method
    per_seed = {}
    for s in seeds:
        per_seed[str(s)] = evaluate_seed(seed_rows[s], seed_selections[s], c_ord, c_rd, eval_caches, budgets=BUDGETS)
        per_seed[str(s)]["global_lam_cv_N200"] = seed_global_cv[s]

    agg_3seed = {}
    metric_keys = ("kl", "ess", "uniq", "e1", "e3", "e5", "sv", "hc", "ih", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1", "rxnm", "rx70", "sa", "mw", "ae")
    methods = sorted(per_seed[str(seeds[0])]["by_budget"]["200"].keys())
    for N in BUDGETS:
        sn = str(N)
        agg_3seed[sn] = {}
        for m in methods:
            row = {}
            for k in metric_keys:
                vals = [per_seed[str(s)]["by_budget"][sn][m][k] for s in seeds if per_seed[str(s)]["by_budget"][sn][m][k] is not None]
                if vals:
                    row[k] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std_sample": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                        "std_pop": round(float(np.std(vals, ddof=0)), 4),
                        "values": vals,
                    }
            agg_3seed[sn][m] = row

    out_summary = {
        "meta": {
            "script": "round20_exp15_rpf_3seed.py",
            "contract_id": "EXP-15",
            "limit": args.limit,
            "seeds": seeds,
            "budgets": list(BUDGETS),
            "elapsed_sec": round(time.time() - t_all, 1),
        },
        "mean_std_by_budget": agg_3seed,
        "per_seed": per_seed,
    }
    fname = f"round20_exp15_rpf_3seed_smoke{args.limit}_summary.json" if args.limit < 512 else "round20_exp15_rpf_3seed_summary.json"
    out_path = OUT / fname
    out_path.write_text(json.dumps(out_summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[r20] COMPLETE in {(time.time()-t_all)/60:.1f}m -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
