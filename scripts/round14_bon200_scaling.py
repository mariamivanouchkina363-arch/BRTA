"""Phase A1 Stage 3: Equal-NFE Inference-Time Scaling Law (N in {10, 25, 50, 100, 200}).

1. Samples 200 i.i.d. unguided trajectories per product on combined512 (439 ID + 73 OOD)
   using 4 x 50 VRAM-safe batches of the exact RPF GraphDiscreteFM(steps=50) model_epoch_300.pt
   (--resume supported).
2. Scores all deduplicated reactant SMILES across s1, s2, s3 via verified KV-cached beam_search_fast
   (with per-seed disk cache).
3. Evaluates prefix budgets N in {10, 25, 50, 100, 200} under:
     - unguided (freq top-1)
     - Terminal-IS (lambda=2.0) and Greedy Argmax for:
       * hard_s1 (s1 fwd-top1 binary)
       * soft_alpha (3-seed fwd-top5 mean)
       * smooth_rank (3-seed smooth weights [1.0, 0.80, 0.65, 0.55, 0.45])
       * mrr (3-seed 1/rank)
4. Translates all unique selected top-1 SMILES across all (N, method) cells using BOTH
   held-out external oracles (seed4 + heterogeneous het6L), producing a complete
   Equal-NFE scaling table (N=200 matches 50x4 steered trajectory budget!).
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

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
from brta_flow.methods.discrete_fm.basic import GraphDiscreteFM  # noqa: E402
from brta_flow.utils import get_molecule_list, get_molecule_smi_list, to_dense  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from mt_forward.smi_utils import canonical_lenient  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from round11_unguided512_and_bon import (  # noqa: E402
    select_freq_top1,
    to_mt_input,
    translate_batch_fast,
)
from round11_final_analysis import rerank_terminal  # noqa: E402

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
MODS = Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models")))
SEED1 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_noaug240_graphpath_seed1_best.pt")
SEED2 = str(MODS / "mt_graphpath_seed2_best.pt")
SEED3 = str(MODS / "mt_graphpath_seed3_best.pt")
SEED4 = str(MODS / "mt_graphpath_seed4_best.pt")
HET6L = str(MODS / "mt_graphpath_het6L_seed11_best.pt")

SMOOTH_W = (1.0, 0.80, 0.65, 0.55, 0.45)
BUDGETS = (10, 25, 50, 100, 200)


def strict_ok(smi):
    if not smi:
        return False
    try:
        return Chem.MolFromSmiles(smi, sanitize=True) is not None
    except Exception:
        return False


def sample_n200(raw_path: Path, limit: int = 512):
    rows512 = [json.loads(x) for x in (OUT / "rpf_ep300_combined512_n50.jsonl").read_text().splitlines() if x.strip()]
    selected = sorted(r["cache_index"] for r in rows512)[:limit]
    selected_set = set(selected)
    done_set = set()
    if raw_path.exists():
        for x in raw_path.read_text().splitlines():
            if x.strip():
                done_set.add(json.loads(x)["cache_index"])
    if len(done_set) >= len(selected):
        print(f"[bon200] sampling already complete ({len(done_set)}/{len(selected)})", flush=True)
        return

    ood_df = pd.read_csv(os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv"))).set_index("test_idx")["is_ood"]
    experiment.set_seed()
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

    started = time.time()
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
            t0 = time.time()
            smis = []
            for _chunk in range(4):  # 4 x 50 = 200 trajectories, VRAM-safe
                work = product.clone()
                work.X = work.X.repeat((50, 1, 1))
                work.E = work.E.repeat((50, 1, 1, 1))
                wmask = node_mask.repeat((50, 1))
                with torch.no_grad():
                    X, E = problem.method.sample(
                        initial_graph=work, node_mask=wmask,
                        context=work.clone(), predictor=problem.model_wrapper,
                    )
                mols = get_molecule_list(X, E, wmask, problem.info.atom_decoder)
                for mol in mols:
                    try:
                        smis.append(Chem.MolToSmiles(mol, canonical=True))
                    except Exception:
                        smis.append(None)
            cands = [
                {"generation_rank": j + 1, "smiles": smis[j], "strict_valid": strict_ok(smis[j])}
                for j in range(len(smis))
            ]
            rec = {
                "cache_index": i,
                "dataset_idx": int(data.idx.item()),
                "is_ood": bool(ood_df.get(i, False)),
                "seconds": time.time() - t0,
                "product": prod_smiles[0],
                "true_reactants": true_smiles[0],
                "candidates": cands,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            if done % 32 == 0 or done == limit:
                el = time.time() - started
                avg = el / max(1, done - len(done_set))
                rem_m = max(0, limit - done) * avg / 60.0
                print(f"[bon200:sample] {done}/{limit} last={rec['seconds']:.1f}s avg={avg:.1f}s eta={rem_m:.1f}m", flush=True)


def translate_with_cache(name, ckpt_path, unique_inputs, cache_path: Path):
    cached = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
        except Exception:
            cached = {}
    missing = [s for s in unique_inputs if s and s.strip() and s not in cached]
    if missing:
        m, voc = load_mt(ckpt_path, "cuda")
        w = MTWrapper(m, voc, "cuda")
        ordered = sorted(missing, key=lambda s: (len(s), s))
        t0 = time.time()
        print(f"[bon200:{name}] translating {len(ordered)} unique inputs", flush=True)
        bs = 64
        for start in range(0, len(ordered), bs):
            chunk = ordered[start : start + bs]
            preds = translate_batch_fast(w, chunk, n_best=5, beam_size=5, batch_size=len(chunk), max_len=220)
            for inp, topk in zip(chunk, preds):
                cached[inp] = [canonical_lenient(x) for x in topk[:5]]
            done = start + len(chunk)
            if done % 2048 == 0 or done == len(ordered):
                el = time.time() - t0
                print(f"[bon200:{name}] {done}/{len(ordered)} elapsed={el:.1f}s", flush=True)
        del w, m
        torch.cuda.empty_cache()
        cache_path.write_text(json.dumps(cached, ensure_ascii=False))
    else:
        print(f"[bon200:{name}] loaded {len(cached)} cached inputs", flush=True)
    return cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=512)
    args = ap.parse_args()

    t_all = time.time()
    raw_path = OUT / "round14_unguided512_n200_raw.jsonl"
    sample_n200(raw_path, limit=args.limit)

    rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    rows = list({r["cache_index"]: r for r in rows}.values())
    rows.sort(key=lambda r: r["cache_index"])
    print(f"[bon200] loaded {len(rows)} sampled products (N=200 each)", flush=True)

    unique_mt = sorted(
        {
            canonical_then_schwallerize(c["smiles"])
            for r in rows
            for c in r["candidates"]
            if c.get("smiles")
        },
        key=lambda s: (len(s), s),
    )
    print(f"[bon200] total unique candidate MT inputs: {len(unique_mt)}", flush=True)

    c_s123 = {}
    for sname, ckpt in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        c_s123[sname] = translate_with_cache(
            sname, ckpt, unique_mt, OUT / f".cache_bon200_canon_{sname}.json"
        )

    # Enrich candidates in memory with s1/s2/s3 scores
    for r in rows:
        tgt = canonical_lenient(r["product"])
        for c in r["candidates"]:
            smi = c.get("smiles")
            if not smi or tgt is None:
                c["r_hard_s1"] = 0.0
                c["r_soft_alpha"] = 0.0
                c["r_smooth"] = 0.0
                c["r_mrr"] = 0.0
                c["h5"] = {"s1": False, "s2": False, "s3": False}
                c["h1"] = {"s1": False, "s2": False, "s3": False}
                continue
            inp = canonical_then_schwallerize(smi)
            h5, h1 = {}, {}
            sm_vals, mrr_vals = [], []
            for sname in ("s1", "s2", "s3"):
                cp = c_s123[sname].get(inp, [])
                h5[sname] = tgt in cp
                h1[sname] = len(cp) > 0 and cp[0] == tgt
                sv, mv = 0.0, 0.0
                for ridx, p in enumerate(cp):
                    if p == tgt:
                        sv = SMOOTH_W[ridx]
                        mv = 1.0 / (ridx + 1)
                        break
                sm_vals.append(sv)
                mrr_vals.append(mv)
            c["h5"] = h5
            c["h1"] = h1
            c["r_hard_s1"] = 1.0 if h1["s1"] else 0.0
            c["r_soft_alpha"] = sum(h5.values()) / 3.0
            c["r_smooth"] = sum(sm_vals) / 3.0
            c["r_mrr"] = sum(mrr_vals) / 3.0

    # Select top-1 for each (budget N, rerank method)
    method_specs = [
        ("unguided", None, "freq"),
        ("bon_is_hard_s1", lambda c: c["r_hard_s1"], "is"),
        ("bon_is_soft_alpha", lambda c: c["r_soft_alpha"], "is"),
        ("bon_is_smooth", lambda c: c["r_smooth"], "is"),
        ("bon_is_mrr", lambda c: c["r_mrr"], "is"),
        ("bon_arg_hard_s1", lambda c: c["r_hard_s1"], "argmax"),
        ("bon_arg_soft_alpha", lambda c: c["r_soft_alpha"], "argmax"),
        ("bon_arg_smooth", lambda c: c["r_smooth"], "argmax"),
        ("bon_arg_mrr", lambda c: c["r_mrr"], "argmax"),
    ]

    selections = {}  # (N, mname) -> dict[ci -> (top_cand, ranked, uniq)]
    sel_unique_mt = set()
    for N in BUDGETS:
        for mname, rfn, mode in method_specs:
            selections[(N, mname)] = {}
        for r in rows:
            ci = r["cache_index"]
            sub = r["candidates"][:N]
            usable = [c for c in sub if c.get("smiles")]
            uniq = len(set(c["smiles"] for c in usable))
            for mname, rfn, mode in method_specs:
                if mode == "freq":
                    top, ranked = select_freq_top1(sub)
                else:
                    top, ranked = rerank_terminal(sub, rfn, mode=mode, lam=2.0)
                selections[(N, mname)][ci] = (top, ranked, uniq)
                if top and top.get("smiles"):
                    sel_unique_mt.add(to_mt_input(top["smiles"]))

    sel_ordered = sorted(sel_unique_mt, key=lambda s: (len(s), s))
    print(f"[bon200] unique selected top-1 SMILES for held-out eval: {len(sel_ordered)}", flush=True)
    c_ho = {}
    for name, ckpt in (("seed4", SEED4), ("het6L", HET6L)):
        c_ho[name] = translate_with_cache(
            name, ckpt, sel_ordered, OUT / f".cache_bon200_ho_{name}.json"
        )

    # Save selected top-1 per (N, method, cache_index) for downstream external oracles (Phase A2)
    sel_out = OUT / "round14_bon200_selections.jsonl"
    with sel_out.open("w") as sf:
        for N in BUDGETS:
            for mname, _, _ in method_specs:
                for r in rows:
                    ci = r["cache_index"]
                    top, ranked, _ = selections[(N, mname)][ci]
                    sf.write(json.dumps({
                        "N": N,
                        "method": mname,
                        "cache_index": ci,
                        "is_ood": bool(r["is_ood"]),
                        "product": r["product"],
                        "true_reactants": r["true_reactants"],
                        "selected_smiles": top["smiles"] if top else None,
                        "e1": r["true_reactants"] in ranked[:1],
                    }, ensure_ascii=False) + "\n")

    # Aggregate full scaling table
    summary = {"n_products": len(rows), "budgets": list(BUDGETS), "scaling": {}}
    print("\n=== EQUAL-NFE TERMINAL SCALING TABLE (ALL / OOD, n=512) ===")
    for N in BUDGETS:
        summary["scaling"][str(N)] = {}
        for mname, _, _ in method_specs:
            recs = []
            for r in rows:
                ci = r["cache_index"]
                tgt = canonical_lenient(r["product"])
                top, ranked, uniq = selections[(N, mname)][ci]
                ex = r["true_reactants"]
                h5 = top["h5"] if top else {"s1": False, "s2": False, "s3": False}
                h1 = top["h1"] if top else {"s1": False, "s2": False, "s3": False}
                if top and top.get("smiles") and tgt is not None:
                    inp = to_mt_input(top["smiles"])
                    cp4 = c_ho["seed4"].get(inp, [])
                    cp6 = c_ho["het6L"].get(inp, [])
                    s4_5, s4_1 = (tgt in cp4), (len(cp4) > 0 and cp4[0] == tgt)
                    h6_5, h6_1 = (tgt in cp6), (len(cp6) > 0 and cp6[0] == tgt)
                else:
                    s4_5 = s4_1 = h6_5 = h6_1 = False
                recs.append({
                    "is_ood": bool(r["is_ood"]),
                    "rt5": sum(h5.values()) >= 2,
                    "rt1": sum(h1.values()) >= 2,
                    "s4_5": s4_5, "h6_5": h6_5, "both5": s4_5 and h6_5,
                    "s4_1": s4_1, "h6_1": h6_1, "both1": s4_1 and h6_1,
                    "e1": ex in ranked[:1], "e3": ex in ranked[:3], "e5": ex in ranked[:5],
                    "uniq": uniq,
                })

            def agg(xs):
                n = len(xs)
                p = lambda k: round(100.0 * sum(x[k] for x in xs) / n, 2) if n else 0.0
                return {
                    "n": n, "rt5": p("rt5"), "rt1": p("rt1"),
                    "s4_5": p("s4_5"), "h6_5": p("h6_5"), "both5": p("both5"),
                    "s4_1": p("s4_1"), "h6_1": p("h6_1"), "both1": p("both1"),
                    "e1": p("e1"), "e3": p("e3"), "e5": p("e5"),
                    "uniq": round(sum(x["uniq"] for x in xs) / max(1, n), 2),
                }

            sa = agg(recs)
            si = agg([x for x in recs if not x["is_ood"]])
            so = agg([x for x in recs if x["is_ood"]])
            summary["scaling"][str(N)][mname] = {"ALL": sa, "ID": si, "OOD": so}
            if mname in ("unguided", "bon_is_hard_s1", "bon_is_soft_alpha", "bon_is_smooth", "bon_arg_soft_alpha", "bon_arg_smooth"):
                print(
                    f"N={N:3d} {mname:18s} | s123 {sa['rt5']:5.2f}/{sa['rt1']:5.2f} "
                    f"| HO-RT5 s4={sa['s4_5']:5.2f} h6={sa['h6_5']:5.2f} b5={sa['both5']:5.2f} "
                    f"| HO-RT1 s4={sa['s4_1']:5.2f} h6={sa['h6_1']:5.2f} b1={sa['both1']:5.2f} "
                    f"| OOD b5={so['both5']:5.2f} b1={so['both1']:5.2f} | E1={sa['e1']:5.2f} uniq={sa['uniq']:5.2f}"
                )

    out_json = OUT / "round14_bon200_scaling_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nBON200_DONE elapsed={time.time()-t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
