"""Phase B1.1: Full 666/666 Choe OOD Benchmark on RPF Discrete Flow Matching.

Achieves 100% coverage of all 666 out-of-distribution USPTO-50k reactions
(ood_test_indices.csv, 9.1x larger OOD statistical power than combined512's 73 OOD).

Pipeline (100% resumable, zero mutation of historical Round 1-16 files):
  Stage 1: Seed with the 73 OOD reactions already sampled at N=200 in
           round14_unguided512_n200_raw.jsonl, and sample the remaining 593 OOD
           reactions at N=200 (4 x 50 VRAM-safe batches of RPF model_epoch_300.pt).
  Stage 2: Score all deduplicated candidate SMILES on:
           - Weak-50k ensemble (s1, s2, s3 via exact KV-cached beam_search_fast)
           - Strong-ORD verifier (Pure-ORD ReactionT5v2-forward in bf16, verified 100% top-1 exact)
           - RDKit chemistry suite (strict_valid, heavy_conserved, SAscore, delta_sa, MW_ratio, id_hack)
  Stage 3: Run full Phase B0 2x2x2 + clean-SA + cross-corpus ensemble selection across
           N in {10, 25, 50, 100, 200} (19 core regimes x 5 budgets = 95 cells).
  Stage 4: Evaluate all unique selected top-1 SMILES on ALL independent external evaluators
           (IBM GT4SD, held-out seed4 & het6L, unsupervised RXNMapper, RDKit, Exact-1/3/5,
           plus rt5_mit reference) and compute exact two-sided McNemar & paired Wilcoxon
           tests with Holm-Bonferroni correction and 95% Bootstrap CIs.

Outputs under $BRTA_OUTPUT_DIR/:
  - round17_rpf_ood666_n200_raw.jsonl
  - phase_b1_caches/
  - round17_phase_b1_ood666_selections.jsonl
  - round17_phase_b1_ood666_summary.json
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

from mt_forward.smi_utils import canonical, canonical_lenient  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from brta_flow.configs.product_baseline import experiment  # noqa: E402
from brta_flow.methods import LinearTimeScheduler, UniformTimeSampler  # noqa: E402
from brta_flow.methods.discrete_fm.basic import GraphDiscreteFM  # noqa: E402
from brta_flow.utils import get_molecule_list, get_molecule_smi_list, to_dense  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input, translate_batch_fast  # noqa: E402
from round15_phase_a2_external_eval import (  # noqa: E402
    bootstrap_ci,
    canon_for_external,
    clean_seq2seq_output,
    format_seq2seq_input,
    heavy_atom_counts,
    holm_bonferroni,
    load_cache,
    save_cache,
)
from round16_phase_b0_strong_proxy import (  # noqa: E402
    BUDGETS,
    SMOOTH_W,
    is_identity_hack,
    select_with_kl,
)

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
A2_CACHE = OUT / "phase_a2_caches"
B0_CACHE = OUT / "phase_b0_caches"
B1_CACHE = OUT / "phase_b1_caches"
EXT_DIR = Path(os.environ.get("BRTA_EXTERNAL_ORACLES_DIR", str(_REPO_ROOT / "external_oracles")))
MODS = Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models")))

SEED1 = str(Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models"))) / "mt_noaug240_graphpath_seed1_best.pt")
SEED2 = str(MODS / "mt_graphpath_seed2_best.pt")
SEED3 = str(MODS / "mt_graphpath_seed3_best.pt")
SEED4 = str(MODS / "mt_graphpath_seed4_best.pt")
HET6L = str(MODS / "mt_graphpath_het6L_seed11_best.pt")


def strict_ok(smi):
    if not smi:
        return False
    try:
        return Chem.MolFromSmiles(smi, sanitize=True) is not None
    except Exception:
        return False


def sample_ood666_n200(raw_path: Path, limit: int = 666):
    ood_df = pd.read_csv(os.environ.get("BRTA_OOD_CSV", str(_REPO_ROOT / "data" / "ood_rsf_aligned" / "ood_test_indices.csv")))
    ood_idxs = sorted(ood_df.loc[ood_df["is_ood"] == True, "test_idx"].astype(int).tolist())  # noqa: E712
    assert len(ood_idxs) == 666, f"Expected 666 OOD indices, got {len(ood_idxs)}"
    target_idxs = ood_idxs[:limit]
    target_set = set(target_idxs)

    done_map = {}
    if raw_path.exists():
        for l in raw_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done_map[r["cache_index"]] = r

    # Seed from already-sampled 73 OOD products in round14_unguided512_n200_raw.jsonl (exact same model/seed!)
    r14_path = OUT / "round14_unguided512_n200_raw.jsonl"
    seeded = 0
    if r14_path.exists():
        with raw_path.open("a") as fout:
            for l in r14_path.read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                ci = r["cache_index"]
                if ci in target_set and ci not in done_map:
                    done_map[ci] = r
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    seeded += 1
    if seeded:
        print(f"[ood666:sample] seeded {seeded} already-sampled OOD products from round14", flush=True)

    missing_set = target_set - set(done_map.keys())
    if not missing_set:
        print(f"[ood666:sample] sampling already complete ({len(done_map)}/{len(target_idxs)})", flush=True)
        return

    print(f"[ood666:sample] have={len(done_map)}/{len(target_idxs)}, sampling {len(missing_set)} remaining OOD products...", flush=True)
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
    newly_done = 0
    with raw_path.open("a") as fout:
        for i, data in enumerate(problem.test_loader):
            if i not in missing_set:
                continue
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

            cands = [
                {"generation_rank": j + 1, "smiles": smis[j], "strict_valid": strict_ok(smis[j])}
                for j in range(len(smis))
            ]
            rec = {
                "cache_index": i,
                "dataset_idx": int(data.idx.item()),
                "is_ood": True,
                "seconds": time.time() - t0,
                "product": prod_smiles[0],
                "true_reactants": true_smiles[0],
                "candidates": cands,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            newly_done += 1
            tot_done = len(done_map) + newly_done
            if newly_done % 32 == 0 or newly_done == len(missing_set):
                el = time.time() - started
                avg = el / newly_done
                eta_m = max(0, len(missing_set) - newly_done) * avg / 60.0
                print(
                    f"[ood666:sample] {tot_done}/{len(target_idxs)} (new={newly_done}/{len(missing_set)}) "
                    f"last={rec['seconds']:.1f}s avg={avg:.1f}s eta={eta_m:.1f}m",
                    flush=True,
                )

    del problem
    torch.cuda.empty_cache()


def translate_mt_cached(name, ckpt_path, unique_inputs, cache_path: Path, seed_paths=()):
    cached = load_cache(cache_path)
    if not cached:
        for sp in seed_paths:
            if Path(sp).exists():
                cached.update(load_cache(Path(sp)))
    missing = sorted(
        {s for s in unique_inputs if s and s.strip() and s not in cached},
        key=lambda x: (len(x), x),
    )
    print(f"[ood666:{name}] total={len(unique_inputs)} cached={len(unique_inputs)-len(missing)} missing={len(missing)}", flush=True)
    if missing:
        t0 = time.time()
        m, voc = load_mt(ckpt_path, "cuda")
        w = MTWrapper(m, voc, "cuda")
        max_pe = int(m.pos.pe.size(1))
        ok_missing = []
        skipped_long = 0
        for s in missing:
            # Check exact vocabulary token length (including <sos>/<eos>) against positional encoding buffer
            if len(voc.encode(s)) > max_pe:
                cached[s] = []
                skipped_long += 1
            else:
                ok_missing.append(s)
        if skipped_long:
            print(f"[ood666:{name}] skipped {skipped_long} runaway seqs exceeding max_pe={max_pe}", flush=True)
        for start in range(0, len(ok_missing), 64):
            chunk = ok_missing[start : start + 64]
            preds = translate_batch_fast(w, chunk, n_best=5, beam_size=5, batch_size=len(chunk), max_len=220)
            for inp, topk in zip(chunk, preds):
                cached[inp] = [canonical_lenient(x) for x in topk[:5]]
            done = min(len(ok_missing), start + len(chunk))
            if done % 2048 == 0 or done == len(ok_missing):
                save_cache(cache_path, cached)
                el = time.time() - t0
                rate = done / max(el, 1e-6)
                print(f"[ood666:{name}] {done}/{len(ok_missing)} rate={rate:.1f}/s eta={(len(ok_missing)-done)/max(rate,1e-6)/60:.1f}m", flush=True)
        save_cache(cache_path, cached)
        del w, m
        torch.cuda.empty_cache()
    return cached


def score_hf_cached(vname, model_dir: Path, unique_smis, cache_path: Path, seed_paths=(), use_bf16=False, bs_short=128, bs_long=64):
    cached = load_cache(cache_path)
    if not cached:
        for sp in seed_paths:
            if Path(sp).exists():
                cached.update(load_cache(Path(sp)))
    missing = [s for s in unique_smis if s not in cached]
    print(f"[ood666:{vname}] total={len(unique_smis)} cached={len(unique_smis)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    kwargs = {"local_files_only": True}
    if use_bf16:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), **kwargs).cuda().eval()

    valid_items = []
    for s in missing:
        prompt = format_seq2seq_input(vname, s)
        if not prompt:
            cached[s] = {"lenient": [], "strict": []}
        else:
            valid_items.append((s, prompt))

    valid_items.sort(key=lambda x: (len(x[1]), x[0]))
    t_run = time.time()
    done = 0
    i = 0
    last_ckpt = 0
    while i < len(valid_items):
        bs = bs_long if (len(valid_items[i][1]) > 180 or not use_bf16) else bs_short
        chunk = valid_items[i : i + bs]
        prompts = [x[1] for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=5,
                num_return_sequences=5,
                max_new_tokens=200,
                return_dict_in_generate=True,
            )
        dec = [
            clean_seq2seq_output(vname, tok.decode(seq, skip_special_tokens=True))
            for seq in out.sequences
        ]
        for j, (orig_smi, _) in enumerate(chunk):
            raw_k = dec[j * 5 : (j + 1) * 5]
            cached[orig_smi] = {
                "lenient": [canonical_lenient(x) for x in raw_k],
                "strict": [canonical(x) for x in raw_k],
            }
        i += len(chunk)
        done += len(chunk)
        if done - last_ckpt >= 1024 or done == len(valid_items):
            save_cache(cache_path, cached)
            last_ckpt = done
            el = time.time() - t_run
            rate = done / max(el, 1e-6)
            print(
                f"[ood666:{vname}] {done}/{len(valid_items)} ({100*done/len(valid_items):.1f}%) "
                f"rate={rate:.1f}/s eta={(len(valid_items)-done)/max(rate,1e-6)/60:.1f}m",
                flush=True,
            )

    del model, tok
    torch.cuda.empty_cache()
    print(f"[ood666:{vname}] DONE elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    return cached


def compute_rdkit_ood(pairs, cache_path: Path, seed_paths=()):
    cached = load_cache(cache_path)
    if not cached:
        for sp in seed_paths:
            if Path(sp).exists():
                cached.update(load_cache(Path(sp)))
    missing = [
        p for p in pairs
        if (f"{p[1]}>>{p[0]}" not in cached) or ("id_hack" not in cached[f"{p[1]}>>{p[0]}"])
    ]
    print(f"[ood666:rdkit] total={len(pairs)} cached={len(pairs)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    prod_cache = {}
    t0 = time.time()
    for prod_smi, react_smi in missing:
        key = f"{react_smi}>>{prod_smi}"
        if prod_smi not in prod_cache:
            pm = Chem.MolFromSmiles(prod_smi, sanitize=True)
            if pm is None:
                pm = Chem.MolFromSmiles(prod_smi, sanitize=False)
                if pm is not None:
                    try:
                        pm.UpdatePropertyCache(strict=False)
                    except Exception:
                        pass
            p_sa = None
            if pm is not None:
                try:
                    p_sa = float(sascorer.calculateScore(pm))
                except Exception:
                    p_sa = None
            p_mw = float(Descriptors.MolWt(pm)) if pm is not None else None
            prod_cache[prod_smi] = (canonical_lenient(prod_smi), heavy_atom_counts(pm), p_sa, p_mw)

        prod_l, p_cnt, p_sa, p_mw = prod_cache[prod_smi]
        rm = Chem.MolFromSmiles(react_smi, sanitize=True)
        strict_valid = rm is not None
        if rm is None:
            rm = Chem.MolFromSmiles(react_smi, sanitize=False)
            if rm is not None:
                try:
                    rm.UpdatePropertyCache(strict=False)
                except Exception:
                    pass

        r_cnt = heavy_atom_counts(rm)
        missing_heavy = sum(max(0, c - r_cnt[el]) for el, c in p_cnt.items())
        heavy_conserved = (rm is not None) and (missing_heavy == 0)

        sa_list = []
        r_mw = None
        if strict_valid and rm is not None:
            try:
                r_mw = float(Descriptors.MolWt(rm))
            except Exception:
                r_mw = None
            try:
                frags = Chem.GetMolFrags(rm, asMols=True, sanitizeFrags=False)
            except Exception:
                frags = []
            for fm in frags:
                try:
                    Chem.SanitizeMol(fm)
                except Exception:
                    continue
                if fm.GetNumHeavyAtoms() < 1:
                    continue
                try:
                    sa_list.append(float(sascorer.calculateScore(fm)))
                except Exception:
                    pass

        sa_max = max(sa_list) if sa_list else None
        delta_sa = (sa_max - p_sa) if (sa_max is not None and p_sa is not None) else None
        mw_ratio = (r_mw / p_mw) if (r_mw is not None and p_mw and p_mw > 0) else None
        cached[key] = {
            "strict_valid": strict_valid,
            "heavy_conserved": heavy_conserved,
            "sa_max": round(sa_max, 4) if sa_max is not None else None,
            "prod_sa": round(p_sa, 4) if p_sa is not None else None,
            "delta_sa": round(delta_sa, 4) if delta_sa is not None else None,
            "mw_ratio": round(mw_ratio, 4) if mw_ratio is not None else None,
            "id_hack": is_identity_hack(prod_l, react_smi),
        }

    save_cache(cache_path, cached)
    print(f"[ood666:rdkit] computed {len(missing)} pairs in {time.time()-t0:.1f}s", flush=True)
    return cached


def eval_rxnmapper_ood(pairs, cache_path: Path, seed_paths=(), batch_size=32):
    cached = load_cache(cache_path)
    if not cached:
        for sp in seed_paths:
            if Path(sp).exists():
                cached.update(load_cache(Path(sp)))
    missing = [p for p in pairs if f"{p[1]}>>{p[0]}" not in cached]
    print(f"[ood666:rxnmapper] total={len(pairs)} cached={len(pairs)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    from rxnmapper import RXNMapper

    t0 = time.time()
    mapper = RXNMapper()
    work = []
    for prod_smi, react_smi in missing:
        key = f"{react_smi}>>{prod_smi}"
        rc = canon_for_external(react_smi)
        pc = canon_for_external(prod_smi)
        if not rc or not pc:
            cached[key] = {"ok": False, "conf": 0.0}
        else:
            work.append((key, f"{rc}>>{pc}"))

    for start in range(0, len(work), batch_size):
        chunk = work[start : start + batch_size]
        rxns = [x[1] for x in chunk]
        try:
            outs = mapper.get_attention_guided_atom_maps(rxns)
            for (key, _), out in zip(chunk, outs):
                cached[key] = {"ok": True, "conf": round(float(out.get("confidence", 0.0)), 6)}
        except Exception:
            for key, rxn in chunk:
                try:
                    out = mapper.get_attention_guided_atom_maps([rxn])[0]
                    cached[key] = {"ok": True, "conf": round(float(out.get("confidence", 0.0)), 6)}
                except Exception:
                    cached[key] = {"ok": False, "conf": 0.0}
        done = min(len(work), start + len(chunk))
        if done % 512 == 0 or done == len(work):
            save_cache(cache_path, cached)
            print(f"[ood666:rxnmapper] {done}/{len(work)} elapsed={time.time()-t0:.1f}s", flush=True)

    save_cache(cache_path, cached)
    del mapper
    torch.cuda.empty_cache()
    return cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=666, help="Number of OOD products (666 = full Choe OOD)")
    args = ap.parse_args()

    t_all = time.time()
    B1_CACHE.mkdir(parents=True, exist_ok=True)
    raw_path = OUT / ("round17_rpf_ood666_n200_smoke.jsonl" if args.limit < 666 else "round17_rpf_ood666_n200_raw.jsonl")

    # Stage 1: Sample all 666 OOD products (reuses 73 already sampled)
    sample_ood666_n200(raw_path, limit=args.limit)

    raw_rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    raw_rows = sorted(list({r["cache_index"]: r for r in raw_rows}.values()), key=lambda r: r["cache_index"])[: args.limit]
    print(f"[ood666] loaded {len(raw_rows)} OOD products (N=200 each)", flush=True)

    unique_smis = sorted(
        {c["smiles"] for r in raw_rows for c in r["candidates"] if c.get("smiles")},
        key=lambda s: (len(s), s),
    )
    unique_pairs = sorted(
        {(r["product"], c["smiles"]) for r in raw_rows for c in r["candidates"] if c.get("smiles")},
        key=lambda kv: (len(kv[1]), kv[0], kv[1]),
    )
    unique_mt50 = sorted(
        {canonical_then_schwallerize(s) for s in unique_smis},
        key=lambda s: (len(s), s),
    )
    print(f"[ood666] {len(unique_smis)} unique SMILES, {len(unique_pairs)} unique pairs", flush=True)

    # Stage 2: Score all candidates with Weak-50k (s1,s2,s3), Strong-ORD (rt5_ord bf16), and RDKit
    c_w = {}
    for sn, ckpt in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        c_w[sn] = translate_mt_cached(
            sn, ckpt, unique_mt50,
            B1_CACHE / f"ood666_w50k_{sn}.json",
            seed_paths=(OUT / f".cache_bon200_canon_{sn}.json",),
        )
    c_ord = score_hf_cached(
        "rt5_ord", EXT_DIR / "ReactionT5v2-forward", unique_smis,
        B1_CACHE / "ood666_rt5_ord_bf16.json",
        seed_paths=(B0_CACHE / "rt5_ord_n200_bf16.json",),
        use_bf16=True, bs_short=128, bs_long=64,
    )
    c_rd = compute_rdkit_ood(
        unique_pairs, B1_CACHE / "ood666_rdkit.json",
        seed_paths=(B0_CACHE / "rdkit_n200_cand.json",),
    )

    # Enrich candidates
    for r in raw_rows:
        prod = r["product"]
        tgt = canonical_lenient(prod)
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

    # Stage 3: Full Phase B1.1 selection matrix across N in {10, 25, 50, 100, 200}
    method_specs = [
        ("unguided", None, "freq", 0.0, False),
        ("w50k_is_lam2", lambda c: c["r_w50k"], "is", 2.0, False),
        ("w50k_is_IG_lam2", lambda c: c["r_w50k"], "is", 2.0, True),
        ("w50k_is_IG_lam5", lambda c: c["r_w50k"], "is", 5.0, True),
        ("w50k_arg", lambda c: c["r_w50k"], "argmax", 0.0, False),
        ("w50k_arg_IG", lambda c: c["r_w50k"], "argmax", 0.0, True),
        ("ord_is_IG_lam1", lambda c: c["r_ord"], "is", 1.0, True),
        ("ord_is_IG_lam2", lambda c: c["r_ord"], "is", 2.0, True),
        ("ord_is_IG_lam3", lambda c: c["r_ord"], "is", 3.0, True),
        ("ord_is_IG_lam5", lambda c: c["r_ord"], "is", 5.0, True),
        ("ord_arg", lambda c: c["r_ord"], "argmax", 0.0, False),
        ("ord_arg_IG", lambda c: c["r_ord"], "argmax", 0.0, True),
        ("ord_is_sa_clean_lam2", lambda c: c["r_ord_sa"], "is", 2.0, True),
        ("ord_is_sa_clean_lam3", lambda c: c["r_ord_sa"], "is", 3.0, True),
        ("ord_arg_sa_clean", lambda c: c["r_ord_sa"], "argmax", 0.0, True),
        ("ens_is_IG_lam2", lambda c: c["r_ens"], "is", 2.0, True),
        ("ens_is_IG_lam3", lambda c: c["r_ens"], "is", 3.0, True),
        ("ens_is_IG_lam5", lambda c: c["r_ens"], "is", 5.0, True),
        ("ens_arg_IG", lambda c: c["r_ens"], "argmax", 0.0, True),
    ]

    selections = {}
    sel_smis, sel_pairs = set(), set()
    # Also include gold reactants for all 666 OOD reactions for calibration!
    for r in raw_rows:
        sel_smis.add(r["true_reactants"])
        sel_pairs.add((r["product"], r["true_reactants"]))

    for N in BUDGETS:
        for mname, rfn, mode, lam, ig in method_specs:
            selections[(N, mname)] = {}
            for r in raw_rows:
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                top, ranked, kl_dist, ess_ratio, _ = select_with_kl(sub, rfn, mode=mode, lam=lam, use_ig=ig)
                smi = top["smiles"] if top else None
                selections[(N, mname)][ci] = {
                    "smiles": smi,
                    "e1": r["true_reactants"] in ranked[:1],
                    "e3": r["true_reactants"] in ranked[:3],
                    "e5": r["true_reactants"] in ranked[:5],
                    "kl": kl_dist,
                    "ess_ratio": ess_ratio,
                    "uniq": uniq,
                }
                if smi:
                    sel_smis.add(smi)
                    sel_pairs.add((r["product"], smi))

    sel_smis_ord = sorted(sel_smis, key=lambda s: (len(s), s))
    sel_pairs_ord = sorted(sel_pairs, key=lambda kv: (len(kv[1]), kv[0], kv[1]))
    print(f"[ood666:select] {len(method_specs)} methods x {len(BUDGETS)} budgets (+gold) -> {len(sel_smis_ord)} unique SMILES", flush=True)

    # Also ensure gold reactants are in c_ord and c_rd
    c_ord = score_hf_cached(
        "rt5_ord", EXT_DIR / "ReactionT5v2-forward", sel_smis_ord,
        B1_CACHE / "ood666_rt5_ord_bf16.json",
        use_bf16=True, bs_short=128, bs_long=64,
    )
    c_rd = compute_rdkit_ood(sel_pairs_ord, B1_CACHE / "ood666_rdkit.json")

    # Stage 4: Independent external evaluators on ALL selected SMILES + gold666
    c_gt = score_hf_cached(
        "gt4sd", EXT_DIR / "GT4SD-text-chem-t5-base-augm", sel_smis_ord,
        B1_CACHE / "ood666_gt4sd_sel.json",
        seed_paths=(B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
        use_bf16=False, bs_short=64, bs_long=64,
    )
    c_mit = score_hf_cached(
        "rt5_mit", EXT_DIR / "ReactionT5v2-forward-USPTO_MIT", sel_smis_ord,
        B1_CACHE / "ood666_rt5_mit_sel.json",
        seed_paths=(B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
        use_bf16=False, bs_short=64, bs_long=64,
    )
    sel_mt_in = sorted({to_mt_input(s) for s in sel_smis_ord if s}, key=lambda x: (len(x), x))
    c_s4 = translate_mt_cached(
        "seed4", SEED4, sel_mt_in,
        B1_CACHE / "ood666_seed4_sel.json",
        seed_paths=(B0_CACHE / "seed4_sel.json", OUT / ".cache_bon200_ho_seed4.json"),
    )
    c_h6 = translate_mt_cached(
        "het6L", HET6L, sel_mt_in,
        B1_CACHE / "ood666_het6L_sel.json",
        seed_paths=(B0_CACHE / "het6L_sel.json", OUT / ".cache_bon200_ho_het6L.json"),
    )
    c_rx = eval_rxnmapper_ood(
        sel_pairs_ord, B1_CACHE / "ood666_rxnmapper_sel.json",
        seed_paths=(B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
    )

    # Save selections JSONL
    if args.limit == 666:
        with (OUT / "round17_phase_b1_ood666_selections.jsonl").open("w") as sf:
            for N in BUDGETS:
                for mname, _, _, _, _ in method_specs:
                    for r in raw_rows:
                        ci = r["cache_index"]
                        rec = selections[(N, mname)][ci]
                        sf.write(json.dumps({
                            "N": N, "method": mname, "cache_index": ci,
                            "selected_smiles": rec["smiles"], "e1": rec["e1"],
                            "kl": round(rec["kl"], 5), "uniq": rec["uniq"],
                        }, ensure_ascii=False) + "\n")

    # Aggregate full metrics + paired tests + 95% CIs
    def eval_one(prod, tgt, smi):
        if not smi or tgt is None:
            return {k: False for k in ("ih", "sv", "hc", "gt1", "gt5", "s4_1", "s4_5", "h6_1", "h6_5", "ord1", "ord5", "mit1", "mit5")} | {"sa": None, "dsa": None, "mw": None, "rxnm": 0.0}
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
        return {
            "ih": ih,
            "sv": bool(rd.get("strict_valid", False)),
            "hc": bool(rd.get("heavy_conserved", False)),
            "sa": rd.get("sa_max"), "dsa": rd.get("delta_sa"), "mw": rd.get("mw_ratio"),
            "gt1": bool(gp and gp[0] == tgt), "gt5": tgt in gp,
            "s4_1": bool(cp4 and cp4[0] == tgt), "s4_5": tgt in cp4,
            "h6_1": bool(cp6 and cp6[0] == tgt), "h6_5": tgt in cp6,
            "ord1": bool(op and op[0] == tgt), "ord5": tgt in op,
            "mit1": bool(mp and mp[0] == tgt), "mit5": tgt in mp,
            "rxnm": rxc,
        }

    def enrich_row(ev, e1, e3, e5, kl, uniq):
        ih = ev["ih"]
        ho1 = ev["s4_1"] and ev["h6_1"]
        ho5 = ev["s4_5"] and ev["h6_5"]
        ext_all3_1 = ev["gt1"] and ev["ord1"] and ev["mit1"]
        ext_maj_1 = (int(ev["gt1"]) + int(ev["ord1"]) + int(ev["mit1"])) >= 2
        all4_1 = ev["gt1"] and ho1 and ev["ord1"]
        return {
            "e1": e1, "e3": e3, "e5": e5, "kl": kl, "uniq": uniq,
            "ih": ih, "sv": ev["sv"], "hc": ev["hc"],
            "sa": ev["sa"], "dsa": ev["dsa"], "mw": ev["mw"],
            "rxnm": ev["rxnm"], "rx70": ev["rxnm"] >= 0.70,
            "nt_gt1": (not ih) and ev["gt1"], "nt_gt5": (not ih) and ev["gt5"],
            "nt_ho1": (not ih) and ho1, "nt_ho5": (not ih) and ho5,
            "nt_ord1": (not ih) and ev["ord1"], "nt_ord5": (not ih) and ev["ord5"],
            "nt_mit1": (not ih) and ev["mit1"], "nt_mit5": (not ih) and ev["mit5"],
            "nt_ext_all3_1": (not ih) and ext_all3_1,
            "nt_ext_maj_1": (not ih) and ext_maj_1,
            "nt_all4_1": (not ih) and all4_1,
        }

    def agg(xs, with_ci=False):
        n = len(xs)
        p = lambda k: round(100.0 * sum(1 for x in xs if x[k]) / n, 2)
        sa = [x["sa"] for x in xs if x["sa"] is not None]
        mw = [x["mw"] for x in xs if x["mw"] is not None]
        out = {
            "n": n, "kl": round(float(np.mean([x["kl"] for x in xs])), 3),
            "uniq": round(float(np.mean([x["uniq"] for x in xs])), 2),
            "e1": p("e1"), "e3": p("e3"), "e5": p("e5"),
            "sv": p("sv"), "hc": p("hc"), "ih": p("ih"),
            "nt_gt1": p("nt_gt1"), "nt_gt5": p("nt_gt5"),
            "nt_ho1": p("nt_ho1"), "nt_ho5": p("nt_ho5"),
            "nt_ord1": p("nt_ord1"), "nt_ord5": p("nt_ord5"),
            "nt_mit1": p("nt_mit1"), "nt_mit5": p("nt_mit5"),
            "nt_ext_all3_1": p("nt_ext_all3_1"), "nt_ext_maj_1": p("nt_ext_maj_1"),
            "nt_all4_1": p("nt_all4_1"),
            "rxnm": round(float(np.mean([x["rxnm"] for x in xs])), 4), "rx70": p("rx70"),
            "sa": round(float(np.mean(sa)), 3) if sa else None,
            "mw": round(float(np.mean(mw)), 4) if mw else None,
        }
        if with_ci:
            for k in ("e1", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1"):
                out[f"{k}_ci95"] = bootstrap_ci([100.0 if x[k] else 0.0 for x in xs])
        return out

    gold_rows = [
        enrich_row(eval_one(r["product"], canonical_lenient(r["product"]), r["true_reactants"]), True, True, True, 0.0, 1)
        for r in raw_rows
    ]
    summary = {"n_ood": len(raw_rows), "gold666": agg(gold_rows, with_ci=True), "results": {}, "paired_N200": {}}
    scored_200 = {}

    for N in BUDGETS:
        summary["results"][str(N)] = {}
        for mname, _, _, _, _ in method_specs:
            xs = []
            for r in raw_rows:
                ci = r["cache_index"]
                rec = selections[(N, mname)][ci]
                row = enrich_row(
                    eval_one(r["product"], canonical_lenient(r["product"]), rec["smiles"]),
                    rec["e1"], rec["e3"], rec["e5"], rec["kl"], rec["uniq"],
                )
                xs.append(row)
                if N == 200:
                    scored_200.setdefault(mname, {})[ci] = row
            summary["results"][str(N)][mname] = agg(xs, with_ci=(N == 200))

    # Paired exact McNemar & Wilcoxon tests with Holm-Bonferroni on ALL 666 OOD reactions
    idxs = [r["cache_index"] for r in raw_rows]
    pair_specs = [
        ("w50k_is_IG_lam2", "unguided"),
        ("w50k_is_IG_lam2", "w50k_arg"),
        ("w50k_is_IG_lam2", "w50k_arg_IG"),
        ("w50k_arg_IG", "w50k_arg"),
        ("w50k_arg", "unguided"),
        ("ord_is_IG_lam2", "unguided"),
        ("ord_is_IG_lam3", "unguided"),
        ("ord_is_IG_lam2", "ord_arg_IG"),
        ("ord_is_sa_clean_lam2", "unguided"),
        ("ord_is_sa_clean_lam2", "ord_arg_sa_clean"),
        ("ens_is_IG_lam2", "unguided"),
        ("ens_is_IG_lam3", "unguided"),
        ("ens_is_IG_lam5", "unguided"),
        ("ens_is_IG_lam5", "ens_arg_IG"),
        ("ens_arg_IG", "unguided"),
    ]
    for met in ("e1", "sv", "ih", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_ext_all3_1", "nt_all4_1"):
        raw_p, det = {}, {}
        for ma, mb in pair_specs:
            b = sum(1 for i in idxs if scored_200[ma][i][met] and not scored_200[mb][i][met])
            c = sum(1 for i in idxs if not scored_200[ma][i][met] and scored_200[mb][i][met])
            p = mcnemar_p(b, c)
            pk = f"{ma}__vs__{mb}"
            raw_p[pk] = p
            det[pk] = {"diff_pt": round(100.0 * (b - c) / len(idxs), 2), "b": b, "c": c, "p_raw": round(p, 6)}
        holm = holm_bonferroni(raw_p)
        for pk in det:
            det[pk]["p_holm"] = holm[pk]
        summary["paired_N200"][met] = det

    for cmet in ("rxnm", "sa", "mw"):
        raw_p, det = {}, {}
        for ma, mb in pair_specs:
            diffs = [
                float(scored_200[ma][i][cmet]) - float(scored_200[mb][i][cmet])
                for i in idxs
                if scored_200[ma][i][cmet] is not None and scored_200[mb][i][cmet] is not None
            ]
            nz = [d for d in diffs if abs(d) > 1e-12]
            p = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else 1.0
            pk = f"{ma}__vs__{mb}"
            raw_p[pk] = p
            det[pk] = {"mean_diff": round(float(np.mean(diffs)), 4) if diffs else 0.0, "n_nonzero": len(nz), "p_raw": round(p, 6)}
        holm = holm_bonferroni(raw_p)
        for pk in det:
            det[pk]["p_holm"] = holm[pk]
        summary["paired_N200"][f"wilcoxon_{cmet}"] = det

    out_json = OUT / ("round17_phase_b1_ood666_smoke.json" if args.limit < 666 else "round17_phase_b1_ood666_summary.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[ood666:done] saved -> {out_json}", flush=True)

    print(f"\n=== FULL CHOE OOD BENCHMARK (n={len(raw_rows)}, N=200, Non-Trivial Top-1) ===", flush=True)
    g = summary["gold666"]
    print(
        f"{'gold666':22s} | KL=0.000 | E1=100.0 | SV={g['sv']:5.2f} | "
        f"IBM={g['nt_gt1']:5.2f} HO={g['nt_ho1']:5.2f} ORD={g['nt_ord1']:5.2f} MIT={g['nt_mit1']:5.2f} "
        f"ALL3={g['nt_ext_all3_1']:5.2f} ALL4={g['nt_all4_1']:5.2f} | RXNM={g['rxnm']:.4f} SA={g['sa']} MW={g['mw']} IH={g['ih']:4.2f}%",
        flush=True,
    )
    for mname, _, _, _, _ in method_specs:
        s = summary["results"]["200"][mname]
        print(
            f"{mname:22s} | KL={s['kl']:5.3f} | E1={s['e1']:5.2f} | SV={s['sv']:5.2f} | "
            f"IBM={s['nt_gt1']:5.2f} HO={s['nt_ho1']:5.2f} ORD={s['nt_ord1']:5.2f} MIT={s['nt_mit1']:5.2f} "
            f"ALL3={s['nt_ext_all3_1']:5.2f} ALL4={s['nt_all4_1']:5.2f} | RXNM={s['rxnm']:.4f} SA={s['sa']} MW={s['mw']} IH={s['ih']:4.2f}%",
            flush=True,
        )
    print(f"\nPHASE_B1_OOD666_DONE elapsed={(time.time()-t_all)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
