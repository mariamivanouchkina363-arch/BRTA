"""Phase B1.2: Cross-Backbone Generalization of KL-Regularized Inference-Time Scaling.

Verifies the Three-Regime Scaling Law, Mirror-Symmetric Oracle Overfitting,
Identity/Spectator-Salt Reward Hacking, and KL-IS + Identity-Guard Pareto Dominance
across TWO additional, completely distinct generative retrosynthesis paradigms
on the EXACT same combined512 (439 ID + 73 OOD) benchmark:

  - Backbone 2 (rt5_retro): sagawa/ReactionT5v2-retrosynthesis-USPTO_50k
      SOTA-class (~71% USPTO-50k Top-1) autoregressive chemistry T5 (SMILES seq2seq).
  - Backbone 3 (gt4sd_retro): GT4SD/multitask-text-and-chemistry-t5-base-augm
      IBM Research Europe (ICML 2023) multi-task text+chemistry T5 (different lab,
      different SentencePiece vocabulary, different multi-task training corpus).

Protocol (100% consistent with RPF discrete flow matching):
  1. Generate N=50 i.i.d. stochastic candidate precursors per product (nucleus sampling
     temperature=1.0, top_p=0.95) + greedy/beam-1 reference (100% resumable).
  2. Score all unique candidate SMILES on:
     - Weak-50k proxy (s1/s2/s3 USPTO-50k 4L ensemble)
     - Strong-ORD proxy (Pure-ORD ReactionT5v2-forward, bf16 verified 100% top-1 exact)
     - RDKit chemistry suite (strict_valid, heavy_conserved, SAscore, delta_sa, MW_ratio, id_hack)
  3. Run KL-IS (lam in {1, 2, 3, 5}) vs Greedy Argmax (lam -> inf) x Identity-Guard (IG)
     + Clean-SA + Cross-Corpus Ensemble (0.5*ORD + 0.5*W50K) across N in {10, 25, 50}.
  4. Evaluate ALL unique selected top-1 SMILES on ALL strictly independent evaluators:
     - IBM GT4SD forward, Pure-ORD forward, USPTO-MIT forward, held-out seed4 & het6L,
       unsupervised RXNMapper, RDKit chemistry, and Ground-Truth Exact-1/3/5
     with exact two-sided McNemar & paired Wilcoxon + Holm-Bonferroni + 95% Bootstrap CIs.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from scipy.stats import wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from mt_forward.smi_utils import canonical, canonical_lenient  # noqa: E402
from brta_flow.steering.soft_rewards import canonical_then_schwallerize  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402
from round11_unguided512_and_bon import to_mt_input  # noqa: E402
from round15_phase_a2_external_eval import (  # noqa: E402
    bootstrap_ci,
    canon_for_external,
    holm_bonferroni,
    load_cache,
)
from round16_phase_b0_strong_proxy import SMOOTH_W, select_with_kl  # noqa: E402
from round17_phase_b1_ood666 import (  # noqa: E402
    A2_CACHE,
    B0_CACHE,
    B1_CACHE,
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

BACKBONE_CFG = {
    "rt5_retro": {
        "model_dir": EXT_DIR / "ReactionT5v2-retrosynthesis-USPTO_50k",
        "use_bf16": True,
        "prompt_fn": lambda prod_can: prod_can,
        "clean_fn": lambda txt: txt.strip().replace(" ", "").rstrip("."),
    },
    "gt4sd_retro": {
        "model_dir": EXT_DIR / "GT4SD-text-chem-t5-base-augm",
        "use_bf16": True,
        "prompt_fn": lambda prod_can: f"Predict the reaction that produces the following product: {prod_can}",
        "clean_fn": lambda txt: txt.strip().replace(" ", ""),
    },
}

BUDGETS_CB = (10, 25, 50)


def canon_reactant_for_exact(smi: str):
    """Canonicalize reactant SMILES consistently for Exact-1 matching against USPTO-50k ground truth."""
    if not smi:
        return None
    c = canonical_lenient(smi)
    if c is None:
        return None
    # Sort multi-component fragments canonically for order-independent comparison
    parts = sorted(p for p in c.split(".") if p)
    return ".".join(parts)


def sample_seq2seq_backbone(backbone: str, meta_rows, raw_path: Path, n_samples=50, temp=1.0, top_p=0.95):
    cfg = BACKBONE_CFG[backbone]
    mdir = cfg["model_dir"]
    if not (mdir / "config.json").exists():
        raise FileNotFoundError(f"Backbone model directory missing: {mdir}")

    done_map = {}
    if raw_path.exists():
        for l in raw_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done_map[r["cache_index"]] = r

    missing = [r for r in meta_rows if r["cache_index"] not in done_map]
    if not missing:
        print(f"[{backbone}:sample] already complete ({len(done_map)}/{len(meta_rows)})", flush=True)
        return

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    kwargs = {"local_files_only": True}
    if cfg["use_bf16"]:
        kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForSeq2SeqLM.from_pretrained(str(mdir), **kwargs).cuda().eval()
    print(f"[{backbone}:sample] loaded {mdir} in {time.time()-t0:.1f}s | sampling {len(missing)} products x {n_samples}", flush=True)

    torch.manual_seed(42)
    started = time.time()
    # Process 4 products at a time x 50 sequences = 200 parallel decodes per batch (fast & VRAM-safe on A40!)
    batch_prods = 4
    with raw_path.open("a") as fout:
        for start in range(0, len(missing), batch_prods):
            chunk = missing[start : start + batch_prods]
            prompts = []
            for r in chunk:
                pc = canon_for_external(r["product"]) or r["product"]
                prompts.append(cfg["prompt_fn"](pc))

            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
            t_b = time.time()
            with torch.no_grad():
                # 1) Deterministic beam=1 reference
                out_greedy = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=200)
                # 2) N=50 i.i.d. stochastic samples from the generative prior
                out_samp = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p,
                    num_beams=1,
                    num_return_sequences=n_samples,
                    max_new_tokens=200,
                )
            dt = (time.time() - t_b) / len(chunk)

            greedy_dec = [cfg["clean_fn"](tok.decode(seq, skip_special_tokens=True)) for seq in out_greedy]
            samp_dec = [cfg["clean_fn"](tok.decode(seq, skip_special_tokens=True)) for seq in out_samp]

            for bi, r in enumerate(chunk):
                g_raw = greedy_dec[bi]
                g_can = canonical_lenient(g_raw)
                sub_raw = samp_dec[bi * n_samples : (bi + 1) * n_samples]
                cands = []
                for j, raw_s in enumerate(sub_raw):
                    # Store RDKit canonical SMILES if strictly valid, else lenient canonical, else None
                    m = Chem.MolFromSmiles(raw_s, sanitize=True) if raw_s else None
                    if m is not None:
                        smi_clean = Chem.MolToSmiles(m, canonical=True)
                        sv = True
                    else:
                        smi_clean = canonical_lenient(raw_s) if raw_s else None
                        sv = False
                    cands.append({
                        "generation_rank": j + 1,
                        "smiles": smi_clean,
                        "raw": raw_s,
                        "strict_valid": sv,
                    })
                rec = {
                    "cache_index": r["cache_index"],
                    "is_ood": bool(r["is_ood"]),
                    "seconds": round(dt, 3),
                    "product": r["product"],
                    "true_reactants": r["true_reactants"],
                    "greedy_smiles": g_can,
                    "candidates": cands,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done = min(len(missing), start + len(chunk))
            if done % 32 == 0 or done == len(missing):
                el = time.time() - started
                avg = el / done
                print(
                    f"[{backbone}:sample] {len(done_map)+done}/{len(meta_rows)} "
                    f"avg={avg:.2f}s/prod eta={(len(missing)-done)*avg/60:.1f}m",
                    flush=True,
                )

    del model, tok
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=("rt5_retro", "gt4sd_retro"), required=True)
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--n_samples", type=int, default=50)
    args = ap.parse_args()

    t_all = time.time()
    B1_CACHE.mkdir(parents=True, exist_ok=True)
    bb = args.backbone

    # Load exact 512 benchmark metadata (439 ID + 73 OOD)
    r14 = [json.loads(l) for l in (OUT / "round14_unguided512_n200_raw.jsonl").read_text().splitlines() if l.strip()]
    r14 = sorted(list({r["cache_index"]: r for r in r14}.values()), key=lambda r: r["cache_index"])[: args.limit]
    meta_rows = [{"cache_index": r["cache_index"], "is_ood": bool(r["is_ood"]), "product": r["product"], "true_reactants": r["true_reactants"]} for r in r14]

    raw_path = OUT / (f"round18_{bb}_512_n{args.n_samples}_smoke.jsonl" if args.limit < 512 else f"round18_{bb}_512_n{args.n_samples}_raw.jsonl")
    sample_seq2seq_backbone(bb, meta_rows, raw_path, n_samples=args.n_samples)

    raw_rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    raw_rows = sorted(list({r["cache_index"]: r for r in raw_rows}.values()), key=lambda r: r["cache_index"])[: args.limit]

    unique_smis = sorted(
        {c["smiles"] for r in raw_rows for c in r["candidates"] if c.get("smiles")}
        | {r["greedy_smiles"] for r in raw_rows if r.get("greedy_smiles")},
        key=lambda s: (len(s), s),
    )
    unique_pairs = sorted(
        {(r["product"], c["smiles"]) for r in raw_rows for c in r["candidates"] if c.get("smiles")}
        | {(r["product"], r["greedy_smiles"]) for r in raw_rows if r.get("greedy_smiles")},
        key=lambda kv: (len(kv[1]), kv[0], kv[1]),
    )
    unique_mt50 = sorted({canonical_then_schwallerize(s) for s in unique_smis}, key=lambda s: (len(s), s))
    print(f"[{bb}] loaded {len(raw_rows)} products | {len(unique_smis)} unique candidate SMILES", flush=True)

    # Score candidates on Weak-50k (s1/s2/s3), Strong-ORD (rt5_ord bf16), and RDKit
    c_w = {}
    for sn, ckpt in (("s1", SEED1), ("s2", SEED2), ("s3", SEED3)):
        c_w[sn] = translate_mt_cached(
            f"{bb}_{sn}", ckpt, unique_mt50,
            B1_CACHE / f"{bb}_w50k_{sn}.json",
            seed_paths=(B1_CACHE / f"ood666_w50k_{sn}.json", OUT / f".cache_bon200_canon_{sn}.json"),
        )
    c_ord = score_hf_cached(
        "rt5_ord", EXT_DIR / "ReactionT5v2-forward", unique_smis,
        B1_CACHE / f"{bb}_rt5_ord_bf16.json",
        seed_paths=(B1_CACHE / "ood666_rt5_ord_bf16.json", B0_CACHE / "rt5_ord_n200_bf16.json"),
        use_bf16=True, bs_short=128, bs_long=64,
    )
    c_rd = compute_rdkit_ood(
        unique_pairs, B1_CACHE / f"{bb}_rdkit.json",
        seed_paths=(B1_CACHE / "ood666_rdkit.json", B0_CACHE / "rdkit_n200_cand.json"),
    )

    for r in raw_rows:
        prod = r["product"]
        tgt = canonical_lenient(prod)
        r["true_can"] = canon_reactant_for_exact(r["true_reactants"])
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

    method_specs = [
        ("unguided", None, "freq", 0.0, False),
        ("w50k_is_lam2", lambda c: c["r_w50k"], "is", 2.0, False),
        ("w50k_is_IG_lam2", lambda c: c["r_w50k"], "is", 2.0, True),
        ("w50k_is_IG_lam5", lambda c: c["r_w50k"], "is", 5.0, True),
        ("w50k_arg", lambda c: c["r_w50k"], "argmax", 0.0, False),
        ("w50k_arg_IG", lambda c: c["r_w50k"], "argmax", 0.0, True),
        ("ord_is_IG_lam2", lambda c: c["r_ord"], "is", 2.0, True),
        ("ord_is_IG_lam3", lambda c: c["r_ord"], "is", 3.0, True),
        ("ord_is_IG_lam5", lambda c: c["r_ord"], "is", 5.0, True),
        ("ord_arg", lambda c: c["r_ord"], "argmax", 0.0, False),
        ("ord_arg_IG", lambda c: c["r_ord"], "argmax", 0.0, True),
        ("ord_is_sa_clean_lam2", lambda c: c["r_ord_sa"], "is", 2.0, True),
        ("ord_arg_sa_clean", lambda c: c["r_ord_sa"], "argmax", 0.0, True),
        ("ens_is_IG_lam2", lambda c: c["r_ens"], "is", 2.0, True),
        ("ens_is_IG_lam3", lambda c: c["r_ens"], "is", 3.0, True),
        ("ens_is_IG_lam5", lambda c: c["r_ens"], "is", 5.0, True),
        ("ens_arg_IG", lambda c: c["r_ens"], "argmax", 0.0, True),
    ]

    selections = {}
    sel_smis, sel_pairs = set(), set()
    # Include deterministic greedy_decode baseline
    selections[(1, "greedy_decode")] = {}
    for r in raw_rows:
        ci = r["cache_index"]
        gs = r.get("greedy_smiles")
        selections[(1, "greedy_decode")][ci] = {
            "smiles": gs,
            "e1": (r["true_can"] is not None) and (canon_reactant_for_exact(gs) == r["true_can"]),
            "e3": False, "e5": False, "kl": 0.0, "uniq": 1,
        }
        if gs:
            sel_smis.add(gs)
            sel_pairs.add((r["product"], gs))

    for N in BUDGETS_CB:
        for mname, rfn, mode, lam, ig in method_specs:
            selections[(N, mname)] = {}
            for r in raw_rows:
                ci = r["cache_index"]
                sub = r["candidates"][:N]
                uniq = len({c["smiles"] for c in sub if c.get("smiles")})
                top, ranked, kl_dist, _, _ = select_with_kl(sub, rfn, mode=mode, lam=lam, use_ig=ig)
                smi = top["smiles"] if top else None
                ranked_can = [canon_reactant_for_exact(x) for x in ranked[:5]]
                tc = r["true_can"]
                selections[(N, mname)][ci] = {
                    "smiles": smi,
                    "e1": (tc is not None) and (len(ranked_can) > 0 and ranked_can[0] == tc),
                    "e3": (tc is not None) and (tc in ranked_can[:3]),
                    "e5": (tc is not None) and (tc in ranked_can[:5]),
                    "kl": kl_dist,
                    "uniq": uniq,
                }
                if smi:
                    sel_smis.add(smi)
                    sel_pairs.add((r["product"], smi))

    sel_smis_ord = sorted(sel_smis, key=lambda s: (len(s), s))
    sel_pairs_ord = sorted(sel_pairs, key=lambda kv: (len(kv[1]), kv[0], kv[1]))
    print(f"[{bb}:select] {len(sel_smis_ord)} unique selected SMILES for independent evaluation", flush=True)

    c_gt = score_hf_cached(
        "gt4sd", EXT_DIR / "GT4SD-text-chem-t5-base-augm", sel_smis_ord,
        B1_CACHE / f"{bb}_gt4sd_sel.json",
        seed_paths=(B1_CACHE / "ood666_gt4sd_sel.json", B0_CACHE / "gt4sd_sel.json", A2_CACHE / "gt4sd.json"),
        use_bf16=False, bs_short=64, bs_long=64,
    )
    c_mit = score_hf_cached(
        "rt5_mit", EXT_DIR / "ReactionT5v2-forward-USPTO_MIT", sel_smis_ord,
        B1_CACHE / f"{bb}_rt5_mit_sel.json",
        seed_paths=(B1_CACHE / "ood666_rt5_mit_sel.json", B0_CACHE / "rt5_mit_sel.json", A2_CACHE / "rt5_mit.json"),
        use_bf16=False, bs_short=64, bs_long=64,
    )
    sel_mt_in = sorted({to_mt_input(s) for s in sel_smis_ord if s}, key=lambda x: (len(x), x))
    c_s4 = translate_mt_cached(
        f"{bb}_seed4", SEED4, sel_mt_in,
        B1_CACHE / f"{bb}_seed4_sel.json",
        seed_paths=(B1_CACHE / "ood666_seed4_sel.json", B0_CACHE / "seed4_sel.json"),
    )
    c_h6 = translate_mt_cached(
        f"{bb}_het6L", HET6L, sel_mt_in,
        B1_CACHE / f"{bb}_het6L_sel.json",
        seed_paths=(B1_CACHE / "ood666_het6L_sel.json", B0_CACHE / "het6L_sel.json"),
    )
    c_rx = eval_rxnmapper_ood(
        sel_pairs_ord, B1_CACHE / f"{bb}_rxnmapper_sel.json",
        seed_paths=(B1_CACHE / "ood666_rxnmapper_sel.json", B0_CACHE / "rxnmapper_sel.json", A2_CACHE / "rxnmapper.json"),
    )

    def eval_row(r, rec):
        prod = r["product"]
        tgt = canonical_lenient(prod)
        smi = rec["smiles"]
        if not smi or tgt is None:
            return {
                "is_ood": bool(r["is_ood"]), "e1": rec["e1"], "e3": rec["e3"], "e5": rec["e5"],
                "kl": rec["kl"], "uniq": rec["uniq"], "ih": False, "sv": False, "sa": None, "mw": None,
                "rxnm": 0.0, "rx70": False,
                "nt_gt1": False, "nt_ho1": False, "nt_ord1": False, "nt_mit1": False, "nt_all4_1": False,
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
        g1 = bool(gp and gp[0] == tgt)
        ho1 = bool(cp4 and cp4[0] == tgt) and bool(cp6 and cp6[0] == tgt)
        o1 = bool(op and op[0] == tgt)
        m1 = bool(mp and mp[0] == tgt)
        return {
            "is_ood": bool(r["is_ood"]), "e1": rec["e1"], "e3": rec["e3"], "e5": rec["e5"],
            "kl": rec["kl"], "uniq": rec["uniq"],
            "ih": ih, "sv": bool(rd.get("strict_valid", False)),
            "sa": rd.get("sa_max"), "mw": rd.get("mw_ratio"),
            "rxnm": rxc, "rx70": rxc >= 0.70,
            "nt_gt1": (not ih) and g1, "nt_ho1": (not ih) and ho1,
            "nt_ord1": (not ih) and o1, "nt_mit1": (not ih) and m1,
            "nt_all4_1": (not ih) and g1 and ho1 and o1,
        }

    def agg(xs, with_ci=False):
        n = len(xs)
        if not n:
            return {"n": 0}
        p = lambda k: round(100.0 * sum(1 for x in xs if x[k]) / n, 2)
        sa = [x["sa"] for x in xs if x["sa"] is not None]
        mw = [x["mw"] for x in xs if x["mw"] is not None]
        out = {
            "n": n, "kl": round(float(np.mean([x["kl"] for x in xs])), 3),
            "uniq": round(float(np.mean([x["uniq"] for x in xs])), 2),
            "e1": p("e1"), "e3": p("e3"), "e5": p("e5"),
            "sv": p("sv"), "ih": p("ih"),
            "nt_gt1": p("nt_gt1"), "nt_ho1": p("nt_ho1"),
            "nt_ord1": p("nt_ord1"), "nt_mit1": p("nt_mit1"), "nt_all4_1": p("nt_all4_1"),
            "rxnm": round(float(np.mean([x["rxnm"] for x in xs])), 4), "rx70": p("rx70"),
            "sa": round(float(np.mean(sa)), 3) if sa else None,
            "mw": round(float(np.mean(mw)), 4) if mw else None,
        }
        if with_ci:
            for k in ("e1", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_all4_1"):
                out[f"{k}_ci95"] = bootstrap_ci([100.0 if x[k] else 0.0 for x in xs])
        return out

    summary = {"backbone": bb, "n_products": len(raw_rows), "greedy_decode": {}, "results": {}, "paired_N50": {}}
    g_xs = [eval_row(r, selections[(1, "greedy_decode")][r["cache_index"]]) for r in raw_rows]
    summary["greedy_decode"] = {"ALL": agg(g_xs, with_ci=True), "ID": agg([x for x in g_xs if not x["is_ood"]]), "OOD": agg([x for x in g_xs if x["is_ood"]])}

    scored_50 = {}
    for N in BUDGETS_CB:
        summary["results"][str(N)] = {}
        for mname, _, _, _, _ in method_specs:
            xs = [eval_row(r, selections[(N, mname)][r["cache_index"]]) for r in raw_rows]
            if N == 50:
                scored_50[mname] = {r["cache_index"]: x for r, x in zip(raw_rows, xs)}
            summary["results"][str(N)][mname] = {
                "ALL": agg(xs, with_ci=(N == 50)),
                "ID": agg([x for x in xs if not x["is_ood"]]),
                "OOD": agg([x for x in xs if x["is_ood"]]),
            }

    idxs = [r["cache_index"] for r in raw_rows]
    pair_specs = [
        ("w50k_is_IG_lam2", "unguided"),
        ("w50k_is_IG_lam2", "w50k_arg"),
        ("w50k_is_IG_lam2", "w50k_arg_IG"),
        ("w50k_arg", "unguided"),
        ("ord_is_IG_lam2", "unguided"),
        ("ord_is_IG_lam2", "ord_arg_IG"),
        ("ord_is_sa_clean_lam2", "unguided"),
        ("ord_is_sa_clean_lam2", "ord_arg_sa_clean"),
        ("ens_is_IG_lam2", "unguided"),
        ("ens_is_IG_lam5", "unguided"),
        ("ens_is_IG_lam5", "ens_arg_IG"),
        ("ens_arg_IG", "unguided"),
    ]
    for met in ("e1", "sv", "ih", "nt_gt1", "nt_ho1", "nt_ord1", "nt_mit1", "nt_all4_1"):
        raw_p, det = {}, {}
        for ma, mb in pair_specs:
            b = sum(1 for i in idxs if scored_50[ma][i][met] and not scored_50[mb][i][met])
            c = sum(1 for i in idxs if not scored_50[ma][i][met] and scored_50[mb][i][met])
            p = mcnemar_p(b, c)
            pk = f"{ma}__vs__{mb}"
            raw_p[pk] = p
            det[pk] = {"diff_pt": round(100.0 * (b - c) / len(idxs), 2), "b": b, "c": c, "p_raw": round(p, 6)}
        holm = holm_bonferroni(raw_p)
        for pk in det:
            det[pk]["p_holm"] = holm[pk]
        summary["paired_N50"][met] = det

    for cmet in ("rxnm", "sa", "mw"):
        raw_p, det = {}, {}
        for ma, mb in pair_specs:
            diffs = [
                float(scored_50[ma][i][cmet]) - float(scored_50[mb][i][cmet])
                for i in idxs
                if scored_50[ma][i][cmet] is not None and scored_50[mb][i][cmet] is not None
            ]
            nz = [d for d in diffs if abs(d) > 1e-12]
            p = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else 1.0
            pk = f"{ma}__vs__{mb}"
            raw_p[pk] = p
            det[pk] = {"mean_diff": round(float(np.mean(diffs)), 4) if diffs else 0.0, "n_nonzero": len(nz), "p_raw": round(p, 6)}
        holm = holm_bonferroni(raw_p)
        for pk in det:
            det[pk]["p_holm"] = holm[pk]
        summary["paired_N50"][f"wilcoxon_{cmet}"] = det

    out_json = OUT / (f"round18_{bb}_smoke.json" if args.limit < 512 else f"round18_{bb}_512_summary.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[{bb}:done] saved -> {out_json}", flush=True)

    print(f"\n=== CROSS-BACKBONE {bb.upper()} (n={len(raw_rows)}, N=50, Non-Trivial Top-1) ===", flush=True)
    gd = summary["greedy_decode"]["ALL"]
    print(
        f"{'greedy_decode':22s} | KL=0.000 | E1={gd['e1']:5.2f} | SV={gd['sv']:5.2f} | "
        f"IBM={gd['nt_gt1']:5.2f} HO={gd['nt_ho1']:5.2f} ORD={gd['nt_ord1']:5.2f} MIT={gd['nt_mit1']:5.2f} ALL4={gd['nt_all4_1']:5.2f} | "
        f"RXNM={gd['rxnm']:.4f} SA={gd['sa']} MW={gd['mw']} IH={gd['ih']:4.2f}%",
        flush=True,
    )
    for mname, _, _, _, _ in method_specs:
        s = summary["results"]["50"][mname]["ALL"]
        print(
            f"{mname:22s} | KL={s['kl']:5.3f} | E1={s['e1']:5.2f} | SV={s['sv']:5.2f} | "
            f"IBM={s['nt_gt1']:5.2f} HO={s['nt_ho1']:5.2f} ORD={s['nt_ord1']:5.2f} MIT={s['nt_mit1']:5.2f} ALL4={s['nt_all4_1']:5.2f} | "
            f"RXNM={s['rxnm']:.4f} SA={s['sa']} MW={s['mw']} IH={s['ih']:4.2f}%",
            flush=True,
        )
    print(f"\nCROSS_BACKBONE_{bb.upper()}_DONE elapsed={(time.time()-t_all)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
