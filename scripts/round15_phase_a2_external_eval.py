"""Phase A2: Truly Heterogeneous Cross-Dataset & Oracle-Free External Validation.

Evaluates ALL saved 512-product methods (439 ID + 73 OOD):
  - 7 mid-trajectory steered variants:
      hard_baseline, smc_only, soft_only, ours_full,
      clean_mrr_diff, clean_ut_smooth_diff, clean_smooth_fixed
  - unguided (N=50)
  - Full Equal-NFE scaling curve (round14_bon200_selections.jsonl):
      N in {10, 25, 50, 100, 200} x 9 methods (45 cells)
  - gold512 calibration reference (512 true USPTO-50k test reactions)

Using genuinely heterogeneous external validators (zero USPTO-50k training overlap):
  1. rt5_ord:   sagawa/ReactionT5v2-forward (Pure ORD ~1.5M corpus, T5-base)
  2. rt5_mit:   sagawa/ReactionT5v2-forward-USPTO_MIT (ORD + USPTO-MIT ~480k, T5-base)
  3. gt4sd:     GT4SD/multitask-text-and-chemistry-t5-base-augm (IBM Research ICML 2023,
                multi-task text+chemistry T5 trained on Pistachio/USPTO/ChEBI)
  4. rxnmapper: IBM RXNMapper (Science Advances 2021, unsupervised ALBERT atom-mapping
                confidence trained on 1.31M USPTO reactions — orthogonal to forward prediction)
  5. rdkit:     Oracle-free cheminformatics suite (strict sanitization validity,
                carbon & heavy-atom conservation, Ertl SAscore, delta-SA complexity
                reduction, QED, fragment count)

All validator predictions are cached independently under:
  $BRTA_OUTPUT_DIR/phase_a2_caches/
and NO historical Round 1-14 files are modified.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import torch
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, QED

RDLogger.DisableLog("rdApp.*")

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402

from mt_forward.smi_utils import canonical, canonical_lenient  # noqa: E402
from round11_unguided512_and_bon import select_freq_top1  # noqa: E402
from round11_final_analysis import mcnemar_p  # noqa: E402

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
CACHE_DIR = OUT / "phase_a2_caches"
EXT_DIR = Path(os.environ.get("BRTA_EXTERNAL_ORACLES_DIR", str(_REPO_ROOT / "external_oracles")))

STEERED_SPECS = [
    ("hard_baseline", "round11_formal_hard_baseline.jsonl"),
    ("smc_only", "round11_formal_smc_only.jsonl"),
    ("soft_only", "round11_formal_soft_only.jsonl"),
    ("ours_full", "round11_formal_ours_full.jsonl"),
    ("clean_mrr_diff", "round13_clean_mrr_diff.jsonl"),
    ("clean_ut_smooth_diff", "round14_clean_ut_smooth_diff.jsonl"),
    ("clean_smooth_fixed", "round14_clean_smooth_fixed.jsonl"),
]

MODEL_PATHS = {
    "rt5_ord": EXT_DIR / "ReactionT5v2-forward",
    "rt5_mit": EXT_DIR / "ReactionT5v2-forward-USPTO_MIT",
    "gt4sd": EXT_DIR / "GT4SD-text-chem-t5-base-augm",
}


def canon_for_external(smi: str):
    """Canonicalize reactant SMILES for external models (RDKit strict, fallback lenient)."""
    if not smi or not smi.strip():
        return None
    m = Chem.MolFromSmiles(smi, sanitize=True)
    if m is not None:
        return Chem.MolToSmiles(m, canonical=True)
    c = canonical_lenient(smi)
    return c


def collect_all_eval_sets():
    """Load selected top-1 SMILES for every method on the exact 512 products."""
    meta = {}
    methods = {}

    # 1) 7 steered variants
    for mname, fname in STEERED_SPECS:
        methods[mname] = {}
        rows = [json.loads(l) for l in (OUT / fname).read_text().splitlines() if l.strip()]
        assert len(rows) == 512, f"{fname}: expected 512 rows, got {len(rows)}"
        for r in rows:
            ci = r["cache_index"]
            if ci not in meta:
                meta[ci] = {
                    "cache_index": ci,
                    "is_ood": bool(r["is_ood"]),
                    "product": r["product"],
                    "tgt_lenient": canonical_lenient(r["product"]),
                    "tgt_strict": canonical(r["product"]),
                    "true_reactants": r["true_reactants"],
                }
            top, ranked = select_freq_top1(r["candidates"])
            methods[mname][ci] = {
                "smiles": top["smiles"] if top else None,
                "e1": r["true_reactants"] in ranked[:1],
            }

    # 2) Unguided 512 (Round 11 N=50)
    methods["unguided"] = {}
    ung_rows = [
        json.loads(l)
        for l in (OUT / "round11_unguided512_3seed_scored.jsonl").read_text().splitlines()
        if l.strip()
    ]
    assert len(ung_rows) == 512
    for r in ung_rows:
        ci = r["cache_index"]
        top, ranked = select_freq_top1(r["candidates"])
        methods["unguided"][ci] = {
            "smiles": top["smiles"] if top else None,
            "e1": r["true_reactants"] in ranked[:1],
        }

    # 3) Equal-NFE BoN-200 scaling selections (5 budgets x 9 methods = 45 cells)
    bon_rows = [
        json.loads(l)
        for l in (OUT / "round14_bon200_selections.jsonl").read_text().splitlines()
        if l.strip()
    ]
    for r in bon_rows:
        key = f"N{r['N']}__{r['method']}"
        methods.setdefault(key, {})[r["cache_index"]] = {
            "smiles": r.get("selected_smiles"),
            "e1": bool(r.get("e1", False)),
        }

    # 4) Gold 512 reference (ground-truth reactants)
    methods["gold512"] = {}
    for ci, m in meta.items():
        methods["gold512"][ci] = {
            "smiles": m["true_reactants"],
            "e1": True,
        }

    # Collect unique reactant SMILES and unique (product, smiles) pairs
    unique_smis = sorted(
        {
            rec["smiles"]
            for mdict in methods.values()
            for rec in mdict.values()
            if rec.get("smiles")
        },
        key=lambda s: (len(s), s),
    )
    unique_pairs = sorted(
        {
            (meta[ci]["product"], rec["smiles"])
            for mdict in methods.values()
            for ci, rec in mdict.items()
            if rec.get("smiles")
        },
        key=lambda kv: (len(kv[1]), kv[0], kv[1]),
    )
    return meta, methods, unique_smis, unique_pairs


def load_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def save_cache(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


def heavy_atom_counts(mol) -> Counter:
    if mol is None:
        return Counter()
    return Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def run_rdkit_chem(unique_pairs):
    """Oracle-free RDKit chemical plausibility & synthetic complexity metrics."""
    cpath = CACHE_DIR / "rdkit_chem.json"
    cached = load_cache(cpath)
    missing = [p for p in unique_pairs if f"{p[1]}>>{p[0]}" not in cached]
    print(f"[rdkit] total={len(unique_pairs)} cached={len(unique_pairs)-len(missing)} missing={len(missing)}", flush=True)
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
            prod_cache[prod_smi] = (heavy_atom_counts(pm), p_sa, p_mw)

        p_cnt, p_sa, p_mw = prod_cache[prod_smi]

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
        carbon_conserved = (rm is not None) and (r_cnt["C"] >= p_cnt["C"])

        sa_list, qed_list = [], []
        n_frags = 0
        r_mw = None
        if strict_valid and rm is not None:
            try:
                r_mw = float(Descriptors.MolWt(rm))
            except Exception:
                r_mw = None
            frags = Chem.GetMolFrags(rm, asMols=True, sanitizeFrags=True)
            n_frags = len(frags)
            for fm in frags:
                if fm.GetNumHeavyAtoms() < 1:
                    continue
                try:
                    sa_list.append(float(sascorer.calculateScore(fm)))
                except Exception:
                    pass
                try:
                    qed_list.append(float(QED.qed(fm)))
                except Exception:
                    pass

        sa_max = max(sa_list) if sa_list else None
        sa_mean = (sum(sa_list) / len(sa_list)) if sa_list else None
        delta_sa = (sa_max - p_sa) if (sa_max is not None and p_sa is not None) else None
        qed_mean = (sum(qed_list) / len(qed_list)) if qed_list else None
        mw_ratio = (r_mw / p_mw) if (r_mw is not None and p_mw and p_mw > 0) else None

        cached[key] = {
            "strict_valid": strict_valid,
            "heavy_conserved": heavy_conserved,
            "carbon_conserved": carbon_conserved,
            "missing_heavy_atoms": int(missing_heavy),
            "sa_max": round(sa_max, 4) if sa_max is not None else None,
            "sa_mean": round(sa_mean, 4) if sa_mean is not None else None,
            "prod_sa": round(p_sa, 4) if p_sa is not None else None,
            "delta_sa": round(delta_sa, 4) if delta_sa is not None else None,
            "qed_mean": round(qed_mean, 4) if qed_mean is not None else None,
            "n_frags": int(n_frags),
            "mw_ratio": round(mw_ratio, 4) if mw_ratio is not None else None,
        }

    save_cache(cpath, cached)
    print(f"[rdkit] computed {len(missing)} pairs in {time.time()-t0:.1f}s", flush=True)
    return cached


def run_rxnmapper(unique_pairs, batch_size=32):
    """IBM RXNMapper (Science Advances 2021) unsupervised atom-mapping confidence."""
    cpath = CACHE_DIR / "rxnmapper.json"
    cached = load_cache(cpath)
    missing = [p for p in unique_pairs if f"{p[1]}>>{p[0]}" not in cached]
    print(f"[rxnmapper] total={len(unique_pairs)} cached={len(unique_pairs)-len(missing)} missing={len(missing)}", flush=True)
    if not missing:
        return cached

    from rxnmapper import RXNMapper

    t0 = time.time()
    mapper = RXNMapper()

    # Pre-canonicalize reactions; invalid SMILES fail gracefully
    work = []
    for prod_smi, react_smi in missing:
        key = f"{react_smi}>>{prod_smi}"
        rc = canon_for_external(react_smi)
        pc = canon_for_external(prod_smi)
        if not rc or not pc:
            cached[key] = {"ok": False, "conf": 0.0, "mapped": None}
        else:
            work.append((key, f"{rc}>>{pc}"))

    for start in range(0, len(work), batch_size):
        chunk = work[start : start + batch_size]
        rxns = [x[1] for x in chunk]
        try:
            outs = mapper.get_attention_guided_atom_maps(rxns)
            for (key, _), out in zip(chunk, outs):
                cached[key] = {
                    "ok": True,
                    "conf": round(float(out.get("confidence", 0.0)), 6),
                    "mapped": out.get("mapped_rxn"),
                }
        except Exception:
            # Fallback item-by-item so one problematic reaction never kills a batch
            for key, rxn in chunk:
                try:
                    out = mapper.get_attention_guided_atom_maps([rxn])[0]
                    cached[key] = {
                        "ok": True,
                        "conf": round(float(out.get("confidence", 0.0)), 6),
                        "mapped": out.get("mapped_rxn"),
                    }
                except Exception:
                    cached[key] = {"ok": False, "conf": 0.0, "mapped": None}

        done = min(len(work), start + len(chunk))
        if done % 512 == 0 or done == len(work):
            print(f"[rxnmapper] {done}/{len(work)} elapsed={time.time()-t0:.1f}s", flush=True)
            save_cache(cpath, cached)

    save_cache(cpath, cached)
    del mapper
    torch.cuda.empty_cache()
    print(f"[rxnmapper] DONE in {time.time()-t0:.1f}s", flush=True)
    return cached


def format_seq2seq_input(validator_name: str, react_smi: str) -> str:
    """Exact upstream input format verified against each model's official code."""
    rc = canon_for_external(react_smi)
    if not rc:
        return ""
    if validator_name in ("rt5_ord", "rt5_mit"):
        # Verified from ReactionT5v2/task_forward/train.py preprocess_df():
        # empty reagent column is filled with a single space " "
        return f"REACTANT:{rc}REAGENT: "
    elif validator_name == "gt4sd":
        # Verified from GT4SD Text+Chem T5 (Christofidellis et al., ICML 2023)
        return f"Predict the product of the following reaction: {rc}"
    raise ValueError(f"Unknown seq2seq validator: {validator_name}")


def clean_seq2seq_output(validator_name: str, text: str) -> str:
    s = text.strip().replace(" ", "")
    if validator_name in ("rt5_ord", "rt5_mit"):
        s = s.rstrip(".")
    return s


def run_hf_seq2seq(validator_name: str, unique_smis, batch_size=32, num_beams=5, smoke_pairs=None):
    """Run HuggingFace T5 forward reaction model (beam=5, top-5 products)."""
    model_dir = MODEL_PATHS[validator_name]
    if not (model_dir / "config.json").exists():
        print(f"[{validator_name}] SKIP: model directory not found at {model_dir}", flush=True)
        return None

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    print(f"[{validator_name}] loaded from {model_dir} on {device} in {time.time()-t_load:.1f}s", flush=True)

    def predict_list(smis):
        results = {}
        valid_items = []
        for s in smis:
            prompt = format_seq2seq_input(validator_name, s)
            if not prompt:
                results[s] = {"raw": [], "lenient": [], "strict": [], "scores": []}
            else:
                valid_items.append((s, prompt))

        # Sort by prompt length to minimize padding overhead
        valid_items.sort(key=lambda x: (len(x[1]), x[0]))
        t0 = time.time()
        for start in range(0, len(valid_items), batch_size):
            chunk = valid_items[start : start + batch_size]
            prompts = [x[1] for x in chunk]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=400,
            ).to(device)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    num_beams=num_beams,
                    num_return_sequences=num_beams,
                    max_new_tokens=200,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            decoded = [
                clean_seq2seq_output(validator_name, tokenizer.decode(seq, skip_special_tokens=True))
                for seq in out.sequences
            ]
            scores = out.sequences_scores.detach().cpu().tolist() if hasattr(out, "sequences_scores") and out.sequences_scores is not None else [0.0] * len(decoded)

            for i, (orig_smi, _) in enumerate(chunk):
                raw_k = decoded[i * num_beams : (i + 1) * num_beams]
                sc_k = [round(float(x), 4) for x in scores[i * num_beams : (i + 1) * num_beams]]
                len_k = [canonical_lenient(x) for x in raw_k]
                str_k = [canonical(x) for x in raw_k]
                results[orig_smi] = {
                    "raw": raw_k,
                    "lenient": len_k,
                    "strict": str_k,
                    "scores": sc_k,
                }

            done = min(len(valid_items), start + len(chunk))
            if done % 256 == 0 or done == len(valid_items):
                el = time.time() - t0
                rate = done / max(el, 1e-6)
                eta = (len(valid_items) - done) / max(rate, 1e-6)
                print(
                    f"[{validator_name}] {done}/{len(valid_items)} "
                    f"elapsed={el:.1f}s ({rate:.1f}/s) eta={eta:.1f}s",
                    flush=True,
                )
        return results

    # Optional smoke test on gold USPTO-50k reactions
    if smoke_pairs is not None:
        smoke_smis = [r for _, r in smoke_pairs]
        res = predict_list(smoke_smis)
        h1, h5 = 0, 0
        for idx, (prod, react) in enumerate(smoke_pairs):
            tgt = canonical_lenient(prod)
            rec = res[react]
            hit1 = len(rec["lenient"]) > 0 and rec["lenient"][0] == tgt
            hit5 = tgt in rec["lenient"]
            h1 += int(hit1)
            h5 += int(hit5)
            if idx < 5:
                print(
                    f"  [smoke:{validator_name} #{idx}] hit1={hit1} hit5={hit5} "
                    f"tgt={tgt[:45]} pred0={str(rec['lenient'][0] if rec['lenient'] else None)[:45]}",
                    flush=True,
                )
        n = len(smoke_pairs)
        print(
            f"[SMOKE:{validator_name}] gold n={n}: Top-1={100*h1/n:.1f}% ({h1}/{n}), "
            f"Top-5={100*h5/n:.1f}% ({h5}/{n})",
            flush=True,
        )
        del model, tokenizer
        torch.cuda.empty_cache()
        return None

    cpath = CACHE_DIR / f"{validator_name}.json"
    cached = load_cache(cpath)
    missing = [s for s in unique_smis if s not in cached]
    print(f"[{validator_name}] total={len(unique_smis)} cached={len(unique_smis)-len(missing)} missing={len(missing)}", flush=True)
    if missing:
        # Process in chunks of 512 so partial progress is safely checkpointed to disk
        for start in range(0, len(missing), 512):
            sub = missing[start : start + 512]
            part = predict_list(sub)
            cached.update(part)
            save_cache(cpath, cached)
            print(f"[{validator_name}] checkpoint saved ({len(cached)}/{len(unique_smis)})", flush=True)

    del model, tokenizer
    torch.cuda.empty_cache()
    return cached


def holm_bonferroni(pvals: dict) -> dict:
    """Exact step-down Holm-Bonferroni adjusted p-values for a dict {key: p}."""
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def bootstrap_ci(vals, n_boot=2000, seed=42):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def cohens_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    tp = sum(1 for x, y in zip(a, b) if x and y)
    tn = sum(1 for x, y in zip(a, b) if (not x) and (not y))
    fp = sum(1 for x, y in zip(a, b) if (not x) and y)
    fn = sum(1 for x, y in zip(a, b) if x and (not y))
    po = (tp + tn) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def load_infamily_and_heldout():
    """Load Round 12/13/14 held-out (seed4, het6L) & in-family (s123) per-sample flags for cross-oracle correlation."""
    ref = defaultdict(dict)
    r12_path = OUT / "round12_heldout_eval_per_sample.jsonl"
    if r12_path.exists():
        for l in r12_path.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            ref[r["method"]][r["cache_index"]] = {
                "s4_5": bool(r["s4_5"]),
                "h6_5": bool(r["h6_5"]),
                "both_ho_5": bool(r["both_ho_5"]),
                "s4_1": bool(r["s4_1"]),
                "h6_1": bool(r["h6_1"]),
                "both_ho_1": bool(r["both_ho_1"]),
            }
    return ref


def aggregate_all(meta, methods, caches):
    """Aggregate metrics, 95% CIs, paired McNemar + Holm-Bonferroni tests, and cross-oracle agreement."""
    idxs = sorted(meta.keys())
    fwd_oracles = [k for k in ("rt5_ord", "rt5_mit", "gt4sd") if k in caches and caches[k]]
    has_rxnm = "rxnmapper" in caches and bool(caches["rxnmapper"])
    has_rdkit = "rdkit" in caches and bool(caches["rdkit"])

    print(f"\n[aggregate] loaded external forward oracles={fwd_oracles}, rxnmapper={has_rxnm}, rdkit={has_rdkit}", flush=True)

    per_method_rows = {}
    per_sample_path = OUT / "round15_phase_a2_per_sample.jsonl"

    with per_sample_path.open("w") as fout:
        for mname, mdict in methods.items():
            per_method_rows[mname] = {}
            for ci in idxs:
                m = meta[ci]
                rec = mdict[ci]
                smi = rec.get("smiles")
                prod = m["product"]
                tgt_l = m["tgt_lenient"]
                tgt_s = m["tgt_strict"]
                pkey = f"{smi}>>{prod}" if smi else None

                row = {
                    "method": mname,
                    "cache_index": ci,
                    "is_ood": m["is_ood"],
                    "e1": bool(rec.get("e1", False)),
                    "has_smiles": bool(smi),
                }

                # Forward external oracles
                o5_hits, o1_hits = [], []
                for oname in fwd_oracles:
                    pred = caches[oname].get(smi) if smi else None
                    if pred and tgt_l is not None:
                        l5 = pred["lenient"][:5]
                        s5 = pred["strict"][:5]
                        h5 = tgt_l in l5
                        h1 = len(l5) > 0 and l5[0] == tgt_l
                        hs1 = (tgt_s is not None) and len(s5) > 0 and (s5[0] == tgt_s)
                        rank = (l5.index(tgt_l) + 1) if h5 else 0
                    else:
                        h5 = h1 = hs1 = False
                        rank = 0
                    row[f"{oname}_5"] = h5
                    row[f"{oname}_1"] = h1
                    row[f"{oname}_s1"] = hs1
                    row[f"{oname}_rank"] = rank
                    o5_hits.append(h5)
                    o1_hits.append(h1)

                if len(fwd_oracles) >= 2:
                    row["ext_all_5"] = all(o5_hits)
                    row["ext_all_1"] = all(o1_hits)
                    row["ext_maj_5"] = sum(o5_hits) >= ((len(fwd_oracles) + 1) // 2 if len(fwd_oracles) % 2 == 1 else len(fwd_oracles))
                    row["ext_maj_1"] = sum(o1_hits) >= ((len(fwd_oracles) + 1) // 2 if len(fwd_oracles) % 2 == 1 else len(fwd_oracles))
                if "rt5_ord" in fwd_oracles and "rt5_mit" in fwd_oracles:
                    row["rt5_both_5"] = row["rt5_ord_5"] and row["rt5_mit_5"]
                    row["rt5_both_1"] = row["rt5_ord_1"] and row["rt5_mit_1"]
                if "rt5_ord" in fwd_oracles and "gt4sd" in fwd_oracles:
                    row["cross_lab_both_5"] = row["rt5_ord_5"] and row["gt4sd_5"]
                    row["cross_lab_both_1"] = row["rt5_ord_1"] and row["gt4sd_1"]

                # RXNMapper
                if has_rxnm:
                    rx = caches["rxnmapper"].get(pkey) if pkey else None
                    conf = float(rx["conf"]) if (rx and rx.get("ok")) else 0.0
                    row["rxnm_ok"] = bool(rx and rx.get("ok"))
                    row["rxnm_conf"] = conf
                    row["rxnm_ge70"] = conf >= 0.70
                    row["rxnm_ge80"] = conf >= 0.80
                    row["rxnm_ge90"] = conf >= 0.90

                # RDKit oracle-free chemistry
                if has_rdkit:
                    rd = caches["rdkit"].get(pkey) if pkey else None
                    if rd:
                        row["strict_valid"] = bool(rd["strict_valid"])
                        row["heavy_conserved"] = bool(rd["heavy_conserved"])
                        row["carbon_conserved"] = bool(rd["carbon_conserved"])
                        row["missing_heavy_atoms"] = rd["missing_heavy_atoms"]
                        row["sa_max"] = rd["sa_max"]
                        row["sa_mean"] = rd["sa_mean"]
                        row["delta_sa"] = rd["delta_sa"]
                        row["qed_mean"] = rd["qed_mean"]
                        row["n_frags"] = rd["n_frags"]
                        row["mw_ratio"] = rd["mw_ratio"]
                    else:
                        row["strict_valid"] = False
                        row["heavy_conserved"] = False
                        row["carbon_conserved"] = False
                        row["missing_heavy_atoms"] = None
                        row["sa_max"] = None
                        row["sa_mean"] = None
                        row["delta_sa"] = None
                        row["qed_mean"] = None
                        row["n_frags"] = 0
                        row["mw_ratio"] = None

                per_method_rows[mname][ci] = row
                fout.write(json.dumps(row) + "\n")

    def summarize(rows, with_ci=False):
        n = len(rows)
        if n == 0:
            return {"n": 0}
        pct = lambda k: round(100.0 * sum(1 for r in rows if r.get(k)) / n, 2)
        out = {"n": n, "e1": pct("e1")}
        for oname in fwd_oracles:
            out[f"{oname}_5"] = pct(f"{oname}_5")
            out[f"{oname}_1"] = pct(f"{oname}_1")
            out[f"{oname}_s1"] = pct(f"{oname}_s1")
            if with_ci:
                out[f"{oname}_1_ci95"] = bootstrap_ci([100.0 if r[f"{oname}_1"] else 0.0 for r in rows])
                out[f"{oname}_5_ci95"] = bootstrap_ci([100.0 if r[f"{oname}_5"] else 0.0 for r in rows])
        if len(fwd_oracles) >= 2:
            out["ext_all_5"] = pct("ext_all_5")
            out["ext_all_1"] = pct("ext_all_1")
            out["ext_maj_5"] = pct("ext_maj_5")
            out["ext_maj_1"] = pct("ext_maj_1")
            if with_ci:
                out["ext_all_1_ci95"] = bootstrap_ci([100.0 if r["ext_all_1"] else 0.0 for r in rows])
        if "rt5_ord" in fwd_oracles and "rt5_mit" in fwd_oracles:
            out["rt5_both_5"] = pct("rt5_both_5")
            out["rt5_both_1"] = pct("rt5_both_1")
        if "rt5_ord" in fwd_oracles and "gt4sd" in fwd_oracles:
            out["cross_lab_both_5"] = pct("cross_lab_both_5")
            out["cross_lab_both_1"] = pct("cross_lab_both_1")
        if has_rxnm:
            confs = [r["rxnm_conf"] for r in rows]
            out["rxnm_mean"] = round(float(np.mean(confs)), 4)
            out["rxnm_median"] = round(float(np.median(confs)), 4)
            out["rxnm_ge70"] = pct("rxnm_ge70")
            out["rxnm_ge80"] = pct("rxnm_ge80")
            out["rxnm_ge90"] = pct("rxnm_ge90")
            if with_ci:
                out["rxnm_mean_ci95"] = [round(x / 100.0, 4) for x in bootstrap_ci([100.0 * c for c in confs])]
        if has_rdkit:
            out["strict_valid"] = pct("strict_valid")
            out["heavy_conserved"] = pct("heavy_conserved")
            out["carbon_conserved"] = pct("carbon_conserved")
            sa_vals = [r["sa_max"] for r in rows if r["sa_max"] is not None]
            dsa_vals = [r["delta_sa"] for r in rows if r["delta_sa"] is not None]
            qed_vals = [r["qed_mean"] for r in rows if r["qed_mean"] is not None]
            mwr_vals = [r["mw_ratio"] for r in rows if r["mw_ratio"] is not None]
            nf_vals = [r["n_frags"] for r in rows if r["n_frags"] is not None]
            out["sa_max_mean"] = round(float(np.mean(sa_vals)), 3) if sa_vals else None
            out["delta_sa_mean"] = round(float(np.mean(dsa_vals)), 3) if dsa_vals else None
            out["qed_mean"] = round(float(np.mean(qed_vals)), 3) if qed_vals else None
            out["mw_ratio_mean"] = round(float(np.mean(mwr_vals)), 4) if mwr_vals else None
            out["n_frags_mean"] = round(float(np.mean(nf_vals)), 3) if nf_vals else None
        return out

    main_order = [
        "gold512",
        "unguided",
        "hard_baseline",
        "smc_only",
        "soft_only",
        "ours_full",
        "clean_mrr_diff",
        "clean_ut_smooth_diff",
        "clean_smooth_fixed",
        "N200__unguided",
        "N200__bon_is_hard_s1",
        "N200__bon_is_soft_alpha",
        "N200__bon_is_smooth",
        "N200__bon_is_mrr",
        "N200__bon_arg_hard_s1",
        "N200__bon_arg_soft_alpha",
        "N200__bon_arg_smooth",
        "N200__bon_arg_mrr",
    ]
    all_keys = main_order + [k for k in sorted(methods.keys()) if k not in main_order]

    summary = {
        "fwd_oracles": fwd_oracles,
        "has_rxnmapper": has_rxnm,
        "has_rdkit": has_rdkit,
        "methods": {},
        "paired_tests": {},
        "cross_oracle_agreement": {},
    }

    for k in all_keys:
        if k not in per_method_rows:
            continue
        xs = [per_method_rows[k][i] for i in idxs]
        is_main = k in main_order
        summary["methods"][k] = {
            "ALL": summarize(xs, with_ci=is_main),
            "ID": summarize([x for x in xs if not x["is_ood"]], with_ci=False),
            "OOD": summarize([x for x in xs if x["is_ood"]], with_ci=False),
        }

    # Exact paired McNemar tests + Holm-Bonferroni correction across core comparisons
    test_metrics = []
    for oname in fwd_oracles:
        test_metrics.extend([f"{oname}_5", f"{oname}_1"])
    if len(fwd_oracles) >= 2:
        test_metrics.extend(["ext_all_5", "ext_all_1", "ext_maj_1"])
    if has_rxnm:
        test_metrics.extend(["rxnm_ge70", "rxnm_ge80"])
    if has_rdkit:
        test_metrics.extend(["heavy_conserved", "carbon_conserved"])
    test_metrics.append("e1")

    pair_specs = [
        # Steered vs hard_baseline
        ("smc_only", "hard_baseline"),
        ("soft_only", "hard_baseline"),
        ("ours_full", "hard_baseline"),
        ("clean_mrr_diff", "hard_baseline"),
        ("clean_ut_smooth_diff", "hard_baseline"),
        ("clean_smooth_fixed", "hard_baseline"),
        # Equal-NFE N=200 BoN vs unguided / hard_baseline / steered
        ("N200__bon_is_smooth", "N200__unguided"),
        ("N200__bon_is_smooth", "hard_baseline"),
        ("N200__bon_is_smooth", "clean_smooth_fixed"),
        ("N200__bon_is_smooth", "smc_only"),
        ("N200__bon_arg_smooth", "N200__bon_is_smooth"),
        ("N200__bon_arg_smooth", "N200__unguided"),
        # Steered vs unguided
        ("hard_baseline", "unguided"),
        ("smc_only", "unguided"),
        ("clean_smooth_fixed", "unguided"),
    ]

    for split_name, split_idxs in (
        ("ALL", idxs),
        ("ID", [i for i in idxs if not meta[i]["is_ood"]]),
        ("OOD", [i for i in idxs if meta[i]["is_ood"]]),
    ):
        summary["paired_tests"][split_name] = {}
        for metric in test_metrics:
            raw_p = {}
            details = {}
            for ma, mb in pair_specs:
                if ma not in per_method_rows or mb not in per_method_rows:
                    continue
                b = sum(1 for i in split_idxs if per_method_rows[ma][i][metric] and not per_method_rows[mb][i][metric])
                c = sum(1 for i in split_idxs if not per_method_rows[ma][i][metric] and per_method_rows[mb][i][metric])
                n = len(split_idxs)
                diff = round(100.0 * (b - c) / n, 2)
                p = mcnemar_p(b, c)
                pk = f"{ma}__vs__{mb}"
                raw_p[pk] = p
                details[pk] = {"diff_pt": diff, "b": b, "c": c, "p_raw": round(p, 6)}
            holm = holm_bonferroni(raw_p)
            for pk in details:
                details[pk]["p_holm"] = holm[pk]
            summary["paired_tests"][split_name][metric] = details

        # Paired two-sided Wilcoxon signed-rank tests for continuous oracle-free metrics
        cont_metrics = []
        if has_rxnm:
            cont_metrics.append("rxnm_conf")
        if has_rdkit:
            cont_metrics.extend(["sa_max", "delta_sa", "mw_ratio"])
        for cmet in cont_metrics:
            raw_p = {}
            details = {}
            for ma, mb in pair_specs:
                if ma not in per_method_rows or mb not in per_method_rows:
                    continue
                diffs = []
                for i in split_idxs:
                    va = per_method_rows[ma][i].get(cmet)
                    vb = per_method_rows[mb][i].get(cmet)
                    if va is not None and vb is not None:
                        diffs.append(float(va) - float(vb))
                nz = [d for d in diffs if abs(d) > 1e-12]
                if len(nz) >= 5:
                    try:
                        p = float(wilcoxon(nz, alternative="two-sided").pvalue)
                    except Exception:
                        p = 1.0
                else:
                    p = 1.0
                pk = f"{ma}__vs__{mb}"
                raw_p[pk] = p
                details[pk] = {
                    "mean_diff": round(float(np.mean(diffs)), 4) if diffs else 0.0,
                    "n_nonzero": len(nz),
                    "p_raw": round(p, 6),
                }
            holm = holm_bonferroni(raw_p)
            for pk in details:
                details[pk]["p_holm"] = holm[pk]
            summary["paired_tests"][split_name][f"wilcoxon_{cmet}"] = details

    # Cross-oracle agreement (Cohen's kappa) on pooled 512 x Round12 methods
    ho_ref = load_infamily_and_heldout()
    shared_methods = [m for m in ("unguided", "hard_baseline", "smc_only", "soft_only", "ours_full") if m in ho_ref]
    if shared_methods and fwd_oracles:
        vecs = defaultdict(list)
        for m in shared_methods:
            for ci in idxs:
                if ci not in ho_ref[m]:
                    continue
                vecs["seed4_1"].append(ho_ref[m][ci]["s4_1"])
                vecs["het6L_1"].append(ho_ref[m][ci]["h6_1"])
                vecs["seed4_5"].append(ho_ref[m][ci]["s4_5"])
                vecs["het6L_5"].append(ho_ref[m][ci]["h6_5"])
                for oname in fwd_oracles:
                    vecs[f"{oname}_1"].append(per_method_rows[m][ci][f"{oname}_1"])
                    vecs[f"{oname}_5"].append(per_method_rows[m][ci][f"{oname}_5"])
                if has_rxnm:
                    vecs["rxnm_ge70"].append(per_method_rows[m][ci]["rxnm_ge70"])
        vkeys = list(vecs.keys())
        kappa_mat = {}
        for k1 in vkeys:
            kappa_mat[k1] = {k2: cohens_kappa(vecs[k1], vecs[k2]) for k2 in vkeys}
        summary["cross_oracle_agreement"] = {
            "n_pooled": len(vecs[vkeys[0]]),
            "pooled_methods": shared_methods,
            "cohens_kappa": kappa_mat,
        }

    out_json = OUT / "round15_phase_a2_external_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[aggregate] saved summary -> {out_json}", flush=True)

    # Pretty console table for main methods
    print("\n=== PHASE A2 EXTERNAL VALIDATION MAIN TABLE (ALL n=512) ===", flush=True)
    for k in main_order:
        if k not in summary["methods"]:
            continue
        s = summary["methods"][k]["ALL"]
        so = summary["methods"][k]["OOD"]
        parts = [f"{k:24s} | E1={s['e1']:5.2f}"]
        for oname in fwd_oracles:
            parts.append(f"{oname}={s[oname+'_5']:5.2f}/{s[oname+'_1']:5.2f} (OOD {so[oname+'_5']:5.2f}/{so[oname+'_1']:5.2f})")
        if has_rxnm:
            parts.append(f"RXNM={s['rxnm_mean']:.4f}(>=.7:{s['rxnm_ge70']:5.2f}%)")
        if has_rdkit:
            parts.append(f"HC={s['heavy_conserved']:5.2f}% CC={s['carbon_conserved']:5.2f}% SA={s['sa_max_mean']} dSA={s['delta_sa_mean']}")
        print(" | ".join(parts), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--validators",
        default="all_ready",
        help="Comma-separated subset of: rdkit,rxnmapper,rt5_ord,rt5_mit,gt4sd or 'all_ready'",
    )
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--smoke_gold", type=int, default=0)
    ap.add_argument("--skip_agg", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta, methods, unique_smis, unique_pairs = collect_all_eval_sets()
    print(
        f"[init] loaded {len(methods)} methods x {len(meta)} products | "
        f"{len(unique_smis)} unique SMILES | {len(unique_pairs)} unique (product, smiles) pairs",
        flush=True,
    )

    if args.validators == "all_ready":
        req = ["rdkit", "rxnmapper"]
        for name, mdir in MODEL_PATHS.items():
            if (mdir / "config.json").exists():
                req.append(name)
    else:
        req = [v.strip() for v in args.validators.split(",") if v.strip()]
    print(f"[init] requested validators: {req}", flush=True)

    # Optional smoke test on gold USPTO-50k reactions
    if args.smoke_gold > 0:
        idxs = sorted(meta.keys())[: args.smoke_gold]
        smoke_pairs = [(meta[i]["product"], meta[i]["true_reactants"]) for i in idxs]
        for v in req:
            if v in MODEL_PATHS:
                run_hf_seq2seq(v, [], batch_size=min(args.batch_size, 16), num_beams=5, smoke_pairs=smoke_pairs)
        print(f"SMOKE_DONE elapsed={time.time()-t_all:.1f}s", flush=True)
        return

    # Run requested validators
    if "rdkit" in req:
        run_rdkit_chem(unique_pairs)
    if "rxnmapper" in req:
        run_rxnmapper(unique_pairs, batch_size=32)
    for v in ("rt5_ord", "rt5_mit", "gt4sd"):
        if v in req:
            run_hf_seq2seq(v, unique_smis, batch_size=args.batch_size, num_beams=5)

    # Load ALL existing caches on disk for unified aggregation
    if not args.skip_agg:
        caches = {}
        for cname, fname in (
            ("rdkit", "rdkit_chem.json"),
            ("rxnmapper", "rxnmapper.json"),
            ("rt5_ord", "rt5_ord.json"),
            ("rt5_mit", "rt5_mit.json"),
            ("gt4sd", "gt4sd.json"),
        ):
            p = CACHE_DIR / fname
            if p.exists():
                caches[cname] = load_cache(p)
        aggregate_all(meta, methods, caches)

    print(f"\nPHASE_A2_DONE elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
