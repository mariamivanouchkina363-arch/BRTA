"""Held-out external oracle evaluation for Round 11 (512 products x 13 methods)
and full 5,007 USPTO-50k graph-converted gold benchmark.

Evaluates two completely held-out forward oracles never used during steering or BoN selection:
  - seed4: same 4+4L architecture, independent random seed=4
  - het6L: heterogeneous 6+6L Transformer architecture, seed=11

Reuses the exact KV-cached beam_search_fast (with per-model 32-sample equivalence self-test).
Writes ONLY new files under $BRTA_OUTPUT_DIR/:
  - round12_heldout_gold5007_summary.json
  - round12_heldout_eval_per_sample.jsonl
  - round12_heldout_eval_summary.json
"""
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from mt_forward.smi_utils import canonical, canonical_lenient  # noqa: E402
from mt_forward.translate import MTWrapper, load_mt  # noqa: E402
from round11_unguided512_and_bon import (  # noqa: E402
    select_freq_top1,
    to_mt_input,
    translate_batch_fast,
    verify_fast_equivalence,
)
from round11_final_analysis import mcnemar_p, rerank_terminal  # noqa: E402

OUT = Path(os.environ.get("BRTA_OUTPUT_DIR", str(_REPO_ROOT / "outputs")))
MODS = Path(os.environ.get("BRTA_MT_MODELS_DIR", str(_REPO_ROOT / "mt_forward" / "models")))
HELDOUT = {
    "seed4": str(MODS / "mt_graphpath_seed4_best.pt"),
    "het6L": str(MODS / "mt_graphpath_het6L_seed11_best.pt"),
}
VARIANTS = ("ours_full", "soft_only", "smc_only", "hard_baseline")


def unique_clean(raw, fn):
    out = []
    for text in raw:
        c = fn(text) if text else None
        if c is not None and c not in out:
            out.append(c)
    return out


def eval_gold_5007(wrappers):
    """Evaluate held-out models on exact same 5,007 graph-converted gold test inputs as seed1/2/3."""
    ref_gold = OUT / "round10_seed3_graph_gold_roundtrip.jsonl"
    if not ref_gold.exists():
        print("[gold5007] reference file missing, skipping gold5007", flush=True)
        return {}
    rows = [json.loads(l) for l in ref_gold.read_text().splitlines() if l.strip()]
    assert len(rows) == 5007, f"expected 5007 gold rows, got {len(rows)}"
    unique_in = sorted({r["mt_input"] for r in rows}, key=lambda s: (len(s), s))
    print(f"[gold5007] 5007 rows ({len(unique_in)} unique inputs)", flush=True)

    gold_summary = {}
    for name, w in wrappers.items():
        t0 = time.time()
        raw_preds = translate_batch_fast(w, unique_in, n_best=5, beam_size=5, batch_size=256, max_len=220)
        pred_map = dict(zip(unique_in, raw_preds))
        hits = {1: 0, 3: 0, 5: 0}
        shits = {1: 0, 3: 0, 5: 0}
        for r in rows:
            raw = pred_map[r["mt_input"]]
            cands_l = unique_clean(raw, canonical_lenient)
            cands_s = unique_clean(raw, canonical)
            tl = r["target_lenient"]
            ts = r["target_strict"]
            for k in (1, 3, 5):
                if tl is not None and tl in cands_l[:k]:
                    hits[k] += 1
                if ts is not None and ts in cands_s[:k]:
                    shits[k] += 1
        gold_summary[name] = {
            "n": 5007,
            "ckpt": HELDOUT[name],
            "ckpt_sha256": hashlib.sha256(Path(HELDOUT[name]).read_bytes()).hexdigest()[:16],
            "top1_lenient": round(100.0 * hits[1] / 5007, 2),
            "top3_lenient": round(100.0 * hits[3] / 5007, 2),
            "top5_lenient": round(100.0 * hits[5] / 5007, 2),
            "top1_strict": round(100.0 * shits[1] / 5007, 2),
            "top3_strict": round(100.0 * shits[3] / 5007, 2),
            "top5_strict": round(100.0 * shits[5] / 5007, 2),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[gold5007] {name}: {gold_summary[name]}", flush=True)
    (OUT / "round12_heldout_gold5007_summary.json").write_text(json.dumps(gold_summary, indent=2))
    return gold_summary


def collect_13_methods():
    """Collect selected top-1 SMILES + stored 3-seed hits + metadata for all 13 methods on 512 products."""
    reeval = {v: {} for v in VARIANTS}
    for l in (OUT / "round11_selected_top1_fwdtop1_reeval.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            reeval[r["variant"]][r["cache_index"]] = r

    selected = {}
    meta = {}

    for v in VARIANTS:
        selected[v] = {}
        for l in (OUT / f"round11_formal_{v}.jsonl").read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            ci = r["cache_index"]
            meta[ci] = {
                "is_ood": bool(r["is_ood"]),
                "product": r["product"],
                "tgt": canonical_lenient(r["product"]),
                "true_reactants": r["true_reactants"],
            }
            top, ranked = select_freq_top1(r["candidates"])
            re = reeval[v][ci]
            selected[v][ci] = {
                "smiles": top["smiles"] if top else None,
                "e1": r["true_reactants"] in ranked[:1],
                "s123_top5": (top.get("per_seed_hit") or {}) if top else {},
                "s123_top1": re["per_seed_hit_top1"],
            }

    ung_rows = [
        json.loads(l)
        for l in (OUT / "round11_unguided512_3seed_scored.jsonl").read_text().splitlines()
        if l.strip()
    ]
    r_hard_s1 = lambda c: 1.0 if (c.get("per_seed_hit_top1") or {}).get("s1") else 0.0
    r_soft_alpha = lambda c: float(c.get("reward_3seed_mean", 0.0))
    r_soft_ab = lambda c: float(c.get("reward_3seed_mean", 0.0)) + 0.5 * (1.0 - float(c.get("reward_3seed_var", 0.0)))
    r_ours_abg = lambda c: r_soft_ab(c) + 0.3 * float(c.get("tanimoto_s1_top5", 0.0))

    bon_specs = [
        ("bon50_is_hard_s1", r_hard_s1, "is", 2.0),
        ("bon50_is_soft_alpha", r_soft_alpha, "is", 2.0),
        ("bon50_is_soft_ab", r_soft_ab, "is", 2.0),
        ("bon50_is_ours_abg", r_ours_abg, "is", 2.0),
        ("bon50_arg_hard_s1", r_hard_s1, "argmax", 2.0),
        ("bon50_arg_soft_alpha", r_soft_alpha, "argmax", 2.0),
        ("bon50_arg_soft_ab", r_soft_ab, "argmax", 2.0),
        ("bon50_arg_ours_abg", r_ours_abg, "argmax", 2.0),
    ]

    selected["unguided"] = {}
    for bname, _, _, _ in bon_specs:
        selected[bname] = {}

    for r in ung_rows:
        ci = r["cache_index"]
        top, ranked = select_freq_top1(r["candidates"])
        selected["unguided"][ci] = {
            "smiles": top["smiles"] if top else None,
            "e1": r["true_reactants"] in ranked[:1],
            "s123_top5": (top.get("per_seed_hit") or {}) if top else {},
            "s123_top1": (top.get("per_seed_hit_top1") or {}) if top else {},
        }
        for bname, rfn, mode, lam in bon_specs:
            btop, branked = rerank_terminal(r["candidates"], rfn, mode=mode, lam=lam)
            selected[bname][ci] = {
                "smiles": btop["smiles"] if btop else None,
                "e1": r["true_reactants"] in branked[:1],
                "s123_top5": (btop.get("per_seed_hit") or {}) if btop else {},
                "s123_top1": (btop.get("per_seed_hit_top1") or {}) if btop else {},
            }

    return selected, meta


def main():
    t_all = time.time()
    wrappers = {}
    for name, ckpt in HELDOUT.items():
        m, voc = load_mt(ckpt, "cuda")
        wrappers[name] = MTWrapper(m, voc, "cuda")
        print(f"Loaded held-out oracle {name} from {ckpt}", flush=True)

    selected, meta = collect_13_methods()
    idxs = sorted(meta.keys())
    assert len(idxs) == 512

    unique_mt = sorted(
        {
            to_mt_input(rec["smiles"])
            for mdict in selected.values()
            for rec in mdict.values()
            if rec.get("smiles")
        },
        key=lambda s: (len(s), s),
    )
    print(f"[heldout512] {len(selected)} methods x 512 -> {len(unique_mt)} unique selected SMILES", flush=True)

    # Verify fast KV-cached equivalence on BOTH 4-layer seed4 and 6-layer het6L!
    for name, w in wrappers.items():
        print(f"Running equivalence self-test for {name}...", flush=True)
        verify_fast_equivalence(w, unique_mt)

    # 1) Full 5,007 graph-converted gold benchmark
    gold_summary = eval_gold_5007(wrappers)

    # 2) Translate unique selected top-1 SMILES for 512 x 13 methods
    canon_preds = {}
    for name, w in wrappers.items():
        t0 = time.time()
        raw_preds = translate_batch_fast(w, unique_mt, n_best=5, beam_size=5, batch_size=256, max_len=220)
        canon_preds[name] = {
            inp: [canonical_lenient(x) for x in topk[:5]]
            for inp, topk in zip(unique_mt, raw_preds)
        }
        print(f"[heldout512] {name}: translated {len(unique_mt)} unique SMILES in {time.time() - t0:.1f}s", flush=True)

    # 3) Score every method on every product
    D = {}
    per_sample_out = OUT / "round12_heldout_eval_per_sample.jsonl"
    with per_sample_out.open("w") as fout:
        for mname, mdict in selected.items():
            D[mname] = {}
            for ci in idxs:
                rec = mdict[ci]
                tgt = meta[ci]["tgt"]
                smi = rec["smiles"]
                if not smi or tgt is None:
                    s4_5 = s4_1 = h6_5 = h6_1 = False
                else:
                    mt_in = to_mt_input(smi)
                    cp4 = canon_preds["seed4"][mt_in]
                    cp6 = canon_preds["het6L"][mt_in]
                    s4_5 = tgt in cp4
                    s4_1 = len(cp4) > 0 and cp4[0] == tgt
                    h6_5 = tgt in cp6
                    h6_1 = len(cp6) > 0 and cp6[0] == tgt
                s123_5 = rec["s123_top5"]
                s123_1 = rec["s123_top1"]
                v5_all5 = (
                    int(bool(s123_5.get("s1")))
                    + int(bool(s123_5.get("s2")))
                    + int(bool(s123_5.get("s3")))
                    + int(s4_5)
                    + int(h6_5)
                ) >= 3
                v1_all5 = (
                    int(bool(s123_1.get("s1")))
                    + int(bool(s123_1.get("s2")))
                    + int(bool(s123_1.get("s3")))
                    + int(s4_1)
                    + int(h6_1)
                ) >= 3
                row = {
                    "method": mname,
                    "cache_index": ci,
                    "is_ood": meta[ci]["is_ood"],
                    "e1": rec["e1"],
                    "s4_5": s4_5, "h6_5": h6_5,
                    "both_ho_5": s4_5 and h6_5,
                    "any_ho_5": s4_5 or h6_5,
                    "vote5_5": v5_all5,
                    "s4_1": s4_1, "h6_1": h6_1,
                    "both_ho_1": s4_1 and h6_1,
                    "any_ho_1": s4_1 or h6_1,
                    "vote5_1": v1_all5,
                }
                D[mname][ci] = row
                fout.write(json.dumps(row) + "\n")

    def summarize(rows):
        n = len(rows)
        pct = lambda k: round(100.0 * sum(r[k] for r in rows) / n, 2)
        return {
            "n": n,
            "s4_5": pct("s4_5"), "h6_5": pct("h6_5"),
            "ho_mean_5": round(0.5 * (pct("s4_5") + pct("h6_5")), 2),
            "both_ho_5": pct("both_ho_5"), "vote5_5": pct("vote5_5"),
            "s4_1": pct("s4_1"), "h6_1": pct("h6_1"),
            "ho_mean_1": round(0.5 * (pct("s4_1") + pct("h6_1")), 2),
            "both_ho_1": pct("both_ho_1"), "vote5_1": pct("vote5_1"),
            "e1": pct("e1"),
        }

    order = [
        "unguided",
        "bon50_is_hard_s1", "bon50_is_soft_alpha", "bon50_is_soft_ab", "bon50_is_ours_abg",
        "bon50_arg_hard_s1", "bon50_arg_soft_alpha", "bon50_arg_soft_ab", "bon50_arg_ours_abg",
        "hard_baseline", "smc_only", "soft_only", "ours_full",
    ]

    summary = {"gold5007": gold_summary, "methods": {}, "paired": {}}
    print("\n=== HELD-OUT EXTERNAL ORACLE RESULTS (n=512: 439 ID + 73 OOD) ===")
    for mname in order:
        xs = [D[mname][i] for i in idxs]
        s_all = summarize(xs)
        s_id = summarize([x for x in xs if not x["is_ood"]])
        s_ood = summarize([x for x in xs if x["is_ood"]])
        summary["methods"][mname] = {"ALL": s_all, "ID": s_id, "OOD": s_ood}
        print(
            f"{mname:22s} | HO-RT5: s4={s_all['s4_5']:5.2f} h6={s_all['h6_5']:5.2f} both={s_all['both_ho_5']:5.2f} "
            f"(OOD s4={s_ood['s4_5']:5.2f} h6={s_ood['h6_5']:5.2f}) "
            f"| HO-RT1: s4={s_all['s4_1']:5.2f} h6={s_all['h6_1']:5.2f} both={s_all['both_ho_1']:5.2f} "
            f"| E1={s_all['e1']:5.2f}"
        )

    pairs = [
        ("soft_only", "hard_baseline"),
        ("ours_full", "hard_baseline"),
        ("smc_only", "hard_baseline"),
        ("soft_only", "ours_full"),
        ("soft_only", "smc_only"),
        ("ours_full", "smc_only"),
        ("soft_only", "unguided"),
        ("ours_full", "unguided"),
        ("hard_baseline", "unguided"),
        ("smc_only", "unguided"),
        ("soft_only", "bon50_is_soft_alpha"),
        ("soft_only", "bon50_arg_soft_alpha"),
        ("ours_full", "bon50_is_ours_abg"),
        ("hard_baseline", "bon50_is_hard_s1"),
        ("bon50_is_soft_alpha", "bon50_is_hard_s1"),
        ("bon50_arg_soft_alpha", "bon50_arg_hard_s1"),
    ]
    keys = ("s4_5", "h6_5", "both_ho_5", "s4_1", "h6_1", "both_ho_1", "vote5_5", "vote5_1")
    print("\n=== HELD-OUT PAIRED MCNEMAR TESTS ===")
    for a, b in pairs:
        res = {}
        for sp, sub in (
            ("ALL", idxs),
            ("ID", [i for i in idxs if not D[a][i]["is_ood"]]),
            ("OOD", [i for i in idxs if D[a][i]["is_ood"]]),
        ):
            res[sp] = {"n": len(sub)}
            for k in keys:
                wa = sum(D[a][i][k] and not D[b][i][k] for i in sub)
                wb = sum(D[b][i][k] and not D[a][i][k] for i in sub)
                diff = 100.0 * (sum(D[a][i][k] for i in sub) - sum(D[b][i][k] for i in sub)) / len(sub)
                res[sp][k] = {"diff_pt": round(diff, 2), "a_only": wa, "b_only": wb, "p": mcnemar_p(wa, wb)}
        summary["paired"][f"{a}_vs_{b}"] = res
        r_all = res["ALL"]
        r_ood = res["OOD"]
        print(
            f"{a:20s} - {b:20s} | ALL s4_5={r_all['s4_5']['diff_pt']:+5.2f}(p={r_all['s4_5']['p']:.3g}) "
            f"h6_5={r_all['h6_5']['diff_pt']:+5.2f}(p={r_all['h6_5']['p']:.3g}) "
            f"s4_1={r_all['s4_1']['diff_pt']:+5.2f}(p={r_all['s4_1']['p']:.3g}) "
            f"h6_1={r_all['h6_1']['diff_pt']:+5.2f}(p={r_all['h6_1']['p']:.3g}) "
            f"| OOD s4_5={r_ood['s4_5']['diff_pt']:+5.2f} h6_5={r_ood['h6_5']['diff_pt']:+5.2f}"
        )

    out_json = OUT / "round12_heldout_eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nHELDOUT_EVAL_DONE elapsed={time.time() - t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
