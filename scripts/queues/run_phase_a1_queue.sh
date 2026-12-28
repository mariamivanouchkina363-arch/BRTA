#!/usr/bin/env bash
# Phase A1 queue: KV-cached smooth-rank FK-SMC variants + Equal-NFE N=200 terminal scaling.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
RUN_UT="$BRTA_ROOT/scripts/round14_ut_smooth_steering.py"
EVAL="$BRTA_ROOT/scripts/round13_clean_eval.py"
RUN_BON="$BRTA_ROOT/scripts/round14_bon200_scaling.py"
mkdir -p "$OUT"

DONE_ALL="$OUT/.phase_a1_all_done"
[ -f "$DONE_ALL" ] && exit 0

exec 9>"$OUT/.phase_a1.lock"
flock -n 9 || exit 0

echo "=== Phase A1 queue start at $(date -u) ==="

if [ ! -f "$OUT/.done_a1_ut_smooth" ]; then
    echo "[Stage 1] clean_ut_smooth_diff (lmbda=2.5, kappa=6.0, ess_tau=0.55)"
    $PY -u "$RUN_UT" \
        --variant clean_ut_smooth_diff \
        --rank_weights 1.0,0.80,0.65,0.55,0.45 \
        --lmbda 2.5 --kappa 6.0 --ess_tau 0.55 \
        --limit 512 \
        --out "$OUT/round14_clean_ut_smooth_diff.jsonl" \
        --resume \
        >> "$OUT/logs_round14_ut_smooth_diff.log" 2>&1
    N1=$(grep -c . "$OUT/round14_clean_ut_smooth_diff.jsonl" || echo 0)
    if [ "$N1" -ge 512 ]; then
        $PY -u "$EVAL" \
            --jsonl "$OUT/round14_clean_ut_smooth_diff.jsonl" \
            --variant clean_ut_smooth_diff \
            --out_summary "$OUT/round14_clean_ut_smooth_diff_summary.json" \
            > "$OUT/logs_round14_ut_smooth_eval.log" 2>&1
        touch "$OUT/.done_a1_ut_smooth"
    fi
fi

if [ ! -f "$OUT/.done_a1_smooth_fixed" ]; then
    echo "[Stage 2] clean_smooth_fixed (lmbda=2.0, kappa=0.0, ess_tau=0.55)"
    $PY -u "$RUN_UT" \
        --variant clean_smooth_fixed \
        --rank_weights 1.0,0.80,0.65,0.55,0.45 \
        --lmbda 2.0 --kappa 0.0 --ess_tau 0.55 \
        --limit 512 \
        --out "$OUT/round14_clean_smooth_fixed.jsonl" \
        --resume \
        >> "$OUT/logs_round14_smooth_fixed.log" 2>&1
    N2=$(grep -c . "$OUT/round14_clean_smooth_fixed.jsonl" || echo 0)
    if [ "$N2" -ge 512 ]; then
        $PY -u "$EVAL" \
            --jsonl "$OUT/round14_clean_smooth_fixed.jsonl" \
            --variant clean_smooth_fixed \
            --out_summary "$OUT/round14_clean_smooth_fixed_summary.json" \
            > "$OUT/logs_round14_smooth_fixed_eval.log" 2>&1
        touch "$OUT/.done_a1_smooth_fixed"
    fi
fi

if [ ! -f "$OUT/.done_a1_bon200" ]; then
    echo "[Stage 3] Equal-NFE Best-of-200 terminal scaling (512 x 200)"
    $PY -u "$RUN_BON" --limit 512 >> "$OUT/logs_round14_bon200.log" 2>&1
    if [ -f "$OUT/round14_bon200_scaling_summary.json" ]; then
        touch "$OUT/.done_a1_bon200"
    fi
fi

if [ -f "$OUT/.done_a1_ut_smooth" ] && [ -f "$OUT/.done_a1_smooth_fixed" ] && [ -f "$OUT/.done_a1_bon200" ]; then
    touch "$DONE_ALL"
    echo "=== Phase A1 queue complete at $(date -u) ==="
fi
