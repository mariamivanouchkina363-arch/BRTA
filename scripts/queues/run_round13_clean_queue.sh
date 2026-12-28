#!/usr/bin/env bash
# Round 13 KV-cached clean FK-SMC steering (clean_mrr_diff) and held-out evaluation.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
RUN="$BRTA_ROOT/scripts/round13_clean_steering.py"
EVAL="$BRTA_ROOT/scripts/round13_clean_eval.py"
JSONL="$OUT/round13_clean_mrr_diff.jsonl"
mkdir -p "$OUT"

DONE="$OUT/.round13_clean_all_done"
[ -f "$DONE" ] && exit 0

exec 9>"$OUT/.round13_clean.lock"
flock -n 9 || exit 0

echo "=== Round 13 clean steering start at $(date -u) ==="
$PY -u "$RUN" \
    --variant clean_mrr_diff \
    --potential diff \
    --ess_tau 0.5 \
    --lmbda 3.0 \
    --limit 512 \
    --out "$JSONL" \
    --resume \
    >> "$OUT/logs_round13_clean_mrr_diff.log" 2>&1

N=$(grep -c . "$JSONL" || echo 0)
if [ "$N" -ge 512 ]; then
    $PY -u "$EVAL" \
        --jsonl "$JSONL" \
        --variant clean_mrr_diff \
        --out_summary "$OUT/round13_clean_mrr_diff_summary.json" \
        > "$OUT/logs_round13_clean_eval.log" 2>&1
    touch "$DONE"
    echo "=== Round 13 clean steering complete at $(date -u) ==="
fi
