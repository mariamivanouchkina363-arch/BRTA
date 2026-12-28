#!/usr/bin/env bash
# Round 11 formal FK-SMC steering queue (soft_only, smc_only, hard_baseline, ours_full).
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
SRC="$BRTA_ROOT/scripts/round11_formal_steering.py"
mkdir -p "$OUT"

DONE_MARKER="$OUT/.round11_all_done"
[ -f "$DONE_MARKER" ] && exit 0

exec 9>"$OUT/.round11.lock"
flock -n 9 || exit 0

echo "=== Round 11 steering queue start at $(date -u) ==="
for variant in hard_baseline smc_only soft_only ours_full; do
    echo "Running variant=$variant"
    $PY -u "$SRC" --variant "$variant" \
        --out "$OUT/round11_formal_${variant}.jsonl" --resume \
        >> "$OUT/logs_round11_formal_${variant}.log" 2>&1
done

touch "$DONE_MARKER"
echo "=== Round 11 steering queue complete at $(date -u) ==="
