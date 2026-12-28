#!/usr/bin/env bash
# Train same-split held-out forward oracles (4L seed4 + 6L Pre-LN het6L) and run Round 12 eval.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_MT_MODELS_DIR="${BRTA_MT_MODELS_DIR:-$BRTA_ROOT/mt_forward/models}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
DATA="$BRTA_ROOT/mt_forward/data_graphpath_aligned"
MODS="$BRTA_MT_MODELS_DIR"
TRAIN="$BRTA_ROOT/mt_forward/train.py"
EVAL="$BRTA_ROOT/scripts/round12_heldout_eval.py"
mkdir -p "$OUT" "$MODS"

DONE_ALL="$OUT/.heldout_all_done"
[ -f "$DONE_ALL" ] && exit 0

exec 9>"$OUT/.heldout_oracles.lock"
flock -n 9 || exit 0

echo "=== Held-out oracle queue start at $(date -u) ==="

if [ ! -f "$OUT/.done_heldout_seed4" ]; then
    echo "[Stage 1] Training mt_graphpath_seed4 (4L, seed=4, 240ep)"
    $PY -u "$TRAIN" \
        --seed 4 --depth 4 --epochs 240 \
        --data_dir "$DATA" --model_dir "$MODS" \
        --run_name graphpath_seed4 \
        >> "$OUT/logs_round12_seed4_train.log" 2>&1
    [ -f "$MODS/mt_graphpath_seed4_best.pt" ] || { echo "ERROR: seed4 checkpoint missing" >&2; exit 1; }
    touch "$OUT/.done_heldout_seed4"
fi

if [ ! -f "$OUT/.done_heldout_het6L" ]; then
    echo "[Stage 2] Training mt_graphpath_het6L_seed11 (6L Pre-LN, seed=11, 240ep)"
    $PY -u "$TRAIN" \
        --seed 11 --depth 6 --epochs 240 \
        --data_dir "$DATA" --model_dir "$MODS" \
        --run_name graphpath_het6L_seed11 \
        >> "$OUT/logs_round12_het6L_train.log" 2>&1
    [ -f "$MODS/mt_graphpath_het6L_seed11_best.pt" ] || { echo "ERROR: het6L checkpoint missing" >&2; exit 1; }
    touch "$OUT/.done_heldout_het6L"
fi

if [ ! -f "$OUT/.done_heldout_eval" ]; then
    echo "[Stage 3] Running round12_heldout_eval.py"
    $PY -u "$EVAL" >> "$OUT/logs_round12_heldout_eval.log" 2>&1
    touch "$OUT/.done_heldout_eval"
fi

touch "$DONE_ALL"
echo "=== Held-out oracle queue complete at $(date -u) ==="
