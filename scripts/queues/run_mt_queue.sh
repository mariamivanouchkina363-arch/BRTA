#!/usr/bin/env bash
# Train 3-seed Molecular Transformer forward oracle (Weak-50k: s1, s2, s3) on graph-path USPTO-50k.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_MT_MODELS_DIR="${BRTA_MT_MODELS_DIR:-$BRTA_ROOT/mt_forward/models}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

DATA_DIR="${DATA_DIR:-$BRTA_ROOT/mt_forward/data_graphpath_aligned}"
EPOCHS="${EPOCHS:-240}"
mkdir -p "$BRTA_OUTPUT_DIR" "$BRTA_MT_MODELS_DIR" "$RETRO_WORKSPACE/models"

echo "=== Training Weak-50k 4L MT seeds 1..3 (epochs=$EPOCHS) ==="
$PY -u "$BRTA_ROOT/mt_forward/train.py" --seed 1 --depth 4 --epochs "$EPOCHS" \
    --data_dir "$DATA_DIR" --model_dir "$BRTA_MT_MODELS_DIR" --run_name noaug240_graphpath_seed1 \
    > "$BRTA_OUTPUT_DIR/logs_mt_graphpath_seed1.log" 2>&1

$PY -u "$BRTA_ROOT/mt_forward/train.py" --seed 2 --depth 4 --epochs "$EPOCHS" \
    --data_dir "$DATA_DIR" --model_dir "$BRTA_MT_MODELS_DIR" --run_name graphpath_seed2 \
    > "$BRTA_OUTPUT_DIR/logs_mt_graphpath_seed2.log" 2>&1

$PY -u "$BRTA_ROOT/mt_forward/train.py" --seed 3 --depth 4 --epochs "$EPOCHS" \
    --data_dir "$DATA_DIR" --model_dir "$BRTA_MT_MODELS_DIR" --run_name graphpath_seed3 \
    > "$BRTA_OUTPUT_DIR/logs_mt_graphpath_seed3.log" 2>&1

ln -sf "$BRTA_MT_MODELS_DIR/mt_noaug240_graphpath_seed1_best.pt" "$RETRO_WORKSPACE/models/mol_former.pt"
echo "=== MT Weak-50k 3-seed training complete ==="
