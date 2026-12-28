#!/usr/bin/env bash
# Graph-path alignment data build, seed1 training, and representation-gap verification.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export RETRO_WANDB_ENABLE=False
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_MT_MODELS_DIR="${BRTA_MT_MODELS_DIR:-$BRTA_ROOT/mt_forward/models}"
export PYTHONPATH="$BRTA_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

mkdir -p "$BRTA_OUTPUT_DIR" "$BRTA_MT_MODELS_DIR"

echo "[1/5] Build graph-path aligned USPTO-50k dataset"
$PY -u "$BRTA_ROOT/scripts/verify_cpu4_graphpath_data.py"

echo "[2/5] Train graph-path aligned 4L MT seed1 (240 epochs)"
$PY -u "$BRTA_ROOT/mt_forward/train.py" \
    --seed 1 --depth 4 --epochs 240 \
    --data_dir "$BRTA_ROOT/mt_forward/data_graphpath_aligned" \
    --model_dir "$BRTA_MT_MODELS_DIR" \
    --run_name noaug240_graphpath_seed1 \
    > "$BRTA_OUTPUT_DIR/logs_graphpath_seed1_train.log" 2>&1

CKPT="$BRTA_MT_MODELS_DIR/mt_noaug240_graphpath_seed1_best.pt"
if [ ! -f "$CKPT" ]; then
    echo "ERROR: expected checkpoint missing: $CKPT" >&2
    exit 1
fi

echo "[3/5] Gold-input full USPTO-50k test beam=5 evaluation"
$PY -u "$BRTA_ROOT/scripts/verify_mt_gold_beam.py" \
    --ckpt "$CKPT" \
    --csv "$BRTA_ROOT/mt_forward/data_rsf_aligned/uspto50k_test.csv" \
    --out "$BRTA_OUTPUT_DIR/graphpath_gold_test5007_beam5.jsonl" \
    --batch_size 32 > "$BRTA_OUTPUT_DIR/logs_graphpath_gold.log" 2>&1

echo "[4/5] Graph-gold round-trip evaluation (5,007 reactions)"
$PY -u "$BRTA_ROOT/scripts/verify_step2_graph_gold.py" \
    --ckpt "$CKPT" \
    --out "$BRTA_OUTPUT_DIR/graphpath_graph_gold_roundtrip.jsonl" \
    --batch_size 32 > "$BRTA_OUTPUT_DIR/logs_graphpath_graph_gold.log" 2>&1

echo "[5/5] Identity & exact-RT verification on pilot samples (if present)"
SAMPLES="$BRTA_OUTPUT_DIR/rpf_ep300_random128_n50.jsonl"
if [ -f "$SAMPLES" ]; then
    $PY -u "$BRTA_ROOT/scripts/verify_step1_identity.py" \
        --samples "$SAMPLES" \
        --gold_beam "$BRTA_OUTPUT_DIR/graphpath_gold_test5007_beam5.jsonl" \
        --ckpt "$CKPT" --out "$BRTA_OUTPUT_DIR/graphpath_identity.jsonl" \
        --batch_size 32 > "$BRTA_OUTPUT_DIR/logs_graphpath_identity.log" 2>&1

    $PY -u "$BRTA_ROOT/scripts/verify_step4_exact_rt.py" \
        --samples "$SAMPLES" \
        --ckpt "$CKPT" --out "$BRTA_OUTPUT_DIR/graphpath_exact_rt_all6400.jsonl" \
        --batch_size 64 > "$BRTA_OUTPUT_DIR/logs_graphpath_exact_rt.log" 2>&1

    $PY -u "$BRTA_ROOT/scripts/verify_cpu3_stereo_exact_rt.py" \
        --samples "$SAMPLES" \
        --input "$BRTA_OUTPUT_DIR/graphpath_exact_rt_all6400.jsonl" \
        --out "$BRTA_OUTPUT_DIR/graphpath_exact_rt_nostereo_all6400.jsonl" \
        > "$BRTA_OUTPUT_DIR/logs_graphpath_exact_rt_nostereo.log" 2>&1
fi

echo "=== Graph-path queue complete ==="
