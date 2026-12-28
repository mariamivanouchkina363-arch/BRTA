#!/usr/bin/env bash
# Phase B1.2 queue: Cross-backbone Seq2Seq evaluation (GT4SD-512 and ReactionT5v2-512).
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_EXTERNAL_ORACLES_DIR="${BRTA_EXTERNAL_ORACLES_DIR:-$BRTA_ROOT/external_oracles}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
SCRIPT="$BRTA_ROOT/scripts/round18_phase_b1_cross_backbone.py"
mkdir -p "$OUT"

GT4SD_DONE="$OUT/.phase_b1_gt4sd_retro_done"
RT5_DONE="$OUT/.phase_b1_rt5_retro_done"
ALL_DONE="$OUT/.phase_b1_all_done"
LOG="$OUT/logs_phase_b1_cross_backbone.log"
[ -f "$ALL_DONE" ] && exit 0

exec 9>"$OUT/.phase_b1_cb.lock"
flock -n 9 || exit 0

if [ ! -f "$GT4SD_DONE" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting GT4SD-512 (512 x 50)..." | tee -a "$LOG"
    $PY -u "$SCRIPT" --backbone gt4sd_retro --limit 512 --n_samples 50 >> "$LOG" 2>&1
    touch "$GT4SD_DONE"
fi

if [ ! -f "$RT5_DONE" ]; then
    RT5_DIR="$BRTA_EXTERNAL_ORACLES_DIR/ReactionT5v2-retrosynthesis-USPTO_50k"
    if [ -f "$RT5_DIR/model.safetensors" ] || [ -f "$RT5_DIR/pytorch_model.bin" ]; then
        echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting RT5v2-512 (512 x 50)..." | tee -a "$LOG"
        $PY -u "$SCRIPT" --backbone rt5_retro --limit 512 --n_samples 50 >> "$LOG" 2>&1
        touch "$RT5_DONE"
    else
        echo "ERROR: missing ReactionT5v2-retrosynthesis-USPTO_50k weights in $RT5_DIR" >&2
        exit 1
    fi
fi

if [ -f "$GT4SD_DONE" ] && [ -f "$RT5_DONE" ]; then
    touch "$ALL_DONE"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Phase B1.2 complete." | tee -a "$LOG"
fi
