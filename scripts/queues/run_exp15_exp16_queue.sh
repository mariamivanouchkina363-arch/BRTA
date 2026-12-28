#!/usr/bin/env bash
# EXP-15 (3-seed RPF-512, N=200) and EXP-16 (RetroBridge Markov Bridge train + eval) queue.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_EXTERNAL_ORACLES_DIR="${BRTA_EXTERNAL_ORACLES_DIR:-$BRTA_ROOT/external_oracles}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
LOG="$OUT/logs_exp15_exp16_queue.log"
mkdir -p "$OUT"

DONE_15="$OUT/.exp15_rpf_3seed_done"
DONE_16="$OUT/.exp16_retrobridge_done"
DONE_ALL="$OUT/.exp15_exp16_all_done"
[ -f "$DONE_ALL" ] && exit 0

exec 9>"$OUT/.exp15_exp16.lock"
flock -n 9 || exit 0

if [ ! -f "$DONE_15" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === START EXP-15 (RPF-512 3-seed N=200) ===" | tee -a "$LOG"
    $PY -u "$BRTA_ROOT/scripts/round20_exp15_rpf_3seed.py" \
        --limit 512 --seeds 42,1024,2025 --chunk_size 100 >> "$LOG" 2>&1
    touch "$DONE_15"
fi

if [ ! -f "$DONE_16" ]; then
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === START EXP-16 (RetroBridge train + eval) ===" | tee -a "$LOG"
    $PY -u "$BRTA_ROOT/scripts/round21_exp16_retrobridge.py" \
        --epochs 250 --max_epochs 350 --batch_size 64 --limit 512 >> "$LOG" 2>&1
    touch "$DONE_16"
fi

if [ -f "$DONE_15" ] && [ -f "$DONE_16" ]; then
    touch "$DONE_ALL"
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] === EXP-15 & EXP-16 complete ===" | tee -a "$LOG"
fi
