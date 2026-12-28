#!/usr/bin/env bash
# Phase B0 queue: Strong-ORD & dual-source proxy + Identity-Guard + KL-IS phase diagram.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_EXTERNAL_ORACLES_DIR="${BRTA_EXTERNAL_ORACLES_DIR:-$BRTA_ROOT/external_oracles}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
SCRIPT="$BRTA_ROOT/scripts/round16_phase_b0_strong_proxy.py"
mkdir -p "$OUT"

DONE="$OUT/.phase_b0_all_done"
[ -f "$DONE" ] && exit 0

exec 9>"$OUT/.phase_b0.lock"
flock -n 9 || exit 0

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting Phase B0 (Strong-ORD + Dual-Proxy + IG)..."
$PY -u "$SCRIPT" >> "$OUT/logs_phase_b0_queue.log" 2>&1
touch "$DONE"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Phase B0 complete."
