#!/usr/bin/env bash
# Phase B1.1 queue: Full 666/666 Choe unseen-center OOD benchmark (RPF-OOD666, N=200).
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export BRTA_OUTPUT_DIR="${BRTA_OUTPUT_DIR:-$BRTA_ROOT/outputs}"
export BRTA_EXTERNAL_ORACLES_DIR="${BRTA_EXTERNAL_ORACLES_DIR:-$BRTA_ROOT/external_oracles}"
export PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"

OUT="$BRTA_OUTPUT_DIR"
SCRIPT="$BRTA_ROOT/scripts/round17_phase_b1_ood666.py"
mkdir -p "$OUT"

DONE="$OUT/.phase_b1_ood666_done"
[ -f "$DONE" ] && exit 0

exec 9>"$OUT/.phase_b1_ood666.lock"
flock -n 9 || exit 0

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting Phase B1.1 (RPF-OOD666, limit=666)..."
$PY -u "$SCRIPT" --limit 666 >> "$OUT/logs_phase_b1_ood666_queue.log" 2>&1
touch "$DONE"
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Phase B1.1 complete."
