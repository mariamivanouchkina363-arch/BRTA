#!/usr/bin/env bash
# Standalone environment setup: virtualenv + dependencies + USPTO-50k download & preprocessing.
set -euo pipefail

BRTA_ROOT="${BRTA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV_DIR="${VENV_DIR:-$BRTA_ROOT/.venv}"
export BRTA_ROOT
export RETRO_WORKSPACE="${RETRO_WORKSPACE:-$BRTA_ROOT/workspace}"
export RETRO_WANDB_ENABLE=False

echo "== [1/3] Create Python virtual environment ($VENV_DIR) =="
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip -q

echo "== [2/3] Install Python dependencies =="
pip install -r "$BRTA_ROOT/requirements.txt" -q

echo "== [3/3] Download USPTO-50k (Zenodo 8114657) and preprocess graphs =="
mkdir -p "$RETRO_WORKSPACE/datasets/USPTO/raw"
cd "$RETRO_WORKSPACE/datasets/USPTO/raw"
for f in uspto50k_train.csv uspto50k_val.csv uspto50k_test.csv; do
    if [ ! -s "$f" ]; then
        wget -q "https://zenodo.org/record/8114657/files/$f?download=1" -O "$f"
    fi
    echo "  $f: $(wc -l < "$f") lines"
done

cd "$BRTA_ROOT"
python scripts/run_preprocess.py
echo "== SETUP COMPLETE =="
