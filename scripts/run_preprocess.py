import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))
os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))

from brta_flow import config
from brta_flow.datasets.retro import RetroDataset

ds = RetroDataset(name="USPTO", batch_size=1)
ds.download()

print("processed files:")
for p in sorted(Path(config.get_dataset_directory()).rglob("*.pt")):
    print(" ", p, p.stat().st_size)
print("PREPROCESS DONE")
