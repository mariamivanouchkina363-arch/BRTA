"""RSF inference smoke test: verify sampling path works (tiny subset, CPU-quick check).

Run AFTER scripts/queues/setup_env.sh finished preprocessing.
Usage: python tests/smoke_test.py
"""
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

os.environ.setdefault("RETRO_WORKSPACE", str(_REPO_ROOT / "workspace"))
os.environ.setdefault("RETRO_WANDB_ENABLE", "False")

import torch  # noqa: E402

from brta_flow import config  # noqa: E402
from brta_flow.datasets.retro import ToyRetroDataset  # noqa: E402
from brta_flow.methods.discrete_fm.basic import GraphDiscreteFM  # noqa: E402
from brta_flow.models import GraphTransformer  # noqa: E402
from brta_flow.problems import Retrosynthesis  # noqa: E402


def main():
    device = config.get_device()
    print("device:", device)

    ds = ToyRetroDataset(name="USPTO", batch_size=2, num_molecules=2)
    train_loader, val_loader, info = ds.load()
    print("dataset info:", info.input_dim, info.output_dim, "max_nodes:", info.max_n_nodes)

    model_wrapper = GraphTransformer()
    method = GraphDiscreteFM()
    torch_model = method.setup(info, model_wrapper, device)
    torch_model = torch_model.to(device)

    # one forward pass on a batch
    batch = next(iter(train_loader)).to(device)
    from brta_flow.utils import to_dense
    from brta_flow.utils.wrappers import GraphWrapper

    reactant, node_mask = to_dense(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    reactant = reactant.mask(node_mask)
    product, _ = to_dense(batch.p_x, batch.p_edge_index, batch.p_edge_attr, batch.batch)
    product = product.mask(node_mask)

    noisy_graph, node_mask_t, t = method.apply_noise(
        reactant.X, reactant.E, reactant.y, product.X, product.E, product.y, node_mask)
    pred = torch_model(noisy_graph, node_mask_t, product, t)
    print("noise+forward OK. pred.X:", pred.X.shape)
    print("smoke test passed")


if __name__ == "__main__":
    main()
