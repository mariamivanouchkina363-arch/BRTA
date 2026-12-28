"""Config for the lightweight Molecular Transformer (USPTO-50k scale)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

BRTA_ROOT = Path(os.environ.get("BRTA_ROOT", Path(__file__).resolve().parents[1]))
MT_DIR = BRTA_ROOT / "mt_forward"


@dataclass
class MTConfig:
    # model (Schwaller 2019 style, scaled for 50k reactions on a single A40)
    d_model: int = 256
    n_heads: int = 8
    enc_layers: int = 4
    dec_layers: int = 4
    dim_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 220

    # training
    batch_tokens: int = 6144          # token-level batching like MT paper
    accum_steps: int = 8              # effective batch = 6144*8 tokens
    lr: float = 2e-3
    beta1: float = 0.9
    beta2: float = 0.998
    warmup_steps: int = 4000
    epochs: int = 30
    label_smoothing: float = 0.0      # MT paper uses 0.0 for chem
    grad_clip: float = 2.0
    val_every: int = 1000             # optimizer steps
    seed: int = 1

    # beam
    beam_size: int = 5
    n_best: int = 5
    len_penalty: float = 0.0

    # paths (filled by entry scripts)
    data_dir: str = str(MT_DIR / "data")
    model_dir: str = str(MT_DIR / "models")
    run_name: str = "seed1"
    vocab_path: str = ""

    # derived
    @property
    def ckpt_path(self) -> str:
        return str(Path(self.model_dir) / f"mt_{self.run_name}_best.pt")

    @property
    def vocab_file(self) -> str:
        return self.vocab_path or str(Path(self.data_dir) / "vocab.share")
