"""Forward-model shim bridging brta_flow to the self-trained PyTorch Molecular Transformer.

get_forward_model(n_best) returns a batch-compatible adapter whose .translate(
src_data_iter, batch_size, attn_debug) -> (scores, predictions) matches the call
signature used by ForwardSynthesisReward and eval_helper.

Checkpoint resolution: $RETRO_MT_CKPT if set, else $RETRO_WORKSPACE/models/mol_former.pt.
"""
import os
import sys
from pathlib import Path

_KIT = os.environ.get("BRTA_ROOT", str(Path(__file__).resolve().parents[2]))
if _KIT not in sys.path:
    sys.path.insert(0, _KIT)

from mt_forward.translate import load_mt as _load_mt
from mt_forward.translate import MTWrapper as _MTW

_CACHE = {}


def smi_tokenizer(smi):
    from mt_forward.smi_utils import smi_tokenizer as _tok
    return _tok(smi)


class _BatchCompat(_MTW):
    """Adapt MTWrapper to the forward translator batch call signature."""

    def translate(self, src_data_iter, batch_size=128, attn_debug=False):
        smiles = [s for s in src_data_iter]
        preds = self.translate_batch(
            ["".join(s.split()) for s in smiles],
            n_best=5, beam_size=5, batch_size=batch_size,
        )
        scores = [None] * len(preds)
        return scores, [[" ".join(list(p)) for p in topk] for topk in preds]


def get_forward_model(n_best):
    ws = os.environ.get("RETRO_WORKSPACE", str(Path(_KIT) / "workspace"))
    ckpt = os.environ.get("RETRO_MT_CKPT", os.path.join(ws, "models", "mol_former.pt"))
    if ckpt not in _CACHE:
        model, vocab = _load_mt(ckpt, "cuda")
        _CACHE[ckpt] = _BatchCompat(model, vocab, "cuda")
    return _CACHE[ckpt]
