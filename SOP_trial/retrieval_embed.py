"""
retrieval_embed.py — single source of truth for the retrieval embedding.

Given a FEN, returns a 1-D numpy vector. The `mode` argument selects
which layers of the trained NNUE are used and how they are combined;
the `clamp` argument selects whether the [0,1] clipped ReLU is applied
between layers.

Modes:
    "fc1"    -> fc1 activation (512-d), L2-normalized
    "fc2"    -> fc2 activation (128-d), L2-normalized
    "fc3"    -> fc3 activation (32-d),  L2-normalized
    "concat" -> late fusion of all three: each layer L2-normalized
                independently, concatenated (672-d), then L2-normalized

clamp=True  reproduces the C++ engine's forward pass (clipped ReLU
            between every hidden layer).
clamp=False keeps the raw pre-activations, preserving sign and dynamic
            range. Often a stronger retrieval signal, at the cost of
            no longer matching the C++ inference path.

Design notes
------------
* The sigmoid on fc4 is never applied here — that's the scalar eval,
  not a retrieval feature.
* No mean-centering in this module. The mean is a property of the
  retrieval corpus, not of the model, so it belongs in retrieval_db.py.
* The model is loaded once at import time from nnue_weights.pth, the
  same file use_model.py and export_bin.py already use. If you retrain,
  this module picks up the new weights on next import.
"""

from __future__ import annotations

import numpy as np
import torch

from model import ChessNNUE
from preprocess import fen_to_tensor


# ----------------------------------------------------------------------
# Model loading (once, at import time)
# ----------------------------------------------------------------------
_WEIGHTS_PATH = "nnue_weights.pth"

_model = ChessNNUE()
_model.load_state_dict(torch.load(_WEIGHTS_PATH, map_location="cpu"))
_model.eval()


# ----------------------------------------------------------------------
# Internal helpers
# ----------------------------------------------------------------------
def _l2_normalize(v: np.ndarray) -> np.ndarray:
    """v / ||v||_2, guarding against a zero vector."""
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v
    return v / n


def _forward_chain(x: torch.Tensor, clamp: bool):
    """
    Run x through fc1 -> fc2 -> fc3 and return the three activations.

    If clamp=True, each layer's output is passed through the clipped
    ReLU [0,1] before being fed to the next layer — this mirrors the
    C++ engine's forward pass (evaluate.cpp, EvaluateNNUE).

    If clamp=False, no clipping is applied at any point; the returned
    vectors are raw linear pre-activations. Note that in the unclamped
    case, fc2's *input* is raw fc1 (not clamped fc1), so the chain is
    self-consistent for raw-only use. Do not mix — the trained weights
    expect whichever path was used in training.
    """
    with torch.no_grad():
        a1 = _model.fc1(x)
        if clamp:
            a1 = torch.clamp(a1, 0.0, 1.0)

        a2 = _model.fc2(a1)
        if clamp:
            a2 = torch.clamp(a2, 0.0, 1.0)

        a3 = _model.fc3(a2)
        if clamp:
            a3 = torch.clamp(a3, 0.0, 1.0)

    return a1, a2, a3


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
VALID_MODES = ("fc1", "fc2", "fc3", "concat", "concat12")


def get_embedding(fen: str, mode: str = "concat", clamp: bool = True) -> np.ndarray:
    """
    Return the retrieval embedding for `fen`.

    Args:
        fen:   full FEN string.
        mode:  one of VALID_MODES.
        clamp: if True, apply the [0,1] clipped ReLU between layers
               (matches the C++ engine's inference path). If False,
               keep raw pre-activations.

    Returns:
        1-D float32 numpy array. Length by mode:
            fc1    -> 512
            fc2    -> 128
            fc3    -> 32
            concat -> 672
    """
    if mode not in VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")

    features = fen_to_tensor(fen)
    x = torch.tensor([features], dtype=torch.float32)

    a1, a2, a3 = _forward_chain(x, clamp=clamp)
    a1 = a1.squeeze(0).numpy()
    a2 = a2.squeeze(0).numpy()
    a3 = a3.squeeze(0).numpy()

    if mode == "fc1":
        return _l2_normalize(a1).astype(np.float32)
    if mode == "fc2":
        return _l2_normalize(a2).astype(np.float32)
    if mode == "fc3":
        return _l2_normalize(a3).astype(np.float32)
    if mode == "concat12":
        fused = np.concatenate([_l2_normalize(a1), _l2_normalize(a2)])
        return _l2_normalize(fused).astype(np.float32)

    # concat: late fusion. Each layer is unit-norm before concatenation,
    # so after the final normalization each block contributes exactly
    # 1/sqrt(3) of the total energy regardless of its raw dimensionality.
    fused = np.concatenate([
        _l2_normalize(a1),
        _l2_normalize(a2),
        _l2_normalize(a3),
    ])
    return _l2_normalize(fused).astype(np.float32)


# ----------------------------------------------------------------------
# Sanity check — run as `python retrieval_embed.py`
# ----------------------------------------------------------------------
if __name__ == "__main__":
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    after_1e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    endgame = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"

    print("Shape / norm sanity check (clamped):")
    for m in VALID_MODES:
        v = get_embedding(start, mode=m, clamp=True)
        print(f"  {m:7s} shape={v.shape}  ||v||={np.linalg.norm(v):.6f}  "
              f"min={v.min():+.4f}  max={v.max():+.4f}")

    # Two reference pairs:
    #   A) start vs after 1.e4  — semantically SIMILAR, want HIGH cosine
    #   B) start vs KP-endgame  — semantically DIFFERENT, want LOW cosine
    print(f"\n{'mode':8s} {'clamp':6s}  cos(start, 1.e4)  cos(start, endgame)")
    print("-" * 56)
    for clamp in (True, False):
        for m in VALID_MODES:
            a = get_embedding(start,     mode=m, clamp=clamp)
            b = get_embedding(after_1e4, mode=m, clamp=clamp)
            c = get_embedding(endgame,   mode=m, clamp=clamp)
            cos_sim = float(np.dot(a, b))
            cos_diff = float(np.dot(a, c))
            print(f"{m:8s} {str(clamp):6s}  {cos_sim:+9.4f}       {cos_diff:+9.4f}")