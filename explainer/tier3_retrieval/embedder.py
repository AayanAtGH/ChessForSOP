"""
embedder.py — self-contained NNUE latent embedder for Tier 3 retrieval.

Reproduces the exact forward pass and late-fusion normalization used to build
`SOP_trial/kasparov_db_{concat12,fc1,fc2}_r.pkl` (raw pre-activations with
`clamp=False`), while loading weights via absolute paths so it works from any
working directory.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ..config import NNUE_WEIGHTS_PATH, SOP_TRIAL_DIR

EMBEDDING_MODES = ("concat12", "fc1", "fc2", "fc3", "concat")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _load_nnue():
    model_mod = _load_module("tier3_nnue_model", SOP_TRIAL_DIR / "model.py")
    prep_mod = _load_module("tier3_nnue_preprocess", SOP_TRIAL_DIR / "preprocess.py")
    model = model_mod.ChessNNUE()
    model.load_state_dict(torch.load(NNUE_WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, prep_mod.fen_to_tensor


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n == 0.0 else (v / n)


def embed_fen(fen: str, mode: str = "concat12", clamp: bool = False) -> np.ndarray:
    """
    Compute the 1-D float32 NNUE latent embedding for `fen`.

    Matches `SOP_trial/retrieval_embed.py` exactly:
      - `clamp=False`: raw linear pre-activation chain (a1 -> a2 -> a3)
      - `clamp=True`:  clipped ReLU [0, 1] between hidden layers
      - `concat12`:    late-fused L2-norm(fc1) || L2-norm(fc2) -> 640-d
    """
    if mode not in EMBEDDING_MODES:
        raise ValueError(f"Unknown retrieval embedding mode {mode!r}; expected one of {EMBEDDING_MODES}")

    model, fen_to_tensor = _load_nnue()
    x = torch.tensor([fen_to_tensor(fen)], dtype=torch.float32)

    with torch.no_grad():
        a1 = model.fc1(x)
        if clamp:
            a1 = torch.clamp(a1, 0.0, 1.0)
        a2 = model.fc2(a1)
        if clamp:
            a2 = torch.clamp(a2, 0.0, 1.0)
        a3 = model.fc3(a2)
        if clamp:
            a3 = torch.clamp(a3, 0.0, 1.0)

    v1 = a1.squeeze(0).numpy()
    v2 = a2.squeeze(0).numpy()
    v3 = a3.squeeze(0).numpy()

    if mode == "fc1":
        return _l2_normalize(v1).astype(np.float32)
    if mode == "fc2":
        return _l2_normalize(v2).astype(np.float32)
    if mode == "fc3":
        return _l2_normalize(v3).astype(np.float32)
    if mode == "concat12":
        fused = np.concatenate([_l2_normalize(v1), _l2_normalize(v2)])
        return _l2_normalize(fused).astype(np.float32)

    fused = np.concatenate([_l2_normalize(v1), _l2_normalize(v2), _l2_normalize(v3)])
    return _l2_normalize(fused).astype(np.float32)
