"""
representation.py — neural representations for Tier 2 linear SVM probes.

Supports two selectable backbones behind a unified interface:
  1. `NNUERepresentation` ("nnue_preactivations"):
       Uses the custom 781->512->128->32->1 MLP trained in SOP_trial/.
       Produces a flat 672-d board-level vector.
  2. `Lc0Representation` ("lc0_hybrid_s1_s3"):
       Uses a pretrained Lc0 10x128 SE-ResNet loaded directly into PyTorch
       from `.pb.gz`. Un-flips Lc0's side-to-move spatial grid back to White's
       absolute board frame and exposes:
         - Strategy 1 (`forward_batch()["board_vecs"]`): hybrid board-level
           vector combining pooled residual tower + policy conv head +
           value hidden layer + turn-modulation terms.
         - Strategy 3 (`square_vectors_batch(...)`): vectorized per-square
           spatial features from `(mid_tower, tower, policy_map, policy_raw,
           value_fc1, pieces_wb)` plus candidate-square filters so SVM probes
           also recover exact square localization (`squares=['d4']`).
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import chess
import numpy as np
import torch
import torch.nn.functional as F

from ...config import LC0_WEIGHTS_PATH, NNUE_WEIGHTS_PATH, SOP_TRIAL_DIR
from .lc0_encoder import encode_boards_batch
from .lc0_net import Lc0SEResNet, load_lc0_weights

# ======================================================================
# 1. NNUE representation (preserved intact)
# ======================================================================
LAYER_DIMS = {"fc1": 512, "fc2": 128, "fc3": 32}
DEFAULT_LAYERS = ("fc1", "fc2", "fc3")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _nnue():
    model_mod = _load_module("sop_nnue_model", SOP_TRIAL_DIR / "model.py")
    prep_mod = _load_module("sop_nnue_preprocess", SOP_TRIAL_DIR / "preprocess.py")
    model = model_mod.ChessNNUE()
    model.load_state_dict(torch.load(NNUE_WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    return model, prep_mod.fen_to_tensor


class NNUERepresentation:
    """Callable turning FENs or Boards into NNUE pre-activation probe vectors."""

    def __init__(self, layers: tuple[str, ...] = DEFAULT_LAYERS):
        bad = [l for l in layers if l not in LAYER_DIMS]
        if bad:
            raise ValueError(f"Unknown layer(s) {bad}; choose from {list(LAYER_DIMS)}")
        self.layers = tuple(layers)
        self.dim = sum(LAYER_DIMS[l] for l in self.layers)

    def spec(self) -> dict:
        return {
            "type": "nnue_preactivations",
            "layers": list(self.layers),
            "dim": self.dim,
            "weights": str(NNUE_WEIGHTS_PATH),
        }

    def embed_batch(self, fens: list[str]) -> np.ndarray:
        model, fen_to_tensor = _nnue()
        x = torch.tensor([fen_to_tensor(f) for f in fens], dtype=torch.float32)
        with torch.no_grad():
            a1 = model.fc1(x)
            a2 = model.fc2(torch.clamp(a1, 0.0, 1.0))
            a3 = model.fc3(torch.clamp(a2, 0.0, 1.0))
        acts = {"fc1": a1, "fc2": a2, "fc3": a3}
        return torch.cat([acts[l] for l in self.layers], dim=1).numpy().astype(np.float32)

    def embed_boards_batch(self, boards: Iterable[chess.Board]) -> np.ndarray:
        return self.embed_batch([b.fen() for b in boards])

    def embed(self, fen: str) -> np.ndarray:
        return self.embed_batch([fen])[0]


# ======================================================================
# 2. Lc0 SE-ResNet representation (Combined Strategy 1 + Strategy 3)
# ======================================================================
BOARD_ONLY_CONCEPTS: frozenset[str] = frozenset({
    "many_pawn_islands",
    "bishop_pair",
    "space_advantage",
    "mobility_advantage",
    "king_under_pressure",
    "material_advantage",
    "exchange_up",
    "opposite_colored_bishops",
})

_PAWN_CONCEPTS = frozenset({
    "isolated_pawn", "isolated_queen_pawn", "doubled_pawns",
    "backward_pawn", "passed_pawn", "pawn_lever", "hanging_pawns",
})
_KING_CONCEPTS = frozenset({
    "weak_pawn_shield", "king_in_center", "open_file_near_king", "back_rank_weakness",
})
_ROOK_CONCEPTS = frozenset({"rook_open_file", "rook_semi_open_file", "rook_on_seventh"})
_MINOR_CONCEPTS = frozenset({"outpost", "undeveloped_minor_pieces"})
_HEAVY_CONCEPTS = frozenset({"heavy_piece_battery"})
_TACTIC_CONCEPTS = frozenset({"pinned_piece", "hanging_piece", "fork", "discovered_attack_potential"})


def is_square_localized_concept(key: str) -> bool:
    return key not in BOARD_ONLY_CONCEPTS


def candidate_squares(board: chess.Board, side: str, key: str) -> list[int]:
    """
    Return the board square indices (0..63) where `(side, key)` can physically
    live (e.g., pawn squares for pawn concepts, king square for king concepts).
    """
    color = chess.WHITE if side == "white" else chess.BLACK
    if key in _PAWN_CONCEPTS:
        return sorted(board.pieces(chess.PAWN, color))
    if key in _KING_CONCEPTS:
        k = board.king(color)
        return [k] if k is not None else []
    if key in _ROOK_CONCEPTS:
        return sorted(board.pieces(chess.ROOK, color))
    if key in _HEAVY_CONCEPTS:
        return sorted(board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color))
    if key == "knight_on_rim":
        return sorted(board.pieces(chess.KNIGHT, color))
    if key == "bad_bishop":
        return sorted(board.pieces(chess.BISHOP, color))
    if key in _MINOR_CONCEPTS:
        return sorted(board.pieces(chess.KNIGHT, color) | board.pieces(chess.BISHOP, color))
    if key == "skewered_piece":
        return sorted(
            board.pieces(chess.KING, color)
            | board.pieces(chess.QUEEN, color)
            | board.pieces(chess.ROOK, color)
        )
    if key in _TACTIC_CONCEPTS:
        return sorted(chess.SquareSet(board.occupied_co[color]) & ~chess.SquareSet(board.pieces(chess.KING, color)))
    return []


@lru_cache(maxsize=4)
def _cached_lc0(weights_path_str: str) -> Lc0SEResNet:
    return load_lc0_weights(Path(weights_path_str))


class Lc0Representation:
    """
    Extracts Strategy 1 (board-level hybrid) and Strategy 3 (per-square)
    features from a pretrained Lc0 SE-ResNet.
    """

    def __init__(self, weights_path: Path = LC0_WEIGHTS_PATH):
        self.weights_path = Path(weights_path)
        self.model = _cached_lc0(str(self.weights_path.resolve()))
        C = self.model.arch.channels
        C_pol = self.model.arch.policy_channels
        V_dim = self.model.val_fc1.out_features
        val_out_dim = self.model.val_fc2.out_features
        self.board_dim = (16 * C) + (16 * C_pol) + (12 * C) + (2 * V_dim) + (2 * val_out_dim) + 1
        self.square_dim = (6 * C) + (2 * C_pol) + (2 * V_dim) + 12 + 3

    def spec(self) -> dict:
        a = self.model.arch
        return {
            "type": "lc0_hybrid_s1_s3",
            "weights": str(self.weights_path),
            "channels": a.channels,
            "num_blocks": a.num_blocks,
            "policy_channels": a.policy_channels,
            "board_dim": self.board_dim,
            "square_dim": self.square_dim,
        }

    def forward_batch(self, boards: list[chess.Board]) -> dict[str, np.ndarray]:
        """
        Run a single forward pass of `Lc0SEResNet` on `boards`, un-flipping
        Black-to-move spatial tensors back to White's absolute `8x8` frame.
        """
        if not boards:
            return {}
        x_np = encode_boards_batch(boards)
        x = torch.from_numpy(x_np)
        feats = self.model.forward_features(x)

        black_mask = torch.tensor([b.turn == chess.BLACK for b in boards], dtype=torch.bool)
        stm_signs = np.where(black_mask.numpy(), -1.0, 1.0).astype(np.float32)

        def _unflip(t: torch.Tensor) -> torch.Tensor:
            if black_mask.any():
                out = t.clone()
                out[black_mask] = torch.flip(out[black_mask], dims=[-2])
                return out
            return t

        mid_t = _unflip(feats["mid_tower"])
        top_t = _unflip(feats["tower"])
        pol_m = _unflip(feats["policy_map"])
        pol_r = _unflip(feats["policy_raw"])
        val_fc1 = feats["value_fc1"]
        wdl = feats["wdl"]

        # Un-flip input planes 0..11 AND swap us(0..5) <-> them(6..11) when Black moves
        # so pieces_wb[:, 0:12] is always [White P..K, Black P..K] on true board squares.
        pieces_wb = _unflip(x[:, :12, :, :].clone())
        if black_mask.any():
            swapped = torch.cat([pieces_wb[black_mask, 6:12], pieces_wb[black_mask, 0:6]], dim=1)
            pieces_wb[black_mask] = swapped

        stm_t = torch.from_numpy(stm_signs).unsqueeze(1)
        t_pool = F.avg_pool2d(top_t, kernel_size=2).flatten(1)
        pr_pool = F.avg_pool2d(pol_r, kernel_size=2).flatten(1)
        t_mm = torch.cat([top_t.mean((2, 3)), top_t.amax((2, 3))], dim=1)
        m_mm = torch.cat([mid_t.mean((2, 3)), mid_t.amax((2, 3))], dim=1)
        pm_mm = torch.cat([pol_m.mean((2, 3)), pol_m.amax((2, 3))], dim=1)

        board_vecs = torch.cat([
            t_pool,
            pr_pool,
            t_mm,
            m_mm,
            pm_mm,
            val_fc1,
            wdl,
            stm_t * t_mm,
            stm_t * m_mm,
            stm_t * pm_mm,
            stm_t * val_fc1,
            stm_t * wdl,
            stm_t,
        ], dim=1).numpy().astype(np.float32)

        return {
            "board_vecs": board_vecs,
            "mid_tower": mid_t.numpy().astype(np.float16),
            "tower": top_t.numpy().astype(np.float16),
            "policy_map": pol_m.numpy().astype(np.float16),
            "policy_raw": pol_r.numpy().astype(np.float16),
            "pieces_wb": pieces_wb.numpy().astype(np.float16),
            "value_fc1": val_fc1.numpy().astype(np.float32),
            "stm_signs": stm_signs,
        }

    def square_vectors_batch(self, forwarded: dict[str, np.ndarray],
                             b_indices: np.ndarray, sq_indices: np.ndarray) -> np.ndarray:
        """
        Vectorized Strategy 3 extractor: builds per-square feature matrix `(K, square_dim)`
        for `(b_indices[k], sq_indices[k])` without Python loops.
        """
        if len(b_indices) == 0:
            return np.zeros((0, self.square_dim), dtype=np.float32)
        r = sq_indices >> 3
        f = sq_indices & 7
        s = forwarded["stm_signs"][b_indices][:, None]

        t_sq = forwarded["tower"][b_indices, :, r, f].astype(np.float32)
        mid_sq = forwarded["mid_tower"][b_indices, :, r, f].astype(np.float32)
        pm_sq = forwarded["policy_map"][b_indices, :, r, f].astype(np.float32)
        pr_sq = forwarded["policy_raw"][b_indices, :, r, f].astype(np.float32)
        pc_sq = forwarded["pieces_wb"][b_indices, :, r, f].astype(np.float32)
        val = forwarded["value_fc1"][b_indices].astype(np.float32)

        coords = np.stack([
            (r / 7.0).astype(np.float32),
            (f / 7.0).astype(np.float32),
            s[:, 0].astype(np.float32),
        ], axis=1)

        return np.concatenate([
            t_sq,
            mid_sq,
            pm_sq,
            pr_sq,
            s * t_sq,
            s * mid_sq,
            s * pm_sq,
            s * pr_sq,
            val,
            s * val,
            pc_sq,
            coords,
        ], axis=1).astype(np.float32)

    def square_vectors(self, forwarded: dict[str, np.ndarray], board_idx: int,
                       squares: list[int]) -> np.ndarray:
        """Convenience single-board wrapper around `square_vectors_batch`."""
        if not squares:
            return np.zeros((0, self.square_dim), dtype=np.float32)
        b_idx = np.full((len(squares),), board_idx, dtype=np.int32)
        sq_idx = np.asarray(squares, dtype=np.int32)
        return self.square_vectors_batch(forwarded, b_idx, sq_idx)


def make_representation(spec: dict):
    """Instantiate the matching representation object from a saved bundle spec."""
    rtype = spec.get("type", "nnue_preactivations")
    if rtype == "nnue_preactivations":
        return NNUERepresentation(tuple(spec.get("layers", DEFAULT_LAYERS)))
    if rtype == "lc0_hybrid_s1_s3":
        wpath = Path(spec.get("weights", LC0_WEIGHTS_PATH))
        if not wpath.is_file():
            wpath = LC0_WEIGHTS_PATH
        return Lc0Representation(wpath)
    raise ValueError(f"Unknown saved representation type: {rtype!r}")
