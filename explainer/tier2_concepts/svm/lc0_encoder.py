"""
lc0_encoder.py — encodes a python-chess Board into Lc0's (112, 8, 8) tensor.

Follows Lc0's `INPUT_CLASSICAL_112_PLANE` specification:
  * Perspective is always the side to move (`us = board.turn`).
  * When `us == chess.BLACK`, ranks are flipped (`rank' = 7 - rank`) so
    row 0 is always the mover's 1st rank and row 7 is the opponent's back rank.
  * Planes 0..103: 8 history plies x 13 planes (6 own pieces, 6 enemy pieces,
    1 repetition indicator). If `board.move_stack` has fewer than 8 plies,
    earlier slots repeat the oldest available board (or zeros if no prior
    board exists — repeating the static position is standard for single FENs).
  * Planes 104..111: castling rights (us_Q, us_K, them_Q, them_K),
    side-to-move (1 if Black else 0), halfmove_clock / 100.0, 0.0, all ones.
"""

from __future__ import annotations

import chess
import numpy as np

_PIECE_ORDER = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def _history_boards(board: chess.Board, steps: int = 8, repeat_static: bool = True) -> list[chess.Board]:
    """
    Collect up to `steps` recent board states [current, prev_1, ..., prev_{steps-1}].
    """
    history = [board.copy(stack=False)]
    if board.move_stack:
        b = board.copy(stack=True)
        while len(history) < steps and b.move_stack:
            b.pop()
            history.append(b.copy(stack=False))
    if repeat_static and history:
        oldest = history[-1]
        while len(history) < steps:
            history.append(oldest)
    return history[:steps]


def _repetition_flags(board: chess.Board, steps: int = 8) -> list[bool]:
    """Check whether each recent state appeared earlier in the game stack."""
    if not board.move_stack:
        return [False] * steps
    b = board.copy(stack=True)
    # Track transposition keys across the whole game stack.
    seen: dict[tuple, int] = {}
    keys: list[tuple] = []
    temp = chess.Board(board.root().fen())
    keys.append(temp._transposition_key())
    seen[keys[-1]] = 1
    for mv in board.move_stack:
        temp.push(mv)
        k = temp._transposition_key()
        seen[k] = seen.get(k, 0) + 1
        keys.append(k)

    # Walk backward for the most recent `steps` states.
    flags: list[bool] = []
    counts = dict(seen)
    for idx in range(len(keys) - 1, -1, -1):
        k = keys[idx]
        flags.append(counts.get(k, 0) >= 2)
        counts[k] -= 1
        if len(flags) == steps:
            break
    while len(flags) < steps:
        flags.append(False)
    return flags


def encode_board_112(board: chess.Board) -> np.ndarray:
    """Return a (112, 8, 8) float32 array in Lc0's canonical side-to-move frame."""
    planes = np.zeros((112, 8, 8), dtype=np.float32)
    us = board.turn
    them = not us
    flip = us == chess.BLACK

    history = _history_boards(board, steps=8, repeat_static=True)
    reps = _repetition_flags(board, steps=8)

    for t, (hist_b, is_rep) in enumerate(zip(history, reps)):
        base = t * 13
        for p_idx, ptype in enumerate(_PIECE_ORDER):
            for sq in hist_b.pieces(ptype, us):
                r, f = chess.square_rank(sq), chess.square_file(sq)
                if flip:
                    r = 7 - r
                planes[base + p_idx, r, f] = 1.0
            for sq in hist_b.pieces(ptype, them):
                r, f = chess.square_rank(sq), chess.square_file(sq)
                if flip:
                    r = 7 - r
                planes[base + 6 + p_idx, r, f] = 1.0
        if is_rep:
            planes[base + 12].fill(1.0)

    # Auxiliary planes (104..111)
    if board.has_queenside_castling_rights(us):
        planes[104].fill(1.0)
    if board.has_kingside_castling_rights(us):
        planes[105].fill(1.0)
    if board.has_queenside_castling_rights(them):
        planes[106].fill(1.0)
    if board.has_kingside_castling_rights(them):
        planes[107].fill(1.0)
    if flip:
        planes[108].fill(1.0)
    planes[109].fill(min(float(board.halfmove_clock), 100.0) / 100.0)
    # planes[110] stays 0.0
    planes[111].fill(1.0)
    return planes


def encode_boards_batch(boards: list[chess.Board]) -> np.ndarray:
    """Batch version returning (B, 112, 8, 8) float32 array."""
    if not boards:
        return np.zeros((0, 112, 8, 8), dtype=np.float32)
    return np.stack([encode_board_112(b) for b in boards], axis=0)
