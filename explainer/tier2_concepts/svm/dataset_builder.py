"""
dataset_builder.py — builds (representation, concept-label) training data.

Supports both backends:
  * NNUE (`build_dataset`): FEN strings -> 672-d pre-activations + board labels.
  * Lc0  (`build_lc0_dataset`): `chess.Board` objects with 8-ply move history
    -> Lc0 Strategy 1 + Strategy 3 feature cache + board-level `Y_board` and
    square-level `Y_squares` labels produced by `HardcodedConceptExtractor`.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from ..concept_catalog import QUALIFIED_KEYS
from ..hardcoded import HardcodedConceptExtractor
from .representation import Lc0Representation, NNUERepresentation

log = logging.getLogger(__name__)


def sample_positions(pgn_path: Path, max_positions: int, skip_plies: int = 8,
                     every_n: int = 3, seed: int = 0) -> list[str]:
    """Walk the PGN, collect unique FENs (skipping the first opening plies)."""
    return [b.fen() for b in sample_boards_with_history(pgn_path, max_positions, skip_plies, every_n, seed)]


def sample_boards_with_history(pgn_path: Path, max_positions: int, skip_plies: int = 8,
                               every_n: int = 3, seed: int = 0) -> list[chess.Board]:
    """
    Walk the PGN and sample unique positions while preserving each board's
    `move_stack` so Lc0's 8-ply history planes and repetition flags are populated.
    Uses an odd ply stride (`every_n=3` by default) so White-to-move and
    Black-to-move turns are balanced ~50/50.
    """
    rng = random.Random(seed)
    seen: set[str] = set()
    boards: list[chess.Board] = []
    with open(pgn_path, encoding="utf-8", errors="ignore") as fh:
        while len(boards) < max_positions * 2:      # oversample then shuffle-cut
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            board = game.board()
            for ply, move in enumerate(game.mainline_moves()):
                board.push(move)
                if ply < skip_plies or ply % every_n:
                    continue
                key = " ".join(board.fen().split()[:4])
                if key in seen or board.is_game_over():
                    continue
                seen.add(key)
                boards.append(board.copy(stack=True))
    rng.shuffle(boards)
    return boards[:max_positions]


def label_positions(fens: list[str]) -> np.ndarray:
    """Return an (N, len(QUALIFIED_KEYS)) 0/1 matrix from the hardcoded teacher."""
    boards = [chess.Board(f) for f in fens]
    Y_board, _ = label_boards(boards)
    return Y_board


def label_boards(boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
    """
    Label `boards` using `HardcodedConceptExtractor`.
    Returns:
      * Y_board   : (N, 64) int8 binary concept presence
      * Y_squares : (N, 64, 64) bool mask where [n, j, sq] is True iff
                    `chess.square_name(sq)` appears in `concept.squares`.
    """
    teacher = HardcodedConceptExtractor()
    index = {k: i for i, k in enumerate(QUALIFIED_KEYS)}
    n_boards = len(boards)
    n_concepts = len(QUALIFIED_KEYS)
    Y_board = np.zeros((n_boards, n_concepts), dtype=np.int8)
    Y_squares = np.zeros((n_boards, n_concepts, 64), dtype=bool)

    for n, board in enumerate(boards):
        for c in teacher.extract(board).concepts:
            if not c.present:
                continue
            j = index[c.qualified_key]
            Y_board[n, j] = 1
            for sq_name in c.squares:
                Y_squares[n, j, chess.parse_square(sq_name)] = True
        if (n + 1) % 2000 == 0:
            log.info("labelled %d / %d", n + 1, n_boards)
    return Y_board, Y_squares


def embed_positions(fens: list[str], rep: NNUERepresentation, batch: int = 1024) -> np.ndarray:
    chunks = [rep.embed_batch(fens[i:i + batch]) for i in range(0, len(fens), batch)]
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, rep.dim), np.float32)


def embed_lc0_boards(boards: list[chess.Board], rep: Lc0Representation,
                     batch_size: int = 128) -> dict[str, np.ndarray]:
    """Forward `boards` through `Lc0Representation` in chunks and concatenate outputs."""
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(boards), batch_size):
        chunk = rep.forward_batch(boards[start:start + batch_size])
        for k, v in chunk.items():
            parts.setdefault(k, []).append(v)
        if (start + batch_size) % 2048 < batch_size:
            log.info("embedded %d / %d boards via Lc0", min(start + batch_size, len(boards)), len(boards))
    return {k: np.concatenate(vs, axis=0) for k, vs in parts.items()}


def build_dataset(pgn_path: Path, max_positions: int, rep: NNUERepresentation,
                  seed: int = 0) -> tuple[list[str], np.ndarray, np.ndarray]:
    log.info("sampling positions from %s", pgn_path)
    fens = sample_positions(pgn_path, max_positions, seed=seed)
    log.info("sampled %d positions; labelling with hardcoded teacher", len(fens))
    Y = label_positions(fens)
    log.info("embedding with NNUE layers %s", rep.layers)
    X = embed_positions(fens, rep)
    return fens, X, Y


def build_lc0_dataset(pgn_path: Path, max_positions: int, rep: Lc0Representation,
                      seed: int = 0, batch_size: int = 128
                      ) -> tuple[list[chess.Board], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    log.info("sampling boards (with history) from %s", pgn_path)
    boards = sample_boards_with_history(pgn_path, max_positions, seed=seed)
    log.info("sampled %d boards; labelling board + square targets", len(boards))
    Y_board, Y_squares = label_boards(boards)
    log.info("embedding %d boards via Lc0 (%s)", len(boards), rep.weights_path.name)
    forwarded = embed_lc0_boards(boards, rep, batch_size=batch_size)
    return boards, forwarded, Y_board, Y_squares
