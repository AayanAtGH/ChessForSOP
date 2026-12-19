"""Shared helpers for the hardcoded concept detectors."""

from __future__ import annotations

import chess

from ...schemas import ConceptInstance
from ..concept_catalog import color_name, spec

PIECE_VALUE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100,
}


def rel_rank(square: chess.Square, color: chess.Color) -> int:
    """Rank index 0..7 from `color`'s own point of view (0 = own back rank)."""
    r = chess.square_rank(square)
    return r if color == chess.WHITE else 7 - r


def forward(color: chess.Color) -> int:
    return 1 if color == chess.WHITE else -1


def names(squares) -> list[str]:
    return [chess.square_name(s) for s in sorted(squares)]


def make(key: str, color: chess.Color, present: bool,
         squares=(), detail: str = "") -> ConceptInstance:
    return ConceptInstance(
        key=key,
        side=color_name(color),
        category=spec(key).category,
        present=bool(present),
        confidence=1.0,
        squares=sorted({s if isinstance(s, str) else chess.square_name(s) for s in squares}),
        detail=detail if present else "",
        source="hardcoded",
    )


def pawn_files(board: chess.Board, color: chess.Color) -> dict[int, list[chess.Square]]:
    out: dict[int, list[chess.Square]] = {}
    for sq in board.pieces(chess.PAWN, color):
        out.setdefault(chess.square_file(sq), []).append(sq)
    return out


def attackers_of_type(board: chess.Board, color: chess.Color, square: chess.Square,
                      piece_type: chess.PieceType) -> chess.SquareSet:
    return board.attackers(color, square) & board.pieces(piece_type, color)


def piece_label(board: chess.Board, square: chess.Square) -> str:
    p = board.piece_at(square)
    if p is None:
        return chess.square_name(square)
    return f"{chess.piece_name(p.piece_type)} on {chess.square_name(square)}"
