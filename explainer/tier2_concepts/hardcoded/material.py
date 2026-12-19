"""
material.py — material balance concepts.

Concepts: material_advantage, exchange_up, opposite_colored_bishops.
"""

from __future__ import annotations

import chess

from ...schemas import ConceptInstance
from ._utils import PIECE_VALUE, make


def material_points(board: chess.Board, color: chess.Color) -> int:
    return sum(PIECE_VALUE[pt] * len(board.pieces(pt, color))
               for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))


def game_phase(board: chess.Board) -> str:
    non_pawn = sum(PIECE_VALUE[pt] * len(board.pieces(pt, c))
                   for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
                   for c in (chess.WHITE, chess.BLACK))
    if board.fullmove_number <= 10 and non_pawn >= 58:
        return "opening"
    if non_pawn <= 26:
        return "endgame"
    return "middlegame"


def detect(board: chess.Board, color: chess.Color) -> tuple[list[ConceptInstance], dict]:
    them = not color
    us_pts, them_pts = material_points(board, color), material_points(board, them)
    diff = us_pts - them_pts

    rooks = len(board.pieces(chess.ROOK, color)) - len(board.pieces(chess.ROOK, them))
    minors = (len(board.pieces(chess.KNIGHT, color)) + len(board.pieces(chess.BISHOP, color))) - \
             (len(board.pieces(chess.KNIGHT, them)) + len(board.pieces(chess.BISHOP, them)))

    wb, bb = board.pieces(chess.BISHOP, chess.WHITE), board.pieces(chess.BISHOP, chess.BLACK)
    ocb = False
    if len(wb) == 1 and len(bb) == 1:
        w, b = next(iter(wb)), next(iter(bb))
        ocb = (chess.square_file(w) + chess.square_rank(w)) % 2 != (chess.square_file(b) + chess.square_rank(b)) % 2

    concepts = [
        make("material_advantage", color, diff >= 1, (), f"ahead by {diff} point(s) ({us_pts} vs {them_pts})"),
        make("exchange_up", color, rooks >= 1 and minors <= -1, (), "rook against minor piece"),
        make("opposite_colored_bishops", color, ocb, wb | bb, "one bishop each, on opposite colours"),
    ]
    metrics = {"material": us_pts}
    return concepts, metrics
