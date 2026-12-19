"""
line_motifs.py — cheap, deterministic labelling of engine lines.

Given a board and a PV, tag the first move(s) with motifs the LLM can
mention safely: capture, check, promotion, castling, sacrifice, etc.
These are *facts about the line*, not interpretations.
"""

from __future__ import annotations

import chess

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def material_balance(board: chess.Board) -> int:
    """White material minus Black material, in pawn units."""
    total = 0
    for piece_type, value in PIECE_VALUES.items():
        total += value * len(board.pieces(piece_type, chess.WHITE))
        total -= value * len(board.pieces(piece_type, chess.BLACK))
    return total


def pv_to_san(board: chess.Board, pv: list[chess.Move]) -> list[str]:
    """Convert a PV to SAN, stopping safely at the first illegal move."""
    out, b = [], board.copy(stack=False)
    for mv in pv:
        if mv not in b.legal_moves:
            break
        out.append(b.san(mv))
        b.push(mv)
    return out


def classify_line(board: chess.Board, pv: list[chess.Move], horizon: int = 4) -> list[str]:
    """
    Tag the first move of `pv` with motifs. `horizon` plies are used to
    decide whether a material drop is a genuine sacrifice (material is not
    recovered within the horizon) or just an exchange.
    """
    if not pv or pv[0] not in board.legal_moves:
        return []

    motifs: list[str] = []
    mover = board.turn
    first = pv[0]
    sign = 1 if mover == chess.WHITE else -1

    if board.is_castling(first):
        motifs.append("castling")
    if board.is_capture(first):
        motifs.append("capture")
    if first.promotion:
        motifs.append("promotion")
    if board.gives_check(first):
        motifs.append("check")

    before = material_balance(board) * sign
    b = board.copy(stack=False)
    material_path = []
    mover_after_reply = []
    for idx, mv in enumerate(pv[:horizon]):
        if mv not in b.legal_moves:
            break
        b.push(mv)
        bal = material_balance(b) * sign
        material_path.append(bal)
        if idx % 2 == 1:      # after opponent's reply (even number of plies played)
            mover_after_reply.append(bal)
        if b.is_checkmate():
            motifs.append("forced_mate_in_line")
            break

    # Only check material balance at even-ply boundaries (after opponent replies)
    # so mid-exchange captures are not misclassified as sacrifices.
    check_points = mover_after_reply if mover_after_reply else material_path
    if check_points:
        worst = min(check_points)
        final = check_points[-1]
        if worst <= before - 2 and final <= before - 2:
            motifs.append("sacrifice")
        elif final >= before + 2:
            motifs.append("wins_material")

    # Quiet move: no capture, no check, no promotion.
    if not any(m in motifs for m in ("capture", "check", "promotion", "castling")):
        motifs.append("quiet_move")
    return motifs
