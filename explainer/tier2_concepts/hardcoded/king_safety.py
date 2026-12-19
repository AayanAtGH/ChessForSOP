"""
king_safety.py — king shelter and exposure concepts.

Concepts: weak_pawn_shield, king_in_center, open_file_near_king,
king_under_pressure, back_rank_weakness.
"""

from __future__ import annotations

import chess

from ...schemas import ConceptInstance
from ._utils import forward, make, pawn_files, rel_rank


def _shield_squares(king: chess.Square, color: chess.Color) -> list[chess.Square]:
    kf, kr = chess.square_file(king), chess.square_rank(king)
    out = []
    for df in (-1, 0, 1):
        f = kf + df
        if not 0 <= f <= 7:
            continue
        for dr in (1, 2):
            r = kr + dr * forward(color)
            if 0 <= r <= 7:
                out.append(chess.square(f, r))
    return out


def _king_zone(board: chess.Board, king: chess.Square, color: chess.Color) -> chess.SquareSet:
    zone = chess.SquareSet(board.attacks(king)) | chess.SquareSet([king])
    # Extend two squares toward the enemy, as in most engines' king-zone definition.
    for sq in list(zone):
        nxt = sq + 8 * forward(color)
        if 0 <= nxt < 64:
            zone.add(nxt)
    return zone


def detect(board: chess.Board, color: chess.Color) -> tuple[list[ConceptInstance], dict]:
    them = not color
    king = board.king(color)
    if king is None:  # malformed position
        return [make(k, color, False) for k in (
            "weak_pawn_shield", "king_in_center", "open_file_near_king",
            "king_under_pressure", "back_rank_weakness")], {}

    kf, rr = chess.square_file(king), rel_rank(king, color)
    own_pawns = board.pieces(chess.PAWN, color)
    enemy_heavy = board.pieces(chess.ROOK, them) | board.pieces(chess.QUEEN, them)
    enemy_has_queen = bool(board.pieces(chess.QUEEN, them))

    # --- pawn shield (only meaningful for a castled / wing king) ---
    on_wing = kf <= 2 or kf >= 5
    shield = [s for s in _shield_squares(king, color) if s in own_pawns]
    weak_shield = on_wing and rr <= 1 and len(shield) < 2 and enemy_has_queen

    # --- king stuck in the centre ---
    lost_castling = not board.has_castling_rights(color)
    king_center = kf in (3, 4) and rr <= 1 and enemy_has_queen and \
        (board.fullmove_number >= 12 or (lost_castling and board.fullmove_number >= 6))

    # --- open / half-open files next to the king ---
    # Only flag this for a castled/wing king, or an uncastled center king past move 10.
    king_exposed_context = on_wing or (board.fullmove_number >= 10) or not board.has_castling_rights(color)
    files = pawn_files(board, color)
    open_near = [f for f in (kf - 1, kf, kf + 1) if 0 <= f <= 7 and f not in files]
    open_near_king = king_exposed_context and bool(open_near) and bool(enemy_heavy) and rr <= 2

    # --- attackers on the king zone ---
    zone = _king_zone(board, king, color)
    attackers = set()
    for sq in zone:
        for a in board.attackers(them, sq):
            if board.piece_type_at(a) not in (chess.PAWN, chess.KING):
                attackers.add(a)
    under_pressure = len(attackers) >= 3

    # --- back-rank weakness ---
    back_rank = False
    if rr == 0 and enemy_heavy:
        escape = []
        for df in (-1, 0, 1):
            f = kf + df
            if not 0 <= f <= 7:
                continue
            sq = chess.square(f, chess.square_rank(king) + forward(color))
            p = board.piece_at(sq)
            if (p is None or p.color == them) and not board.is_attacked_by(them, sq):
                escape.append(sq)
        back_rank = not escape

    concepts = [
        make("weak_pawn_shield", color, weak_shield, [king],
             f"only {len(shield)} pawn(s) in front of the king on {chess.square_name(king)}"),
        make("king_in_center", color, king_center, [king],
             f"king still on {chess.square_name(king)} with queens on"),
        make("open_file_near_king", color, open_near_king, [king],
             "no own pawns on the " + ", ".join(chess.FILE_NAMES[f] + "-file" for f in open_near)),
        make("king_under_pressure", color, under_pressure, attackers,
             f"{len(attackers)} enemy pieces bear on the king zone"),
        make("back_rank_weakness", color, back_rank, [king],
             f"king on {chess.square_name(king)} has no escape square off the back rank"),
    ]
    metrics = {"king_zone_attackers": len(attackers), "pawn_shield": len(shield)}
    return concepts, metrics
