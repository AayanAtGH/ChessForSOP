"""
tactics_static.py — tactical patterns visible on the board *right now*.

These are static facts (no search). Whether they actually *work* is
decided by Tier 1; Tier 2 only names what is geometrically present.

Concepts: pinned_piece, skewered_piece, hanging_piece, fork,
discovered_attack_potential.
"""

from __future__ import annotations

import chess

from ...schemas import ConceptInstance
from ._utils import PIECE_VALUE, make, piece_label

_ROOK_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
_BISHOP_DIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def _dirs(piece_type: chess.PieceType):
    if piece_type == chess.ROOK:
        return _ROOK_DIRS
    if piece_type == chess.BISHOP:
        return _BISHOP_DIRS
    if piece_type == chess.QUEEN:
        return _ROOK_DIRS + _BISHOP_DIRS
    return []


def _ray(board: chess.Board, start: chess.Square, d: tuple[int, int], max_hits: int = 2):
    """Yield the first `max_hits` occupied squares along direction d."""
    f, r = chess.square_file(start), chess.square_rank(start)
    hits = []
    while len(hits) < max_hits:
        f, r = f + d[0], r + d[1]
        if not (0 <= f <= 7 and 0 <= r <= 7):
            break
        sq = chess.square(f, r)
        if board.piece_at(sq) is not None:
            hits.append(sq)
    return hits


def line_patterns(board: chess.Board, victim: chess.Color):
    """
    Scan every enemy slider's rays for (pin, skewer) against `victim`.
    Returns (pins, skewers) as lists of (front_sq, back_sq, slider_sq).
    """
    pins, skewers = [], []
    attacker = not victim
    for pt in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        for s in board.pieces(pt, attacker):
            for d in _dirs(pt):
                hits = _ray(board, s, d)
                if len(hits) < 2:
                    continue
                front, back = (board.piece_at(h) for h in hits)
                if front.color != victim or back.color != victim:
                    continue
                vf, vb = PIECE_VALUE[front.piece_type], PIECE_VALUE[back.piece_type]
                slider_v = PIECE_VALUE[pt]
                # Pin: cheaper piece in front of the king (absolute), or of a
                # more valuable piece where either the back piece outvalues the
                # pinning slider OR the back piece is undefended (e.g. Richter-Rauzer Bg5-Nf6-Qd8).
                back_undefended = not board.attackers(victim, hits[1])
                absolute = back.piece_type == chess.KING
                relative = (
                    back.piece_type in (chess.QUEEN, chess.ROOK)
                    and vb > vf
                    and (vb > slider_v or back_undefended or (back.piece_type == chess.QUEEN and slider_v <= 3))
                )
                # Skewer: valuable piece in front, something non-pawn behind it.
                skewer = front.piece_type in (chess.KING, chess.QUEEN, chess.ROOK) and vf > vb and \
                    (front.piece_type == chess.KING or vf > slider_v) and back.piece_type != chess.PAWN
                if absolute or relative:
                    pins.append((hits[0], hits[1], s))
                elif skewer:
                    skewers.append((hits[0], hits[1], s))
    return pins, skewers


def hanging_pieces(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    out = []
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not color, sq)
        if not attackers:
            continue
        defenders = board.attackers(color, sq)
        cheapest = min(PIECE_VALUE[board.piece_type_at(a)] for a in attackers)
        if not defenders or cheapest < PIECE_VALUE[piece.piece_type]:
            out.append(sq)
    return out


def forks(board: chess.Board, color: chess.Color) -> list[tuple[chess.Square, list[chess.Square]]]:
    """Pieces of `color` currently attacking >= 2 'worthwhile' enemy targets."""
    out = []
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        my_v = PIECE_VALUE[piece.piece_type]
        targets = []
        for t in board.attacks(sq):
            tp = board.piece_at(t)
            if tp is None or tp.color == color:
                continue
            undefended = not board.attackers(not color, t)
            if tp.piece_type == chess.KING or PIECE_VALUE[tp.piece_type] > my_v or \
                    (undefended and tp.piece_type != chess.PAWN):
                targets.append(t)
        if len(targets) >= 2:
            out.append((sq, targets))
    return out


def discovered_attacks(board: chess.Board, color: chess.Color) -> list[tuple[chess.Square, chess.Square, chess.Square]]:
    """Own slider -> own blocker -> enemy king/queen. Returns (blocker, slider, target)."""
    out = []
    for pt in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        for s in board.pieces(pt, color):
            for d in _dirs(pt):
                hits = _ray(board, s, d)
                if len(hits) < 2:
                    continue
                blocker, target = (board.piece_at(h) for h in hits)
                if blocker.color != color or target.color == color:
                    continue
                hits_king = target.piece_type == chess.KING
                hits_queen = target.piece_type == chess.QUEEN and pt != chess.QUEEN
                if hits_king or hits_queen:
                    out.append((hits[0], s, hits[1]))
    return out


def detect(board: chess.Board, color: chess.Color) -> tuple[list[ConceptInstance], dict]:
    pins, skewers = line_patterns(board, victim=color)
    hanging = hanging_pieces(board, color)
    frk = forks(board, color)
    disc = discovered_attacks(board, color)

    def pin_text(front, back, slider):
        return f"{piece_label(board, front)} pinned to {piece_label(board, back)} by {piece_label(board, slider)}"

    def skewer_text(front, back, slider):
        return f"{piece_label(board, front)} skewered by {piece_label(board, slider)} (behind: {piece_label(board, back)})"

    concepts = [
        make("pinned_piece", color, pins, [p[0] for p in pins], "; ".join(pin_text(*p) for p in pins)),
        make("skewered_piece", color, skewers, [s[0] for s in skewers], "; ".join(skewer_text(*s) for s in skewers)),
        make("hanging_piece", color, hanging, hanging, "; ".join(piece_label(board, s) for s in hanging)),
        make("fork", color, frk, [f[0] for f in frk],
             "; ".join(f"{piece_label(board, s)} attacks " + " and ".join(piece_label(board, t) for t in ts)
                       for s, ts in frk)),
        make("discovered_attack_potential", color, disc, [d[0] for d in disc],
             "; ".join(f"moving the {piece_label(board, b)} uncovers the {piece_label(board, s)} "
                       f"on the {piece_label(board, t)}" for b, s, t in disc)),
    ]
    metrics = {"hanging_pieces": len(hanging)}
    return concepts, metrics
