"""
piece_activity.py — piece placement & activity concepts.

Concepts: outpost, bishop_pair, bad_bishop, rook_open_file,
rook_semi_open_file, rook_on_seventh, heavy_piece_battery, knight_on_rim,
undeveloped_minor_pieces, space_advantage, mobility_advantage.
"""

from __future__ import annotations

import chess

from ...schemas import ConceptInstance
from ._utils import make, names, pawn_files, piece_label, rel_rank

_START_MINORS = {
    chess.WHITE: {chess.B1: chess.KNIGHT, chess.G1: chess.KNIGHT, chess.C1: chess.BISHOP, chess.F1: chess.BISHOP},
    chess.BLACK: {chess.B8: chess.KNIGHT, chess.G8: chess.KNIGHT, chess.C8: chess.BISHOP, chess.F8: chess.BISHOP},
}


def _square_color(sq: chess.Square) -> int:
    return (chess.square_file(sq) + chess.square_rank(sq)) % 2


# ----------------------------------------------------------------------
def outposts(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    own_pawns = board.pieces(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)
    out = []
    for pt in (chess.KNIGHT, chess.BISHOP):
        for sq in board.pieces(pt, color):
            r, f = rel_rank(sq, color), chess.square_file(sq)
            if not 3 <= r <= 5:
                continue
            if not (board.attackers(color, sq) & own_pawns):
                continue
            # Can an enemy pawn ever reach a square attacking `sq`?
            attackable = any(
                abs(chess.square_file(e) - f) == 1 and rel_rank(e, color) > r for e in enemy_pawns
            )
            if not attackable:
                out.append(sq)
    return out


def bad_bishops(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    pawns = list(board.pieces(chess.PAWN, color))
    out = []
    for b in board.pieces(chess.BISHOP, color):
        same = [p for p in pawns if _square_color(p) == _square_color(b)]
        # "Fixed" pawns = blocked by any piece directly in front.
        step = 8 if color == chess.WHITE else -8
        fixed = [p for p in same if 0 <= p + step < 64 and board.piece_at(p + step) is not None]
        if len(same) >= 4 and len(same) >= 0.6 * max(1, len(pawns)) and len(fixed) >= 2:
            out.append(b)
    return out


def rook_files(board: chess.Board, color: chess.Color) -> tuple[list, list]:
    own = pawn_files(board, color)
    enemy = pawn_files(board, not color)
    open_, semi = [], []
    for sq in board.pieces(chess.ROOK, color):
        f = chess.square_file(sq)
        if f not in own and f not in enemy:
            open_.append(sq)
        elif f not in own:
            semi.append(sq)
    return open_, semi


def rooks_on_seventh(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    enemy_king = board.king(not color)
    enemy_pawns_on_7th = [p for p in board.pieces(chess.PAWN, not color) if rel_rank(p, color) == 6]
    king_on_8th = enemy_king is not None and rel_rank(enemy_king, color) == 7
    if not (enemy_pawns_on_7th or king_on_8th):
        return []
    return [sq for sq in board.pieces(chess.ROOK, color) if rel_rank(sq, color) == 6]


def heavy_batteries(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    heavy = list(board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color))
    out = set()
    for i, a in enumerate(heavy):
        for b in heavy[i + 1:]:
            if chess.square_file(a) != chess.square_file(b):
                continue
            if not (chess.between(a, b) & board.occupied):
                out.update({a, b})
    return sorted(out)


def undeveloped_minors(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    if board.fullmove_number < 10:
        return []
    return [sq for sq, pt in _START_MINORS[color].items()
            if (p := board.piece_at(sq)) is not None and p.color == color and p.piece_type == pt]


def space_count(board: chess.Board, color: chess.Color) -> int:
    """Squares in the opponent's half controlled by our pawns (+ advanced pawns)."""
    controlled = chess.SquareSet()
    advanced = 0
    for p in board.pieces(chess.PAWN, color):
        if rel_rank(p, color) >= 4:
            advanced += 1
        for t in board.attacks(p):
            if rel_rank(t, color) >= 4:
                controlled.add(t)
    return len(controlled) + advanced


def mobility_count(board: chess.Board, color: chess.Color) -> int:
    """Pseudo-legal non-pawn, non-king moves for `color` (turn flipped if needed).

    Pseudo-legal moves are used so the metric is well-defined even when the
    null-move flip produces a position where the other king is in check.
    """
    b = board.copy(stack=False)
    if b.turn != color:
        b.push(chess.Move.null())
    count = 0
    for mv in b.pseudo_legal_moves:
        pt = b.piece_type_at(mv.from_square)
        if pt not in (chess.PAWN, chess.KING):
            count += 1
    return count


# ----------------------------------------------------------------------
def detect(board: chess.Board, color: chess.Color) -> tuple[list[ConceptInstance], dict]:
    them = not color
    ops = outposts(board, color)
    has_pair = len(board.pieces(chess.BISHOP, color)) >= 2 and \
        len({_square_color(s) for s in board.pieces(chess.BISHOP, color)}) == 2
    opp_pair = len(board.pieces(chess.BISHOP, them)) >= 2
    bad = bad_bishops(board, color)
    open_, semi = rook_files(board, color)
    seventh = rooks_on_seventh(board, color)
    battery = heavy_batteries(board, color)
    rim = [s for s in board.pieces(chess.KNIGHT, color) if chess.square_file(s) in (0, 7)]
    undeveloped = undeveloped_minors(board, color)

    space_us, space_them = space_count(board, color), space_count(board, them)
    mob_us, mob_them = mobility_count(board, color), mobility_count(board, them)

    concepts = [
        make("outpost", color, ops, ops, "; ".join(piece_label(board, s) for s in ops)),
        make("bishop_pair", color, has_pair and not opp_pair, board.pieces(chess.BISHOP, color),
             "owns both bishops against an opponent without the pair"),
        make("bad_bishop", color, bad, bad, "; ".join(piece_label(board, s) for s in bad)),
        make("rook_open_file", color, open_, open_,
             ", ".join(f"rook on open {chess.FILE_NAMES[chess.square_file(s)]}-file" for s in open_)),
        make("rook_semi_open_file", color, semi, semi,
             ", ".join(f"rook on half-open {chess.FILE_NAMES[chess.square_file(s)]}-file" for s in semi)),
        make("rook_on_seventh", color, seventh, seventh, f"rook(s) on {', '.join(names(seventh))}"),
        make("heavy_piece_battery", color, battery, battery,
             f"heavy pieces doubled on {', '.join(names(battery))}"),
        make("knight_on_rim", color, rim, rim, f"knight(s) on {', '.join(names(rim))}"),
        make("undeveloped_minor_pieces", color, len(undeveloped) >= 2, undeveloped,
             f"{len(undeveloped)} minor piece(s) still at home"),
        make("space_advantage", color, space_us - space_them >= 3, (),
             f"pawn space {space_us} vs {space_them}"),
        make("mobility_advantage", color, mob_us - mob_them >= 8 and mob_us >= 1.3 * max(1, mob_them), (),
             f"piece mobility {mob_us} vs {mob_them}"),
    ]
    metrics = {"space": space_us, "mobility": mob_us}
    return concepts, metrics
