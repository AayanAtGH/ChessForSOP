"""
pawn_structure.py — exact pawn-structure concepts from bitboards.

Concepts: isolated_pawn, isolated_queen_pawn, doubled_pawns, backward_pawn,
passed_pawn, pawn_lever, hanging_pawns, many_pawn_islands.
"""

from __future__ import annotations

import chess

from ...schemas import ConceptInstance
from ._utils import forward, make, names, pawn_files, rel_rank


# ----------------------------------------------------------------------
# Individual detectors (each returns the list of affected squares)
# ----------------------------------------------------------------------
def isolated_pawns(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    files = pawn_files(board, color)
    return [sq for f, sqs in files.items()
            if (f - 1) not in files and (f + 1) not in files for sq in sqs]


def doubled_pawns(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    return [sq for sqs in pawn_files(board, color).values() if len(sqs) > 1 for sq in sqs]


def passed_pawns(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    enemy = board.pieces(chess.PAWN, not color)
    out = []
    for sq in board.pieces(chess.PAWN, color):
        f, r = chess.square_file(sq), rel_rank(sq, color)
        blocked = any(
            abs(chess.square_file(e) - f) <= 1 and rel_rank(e, color) > r
            for e in enemy
        )
        if not blocked:
            out.append(sq)
    return out


def backward_pawns(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    own = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, not color)
    isolated = set(isolated_pawns(board, color))
    out = []
    for sq in own:
        if sq in isolated:
            continue
        f, r = chess.square_file(sq), rel_rank(sq, color)
        # Any neighbour level with or behind it could still support it.
        supported_later = any(
            abs(chess.square_file(o) - f) == 1 and rel_rank(o, color) <= r for o in own
        )
        if supported_later:
            continue
        stop = sq + 8 * forward(color)
        if not (0 <= stop < 64):
            continue
        stop_attacked_by_pawn = bool(board.attackers(not color, stop) & enemy)
        if stop_attacked_by_pawn:
            out.append(sq)
    return out


def pawn_levers(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    enemy = board.pieces(chess.PAWN, not color)
    return [sq for sq in board.pieces(chess.PAWN, color) if board.attacks(sq) & enemy]


def pawn_islands(board: chess.Board, color: chess.Color) -> list[list[int]]:
    files = sorted(pawn_files(board, color))
    islands: list[list[int]] = []
    for f in files:
        if islands and islands[-1][-1] == f - 1:
            islands[-1].append(f)
        else:
            islands.append([f])
    return islands


def hanging_pawns(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    files = pawn_files(board, color)
    enemy_files = pawn_files(board, not color)
    for island in pawn_islands(board, color):
        if len(island) != 2:
            continue
        a, b = island
        if len(files[a]) != 1 or len(files[b]) != 1:
            continue
        sa, sb = files[a][0], files[b][0]
        same_rank = chess.square_rank(sa) == chess.square_rank(sb)
        half_open = a not in enemy_files and b not in enemy_files
        central = {a, b} & {2, 3, 4}           # c, d, e files
        if same_rank and half_open and central and rel_rank(sa, color) >= 2:
            return [sa, sb]
    return []


# ----------------------------------------------------------------------
# Module entry point
# ----------------------------------------------------------------------
def detect(board: chess.Board, color: chess.Color) -> tuple[list[ConceptInstance], dict]:
    iso = isolated_pawns(board, color)
    iqp = [s for s in iso if chess.square_file(s) == 3]
    dbl = doubled_pawns(board, color)
    bwd = backward_pawns(board, color)
    pas = passed_pawns(board, color)
    lev = pawn_levers(board, color)
    hng = hanging_pawns(board, color)
    islands = pawn_islands(board, color)

    def most_advanced(sqs):
        if not sqs:
            return ""
        best = max(sqs, key=lambda s: rel_rank(s, color))
        return f"most advanced on {chess.square_name(best)} (relative rank {rel_rank(best, color) + 1})"

    concepts = [
        make("isolated_pawn", color, iso, iso, f"isolated pawn(s) on {', '.join(names(iso))}"),
        make("isolated_queen_pawn", color, iqp, iqp, "isolated d-pawn"),
        make("doubled_pawns", color, dbl, dbl, f"doubled on {', '.join(names(dbl))}"),
        make("backward_pawn", color, bwd, bwd, f"backward pawn(s) on {', '.join(names(bwd))}"),
        make("passed_pawn", color, pas, pas, most_advanced(pas)),
        make("pawn_lever", color, lev, lev, f"pawn(s) on {', '.join(names(lev))} can capture an enemy pawn"),
        make("hanging_pawns", color, hng, hng, f"hanging pawns on {', '.join(names(hng))}"),
        make("many_pawn_islands", color, len(islands) >= 3, (),
             f"{len(islands)} pawn islands"),
    ]
    metrics = {"pawn_islands": len(islands), "passed_pawns": len(pas)}
    return concepts, metrics
