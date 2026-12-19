"""
move_parser.py — find chess moves inside free-text user messages.

Used by the dialogue manager to intercept "what if I play Nxe5?" style
questions *before* they reach the LLM, so the engine — not the LLM —
decides whether the move works.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import chess

# SAN-ish tokens, castling (O-O / 0-0) and UCI (e2e4, e7e8q).
_TOKEN_RE = re.compile(
    r"(?<![\w-])("
    r"[Oo0]-[Oo0](?:-[Oo0])?"
    r"|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]"
    r"|[a-h]x[a-h][1-8](?:=?[QRBNqrbn])?"
    r"|[a-h][1-8][a-h][1-8][qrbn]?"
    r"|[a-h][1-8](?:=?[QRBNqrbn])?"
    r")[+#!?]*(?![\w])"
)

# Words that signal a hypothetical / alternative move.
_TRIGGERS = re.compile(
    r"\b(what if|what about|how about|why not|instead|play|plays|playing|played|"
    r"push|try|consider|can i|could i|should i|move|go|take|takes|capture)\b",
    re.IGNORECASE,
)
_OPPONENT_HINT = re.compile(r"\b(they|opponent|he|she|black plays|white plays|"
                            r"black play|white play|reply|respond)\b", re.IGNORECASE)


@dataclass
class ParsedMove:
    move: chess.Move
    san: str
    token: str
    by_side_to_move: bool        # False => move belongs to the opponent (null-move board)
    board: chess.Board           # board on which the move is legal


def _normalise(token: str) -> str:
    t = token.rstrip("+#!?")
    if t[0] in "Oo0" and "-" in t:
        return t.replace("0", "O").replace("o", "O")
    if "=" not in t and len(t) >= 3 and t[-1] in "QRBNqrbn" and t[-2] in "18" and not t[0].isupper():
        t = t[:-1] + "=" + t[-1].upper()        # e8Q -> e8=Q
    return t


def _try_parse(board: chess.Board, token: str) -> Optional[chess.Move]:
    t = _normalise(token)
    if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", t):
        try:
            mv = chess.Move.from_uci(t)
            return mv if mv in board.legal_moves else None
        except ValueError:
            return None
    try:
        return board.parse_san(t)
    except ValueError:
        return None


def _is_unambiguous_move_token(token: str) -> bool:
    """Piece moves, captures, castling and UCI are clearly moves; 'e5' may just be a square."""
    t = token.rstrip("+#!?")
    return t[0] in "KQRBNOo0" or "x" in t or bool(re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", t))


def find_moves(text: str, board: chess.Board) -> list[ParsedMove]:
    """Return every move mentioned in `text` that is legal for either side."""
    has_trigger = bool(_TRIGGERS.search(text))
    prefer_opponent = bool(_OPPONENT_HINT.search(text))

    flipped: Optional[chess.Board] = None
    if not board.is_check():
        flipped = board.copy(stack=False)
        flipped.push(chess.Move.null())
        flipped = chess.Board(flipped.fen())

    found: list[ParsedMove] = []
    for m in _TOKEN_RE.finditer(text):
        token = m.group(1)
        if not (has_trigger or _is_unambiguous_move_token(token)):
            continue
        order = [(flipped, False), (board, True)] if prefer_opponent else [(board, True), (flipped, False)]
        for b, own in order:
            if b is None:
                continue
            mv = _try_parse(b, token)
            if mv is not None:
                found.append(ParsedMove(mv, b.san(mv), token, own, b))
                break
    return found


def parse_single_move(text: str, board: chess.Board) -> Optional[chess.Move]:
    """Strict parser for commands like '/play Nf3' (side to move only)."""
    return _try_parse(board, text.strip())
