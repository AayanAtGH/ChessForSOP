"""
move_verifier.py — post-generation hallucination filter.

Every move-like token in the LLM's answer must belong to the set of moves
the backend actually produced (legal moves at the root for both sides,
engine PVs, threat line, counterfactual lines, last move). Anything else
is flagged as a hallucination.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import chess

from ..schemas import PositionDossier

# A move token, optionally preceded by a move number ("12." / "12...").
_MOVE_RE = re.compile(
    r"(?<![\w-])(?P<num>\d+\.(?:\.\.)?\s*|\.\.\.\s*)?"
    r"(?P<mv>O-O-O|O-O|0-0-0|0-0"
    r"|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]"
    r"|[a-h]x[a-h][1-8](?:=[QRBN])?"
    r"|[a-h][1-8](?:=[QRBN])?)"
    r"[+#]?(?![\w])"
)


def _norm(san: str) -> str:
    return san.rstrip("+#!?").replace("0", "O")


def _loose(san: str) -> str:
    """Piece letter + destination ('Nbd7' -> 'Nd7', 'exd5' -> 'Pd5')."""
    s = _norm(san)
    if s.startswith("O-O"):
        return s
    dest = re.findall(r"[a-h][1-8]", s)
    piece = s[0] if s[0] in "KQRBN" else "P"
    return piece + (dest[-1] if dest else s)


@dataclass
class VerificationResult:
    ok: bool
    checked: list[str] = field(default_factory=list)
    illegal: list[str] = field(default_factory=list)


def allowed_moves(dossier: PositionDossier) -> set[str]:
    board = chess.Board(dossier.fen)
    allowed: set[str] = {board.san(m) for m in board.legal_moves}
    if not board.is_check():
        flipped = board.copy(stack=False)
        flipped.push(chess.Move.null())
        allowed |= {flipped.san(m) for m in flipped.legal_moves}

    t = dossier.tactical
    for c in t.candidate_lines:
        allowed.update(c.pv_san)
    if t.threat:
        allowed.update(t.threat.threat_pv_san)
    for cf in dossier.counterfactuals:
        allowed.add(cf.move_san)
        allowed.add(cf.best_move_san)
        allowed.update(cf.refutation_pv_san)
        if cf.concept_delta:
            allowed.update(cf.concept_delta.moves_san)
    if dossier.last_move_delta:
        allowed.update(dossier.last_move_delta.moves_san)
    for prec in dossier.precedents:
        if prec.master_move_san:
            allowed.add(prec.master_move_san)
        allowed.update(prec.continuation_san)

    normed = {_norm(s) for s in allowed}
    return normed | {_loose(s) for s in normed}


def extract_move_tokens(text: str) -> list[str]:
    """
    Move-like tokens. Bare pawn squares ('e5') are only treated as moves when
    preceded by a move number, because 'the e5 square' is not a move.
    """
    out = []
    for m in _MOVE_RE.finditer(text):
        mv = m.group("mv")
        is_bare_square = re.fullmatch(r"[a-h][1-8]", mv) is not None
        if is_bare_square and not m.group("num"):
            continue
        out.append(mv)
    return out


def verify(text: str, dossier: PositionDossier) -> VerificationResult:
    allowed = allowed_moves(dossier)
    tokens = extract_move_tokens(text)
    illegal = []
    for tok in tokens:
        n = _norm(tok)
        if n not in allowed and _loose(n) not in allowed and tok not in illegal:
            illegal.append(tok)
    return VerificationResult(ok=not illegal, checked=tokens, illegal=illegal)
