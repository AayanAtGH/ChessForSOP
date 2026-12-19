"""
concept_prioritizer.py — pick the k concepts that actually matter.

A position typically has 10–25 "present" concepts; dumping all of them on
the LLM produces generic, list-like commentary. Salience combines:

    salience = base_weight(concept) * confidence
             + delta bonus        (concept just appeared / changed)
             + PV relevance       (concept squares touched by the engine's best line)
             + threat relevance   (concept squares touched by the null-move threat)
             + urgency            (e.g. a hanging piece of the side NOT to move)
"""

from __future__ import annotations

from typing import Optional

import chess

from ..schemas import ConceptDelta, ConceptReport, PrioritizedConcept, TacticalReport
from .concept_catalog import spec

DELTA_BONUS = {"appeared": 0.8, "strengthened": 0.4, "relocated": 0.3, "weakened": 0.2}
PV_BONUS = 0.6
THREAT_BONUS = 0.5
URGENCY_BONUS = 0.6
PV_PLIES = 4


def _squares_of_uci(moves: list[str]) -> set[str]:
    out = set()
    for u in moves:
        try:
            mv = chess.Move.from_uci(u)
        except ValueError:
            continue
        out.add(chess.square_name(mv.from_square))
        out.add(chess.square_name(mv.to_square))
    return out


def _squares_of_san(fen: str, sans: list[str]) -> set[str]:
    b = chess.Board(fen)
    out = set()
    for s in sans:
        try:
            mv = b.parse_san(s)
        except ValueError:
            break
        out |= {chess.square_name(mv.from_square), chess.square_name(mv.to_square)}
        b.push(mv)
    return out


def prioritize(report: ConceptReport, k: int,
               tactical: Optional[TacticalReport] = None,
               delta: Optional[ConceptDelta] = None) -> list[PrioritizedConcept]:
    side_to_move = chess.Board(report.fen).turn
    stm_name = "white" if side_to_move == chess.WHITE else "black"

    pv_squares: set[str] = set()
    threat_squares: set[str] = set()
    if tactical and tactical.candidate_lines:
        pv_squares = _squares_of_uci(tactical.candidate_lines[0].pv_uci[:PV_PLIES])
    if tactical and tactical.threat and tactical.threat.has_threat:
        flipped = chess.Board(report.fen)
        flipped.push(chess.Move.null())
        threat_squares = _squares_of_san(flipped.fen(), tactical.threat.threat_pv_san[:2])

    delta_map = {c.qualified_key: c for c in delta.changes} if delta else {}

    ranked: list[PrioritizedConcept] = []
    for c in report.present():
        s = spec(c.key)
        score = s.base_weight * c.confidence
        reasons = [f"base weight {s.base_weight}"]

        if c.qualified_key in delta_map:
            ch = delta_map[c.qualified_key].change
            score += DELTA_BONUS.get(ch, 0.0)
            reasons.append(f"{ch} after the last move")

        sq = set(c.squares)
        if sq & pv_squares:
            score += PV_BONUS
            reasons.append("involved in the engine's main line")
        if sq & threat_squares:
            score += THREAT_BONUS
            reasons.append("involved in the opponent's threat")

        if c.key == "hanging_piece" and c.side != stm_name:
            score += URGENCY_BONUS
            reasons.append("can be captured right now")
        if c.key in ("pinned_piece", "fork") and c.category == "tactics":
            score += 0.2

        ranked.append(PrioritizedConcept(concept=c, salience=round(score, 3), reasons=reasons))

    ranked.sort(key=lambda p: p.salience, reverse=True)
    return ranked[:k]
