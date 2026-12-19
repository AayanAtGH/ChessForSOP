"""
concept_delta.py — what changed conceptually between two positions?

Δc = concepts(after) − concepts(before). Works with *any* backend because
it only compares two ConceptReports produced by the same extractor:

* hardcoded -> presence flips + square-set changes ("a new isolated pawn on c6")
* svm       -> presence flips + probability shifts ("king safety probe weakened")
"""

from __future__ import annotations

from typing import Iterable

import chess

from ..schemas import ConceptChange, ConceptDelta, ConceptInstance, ConceptReport
from .base import ConceptExtractor

PROB_SHIFT_THRESHOLD = 0.25   # SVM: minimum change in p(present) to report


def _p_present(c: ConceptInstance | None) -> float:
    if c is None:
        return 0.0
    return c.confidence if c.present else 1.0 - c.confidence


def diff_reports(before: ConceptReport, after: ConceptReport,
                 moves_san: Iterable[str] = ()) -> ConceptDelta:
    b_map, a_map = before.by_key(), after.by_key()
    changes: list[ConceptChange] = []

    for key in sorted(set(b_map) | set(a_map)):
        cb, ca = b_map.get(key), a_map.get(key)
        pb, pa = _p_present(cb), _p_present(ca)
        was, now = bool(cb and cb.present), bool(ca and ca.present)
        sq_b = cb.squares if cb else []
        sq_a = ca.squares if ca else []

        if not was and now:
            change = "appeared"
        elif was and not now:
            change = "disappeared"
        elif was and now and set(sq_b) != set(sq_a) and (sq_b or sq_a):
            change = "strengthened" if len(sq_a) > len(sq_b) else \
                     "weakened" if len(sq_a) < len(sq_b) else "relocated"
        elif abs(pa - pb) >= PROB_SHIFT_THRESHOLD and (ca and ca.source.startswith("svm")):
            change = "strengthened" if pa > pb else "weakened"
        else:
            continue

        changes.append(ConceptChange(
            qualified_key=key, change=change,
            before=round(pb, 3), after=round(pa, 3),
            squares_before=sq_b, squares_after=sq_a,
            detail=(ca.detail if ca and ca.present else (cb.detail if cb else "")),
        ))

    metric_changes = {}
    for side in ("white", "black"):
        mb, ma = before.metrics.get(side, {}), after.metrics.get(side, {})
        for k in set(mb) & set(ma):
            if mb[k] != ma[k]:
                metric_changes[f"{side}.{k}"] = {"before": mb[k], "after": ma[k]}

    return ConceptDelta(
        fen_before=before.fen, fen_after=after.fen,
        moves_san=list(moves_san), changes=changes, metric_changes=metric_changes,
    )


def compute_concept_delta(extractor: ConceptExtractor, board_before: chess.Board,
                          moves: list[chess.Move],
                          report_before: ConceptReport | None = None) -> ConceptDelta:
    """Apply `moves` to `board_before` and diff the concept reports."""
    before = report_before or extractor.extract(board_before)
    b = board_before.copy(stack=False)
    sans = []
    for mv in moves:
        sans.append(b.san(mv))
        b.push(mv)
    after = extractor.extract(b)
    return diff_reports(before, after, sans)
