"""
extractor.py — the hardcoded (symbolic) concept backend.

Simply runs every detector module for both colours and merges the
results into a ConceptReport. To add a new family of concepts: write a
module exposing `detect(board, color) -> (concepts, metrics)`, register
the concept keys in concept_catalog.py, and append the module to
DETECTORS below.
"""

from __future__ import annotations

import chess

from ...schemas import ConceptReport
from ..base import ConceptExtractor
from ..concept_catalog import color_name
from . import king_safety, material, pawn_structure, piece_activity, tactics_static
from .material import game_phase

DETECTORS = [pawn_structure, piece_activity, king_safety, tactics_static, material]


class HardcodedConceptExtractor(ConceptExtractor):
    name = "hardcoded"

    def extract(self, board: chess.Board) -> ConceptReport:
        concepts, metrics = [], {"phase": game_phase(board)}
        for color in (chess.WHITE, chess.BLACK):
            side_metrics = {}
            for module in DETECTORS:
                c, m = module.detect(board, color)
                concepts.extend(c)
                side_metrics.update(m)
            metrics[color_name(color)] = side_metrics
        return ConceptReport(fen=board.fen(), backend=self.name, concepts=concepts, metrics=metrics)
