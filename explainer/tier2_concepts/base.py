"""
base.py — the interface every concept backend must implement.

Tier 2 consumers (delta, prioritizer, dossier builder) only ever call
`ConceptExtractor.extract(board)`; they never know whether the answer came
from bitboard arithmetic or from a linear probe on NNUE activations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import chess

from ..schemas import ConceptReport


class ConceptExtractor(ABC):
    #: short identifier shown in the dossier ("hardcoded" / "svm")
    name: str = "abstract"

    @abstractmethod
    def extract(self, board: chess.Board) -> ConceptReport:
        """Return every catalogued concept (present or absent) for both sides."""

    def extract_fen(self, fen: str) -> ConceptReport:
        return self.extract(chess.Board(fen))
