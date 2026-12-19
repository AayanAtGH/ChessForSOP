"""
dossier_builder.py — fuses Tier 1 + Tier 2 + Tier 3 into one
PositionDossier, the only object Tier 4 ever sees.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import chess

from ..config import ExplainerConfig
from ..schemas import CounterfactualReport, PositionDossier
from ..tier1_tactical import TacticalProber
from ..tier2_concepts import ConceptExtractor, compute_concept_delta, diff_reports, prioritize
from ..tier3_retrieval import PrecedentRetriever

log = logging.getLogger(__name__)


class DossierBuilder:
    def __init__(
        self,
        prober: TacticalProber,
        extractor: ConceptExtractor,
        cfg: ExplainerConfig,
        retriever: Optional[PrecedentRetriever] = None,
    ):
        self.prober = prober
        self.extractor = extractor
        self.cfg = cfg
        self.retriever = retriever

    # ------------------------------------------------------------------
    def build(self, board: chess.Board) -> PositionDossier:
        """
        Build the dossier for `board`. If the board carries a move stack, the
        last move is used to compute a concept delta ("what did that move change?").
        """
        t0 = time.time()
        tactical = self.prober.analyse_position(board)
        t1 = time.time()
        concepts = self.extractor.extract(board)

        last_delta = None
        if board.move_stack:
            prev = board.copy()
            last = prev.pop()
            last_delta = diff_reports(self.extractor.extract(prev), concepts, [prev.san(last)])
        t2 = time.time()

        top = prioritize(concepts, self.cfg.top_k_concepts, tactical, last_delta)

        precedents = []
        tier3_label = "off"
        if self.retriever is not None and self.retriever.mode != "off":
            try:
                precedents = self.retriever.retrieve(board, concepts, tactical)
                tier3_label = self.retriever.name
            except Exception as exc:
                log.warning("Tier 3 retrieval failed (%s); continuing without precedents.", exc)
                tier3_label = f"error ({exc})"
        t3 = time.time()

        return PositionDossier(
            fen=board.fen(),
            side_to_move="white" if board.turn == chess.WHITE else "black",
            tactical=tactical,
            concepts=concepts,
            top_concepts=top,
            last_move_delta=last_delta,
            precedents=precedents,
            counterfactuals=[],
            metadata={
                "concept_backend": self.extractor.name,
                "engine": tactical.engine_name,
                "depth": tactical.depth,
                "tier3_retrieval": tier3_label,
                "timing_s": {
                    "tier1": round(t1 - t0, 2),
                    "tier2": round(t2 - t1, 2),
                    "tier3": round(t3 - t2, 3),
                },
            },
        )

    # ------------------------------------------------------------------
    def counterfactual(self, board: chess.Board, move: chess.Move,
                       dossier: Optional[PositionDossier] = None) -> CounterfactualReport:
        """
        Ground-truth answer to "what if <move>?" on `board`:
        engine verdict + refutation line + concept delta over (move, best reply).
        """
        best_lines = dossier.tactical.candidate_lines if (
            dossier and dossier.fen == board.fen() and dossier.tactical.candidate_lines) else None
        cf = self.prober.probe_counterfactual_move(board, move, best_lines)

        # Concept delta over the move and the engine's reply (2 plies) —
        # this is what reveals *why* a move fails or succeeds.
        moves = [move]
        after = board.copy(stack=False)
        after.push(move)
        if cf.refutation_pv_san:
            try:
                moves.append(after.parse_san(cf.refutation_pv_san[0]))
            except ValueError:
                pass
        base = dossier.concepts if dossier and dossier.fen == board.fen() else None
        cf.concept_delta = compute_concept_delta(self.extractor, board, moves, base)
        return cf
