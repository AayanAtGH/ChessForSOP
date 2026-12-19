"""
tactical_prober.py — Tier 1: calculated ground truth.

Public functions
----------------
* get_multipv(board)                   -> list[CandidateLine]
* probe_null_move_threat(board, eval)  -> ThreatReport
* probe_counterfactual_move(board, mv) -> CounterfactualReport
* analyse_position(board)              -> TacticalReport   (all of the above)

Nothing here interprets chess *strategically*; it only reports what the
engine calculated. Strategic meaning is Tier 2's job.
"""

from __future__ import annotations

import logging
from typing import Optional

import chess

from ..config import MOVE_QUALITY_THRESHOLDS, THREAT_SIGNIFICANCE_CP, ExplainerConfig
from ..schemas import (
    CandidateLine,
    CounterfactualReport,
    EvalScore,
    TacticalReport,
    ThreatReport,
)
from .engine_wrapper import EngineWrapper, pov_to_eval
from .line_motifs import classify_line, pv_to_san

log = logging.getLogger(__name__)


def _color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def classify_cp_loss(cp_loss: int) -> str:
    for threshold, label in MOVE_QUALITY_THRESHOLDS:
        if cp_loss <= threshold:
            return label
    return "blunder"


class TacticalProber:
    def __init__(self, engine: EngineWrapper, config: ExplainerConfig):
        self.engine = engine
        self.cfg = config
        self._root_cache: dict[str, list[CandidateLine]] = {}

    # ------------------------------------------------------------------
    # Multi-PV
    # ------------------------------------------------------------------
    def get_multipv(self, board: chess.Board, depth: Optional[int] = None,
                    multipv: Optional[int] = None) -> list[CandidateLine]:
        depth = depth or self.cfg.depth
        multipv = multipv or self.cfg.multipv
        key = f"{board.fen()}|{depth}|{multipv}"
        if key in self._root_cache:
            return self._root_cache[key]

        infos = self.engine.analyse(board, depth=depth, multipv=multipv)
        lines: list[CandidateLine] = []
        for rank, info in enumerate(infos, start=1):
            pv = info["pv"]
            pv_san = pv_to_san(board, pv)
            if not pv_san:
                continue
            lines.append(CandidateLine(
                rank=rank,
                move_san=pv_san[0],
                move_uci=pv[0].uci(),
                score=pov_to_eval(info["score"]),
                pv_san=pv_san,
                pv_uci=[m.uci() for m in pv[:len(pv_san)]],
                motifs=classify_line(board, pv),
            ))
        self._root_cache[key] = lines
        return lines

    # ------------------------------------------------------------------
    # Null-move threat probe
    # ------------------------------------------------------------------
    def probe_null_move_threat(self, board: chess.Board,
                               root_eval: EvalScore) -> ThreatReport:
        """
        "If I passed, what would my opponent do?"  We hand the move to the
        opponent (null move), search shallowly, and compare the result with
        the real evaluation. A large gain for the opponent == a real threat.
        """
        if board.is_check():
            return ThreatReport(has_threat=False, note="side to move is in check; null move illegal")

        flipped = board.copy(stack=False)
        flipped.push(chess.Move.null())
        flipped = chess.Board(flipped.fen())       # drop the null move from the stack
        if not flipped.is_valid() or flipped.is_game_over():
            return ThreatReport(has_threat=False, note="null-move position invalid or terminal")

        infos = self.engine.analyse(flipped, depth=self.cfg.threat_depth, multipv=1)
        if not infos:
            return ThreatReport(has_threat=False, note="engine returned no PV")

        opponent_is_white = flipped.turn == chess.WHITE
        null_eval = pov_to_eval(infos[0]["score"])
        gain = null_eval.for_side(opponent_is_white) - root_eval.for_side(opponent_is_white)
        pv_san = pv_to_san(flipped, infos[0]["pv"])

        has_threat = gain >= THREAT_SIGNIFICANCE_CP and bool(pv_san)
        return ThreatReport(
            has_threat=has_threat,
            threat_move_san=pv_san[0] if pv_san else None,
            threat_pv_san=pv_san[:6],
            magnitude_cp=int(gain),
            note=("opponent would gain significantly if allowed a free move"
                  if has_threat else "no significant threat detected"),
        )

    # ------------------------------------------------------------------
    # Counterfactual ("what if I play X?")
    # ------------------------------------------------------------------
    def probe_counterfactual_move(self, board: chess.Board, move: chess.Move,
                                  best_lines: Optional[list[CandidateLine]] = None
                                  ) -> CounterfactualReport:
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {move.uci()} in {board.fen()}")

        depth = self.cfg.counterfactual_depth
        mover_white = board.turn == chess.WHITE
        # Use the cached root analysis when available so "best" is consistent
        # with what the dossier already told the LLM.
        best_lines = best_lines or self.get_multipv(board)
        best = best_lines[0]

        # Searching with root_moves=[move] gives a PV that starts with the move.
        infos = self.engine.analyse(board, depth=depth, multipv=1, root_moves=[move])
        if infos:
            score_after = pov_to_eval(infos[0]["score"])
            pv = infos[0]["pv"]
        else:  # e.g. the move delivers mate/stalemate immediately
            after = board.copy(stack=False)
            after.push(move)
            score_after = EvalScore(cp=0) if not after.is_checkmate() else \
                EvalScore(cp=100_000 if mover_white else -100_000, mate=0)
            pv = [move]

        if move.uci() == best.move_uci:
            cp_loss = 0
        else:
            cp_loss = max(0, best.score.for_side(mover_white) - score_after.for_side(mover_white))

        pv_san = pv_to_san(board, pv)
        return CounterfactualReport(
            move_san=board.san(move),
            move_uci=move.uci(),
            played_by=_color_name(board.turn),
            score_after=score_after,
            best_move_san=best.move_san,
            best_score=best.score,
            cp_loss=int(cp_loss),
            quality=classify_cp_loss(int(cp_loss)),
            refutation_pv_san=pv_san[1:8],        # what happens *after* the move
            motifs=classify_line(board, pv),
        )

    # ------------------------------------------------------------------
    # Full Tier-1 report
    # ------------------------------------------------------------------
    def analyse_position(self, board: chess.Board) -> TacticalReport:
        if board.is_game_over():
            outcome = board.outcome()
            return TacticalReport(
                fen=board.fen(), side_to_move=_color_name(board.turn),
                engine_name=self.engine.name, depth=0,
                evaluation=EvalScore(cp=0), candidate_lines=[], threat=None,
                is_check=board.is_check(), is_game_over=True,
                game_over_reason=outcome.termination.name if outcome else "unknown",
            )

        lines = self.get_multipv(board)
        root_eval = lines[0].score if lines else EvalScore(cp=0)
        threat = self.probe_null_move_threat(board, root_eval)
        return TacticalReport(
            fen=board.fen(),
            side_to_move=_color_name(board.turn),
            engine_name=self.engine.name,
            depth=self.cfg.depth,
            evaluation=root_eval,
            candidate_lines=lines,
            threat=threat,
            is_check=board.is_check(),
        )
