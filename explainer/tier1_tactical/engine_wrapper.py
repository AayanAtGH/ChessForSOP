"""
engine_wrapper.py — thin, swappable wrapper around any UCI engine.

The rest of Tier 1 only talks to `EngineWrapper`, so Stockfish can be
replaced by the custom C++ engine (chess_restruc.exe) or Lc0 without
touching the probing logic.
"""

from __future__ import annotations

import logging
from typing import Optional

import chess
import chess.engine

from ..config import MATE_SCORE_CP
from ..schemas import EvalScore

log = logging.getLogger(__name__)


def pov_to_eval(score: chess.engine.PovScore) -> EvalScore:
    """Convert a python-chess PovScore into our White-POV EvalScore."""
    white = score.white()
    return EvalScore(cp=int(white.score(mate_score=MATE_SCORE_CP)), mate=white.mate())


class EngineWrapper:
    """Context-managed UCI engine with graceful MultiPV fallback."""

    def __init__(self, path: str, threads: int = 2, hash_mb: int = 128):
        self.path = path
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._threads = threads
        self._hash_mb = hash_mb
        self.supports_multipv = True

    # -------------------------------------------------- lifecycle
    def open(self) -> "EngineWrapper":
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.path)
            opts = self._engine.options
            cfg = {}
            if "Threads" in opts:
                cfg["Threads"] = self._threads
            if "Hash" in opts:
                cfg["Hash"] = self._hash_mb
            if cfg:
                self._engine.configure(cfg)
            self.supports_multipv = "MultiPV" in opts
            log.info("Engine opened: %s (MultiPV=%s)", self.name, self.supports_multipv)
        return self

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:  # engine may already be dead
                pass
            self._engine = None

    def __enter__(self) -> "EngineWrapper":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -------------------------------------------------- properties
    @property
    def engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self.open()
        return self._engine  # type: ignore[return-value]

    @property
    def name(self) -> str:
        if self._engine is None:
            return self.path
        return self._engine.id.get("name", self.path)

    # -------------------------------------------------- analysis
    def analyse(
        self,
        board: chess.Board,
        depth: int,
        multipv: int = 1,
        root_moves: Optional[list[chess.Move]] = None,
    ) -> list[dict]:
        """
        Run a fixed-depth search. Always returns a *list* of info dicts
        (one per PV), sorted best-first, regardless of MultiPV support.
        """
        if not self.supports_multipv:
            multipv = 1
        limit = chess.engine.Limit(depth=depth)
        infos = self.engine.analyse(board, limit, multipv=multipv, root_moves=root_moves)
        if isinstance(infos, dict):
            infos = [infos]
        return [i for i in infos if "pv" in i and i["pv"]]
