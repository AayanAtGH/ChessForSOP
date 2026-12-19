"""
dialogue_manager.py — multi-turn conversation router.

Per user message:
  1. Commands (/fen, /play, /undo, /dossier, /prompt, /help) are handled directly.
  2. Otherwise, move mentions are intercepted (core.move_parser). If one is
     found, Tier 1 + Tier 2 compute a CounterfactualReport *before* the LLM
     sees the question — the LLM only explains a verified result.
  3. The prompt is rebuilt from the current dossier + all counterfactuals on
     this position + a sliding window of recent turns.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import chess

from ..config import MAX_HISTORY_TURNS, ExplainerConfig
from ..schemas import CounterfactualReport, PositionDossier
from ..tier4_synthesis import LLMCoach
from .dossier_builder import DossierBuilder
from .move_parser import find_moves, parse_single_move

log = logging.getLogger(__name__)

HELP = """Commands:
  /fen <FEN>      load a new position
  /play <move>    actually play a move (SAN or UCI) and re-analyse
  /undo           take back the last played move
  /dossier        print the raw dossier (JSON)
  /prompt         print the last prompt sent to the LLM
  /help           this help
  /quit           exit
Anything else is a question for the coach, e.g. "explain this position"
or "what if I play Nxe5?"."""


class DialogueManager:
    def __init__(self, builder: DossierBuilder, coach: LLMCoach, cfg: ExplainerConfig,
                 board: Optional[chess.Board] = None):
        self.builder = builder
        self.coach = coach
        self.cfg = cfg
        self.board = board or chess.Board()
        self.history: list[tuple[str, str]] = []
        self.dossier: Optional[PositionDossier] = None
        self._cf_cache: dict[tuple[str, str], CounterfactualReport] = {}
        self.last_prompt: str = ""

    # ------------------------------------------------------------------
    def ensure_dossier(self) -> PositionDossier:
        if self.dossier is None or self.dossier.fen != self.board.fen():
            log.info("building dossier for %s", self.board.fen())
            self.dossier = self.builder.build(self.board)
        return self.dossier

    def _reset_position(self, board: chess.Board) -> None:
        self.board = board
        self.dossier = None
        self.history.clear()           # old dialogue refers to another position

    # ------------------------------------------------------------------
    def handle(self, message: str) -> str:
        msg = message.strip()
        if not msg:
            return ""
        if msg.startswith("/"):
            return self._command(msg)

        dossier = self.ensure_dossier()
        focus = None
        parsed = find_moves(msg, self.board)
        if parsed:
            pm = parsed[0]                       # one counterfactual per turn keeps prompts focused
            key = (pm.board.fen(), pm.move.uci())
            cf = self._cf_cache.get(key)
            if cf is None:
                cf = self.builder.counterfactual(pm.board, pm.move, dossier if pm.by_side_to_move else None)
                self._cf_cache[key] = cf
            if all(c.move_uci != cf.move_uci or c.played_by != cf.played_by for c in dossier.counterfactuals):
                dossier.counterfactuals.append(cf)
            focus = (cf, pm.board.fen(), not pm.by_side_to_move)

        resp = self.coach.answer(dossier, msg, self.history[-2 * MAX_HISTORY_TURNS:], focus)
        self.last_prompt = f"[SYSTEM]\n{resp.system}\n\n[PROMPT]\n{resp.prompt}"
        self.history.append(("user", msg))
        self.history.append(("coach", resp.text))
        return resp.text

    # ------------------------------------------------------------------
    def _command(self, msg: str) -> str:
        cmd, _, arg = msg.partition(" ")
        cmd, arg = cmd.lower(), arg.strip()

        if cmd == "/help":
            return HELP
        if cmd == "/fen":
            try:
                self._reset_position(chess.Board(arg))
            except ValueError as exc:
                return f"Invalid FEN: {exc}"
            return f"Loaded position. {self.board.turn and 'White' or 'Black'} to move."
        if cmd == "/play":
            mv = parse_single_move(arg, self.board)
            if mv is None:
                return f"'{arg}' is not a legal move here."
            san = self.board.san(mv)
            self.board.push(mv)
            self.dossier = None
            self.history.append(("user", f"(played {san})"))
            return f"Played {san}. Ask me about the new position."
        if cmd == "/undo":
            if not self.board.move_stack:
                return "Nothing to undo."
            mv = self.board.pop()
            self.dossier = None
            return f"Took back {mv.uci()}."
        if cmd == "/dossier":
            return json.dumps(self.ensure_dossier().to_dict(), indent=2)
        if cmd == "/prompt":
            return self.last_prompt or "(no prompt sent yet)"
        return f"Unknown command {cmd}. Type /help."
