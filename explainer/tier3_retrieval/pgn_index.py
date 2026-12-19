"""
pgn_index.py — fast byte-offset index for extracting master-game metadata
and multi-ply continuations from a PGN corpus (e.g. `SOP_trial/Kasparov.pgn`).

Scanning the PGN once records each game's exact byte offset and headers in a
lightweight JSON sidecar (~250 KB for 2,128 Kasparov games). Subsequent lookups
seek directly to `offset` and parse only that single game (< 1 ms).
"""

from __future__ import annotations

import io
import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import chess
import chess.pgn

from ..config import DEFAULT_TRAINING_PGN, KASPAROV_PGN_INDEX_PATH

log = logging.getLogger(__name__)

_HEADER_RE = re.compile(rb'^\[(\w+)\s+"(.*)"\]\s*$')
_KEEP_HEADERS = ("Event", "Site", "Date", "Round", "White", "Black", "Result", "ECO")


def _four_field_fen(fen: str) -> str:
    return " ".join(fen.split()[:4])


def build_pgn_index(pgn_path: Path, index_path: Optional[Path] = None) -> dict:
    """
    Scan `pgn_path` in binary mode and record exact byte offsets + headers
    indexed by 0-based `game_idx` (matching `chess.pgn.read_game` order).
    """
    pgn_path = Path(pgn_path)
    games: list[dict] = []

    with open(pgn_path, "rb") as f:
        cur_offset: Optional[int] = None
        cur_headers: dict[str, str] = {}
        in_headers = False

        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break

            stripped = line.strip()
            if line.startswith(b"[Event "):
                if cur_offset is not None:
                    games.append(_finalize_entry(cur_offset, cur_headers))
                cur_offset = pos
                cur_headers = {}
                in_headers = True

            if in_headers:
                if not stripped:
                    in_headers = False
                else:
                    m = _HEADER_RE.match(stripped)
                    if m:
                        k = m.group(1).decode("latin-1", errors="replace")
                        if k in _KEEP_HEADERS:
                            cur_headers[k] = m.group(2).decode("utf-8", errors="replace")

        if cur_offset is not None:
            games.append(_finalize_entry(cur_offset, cur_headers))

    payload = {
        "pgn_path": str(pgn_path.resolve()),
        "pgn_size": pgn_path.stat().st_size,
        "n_games": len(games),
        "games": games,
    }

    if index_path is not None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(payload), encoding="utf-8")
        log.info("Built PGN index (%d games) -> %s", len(games), index_path)

    return payload


def _finalize_entry(offset: int, headers: dict[str, str]) -> dict:
    date = headers.get("Date", "")
    year = date[:4] if len(date) >= 4 and date[:4].isdigit() else ""
    return {
        "offset": offset,
        "white": headers.get("White", ""),
        "black": headers.get("Black", ""),
        "event": headers.get("Event", ""),
        "site": headers.get("Site", ""),
        "date": date,
        "year": year,
        "round": headers.get("Round", ""),
        "eco": headers.get("ECO", ""),
        "result": headers.get("Result", "*"),
    }


class PGNContinuationStore:
    """Random-access game metadata and continuation reader backed by a byte-offset index."""

    def __init__(self, pgn_path: Path = DEFAULT_TRAINING_PGN,
                 index_path: Optional[Path] = KASPAROV_PGN_INDEX_PATH):
        self.pgn_path = Path(pgn_path)
        self.index_path = index_path
        self._games: Optional[list[dict]] = None

    def _ensure_loaded(self) -> list[dict]:
        if self._games is not None:
            return self._games

        if not self.pgn_path.is_file():
            self._games = []
            return self._games

        pgn_size = self.pgn_path.stat().st_size
        if self.index_path and self.index_path.is_file():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if data.get("pgn_size") == pgn_size and isinstance(data.get("games"), list):
                    self._games = data["games"]
                    return self._games
            except Exception as exc:
                log.warning("PGN index corrupted (%s); rebuilding.", exc)

        data = build_pgn_index(self.pgn_path, self.index_path)
        self._games = data["games"]
        return self._games

    def get_headers(self, game_idx: int) -> dict:
        games = self._ensure_loaded()
        if 0 <= game_idx < len(games):
            return games[game_idx]
        return {}

    @lru_cache(maxsize=256)
    def _read_game_text(self, offset: int, next_offset: int) -> str:
        with open(self.pgn_path, "rb") as f:
            f.seek(offset)
            raw = f.read(next_offset - offset) if next_offset > offset else f.read()
        return raw.decode("utf-8", errors="replace")

    def fetch_continuation(
        self,
        game_idx: int,
        target_fen: str,
        max_plies: int = 6,
    ) -> tuple[dict, list[str], list[chess.Move]]:
        """
        Return `(headers, continuation_san, continuation_moves)` starting from
        `target_fen` inside game `game_idx`.
        """
        games = self._ensure_loaded()
        if not (0 <= game_idx < len(games)) or not self.pgn_path.is_file():
            return {}, [], []

        entry = games[game_idx]
        offset = entry["offset"]
        next_offset = games[game_idx + 1]["offset"] if (game_idx + 1) < len(games) else -1
        text = self._read_game_text(offset, next_offset)

        game = chess.pgn.read_game(io.StringIO(text))
        if game is None:
            return entry, [], []

        target_key = _four_field_fen(target_fen)
        board = game.board()
        moves = list(game.mainline_moves())

        for idx, mv in enumerate(moves):
            if _four_field_fen(board.fen()) == target_key:
                cont_san: list[str] = []
                cont_moves: list[chess.Move] = []
                b = board.copy(stack=False)
                for m in moves[idx:idx + max_plies]:
                    if m not in b.legal_moves:
                        break
                    cont_san.append(b.san(m))
                    cont_moves.append(m)
                    b.push(m)
                return entry, cont_san, cont_moves
            board.push(mv)

        return entry, [], []


def format_game_label(white: str, black: str, year: str = "",
                      event: str = "", eco: str = "") -> str:
    """Format a readable, verifiable citation like 'Kasparov vs. Karpov (1985, Wch, ECO B44)'."""
    players = f"{white or '?'} vs. {black or '?'}"
    meta = [x for x in (year, event if event and event != "Unknown" else "", f"ECO {eco}" if eco else "") if x]
    return f"{players} ({', '.join(meta)})" if meta else players
