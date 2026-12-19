"""
precedent_retriever.py — Tier 3 Neuro-Symbolic Historical Precedent Retrieval.

Two-stage retrieve-and-rerank pipeline over grandmaster games (default: 79,804
Kasparov positions indexed with NNUE `concat12` pre-activations):

  Stage 1 (Latent Recall):
    Mean-centered cosine similarity in NNUE hidden-layer space (`concat12`,
    `fc1`, or `fc2`), filtered by matching side-to-move and deduplicated to
    at most one position per historical game.

  Stage 2 (Neuro-Symbolic Reranking — Tier 2 x Tier 3 Coupling):
    Scores the top-M shortlist with:
      similarity = w_latent * latent_sim + w_concept * concept_sim + w_pawn * pawn_sim
    producing an explainable breakdown (`shared_concepts`, `match_type`,
    `pawn_similarity`, `concept_similarity`).

  Stage 3 (Verified Historical Plan Extraction):
    Fetches the actual multi-ply continuation from `Kasparov.pgn` via byte-offset
    indexing, tags motifs (`classify_line`), computes a 2-ply historical
    `ConceptDelta` for factual plan effects, and verifies whether the master's
    move is legal in the query position and/or matches Tier 1's top engine line.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Iterable, Optional

import chess
import numpy as np

from ..config import (
    DEFAULT_RETRIEVAL_EMBEDDING,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K_PRECEDENTS,
    DEFAULT_TRAINING_PGN,
    KASPAROV_DB_PATHS,
    KASPAROV_PGN_INDEX_PATH,
    RETRIEVAL_CONTINUATION_PLIES,
    RETRIEVAL_HYBRID_WEIGHTS,
    RETRIEVAL_MIN_SIMILARITY,
    RETRIEVAL_SHORTLIST_SIZE,
)
from ..schemas import ConceptReport, HistoricalPrecedent, TacticalReport
from ..tier1_tactical.line_motifs import classify_line
from ..tier2_concepts.concept_delta import compute_concept_delta
from ..tier2_concepts.hardcoded import HardcodedConceptExtractor
from .embedder import embed_fen
from .pgn_index import PGNContinuationStore, format_game_label
from .similarity import (
    classify_match_type,
    concept_similarity,
    pawn_structure_similarity,
)

log = logging.getLogger(__name__)

RETRIEVAL_MODES = ("hybrid", "latent_only", "symbolic_only", "off")


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return arr / norms


def _format_effect(change_obj) -> str:
    label = change_obj.qualified_key.replace(".", " ").replace("_", " ")
    sq = f" [{', '.join(change_obj.squares_after)}]" if change_obj.squares_after else ""
    return f"{change_obj.change} {label}{sq}"


class PrecedentRetriever:
    """
    Retrieves and explains analogous grandmaster precedents for any chess position.
    """

    def __init__(
        self,
        mode: str = DEFAULT_RETRIEVAL_MODE,
        embedding_mode: str = DEFAULT_RETRIEVAL_EMBEDDING,
        db_path: Optional[Path] = None,
        pgn_path: Optional[Path] = None,
        pgn_index_path: Optional[Path] = KASPAROV_PGN_INDEX_PATH,
        top_k: int = DEFAULT_TOP_K_PRECEDENTS,
        shortlist_size: int = RETRIEVAL_SHORTLIST_SIZE,
        min_similarity: float = RETRIEVAL_MIN_SIMILARITY,
        continuation_plies: int = RETRIEVAL_CONTINUATION_PLIES,
        hybrid_weights: tuple[float, float, float] = RETRIEVAL_HYBRID_WEIGHTS,
    ):
        mode = mode.lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; choose from {RETRIEVAL_MODES}")
        self.mode = mode
        self.embedding_mode = embedding_mode.lower()
        self.db_path = Path(db_path) if db_path else KASPAROV_DB_PATHS.get(self.embedding_mode)
        self.pgn_path = Path(pgn_path) if pgn_path else DEFAULT_TRAINING_PGN
        self.top_k = top_k
        self.shortlist_size = shortlist_size
        self.min_similarity = min_similarity
        self.continuation_plies = continuation_plies
        self.w_latent, self.w_concept, self.w_pawn = hybrid_weights

        # Lazy-loaded runtime state
        self._loaded = False
        self._positions: list[dict] = []
        self._mean: Optional[np.ndarray] = None
        self._db_norm: Optional[np.ndarray] = None
        self._clamp: bool = False
        self._db_embed_mode: str = self.embedding_mode
        self._stm_indices: dict[str, np.ndarray] = {}
        self._stm_norms: dict[str, np.ndarray] = {}

        self._symbolic = HardcodedConceptExtractor()
        self._pgn_store = PGNContinuationStore(
            pgn_path=self.pgn_path,
            index_path=pgn_index_path if self.pgn_path == DEFAULT_TRAINING_PGN else None,
        )

    @property
    def name(self) -> str:
        if self.mode == "off":
            return "off"
        return f"{self.mode}({self._db_embed_mode})"

    # ------------------------------------------------------------------
    # Lazy DB Loading
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> bool:
        if self.mode == "off":
            return False
        if self._loaded:
            return True

        if self.db_path is None or not self.db_path.is_file():
            log.warning("Tier 3 retrieval DB not found at %s; returning no precedents.", self.db_path)
            return False

        with open(self.db_path, "rb") as f:
            db = pickle.load(f)

        self._positions = db["positions"]
        self._mean = np.asarray(db["mean"], dtype=np.float32)
        self._clamp = bool(db.get("clamp", False))
        self._db_embed_mode = str(db.get("mode", self.embedding_mode))

        raw_embs = np.asarray(db["embeddings"], dtype=np.float32)
        centered = raw_embs - self._mean[None, :]
        self._db_norm = _normalize_rows(centered).astype(np.float32)

        # Pre-partition by side to move so Stage-1 dot products only touch matching turns
        stms = np.array([p["side_to_move"] for p in self._positions])
        for stm in ("w", "b"):
            idx = np.flatnonzero(stms == stm).astype(np.int32)
            self._stm_indices[stm] = idx
            self._stm_norms[stm] = self._db_norm[idx]

        self._loaded = True
        log.info(
            "Loaded Tier 3 DB %s (%d positions, mode=%s, clamp=%s)",
            self.db_path.name, len(self._positions), self._db_embed_mode, self._clamp,
        )
        return True

    # ------------------------------------------------------------------
    # Public Retrieval API
    # ------------------------------------------------------------------
    def retrieve(
        self,
        board: chess.Board,
        query_concepts: Optional[ConceptReport] = None,
        tactical: Optional[TacticalReport] = None,
        top_k: Optional[int] = None,
        exclude_game_indices: Optional[Iterable[int]] = None,
        min_similarity: Optional[float] = None,
        enrich_pgn: bool = True,
    ) -> list[HistoricalPrecedent]:
        """
        Retrieve up to `top_k` structurally and conceptually analogous master games.
        """
        if self.mode == "off" or not self._ensure_loaded():
            return []

        k = self.top_k if top_k is None else top_k
        if k <= 0:
            return []

        floor = self.min_similarity if min_similarity is None else min_similarity
        excluded = set(exclude_game_indices) if exclude_game_indices else set()

        stm = "w" if board.turn == chess.WHITE else "b"
        idx_pool = self._stm_indices.get(stm)
        norm_pool = self._stm_norms.get(stm)
        if idx_pool is None or len(idx_pool) == 0:
            return []

        # ---- Stage 1: Mean-centered NNUE latent recall ----
        q_raw = embed_fen(board.fen(), mode=self._db_embed_mode, clamp=self._clamp)
        q_centered = q_raw - self._mean
        q_norm_val = float(np.linalg.norm(q_centered))
        if q_norm_val == 0.0:
            return []
        q_vec = (q_centered / q_norm_val).astype(np.float32)

        sims = norm_pool @ q_vec

        # Draw a generous pool before game-deduplication so we get `shortlist` distinct games
        shortlist_target = self.shortlist_size if self.mode != "symbolic_only" else max(self.shortlist_size * 3, 120)
        raw_pull = min(len(sims), max(shortlist_target * 4, k * 12, 80))
        part = np.argpartition(-sims, raw_pull - 1)[:raw_pull]
        order = part[np.argsort(-sims[part])]

        # Filter trivial opening plies when the query is already in the middlegame/endgame
        min_db_move = 4 if board.fullmove_number >= 8 else 1

        shortlist: list[tuple[int, float]] = []
        seen_games: set[int] = set()
        for local_i in order:
            global_i = int(idx_pool[local_i])
            pos = self._positions[global_i]
            g_idx = int(pos["game_idx"])
            if g_idx in excluded or g_idx in seen_games:
                continue
            if int(pos.get("move_number", 1)) < min_db_move:
                continue
            seen_games.add(g_idx)
            shortlist.append((global_i, float(sims[local_i])))
            if len(shortlist) >= shortlist_target:
                break

        if not shortlist:
            return []

        # ---- Stage 2: Neuro-Symbolic Reranking (Tier 2 x Tier 3) ----
        # Always use deterministic hardcoded concepts for apples-to-apples candidate comparison
        if query_concepts is not None and query_concepts.backend == "hardcoded":
            q_sym_report = query_concepts
        else:
            q_sym_report = self._symbolic.extract(board)

        scored: list[tuple[float, dict]] = []
        for global_i, raw_lat in shortlist:
            pos = self._positions[global_i]
            cand_board = chess.Board(pos["fen"])
            cand_concepts = self._symbolic.extract(cand_board)

            lat_clamped = max(0.0, min(1.0, raw_lat))
            pawn_sim = pawn_structure_similarity(board, cand_board)
            conc_sim, shared = concept_similarity(q_sym_report, cand_concepts)
            mtype = classify_match_type(board, cand_board, pawn_sim)

            if self.mode == "latent_only":
                composite = lat_clamped
            elif self.mode == "symbolic_only":
                composite = 0.55 * conc_sim + 0.45 * pawn_sim
            else:  # "hybrid"
                composite = (
                    self.w_latent * lat_clamped
                    + self.w_concept * conc_sim
                    + self.w_pawn * pawn_sim
                )

            scored.append((
                composite,
                {
                    "pos": pos,
                    "board": cand_board,
                    "concepts": cand_concepts,
                    "latent_sim": raw_lat,
                    "concept_sim": conc_sim,
                    "pawn_sim": pawn_sim,
                    "shared": shared,
                    "match_type": mtype,
                },
            ))

        scored.sort(key=lambda t: (-t[0], -t[1]["latent_sim"]))

        # ---- Stage 3: Filter by relevance floor + PGN continuation enrichment ----
        engine_top_sans = set()
        if tactical and tactical.candidate_lines:
            engine_top_sans = {c.move_san for c in tactical.candidate_lines[:2]}

        results: list[HistoricalPrecedent] = []
        for composite, item in scored:
            if composite < floor:
                continue
            pos = item["pos"]
            cand_board = item["board"]
            g_idx = int(pos["game_idx"])
            master_san = str(pos.get("move_san", ""))

            year = ""
            eco = ""
            white = str(pos.get("white", ""))
            black = str(pos.get("black", ""))
            event = str(pos.get("event", ""))
            result = str(pos.get("result", "*"))
            cont_san: list[str] = [master_san] if master_san else []
            cont_moves: list[chess.Move] = []

            if enrich_pgn:
                headers, fetched_san, fetched_moves = self._pgn_store.fetch_continuation(
                    g_idx, pos["fen"], max_plies=self.continuation_plies
                )
                if headers:
                    year = headers.get("year", "")
                    eco = headers.get("eco", "")
                    white = headers.get("white", white) or white
                    black = headers.get("black", black) or black
                    event = headers.get("event", event) or event
                    result = headers.get("result", result) or result
                if fetched_san:
                    cont_san = fetched_san
                    cont_moves = fetched_moves

            # Fallback single move object if PGN wasn't fetched
            if not cont_moves and master_san:
                try:
                    cont_moves = [cand_board.parse_san(master_san)]
                except ValueError:
                    cont_moves = []

            # Deterministic motifs + 2-ply verified concept effects of master's plan
            motifs = classify_line(cand_board, cont_moves) if cont_moves else []
            effects: list[str] = []
            if enrich_pgn and cont_moves:
                delta = compute_concept_delta(
                    self._symbolic, cand_board, cont_moves[:2], item["concepts"]
                )
                effects = [_format_effect(ch) for ch in delta.changes[:4]]

            # Check if master's historical move is even legal on the query board
            move_legal = False
            if master_san:
                try:
                    board.parse_san(master_san)
                    move_legal = True
                except ValueError:
                    move_legal = False

            results.append(HistoricalPrecedent(
                game_label=format_game_label(white, black, year, event, eco),
                fen=pos["fen"],
                similarity=round(composite, 4),
                continuation_san=cont_san,
                white=white,
                black=black,
                event=event,
                year=year,
                eco=eco,
                result=result,
                move_number=int(pos.get("move_number", 0)),
                side_to_move="white" if pos.get("side_to_move") == "w" else "black",
                game_idx=g_idx,
                master_move_san=master_san,
                latent_similarity=round(item["latent_sim"], 4),
                concept_similarity=round(item["concept_sim"], 4),
                pawn_similarity=round(item["pawn_sim"], 4),
                match_type=item["match_type"],
                shared_concepts=item["shared"][:8],
                continuation_motifs=motifs,
                continuation_effects=effects,
                move_legal_in_query=move_legal,
                matches_engine_top_pv=move_legal and (master_san in engine_top_sans),
            ))

            if len(results) >= k:
                break

        return results


def get_retriever(
    mode: str = DEFAULT_RETRIEVAL_MODE,
    embedding_mode: str = DEFAULT_RETRIEVAL_EMBEDDING,
    db_path: Optional[Path] = None,
    pgn_path: Optional[Path] = None,
    top_k: int = DEFAULT_TOP_K_PRECEDENTS,
) -> PrecedentRetriever:
    """Factory mirroring `tier2_concepts.get_extractor`."""
    return PrecedentRetriever(
        mode=mode,
        embedding_mode=embedding_mode,
        db_path=db_path,
        pgn_path=pgn_path,
        top_k=top_k,
    )
