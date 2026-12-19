"""
similarity.py — symbolic & structural similarity metrics for Tier 3 reranking.

Couples Tier 2 (concepts) and pawn-structure geometry with Tier 3 latent
embeddings so every retrieved precedent comes with an *explainable* similarity
breakdown:
  - pawn_structure_similarity : exact-square pawn Dice + file-profile cosine
  - concept_similarity        : base-weight-weighted Tier 2 concept Jaccard
  - classify_match_type       : exact_position | same_pawn_structure | latent_analogy
"""

from __future__ import annotations

import math

import chess

from ..schemas import ConceptReport
from ..tier2_concepts.concept_catalog import spec


def four_field_fen(fen: str) -> str:
    """Piece placement + turn + castling + en-passant (ignores move clocks)."""
    return " ".join(fen.split()[:4])


def _color_pawn_similarity(pawns_a: int, pawns_b: int) -> float:
    """Blend exact-square pawn Dice overlap (0.60) and file-count cosine (0.40)."""
    cnt_a = pawns_a.bit_count()
    cnt_b = pawns_b.bit_count()
    if cnt_a == 0 and cnt_b == 0:
        return 1.0
    if cnt_a == 0 or cnt_b == 0:
        return 0.0

    # 1. Exact square Dice coefficient: 2|A ∩ B| / (|A| + |B|)
    exact_dice = (2.0 * (pawns_a & pawns_b).bit_count()) / (cnt_a + cnt_b)

    # 2. File occupancy vector cosine (8 files) — tolerant to 1-rank advances
    dot = 0.0
    na = 0.0
    nb = 0.0
    for f_mask in chess.BB_FILES:
        fa = (pawns_a & f_mask).bit_count()
        fb = (pawns_b & f_mask).bit_count()
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    file_cos = dot / math.sqrt(na * nb) if (na > 0 and nb > 0) else 0.0

    return 0.60 * exact_dice + 0.40 * file_cos


def pawn_structure_similarity(board_a: chess.Board, board_b: chess.Board) -> float:
    """Symmetric pawn-skeleton similarity in [0, 1] averaged across White and Black."""
    w_sim = _color_pawn_similarity(
        int(board_a.pieces_mask(chess.PAWN, chess.WHITE)),
        int(board_b.pieces_mask(chess.PAWN, chess.WHITE)),
    )
    b_sim = _color_pawn_similarity(
        int(board_a.pieces_mask(chess.PAWN, chess.BLACK)),
        int(board_b.pieces_mask(chess.PAWN, chess.BLACK)),
    )
    return 0.5 * (w_sim + b_sim)


def concept_similarity(
    report_a: ConceptReport,
    report_b: ConceptReport,
) -> tuple[float, list[str]]:
    """
    Weighted Jaccard similarity between two Tier 2 ConceptReports.

    Uses `ConceptSpec.base_weight` from the concept catalog so high-signal
    strategic/tactical concepts (IQP, outpost, passed pawn, king under pressure)
    contribute more than minor structural indicators.

    Returns `(score_in_0_1, shared_qualified_keys_sorted_by_weight)`.
    """
    present_a = {c.qualified_key: c for c in report_a.present()}
    present_b = {c.qualified_key: c for c in report_b.present()}

    if not present_a and not present_b:
        return 1.0, []
    if not present_a or not present_b:
        return 0.0, []

    all_keys = set(present_a) | set(present_b)
    inter_w = 0.0
    union_w = 0.0
    shared: list[tuple[float, str]] = []

    for qk in all_keys:
        _, key = qk.split(".", 1)
        w = spec(key).base_weight
        in_a = qk in present_a
        in_b = qk in present_b
        union_w += w
        if in_a and in_b:
            inter_w += w
            shared.append((w, qk))

    shared.sort(key=lambda t: (-t[0], t[1]))
    score = inter_w / union_w if union_w > 0 else 0.0
    return score, [qk for _, qk in shared]


def classify_match_type(
    board_a: chess.Board,
    board_b: chess.Board,
    pawn_sim: float,
) -> str:
    """Label how the historical precedent relates to the query board."""
    if four_field_fen(board_a.fen()) == four_field_fen(board_b.fen()):
        return "exact_position"
    if board_a.board_fen() == board_b.board_fen() and board_a.turn == board_b.turn:
        return "exact_position"
    if pawn_sim >= 0.80:
        return "same_pawn_structure"
    return "latent_analogy"
