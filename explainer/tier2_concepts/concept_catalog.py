"""
concept_catalog.py — the single list of concepts both backends speak.

Every concept is *side-specific*: it is reported once for White and once
for Black (qualified key "white.isolated_pawn"). `owner` documents what
the side means, because for some concepts the side is the victim (a pinned
piece) and for others the beneficiary (an outpost).

The hardcoded backend computes these exactly; the SVM backend learns one
linear probe per qualified key, using the hardcoded output as labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class ConceptSpec:
    key: str
    category: str
    owner: str          # "beneficiary" | "victim" | "neutral"
    description: str
    base_weight: float  # prior salience used by the prioritizer


_SPECS = [
    # ---------------- pawn structure ----------------
    ConceptSpec("isolated_pawn", "pawn_structure", "victim",
                "A pawn with no friendly pawns on adjacent files; it cannot be defended by pawns.", 0.9),
    ConceptSpec("isolated_queen_pawn", "pawn_structure", "neutral",
                "An isolated d-pawn (IQP): gives piece activity and space but is a long-term target.", 1.2),
    ConceptSpec("doubled_pawns", "pawn_structure", "victim",
                "Two or more friendly pawns on the same file.", 0.6),
    ConceptSpec("backward_pawn", "pawn_structure", "victim",
                "A pawn that has fallen behind its neighbours and whose advance square is controlled by an enemy pawn.", 0.9),
    ConceptSpec("passed_pawn", "pawn_structure", "beneficiary",
                "A pawn with no enemy pawns in front of it on its own or adjacent files.", 1.3),
    ConceptSpec("pawn_lever", "pawn_structure", "beneficiary",
                "A pawn that can capture an enemy pawn (pawn tension / lever).", 0.7),
    ConceptSpec("hanging_pawns", "pawn_structure", "neutral",
                "Two side-by-side pawns on half-open files with no friendly pawns on the neighbouring files.", 1.0),
    ConceptSpec("many_pawn_islands", "pawn_structure", "victim",
                "Three or more separate pawn islands (a fragmented structure).", 0.5),
    # ---------------- piece activity ----------------
    ConceptSpec("outpost", "piece_activity", "beneficiary",
                "A knight or bishop on an advanced square defended by a pawn that no enemy pawn can ever attack.", 1.2),
    ConceptSpec("bishop_pair", "piece_activity", "beneficiary",
                "This side has both bishops while the opponent does not.", 0.6),
    ConceptSpec("bad_bishop", "piece_activity", "victim",
                "A bishop hemmed in by many of its own pawns fixed on its square colour.", 0.8),
    ConceptSpec("rook_open_file", "piece_activity", "beneficiary",
                "A rook on a file with no pawns.", 0.9),
    ConceptSpec("rook_semi_open_file", "piece_activity", "beneficiary",
                "A rook on a file with no friendly pawns but with enemy pawns.", 0.6),
    ConceptSpec("rook_on_seventh", "piece_activity", "beneficiary",
                "A rook on the opponent's second rank attacking pawns or confining the king.", 1.1),
    ConceptSpec("heavy_piece_battery", "piece_activity", "beneficiary",
                "Two heavy pieces (rooks/queen) lined up on the same file.", 0.7),
    ConceptSpec("knight_on_rim", "piece_activity", "victim",
                "A knight on the a- or h-file, where it controls few squares.", 0.4),
    ConceptSpec("undeveloped_minor_pieces", "piece_activity", "victim",
                "Two or more knights/bishops still on their starting squares past the opening.", 0.8),
    ConceptSpec("space_advantage", "piece_activity", "beneficiary",
                "This side's pawns control clearly more squares in the opponent's half.", 0.7),
    ConceptSpec("mobility_advantage", "piece_activity", "beneficiary",
                "This side's pieces have clearly more available moves.", 0.6),
    # ---------------- king safety ----------------
    ConceptSpec("weak_pawn_shield", "king_safety", "victim",
                "The castled king has fewer than two pawns sheltering it.", 1.1),
    ConceptSpec("king_in_center", "king_safety", "victim",
                "The king is stuck in the centre while queens are on the board.", 1.1),
    ConceptSpec("open_file_near_king", "king_safety", "victim",
                "A file next to the king has no friendly pawns and the opponent has heavy pieces.", 1.0),
    ConceptSpec("king_under_pressure", "king_safety", "victim",
                "Several enemy pieces attack the squares around the king.", 1.3),
    ConceptSpec("back_rank_weakness", "king_safety", "victim",
                "The king on its back rank has no escape squares and the opponent has a rook or queen.", 1.2),
    # ---------------- static tactics ----------------
    ConceptSpec("pinned_piece", "tactics", "victim",
                "A piece that cannot (or should not) move because it shields the king or a more valuable piece.", 1.4),
    ConceptSpec("skewered_piece", "tactics", "victim",
                "A valuable piece is attacked along a line with a less valuable piece behind it.", 1.3),
    ConceptSpec("hanging_piece", "tactics", "victim",
                "A piece that is attacked and either undefended or attacked by a cheaper piece.", 1.5),
    ConceptSpec("fork", "tactics", "beneficiary",
                "A piece of this side currently attacks two or more valuable/undefended enemy pieces.", 1.4),
    ConceptSpec("discovered_attack_potential", "tactics", "beneficiary",
                "A friendly piece blocks a friendly slider aimed at the enemy king or queen.", 1.0),
    # ---------------- material ----------------
    ConceptSpec("material_advantage", "material", "beneficiary",
                "This side is ahead in material (1 = pawn, 3 = minor, 5 = rook, 9 = queen).", 1.0),
    ConceptSpec("exchange_up", "material", "beneficiary",
                "This side has a rook for a minor piece.", 0.9),
    ConceptSpec("opposite_colored_bishops", "material", "neutral",
                "Each side has one bishop and they travel on different colours (drawish in endgames, sharp in middlegames).", 0.7),
]

CATALOG: dict[str, ConceptSpec] = {s.key: s for s in _SPECS}
CONCEPT_KEYS: list[str] = [s.key for s in _SPECS]
SIDES = ("white", "black")
QUALIFIED_KEYS: list[str] = [f"{side}.{k}" for side in SIDES for k in CONCEPT_KEYS]


def color_name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def spec(key: str) -> ConceptSpec:
    return CATALOG[key]
