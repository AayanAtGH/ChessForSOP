"""
schemas.py — the data contracts between tiers.

Tiers never pass raw engine objects or python-chess boards to each other;
they exchange these plain dataclasses. That is what makes each tier
swappable (Stockfish <-> custom engine, hardcoded <-> SVM concepts, Gemini
<-> any other LLM) without touching the others.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


def _clean(obj: Any) -> Any:
    """Recursively convert dataclasses / sets / tuples into JSON-friendly types."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _clean(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in obj]
    return obj


class _Serializable:
    def to_dict(self) -> dict:
        return _clean(self)


# ======================================================================
# Tier 1 — tactical ground truth
# ======================================================================
@dataclass
class EvalScore(_Serializable):
    """Engine evaluation, always stored from WHITE's point of view."""

    cp: int                       # centipawns (mate mapped to +/- MATE_SCORE_CP)
    mate: Optional[int] = None    # moves to mate (positive = White mates)

    @property
    def text(self) -> str:
        if self.mate is not None:
            return f"#{self.mate}" if self.mate > 0 else f"#-{abs(self.mate)}"
        return f"{self.cp / 100:+.2f}"

    def for_side(self, white_to_move: bool) -> int:
        """Centipawns from the perspective of the given side."""
        return self.cp if white_to_move else -self.cp


@dataclass
class CandidateLine(_Serializable):
    rank: int                     # 1 = engine's top choice
    move_san: str
    move_uci: str
    score: EvalScore
    pv_san: list[str]
    pv_uci: list[str]
    motifs: list[str] = field(default_factory=list)   # e.g. ["capture", "check", "sacrifice"]


@dataclass
class ThreatReport(_Serializable):
    """Result of the null-move probe: what would the opponent do if it were their turn?"""

    has_threat: bool
    threat_move_san: Optional[str] = None
    threat_pv_san: list[str] = field(default_factory=list)
    magnitude_cp: int = 0         # how much the opponent gains vs. the real eval
    note: str = ""


@dataclass
class CounterfactualReport(_Serializable):
    """Ground-truth analysis of a user-proposed move (the 'what if I play X?' case)."""

    move_san: str
    move_uci: str
    played_by: str                # "white" | "black"
    score_after: EvalScore
    best_move_san: str
    best_score: EvalScore
    cp_loss: int                  # from the mover's POV, >= 0
    quality: str                  # best / excellent / good / inaccuracy / mistake / blunder
    refutation_pv_san: list[str]  # engine's best continuation after the move
    motifs: list[str] = field(default_factory=list)
    concept_delta: Optional["ConceptDelta"] = None


@dataclass
class TacticalReport(_Serializable):
    fen: str
    side_to_move: str
    engine_name: str
    depth: int
    evaluation: EvalScore
    candidate_lines: list[CandidateLine]
    threat: Optional[ThreatReport]
    is_check: bool = False
    is_game_over: bool = False
    game_over_reason: str = ""


# ======================================================================
# Tier 2 — concepts
# ======================================================================
@dataclass
class ConceptInstance(_Serializable):
    """One detected (or probed) strategic/tactical concept."""

    key: str                      # e.g. "isolated_pawn"
    side: str                     # "white" | "black"
    category: str                 # pawn_structure / piece_activity / king_safety / tactics / material
    present: bool
    confidence: float = 1.0       # 1.0 for hardcoded, sigmoid(margin) for SVM
    squares: list[str] = field(default_factory=list)
    detail: str = ""
    source: str = "hardcoded"     # "hardcoded" | "svm"

    @property
    def qualified_key(self) -> str:
        return f"{self.side}.{self.key}"


@dataclass
class ConceptReport(_Serializable):
    fen: str
    backend: str
    concepts: list[ConceptInstance]
    metrics: dict = field(default_factory=dict)   # e.g. material, mobility, space numbers
    warnings: list[str] = field(default_factory=list)

    def present(self) -> list[ConceptInstance]:
        return [c for c in self.concepts if c.present]

    def by_key(self) -> dict[str, ConceptInstance]:
        return {c.qualified_key: c for c in self.concepts}


@dataclass
class ConceptChange(_Serializable):
    qualified_key: str
    change: str                   # "appeared" | "disappeared" | "strengthened" | "weakened"
    before: float
    after: float
    squares_before: list[str] = field(default_factory=list)
    squares_after: list[str] = field(default_factory=list)
    detail: str = ""


@dataclass
class ConceptDelta(_Serializable):
    fen_before: str
    fen_after: str
    moves_san: list[str]
    changes: list[ConceptChange]
    metric_changes: dict = field(default_factory=dict)


@dataclass
class PrioritizedConcept(_Serializable):
    concept: ConceptInstance
    salience: float
    reasons: list[str] = field(default_factory=list)


# ======================================================================
# Tier 3 — latent + symbolic case-based retrieval (historical precedents)
# ======================================================================
@dataclass
class HistoricalPrecedent(_Serializable):
    """One retrieved grandmaster precedent game with explainable similarity."""

    game_label: str = ""                 # e.g. "Kasparov, Gary vs. Karpov, Anatoly (1985, Wch, ECO B44)"
    fen: str = ""                        # FEN of the matched position in the historical game
    similarity: float = 0.0              # composite hybrid similarity score in [0, 1]
    continuation_san: list[str] = field(default_factory=list)   # actual game continuation (SAN)

    # Rich game metadata
    white: str = ""
    black: str = ""
    event: str = ""
    year: str = ""
    eco: str = ""
    result: str = "*"
    move_number: int = 0
    side_to_move: str = "white"          # "white" | "black"
    game_idx: int = -1
    master_move_san: str = ""

    # Explainable multi-signal similarity breakdown
    latent_similarity: float = 0.0       # mean-centered NNUE cosine similarity
    concept_similarity: float = 0.0      # weighted Tier 2 concept Jaccard
    pawn_similarity: float = 0.0         # pawn-skeleton structural overlap
    match_type: str = "latent_analogy"   # "exact_position" | "same_pawn_structure" | "latent_analogy"
    shared_concepts: list[str] = field(default_factory=list)

    # Verified strategic/tactical consequences of the master's historical continuation
    continuation_motifs: list[str] = field(default_factory=list)
    continuation_effects: list[str] = field(default_factory=list)

    # Alignment with the user's current board & Tier 1 engine
    move_legal_in_query: bool = False
    matches_engine_top_pv: bool = False


# ======================================================================
# The unified dossier handed to Tier 4
# ======================================================================
@dataclass
class PositionDossier(_Serializable):
    fen: str
    side_to_move: str
    tactical: TacticalReport
    concepts: ConceptReport
    top_concepts: list[PrioritizedConcept]
    last_move_delta: Optional[ConceptDelta] = None
    precedents: list[HistoricalPrecedent] = field(default_factory=list)   # Tier 3 precedents
    counterfactuals: list[CounterfactualReport] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
