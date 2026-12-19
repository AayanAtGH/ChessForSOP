"""
config.py — central configuration for the Chess Position Explainer.

Every tunable constant lives here so that individual tiers never hard-code
paths or magic numbers. CLI arguments (see main.py) override these defaults
at runtime through `ExplainerConfig`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent          # .../CHESS/explainer
REPO_ROOT = PACKAGE_DIR.parent                         # .../CHESS
SOP_TRIAL_DIR = REPO_ROOT / "SOP_trial"                # NNUE model + Kasparov corpus

DEFAULT_ENGINE_CANDIDATES = [
    os.environ.get("CHESS_ENGINE_PATH", ""),
    r"C:\stockfish\stockfish-windows-x86-64-avx2.exe",
    str(REPO_ROOT / "chess_restruc.exe"),               # custom C++ engine (fallback)
]

NNUE_WEIGHTS_PATH = SOP_TRIAL_DIR / "nnue_weights.pth"
DEFAULT_TRAINING_PGN = SOP_TRIAL_DIR / "Kasparov.pgn"
SVM_ARTIFACTS_DIR = PACKAGE_DIR / "tier2_concepts" / "svm" / "artifacts"
SVM_NNUE_PROBES_PATH = SVM_ARTIFACTS_DIR / "concept_probes_nnue.joblib"
SVM_LC0_PROBES_PATH = SVM_ARTIFACTS_DIR / "concept_probes_lc0.joblib"
SVM_PROBES_PATH = SVM_NNUE_PROBES_PATH   # backward-compatible alias
LC0_WEIGHTS_PATH = SVM_ARTIFACTS_DIR / "lc0_10x128.pb.gz"

# Tier 3 — retrieval corpus & precomputed NNUE databases
TIER3_ARTIFACTS_DIR = PACKAGE_DIR / "tier3_retrieval" / "artifacts"
KASPAROV_PGN_INDEX_PATH = TIER3_ARTIFACTS_DIR / "kasparov_pgn_index.json"
KASPAROV_DB_PATHS = {
    "concat12": SOP_TRIAL_DIR / "kasparov_db_concat12_r.pkl",
    "fc1": SOP_TRIAL_DIR / "kasparov_db_fc1_r.pkl",
    "fc2": SOP_TRIAL_DIR / "kasparov_db_fc2_r.pkl",
}

# ----------------------------------------------------------------------
# Tier 1 — engine defaults
# ----------------------------------------------------------------------
DEFAULT_DEPTH = 18
DEFAULT_MULTIPV = 3
THREAT_PROBE_DEPTH = 12
COUNTERFACTUAL_DEPTH = 18            # keep equal to DEFAULT_DEPTH for consistent cp-loss
THREAT_SIGNIFICANCE_CP = 80          # null-move gain needed to call something a "threat"
MATE_SCORE_CP = 100_000

# Centipawn-loss thresholds for classifying a move (side-to-move POV).
MOVE_QUALITY_THRESHOLDS = [
    (10, "best"),
    (40, "excellent"),
    (90, "good"),
    (150, "inaccuracy"),
    (300, "mistake"),
    (10**9, "blunder"),
]

# ----------------------------------------------------------------------
# Tier 2 — concept prioritisation
# ----------------------------------------------------------------------
DEFAULT_TOP_K_CONCEPTS = 6
SVM_PRESENCE_THRESHOLD = 0.0         # decision_function margin > threshold => present

# ----------------------------------------------------------------------
# Tier 3 — latent + symbolic precedent retrieval
# ----------------------------------------------------------------------
DEFAULT_RETRIEVAL_MODE = "hybrid"        # "hybrid" | "latent_only" | "symbolic_only" | "off"
DEFAULT_RETRIEVAL_EMBEDDING = "concat12" # "concat12" | "fc1" | "fc2"
DEFAULT_TOP_K_PRECEDENTS = 3
RETRIEVAL_SHORTLIST_SIZE = 40            # Stage-1 latent shortlist reranked by Stage-2 symbolic cues
RETRIEVAL_MIN_SIMILARITY = 0.35          # relevance floor so unrelated endgames return []
RETRIEVAL_CONTINUATION_PLIES = 6         # actual game plies fetched from PGN
RETRIEVAL_HYBRID_WEIGHTS = (0.55, 0.25, 0.20)  # (latent_sim, concept_sim, pawn_sim)

# ----------------------------------------------------------------------
# Tier 4 — LLM
# ----------------------------------------------------------------------
DEFAULT_LLM_PROVIDER = "gemini"      # "gemini" | "template"
DEFAULT_LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_TEMPERATURE = 0.2
DEFAULT_ELO = 1500
MAX_HISTORY_TURNS = 6                # sliding window of raw dialogue kept in prompt
MAX_VERIFICATION_RETRIES = 1


@dataclass
class ExplainerConfig:
    """Runtime configuration assembled from CLI arguments."""

    concept_backend: str = "hardcoded"           # "hardcoded" | "svm_lc0" | "svm_nnue" | "svm"
    engine_path: str | None = None
    depth: int = DEFAULT_DEPTH
    multipv: int = DEFAULT_MULTIPV
    threat_depth: int = THREAT_PROBE_DEPTH
    counterfactual_depth: int = COUNTERFACTUAL_DEPTH
    top_k_concepts: int = DEFAULT_TOP_K_CONCEPTS
    svm_probes_path: Path | None = None          # override path when passed via --probes
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE # "hybrid" | "latent_only" | "symbolic_only" | "off"
    retrieval_embedding: str = DEFAULT_RETRIEVAL_EMBEDDING  # "concat12" | "fc1" | "fc2"
    top_k_precedents: int = DEFAULT_TOP_K_PRECEDENTS
    retrieval_db_path: Path | None = None        # optional override path to retrieval .pkl
    retrieval_pgn_path: Path | None = None       # optional override path to master PGN
    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_model: str = DEFAULT_LLM_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    elo: int = DEFAULT_ELO
    verbose: bool = False
    extra: dict = field(default_factory=dict)

    def resolve_engine_path(self) -> str:
        """Return the first engine binary that exists on disk."""
        candidates = [self.engine_path] if self.engine_path else []
        candidates += DEFAULT_ENGINE_CANDIDATES
        for c in candidates:
            if c and Path(c).is_file():
                return str(c)
        raise FileNotFoundError(
            "No UCI engine found. Pass --engine-path or set CHESS_ENGINE_PATH. "
            f"Tried: {[c for c in candidates if c]}"
        )
