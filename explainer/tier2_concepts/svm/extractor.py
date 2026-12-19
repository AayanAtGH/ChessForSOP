"""
extractor.py — the SVM (linear-probe) concept backend supporting NNUE & Lc0.

Reads a saved joblib bundle trained by `train_probes.py` and automatically
instantiates the matching representation (`NNUERepresentation` for NNUE
pre-activations, or `Lc0Representation` for Strategy 1 + Strategy 3 on
the Lc0 10x128 SE-ResNet).

When using Lc0 Combined Strategy 1 + Strategy 3:
  * Board-wide concepts use Strategy 1 (`board_s1`) global features.
  * Square-localized concepts use Strategy 1 + Strategy 3 (`hybrid_s1_s3`),
    scoring candidate piece squares individually to recover exact square
    localization (`squares=['d4']`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import chess
import joblib
import numpy as np

from ...config import SVM_PRESENCE_THRESHOLD, SVM_PROBES_PATH
from ...schemas import ConceptInstance, ConceptReport
from ..base import ConceptExtractor
from ..concept_catalog import spec
from .representation import candidate_squares, make_representation


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class SVMConceptExtractor(ConceptExtractor):
    def __init__(
        self,
        probes_path: Path = SVM_PROBES_PATH,
        threshold: float = SVM_PRESENCE_THRESHOLD,
        name: Optional[str] = None,
    ):
        probes_path = Path(probes_path)
        if not probes_path.is_file():
            raise FileNotFoundError(
                f"No trained probes at {probes_path}. Train them first:\n"
                "    python -m explainer.tier2_concepts.svm.train_probes --backbone lc0"
            )
        bundle = joblib.load(probes_path)
        self.probes_path = probes_path
        self.probes: dict = bundle["probes"]
        self.metrics: dict = bundle.get("metrics", {})
        self.skipped: dict = bundle.get("skipped", {})
        rep_spec = bundle["representation"]
        self.rep_type: str = rep_spec.get("type", "nnue_preactivations")
        self.rep = make_representation(rep_spec)
        self.threshold = threshold
        self.name = name or ("svm_lc0" if self.rep_type == "lc0_hybrid_s1_s3" else "svm_nnue")

    def extract(self, board: chess.Board) -> ConceptReport:
        if self.rep_type == "lc0_hybrid_s1_s3":
            return self._extract_lc0(board)
        return self._extract_nnue(board)

    # ------------------------------------------------------------------
    def _extract_nnue(self, board: chess.Board) -> ConceptReport:
        x = self.rep.embed(board.fen()).reshape(1, -1)
        concepts = []
        for qkey, entry in self.probes.items():
            clf = entry["board_clf"] if isinstance(entry, dict) else entry
            thr = entry.get("threshold", self.threshold) if isinstance(entry, dict) else self.threshold
            side, key = qkey.split(".", 1)
            margin = float(clf.decision_function(x)[0]) - thr
            conf = _sigmoid(margin)
            present = margin > 0.0
            m = self.metrics.get(qkey, {})
            concepts.append(ConceptInstance(
                key=key,
                side=side,
                category=spec(key).category,
                present=present,
                confidence=round(conf if present else 1.0 - conf, 3),
                squares=[],
                detail=(
                    f"NNUE linear probe (margin {margin:+.2f}, probe test F1 {m.get('f1', float('nan')):.2f})"
                ) if present else "",
                source=self.name,
            ))
        warnings = ["NNUE SVM probes give presence only (no square-level localisation)."]
        if self.skipped:
            warnings.append(f"{len(self.skipped)} concepts have no probe (too few training examples).")
        return ConceptReport(
            fen=board.fen(),
            backend=self.name,
            concepts=concepts,
            metrics={"probe_margins_available": True, "backbone": "nnue"},
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    def _extract_lc0(self, board: chess.Board) -> ConceptReport:
        fw = self.rep.forward_batch([board])
        board_vec = fw["board_vecs"]
        b0 = np.zeros(1, dtype=np.int32)
        concepts = []

        for qkey, entry in self.probes.items():
            side, key = qkey.split(".", 1)
            m = self.metrics.get(qkey, {})

            if isinstance(entry, dict) and entry.get("mode") == "hybrid_s1_s3":
                b_margin = float(entry["board_clf"].decision_function(board_vec)[0])
                cands = candidate_squares(board, side, key)
                if cands:
                    b_idx = np.broadcast_to(b0, (len(cands),)).astype(np.int32)
                    sq_idx = np.asarray(cands, dtype=np.int32)
                    sq_vecs = self.rep.square_vectors_batch(fw, b_idx, sq_idx)
                    sq_margins = entry["sq_clf"].decision_function(sq_vecs)
                    alpha = float(entry["alpha"])
                    thr = float(entry["threshold"])
                    scores = alpha * sq_margins + (1.0 - alpha) * b_margin - thr
                    pos_squares = [chess.square_name(sq) for sq, sc in zip(cands, scores) if sc > 0.0]
                    margin = float(np.max(scores))
                    present = len(pos_squares) > 0
                else:
                    pos_squares = []
                    margin = -1.0
                    present = False
                sq_info = f" on {', '.join(pos_squares)}" if pos_squares else ""
                f1_val = m.get("f1", float("nan"))
                detail = (
                    f"Lc0 10x128 S1+S3 probe{sq_info} (margin {margin:+.2f}, probe test F1 {f1_val:.2f})"
                ) if present else ""
            else:
                clf = entry["board_clf"] if isinstance(entry, dict) else entry
                thr = float(entry.get("threshold", self.threshold)) if isinstance(entry, dict) else self.threshold
                margin = float(clf.decision_function(board_vec)[0]) - thr
                present = margin > 0.0
                pos_squares = []
                f1_val = m.get("f1", float("nan"))
                detail = (
                    f"Lc0 10x128 board probe (margin {margin:+.2f}, probe test F1 {f1_val:.2f})"
                ) if present else ""

            conf = _sigmoid(margin)
            concepts.append(ConceptInstance(
                key=key,
                side=side,
                category=spec(key).category,
                present=present,
                confidence=round(conf if present else 1.0 - conf, 3),
                squares=pos_squares,
                detail=detail,
                source=self.name,
            ))

        warnings = []
        if self.skipped:
            warnings.append(f"{len(self.skipped)} concepts have no probe (too few training examples).")
        return ConceptReport(
            fen=board.fen(),
            backend=self.name,
            concepts=concepts,
            metrics={"probe_margins_available": True, "backbone": "lc0_10x128"},
            warnings=warnings,
        )

    def margins(self, board: chess.Board) -> dict[str, float]:
        """Board-level signed margins for every probe."""
        if self.rep_type == "lc0_hybrid_s1_s3":
            x = self.rep.forward_batch([board])["board_vecs"]
        else:
            x = self.rep.embed(board.fen()).reshape(1, -1)
        out = {}
        for k, entry in self.probes.items():
            clf = entry["board_clf"] if isinstance(entry, dict) else entry
            out[k] = float(clf.decision_function(x)[0])
        return out
