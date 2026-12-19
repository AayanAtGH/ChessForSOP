"""
train_probes.py — trains linear SVM probes for Tier 2 (supports Lc0 & NNUE).

Usage (from the CHESS/ folder):
    # Train Lc0 10x128 SE-ResNet probes (Combined Strategy 1 + Strategy 3):
    python -m explainer.tier2_concepts.svm.train_probes --backbone lc0 --max-positions 6000

    # Train NNUE probes (legacy 672-d MLP representation):
    python -m explainer.tier2_concepts.svm.train_probes --backbone nnue --max-positions 6000

Outputs:
    concept_probes_lc0.joblib  + concept_probes_lc0.metrics.json   (--backbone lc0)
    concept_probes_nnue.joblib + concept_probes_nnue.metrics.json  (--backbone nnue)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import chess
import joblib
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ...config import (
    DEFAULT_TRAINING_PGN,
    LC0_WEIGHTS_PATH,
    SVM_LC0_PROBES_PATH,
    SVM_NNUE_PROBES_PATH,
)
from ..concept_catalog import QUALIFIED_KEYS
from .dataset_builder import build_dataset, build_lc0_dataset
from .representation import (
    DEFAULT_LAYERS,
    Lc0Representation,
    NNUERepresentation,
    candidate_squares,
    is_square_localized_concept,
)

log = logging.getLogger(__name__)


# ======================================================================
# NNUE trainer (preserved intact)
# ======================================================================
def train_all(X: np.ndarray, Y: np.ndarray, min_positives: int = 30, C: float = 0.05,
              seed: int = 0) -> tuple[dict, dict, dict]:
    probes, metrics, skipped = {}, {}, {}
    idx = np.arange(len(X))
    tr, te = train_test_split(idx, test_size=0.2, random_state=seed)

    for j, key in enumerate(QUALIFIED_KEYS):
        y = Y[:, j]
        pos = int(y.sum())
        if pos < min_positives or pos > len(y) - min_positives:
            skipped[key] = f"only {pos} positives / {len(y) - pos} negatives"
            continue
        clf = make_pipeline(
            StandardScaler(),
            LinearSVC(C=C, class_weight="balanced", max_iter=5000, dual="auto"),
        )
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        metrics[key] = {
            "positives": pos,
            "base_rate": round(pos / len(y), 4),
            "accuracy": round(accuracy_score(y[te], pred), 4),
            "precision": round(precision_score(y[te], pred, zero_division=0), 4),
            "recall": round(recall_score(y[te], pred, zero_division=0), 4),
            "f1": round(f1_score(y[te], pred, zero_division=0), 4),
        }
        probes[key] = clf
        log.info("%-40s acc=%.3f f1=%.3f (pos=%d)", key, metrics[key]["accuracy"], metrics[key]["f1"], pos)
    return probes, metrics, skipped


# ======================================================================
# Lc0 Combined Strategy 1 (Board) + Strategy 3 (Per-Square) trainer
# ======================================================================
def _collect_square_samples(boards: list[chess.Board], board_indices: np.ndarray,
                            side: str, key: str, Y_squares: np.ndarray, j: int
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """
    Build parallel arrays `(b_idx, sq_idx, y_sq)` over candidate squares in
    `board_indices`, plus `spans[local_board_pos] = (start, end)` indexing into them.
    """
    b_list: list[int] = []
    sq_list: list[int] = []
    y_list: list[int] = []
    spans: list[tuple[int, int]] = []

    for b_idx in board_indices:
        start = len(b_list)
        cands = candidate_squares(boards[int(b_idx)], side, key)
        for sq in cands:
            b_list.append(int(b_idx))
            sq_list.append(int(sq))
            y_list.append(1 if Y_squares[int(b_idx), j, sq] else 0)
        spans.append((start, len(b_list)))

    return (
        np.asarray(b_list, dtype=np.int32),
        np.asarray(sq_list, dtype=np.int32),
        np.asarray(y_list, dtype=np.int8),
        spans,
    )


def _make_svc_pipeline(C: float):
    """Drop dead/near-constant ReLU channels before scaling; dual=True avoids primal slowdown."""
    return make_pipeline(
        VarianceThreshold(threshold=1e-3),
        StandardScaler(),
        LinearSVC(C=C, class_weight="balanced", max_iter=2500, tol=2e-3, dual=True, random_state=0),
    )


def _eval_hybrid_boards(board_margins: np.ndarray, sq_margins: np.ndarray,
                        spans: list[tuple[int, int]], alpha: float, thr: float
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Return board-level binary predictions and per-square binary predictions."""
    n_boards = len(board_margins)
    b_preds = np.zeros((n_boards,), dtype=np.int8)
    sq_preds = np.zeros((len(sq_margins),), dtype=np.int8)
    for k, (start, end) in enumerate(spans):
        if start == end:
            continue
        scores = alpha * sq_margins[start:end] + (1.0 - alpha) * float(board_margins[k]) - thr
        hit = scores > 0.0
        sq_preds[start:end] = hit.astype(np.int8)
        if np.any(hit):
            b_preds[k] = 1
    return b_preds, sq_preds


def train_all_lc0(boards: list[chess.Board], forwarded: dict[str, np.ndarray],
                  Y_board: np.ndarray, Y_squares: np.ndarray,
                  rep: Lc0Representation, min_positives: int = 15,
                  C: float = 0.02, seed: int = 0) -> tuple[dict, dict, dict]:
    probes, metrics, skipped = {}, {}, {}
    X_board = forwarded["board_vecs"]
    n_total = len(boards)

    idx = np.arange(n_total)
    tr, te = train_test_split(idx, test_size=0.2, random_state=seed)
    tr_fit, cal = train_test_split(tr, test_size=0.2, random_state=seed)

    thr_grid = np.linspace(-0.4, 0.8, 13)
    alpha_grid = (0.35, 0.65, 1.0)

    for j, qkey in enumerate(QUALIFIED_KEYS):
        y = Y_board[:, j]
        pos = int(y.sum())
        if pos < min_positives or pos > n_total - min_positives:
            skipped[qkey] = f"only {pos} positives / {n_total - pos} negatives"
            continue

        side, key = qkey.split(".", 1)
        use_sq = is_square_localized_concept(key)

        # Check Strategy 3 candidate-square data on tr_fit & tr
        sq_fit_b, sq_fit_s, sq_fit_y, _ = (
            _collect_square_samples(boards, tr_fit, side, key, Y_squares, j)
            if use_sq else (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int8), [])
        )
        sq_tr_b, sq_tr_s, sq_tr_y, _ = (
            _collect_square_samples(boards, tr, side, key, Y_squares, j)
            if use_sq else (np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int8), [])
        )
        enough_sq = (
            use_sq
            and int(sq_fit_y.sum()) >= 5
            and int(sq_tr_y.sum()) >= min_positives
            and int(Y_board[cal, j].sum()) >= 3
        )

        # --- Calibration step on held-out `cal` slice ---
        best_alpha = 0.0
        best_thr = 0.0
        if int(Y_board[cal, j].sum()) >= 3 and int(Y_board[tr_fit, j].sum()) >= 5:
            cal_board_clf = _make_svc_pipeline(C)
            cal_board_clf.fit(X_board[tr_fit], y[tr_fit])
            cal_bm = cal_board_clf.decision_function(X_board[cal])

            if enough_sq:
                cal_sq_clf = _make_svc_pipeline(C)
                cal_sq_clf.fit(rep.square_vectors_batch(forwarded, sq_fit_b, sq_fit_s), sq_fit_y)
                cal_b, cal_s, cal_sy, cal_spans = _collect_square_samples(boards, cal, side, key, Y_squares, j)
                cal_sm = cal_sq_clf.decision_function(rep.square_vectors_batch(forwarded, cal_b, cal_s)) \
                    if len(cal_b) else np.zeros(0, np.float32)

                best_score = -1.0
                for alpha in alpha_grid:
                    for thr in thr_grid:
                        bp, sp = _eval_hybrid_boards(cal_bm, cal_sm, cal_spans, float(alpha), float(thr))
                        b_f1 = f1_score(y[cal], bp, zero_division=0)
                        s_f1 = f1_score(cal_sy, sp, zero_division=0) if len(cal_sy) else b_f1
                        comb = 0.7 * b_f1 + 0.3 * s_f1
                        if comb > best_score:
                            best_score = comb
                            best_alpha, best_thr = float(alpha), float(thr)
            else:
                best_f1 = -1.0
                for thr in thr_grid:
                    bp = (cal_bm > thr).astype(np.int8)
                    sc = f1_score(y[cal], bp, zero_division=0)
                    if sc > best_f1:
                        best_f1 = sc
                        best_thr = float(thr)

        # --- Final fit on full `tr` and strict test evaluation on `te` ---
        board_clf = _make_svc_pipeline(C)
        board_clf.fit(X_board[tr], y[tr])
        te_bm = board_clf.decision_function(X_board[te])

        if use_sq and int(sq_tr_y.sum()) >= min_positives:
            sq_clf = _make_svc_pipeline(C)
            sq_clf.fit(rep.square_vectors_batch(forwarded, sq_tr_b, sq_tr_s), sq_tr_y)
            te_b, te_s, te_sy, te_spans = _collect_square_samples(boards, te, side, key, Y_squares, j)
            te_sm = sq_clf.decision_function(rep.square_vectors_batch(forwarded, te_b, te_s)) \
                if len(te_b) else np.zeros(0, np.float32)

            alpha = best_alpha if best_alpha > 0.0 else 0.65
            b_pred, s_pred = _eval_hybrid_boards(te_bm, te_sm, te_spans, alpha, best_thr)
            sq_f1 = round(f1_score(te_sy, s_pred, zero_division=0), 4) if len(te_sy) else None
            probes[qkey] = {
                "mode": "hybrid_s1_s3",
                "board_clf": board_clf,
                "sq_clf": sq_clf,
                "alpha": round(alpha, 3),
                "threshold": round(best_thr, 3),
            }
            mode_label = f"S1+S3(a={alpha:.2f})"
        else:
            b_pred = (te_bm > best_thr).astype(np.int8)
            sq_f1 = None
            probes[qkey] = {
                "mode": "board_s1",
                "board_clf": board_clf,
                "threshold": round(best_thr, 3),
            }
            mode_label = "S1"

        m = {
            "mode": probes[qkey]["mode"],
            "positives": pos,
            "base_rate": round(pos / n_total, 4),
            "accuracy": round(accuracy_score(y[te], b_pred), 4),
            "precision": round(precision_score(y[te], b_pred, zero_division=0), 4),
            "recall": round(recall_score(y[te], b_pred, zero_division=0), 4),
            "f1": round(f1_score(y[te], b_pred, zero_division=0), 4),
        }
        if sq_f1 is not None:
            m["square_f1"] = sq_f1
        metrics[qkey] = m
        sq_msg = f" sq_f1={sq_f1:.3f}" if sq_f1 is not None else ""
        log.info("%-40s %-14s acc=%.3f f1=%.3f%s (pos=%d)",
                 qkey, mode_label, m["accuracy"], m["f1"], sq_msg, pos)

    return probes, metrics, skipped


# ======================================================================
# CLI
# ======================================================================
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train linear SVM concept probes on Lc0 or NNUE activations.")
    ap.add_argument("--backbone", choices=("lc0", "nnue"), default="lc0")
    ap.add_argument("--pgn", type=Path, default=DEFAULT_TRAINING_PGN)
    ap.add_argument("--max-positions", type=int, default=6000)
    ap.add_argument("--lc0-weights", type=Path, default=LC0_WEIGHTS_PATH)
    ap.add_argument("--layers", nargs="+", default=list(DEFAULT_LAYERS), help="NNUE hidden layers")
    ap.add_argument("--C", type=float, default=None, help="SVM regularisation strength")
    ap.add_argument("--min-positives", type=int, default=15)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()

    if args.backbone == "lc0":
        out_path = args.out or SVM_LC0_PROBES_PATH
        C = args.C if args.C is not None else 0.01
        rep = Lc0Representation(args.lc0_weights)
        boards, forwarded, Y_board, Y_squares = build_lc0_dataset(
            args.pgn, args.max_positions, rep, seed=args.seed,
        )
        n_pos = len(boards)
        probes, metrics, skipped = train_all_lc0(
            boards, forwarded, Y_board, Y_squares, rep,
            min_positives=args.min_positives, C=C, seed=args.seed,
        )
    else:
        out_path = args.out or SVM_NNUE_PROBES_PATH
        C = args.C if args.C is not None else 0.05
        rep = NNUERepresentation(tuple(args.layers))
        fens, X, Y = build_dataset(args.pgn, args.max_positions, rep, seed=args.seed)
        n_pos = len(fens)
        probes, metrics, skipped = train_all(X, Y, args.min_positives, C, args.seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "probes": probes,
        "metrics": metrics,
        "skipped": skipped,
        "representation": rep.spec(),
        "n_positions": n_pos,
        "pgn": str(args.pgn),
    }
    joblib.dump(bundle, out_path)
    report_path = out_path.with_suffix(".metrics.json")
    report_path.write_text(json.dumps({k: v for k, v in bundle.items() if k != "probes"}, indent=2))

    if metrics:
        mean_acc = float(np.mean([m["accuracy"] for m in metrics.values()]))
        mean_f1 = float(np.mean([m["f1"] for m in metrics.values()]))
        sq_vals = [m["square_f1"] for m in metrics.values() if "square_f1" in m]
        sq_str = f" | mean sq_F1 {np.mean(sq_vals):.3f}" if sq_vals else ""
        log.info("trained %d probes (skipped %d) | mean acc %.3f | mean F1 %.3f%s | %.0fs",
                 len(probes), len(skipped), mean_acc, mean_f1, sq_str, time.time() - t0)
    log.info("saved probes to %s and metrics to %s", out_path, report_path)


if __name__ == "__main__":
    main()
