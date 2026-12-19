"""
eval_tier3.py — Reproducible Tier 3 ablation benchmark on held-out Kasparov games.

Compares four retrieval strategies on positions sampled from the held-out split
(`SOP_trial/kasparov_holdout.json`, never indexed in `kasparov_db_concat12_r.pkl`):

  1. `exact_fen`     : standard opening-book / exact 4-field FEN lookup baseline
  2. `latent_only`   : mean-centered NNUE `concat12` cosine similarity only
  3. `symbolic_only` : Tier 2 concept Jaccard + pawn-skeleton similarity rerank
  4. `hybrid`        : Neuro-Symbolic Tier 3 (0.55 latent + 0.25 concept + 0.20 pawn)

Evaluates both **Overall** and **Unseen (Non-Exact-FEN)** middlegame/endgame
positions across:
  - Coverage@1 (fraction of queries finding a valid precedent above threshold)
  - Concept Alignment@3 (mean weighted Tier 2 Concept Jaccard of top-3 matches)
  - Pawn Structure Sim@3 (mean pawn-skeleton overlap of top-3 matches)
  - Master Move Hit@1 and Hit@3 (whether Kasparov's actual move appears in top-k)
  - Mean query latency (ms)

Usage (from CHESS/):
    .\\chess-nnue-env\\Scripts\\python.exe -m explainer.tier3_retrieval.eval_tier3 --n-queries 300
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import chess
import chess.pgn

from ..config import DEFAULT_TRAINING_PGN, SOP_TRIAL_DIR, TIER3_ARTIFACTS_DIR
from ..tier2_concepts.hardcoded import HardcodedConceptExtractor
from .precedent_retriever import PrecedentRetriever
from .similarity import concept_similarity, four_field_fen, pawn_structure_similarity

HOLDOUT_JSON = SOP_TRIAL_DIR / "kasparov_holdout.json"
DEFAULT_OUT = TIER3_ARTIFACTS_DIR / "tier3_ablation_results.json"


def load_heldout_queries(pgn_path: Path, holdout_path: Path, n_queries: int,
                         min_move: int = 8, seed: int = 42) -> list[dict]:
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    holdout_set = set(holdout["holdout_raw_indices"])

    all_q: list[dict] = []
    with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
        raw_idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            if raw_idx not in holdout_set:
                raw_idx += 1
                continue

            kasparov_white = "Kasparov" in game.headers.get("White", "")
            board = game.board()
            for mv in game.mainline_moves():
                k_turn = (
                    (board.turn == chess.WHITE and kasparov_white)
                    or (board.turn == chess.BLACK and not kasparov_white)
                )
                if k_turn and board.fullmove_number >= min_move and not board.is_game_over():
                    all_q.append({
                        "fen": board.fen(),
                        "actual_san": board.san(mv),
                        "game_idx": raw_idx,
                        "move_number": board.fullmove_number,
                    })
                board.push(mv)
            raw_idx += 1

    rng = random.Random(seed)
    if len(all_q) > n_queries:
        all_q = rng.sample(all_q, n_queries)
    return all_q


def evaluate(n_queries: int = 300, top_k: int = 3, min_move: int = 8, seed: int = 42) -> dict:
    queries = load_heldout_queries(DEFAULT_TRAINING_PGN, HOLDOUT_JSON, n_queries, min_move, seed)
    print(f"[eval_tier3] Loaded {len(queries)} held-out Kasparov queries (move >= {min_move})")

    # Share one loaded DB across modes by instantiating once and flipping .mode
    retriever = PrecedentRetriever(mode="hybrid", embedding_mode="concat12", top_k=top_k)
    assert retriever._ensure_loaded(), "Could not load retrieval DB"

    # Build exact 4-field FEN lookup table from the exact same DB for the opening-book baseline
    fen_index: dict[str, list[dict]] = defaultdict(list)
    for pos in retriever._positions:
        fen_index[four_field_fen(pos["fen"])].append(pos)

    sym_ext = HardcodedConceptExtractor()
    # Precompute query boards, concepts, and exact-FEN status
    q_boards = [chess.Board(q["fen"]) for q in queries]
    q_concepts = [sym_ext.extract(b) for b in q_boards]
    q_has_exact = [four_field_fen(q["fen"]) in fen_index for q in queries]
    n_exact = sum(q_has_exact)
    n_unseen = len(queries) - n_exact
    print(f"[eval_tier3] Exact-FEN in DB: {n_exact} | Unseen positions: {n_unseen}\n")

    def summarize_bucket(rows: list[dict]) -> dict:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        covered = [r for r in rows if r["n_ret"] > 0]
        cov_rate = len(covered) / n
        return {
            "n": n,
            "coverage": round(cov_rate, 4),
            "hit@1": round(sum(r["hit1"] for r in rows) / n, 4),
            "hit@3": round(sum(r["hit3"] for r in rows) / n, 4),
            "concept_jaccard@3": round(
                sum(r["concept_sim"] for r in covered) / len(covered), 4
            ) if covered else 0.0,
            "pawn_sim@3": round(
                sum(r["pawn_sim"] for r in covered) / len(covered), 4
            ) if covered else 0.0,
            "mean_latency_ms": round(sum(r["ms"] for r in rows) / n, 2),
        }

    report: dict = {
        "n_queries": len(queries),
        "min_move": min_move,
        "n_exact_fen_in_db": n_exact,
        "n_unseen_positions": n_unseen,
        "methods": {},
    }

    # --- Baseline 1: exact_fen ---
    exact_rows = []
    for q, qb, qc, has_ex in zip(queries, q_boards, q_concepts, q_has_exact):
        t0 = time.perf_counter()
        hits = fen_index.get(four_field_fen(q["fen"]), [])[:top_k]
        ms = (time.perf_counter() - t0) * 1000.0
        sans = [h["move_san"] for h in hits]
        exact_rows.append({
            "unseen": not has_ex,
            "n_ret": len(hits),
            "hit1": int(bool(sans) and sans[0] == q["actual_san"]),
            "hit3": int(q["actual_san"] in sans),
            "concept_sim": 1.0 if hits else 0.0,
            "pawn_sim": 1.0 if hits else 0.0,
            "ms": ms,
        })
    report["methods"]["exact_fen"] = {
        "overall": summarize_bucket(exact_rows),
        "unseen_only": summarize_bucket([r for r in exact_rows if r["unseen"]]),
    }

    # --- Neural / Neuro-Symbolic Modes ---
    for mode in ("latent_only", "symbolic_only", "hybrid"):
        retriever.mode = mode
        rows = []
        for q, qb, qc, has_ex in zip(queries, q_boards, q_concepts, q_has_exact):
            t0 = time.perf_counter()
            precs = retriever.retrieve(
                qb, query_concepts=qc, top_k=top_k, enrich_pgn=False
            )
            ms = (time.perf_counter() - t0) * 1000.0
            sans = [p.master_move_san for p in precs]
            c_mean = sum(p.concept_similarity for p in precs) / len(precs) if precs else 0.0
            p_mean = sum(p.pawn_similarity for p in precs) / len(precs) if precs else 0.0
            rows.append({
                "unseen": not has_ex,
                "n_ret": len(precs),
                "hit1": int(bool(sans) and sans[0] == q["actual_san"]),
                "hit3": int(q["actual_san"] in sans),
                "concept_sim": c_mean,
                "pawn_sim": p_mean,
                "ms": ms,
            })
        report["methods"][mode] = {
            "overall": summarize_bucket(rows),
            "unseen_only": summarize_bucket([r for r in rows if r["unseen"]]),
        }

    # Pretty print summary table
    for split in ("overall", "unseen_only"):
        print(f"=== {split.upper()} ===")
        print(f"{'Method':15s} {'Cov':>6s} {'Hit@1':>7s} {'Hit@3':>7s} {'Conc@3':>8s} {'Pawn@3':>8s} {'ms/q':>7s}")
        print("-" * 64)
        for m, res in report["methods"].items():
            b = res[split]
            print(
                f"{m:15s} {b['coverage']:6.3f} {b['hit@1']:7.3f} {b['hit@3']:7.3f} "
                f"{b['concept_jaccard@3']:8.3f} {b['pawn_sim@3']:8.3f} {b['mean_latency_ms']:7.1f}"
            )
        print()

    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval_tier3] Saved ablation results -> {DEFAULT_OUT}")
    return report


def main():
    ap = argparse.ArgumentParser(description="Held-out Kasparov ablation benchmark for Tier 3")
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-move", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    evaluate(args.n_queries, args.top_k, args.min_move, args.seed)


if __name__ == "__main__":
    main()
