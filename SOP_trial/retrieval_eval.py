"""
retrieval_eval.py — evaluate the retrieval system against held-out games.

For each held-out Kasparov position, retrieve top-k neighbors from the DB
and score whether Kasparov's actual move appears among the neighbors' moves.

Metrics per mode:
  Hit@k         — is the actual move among the top-k neighbors' moves?
  MRR           — mean reciprocal rank of the first correct hit
  Mean rank     — average rank of the first correct hit
  Agreement@k   — fraction of top-k neighbors that played the same move

Baselines:
  Random        — sample k random DB positions per query
  FEN lookup    — most common DB move for exactly-matching FEN (transpositions)
  Stockfish     — engine's top move at fixed depth vs. Kasparov's actual move

Diagnostics:
  Per-query CSV — one row per query with all signals.
  Cross-tabs    — retrieval × Stockfish success, reported:
                    (a) overall (top-1 and top-20)
                    (b) stratified by whether the query FEN exists in the DB
                  The stratified version is the one that tells us whether
                  "retrieval-only hits" are genuine signals or FEN-lookup
                  artifacts.
  Distance curve — accuracy binned by top-1 similarity.

Usage:
    python retrieval_eval.py --mode fc2 --clamp false
    python retrieval_eval.py --all
    python retrieval_eval.py --all --stockfish "C:\\stockfish\\stockfish.exe"
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn
import numpy as np

try:
    import chess.engine
except ImportError:
    chess.engine = None

from retrieval_embed import get_embedding


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
HOLDOUT_JSON       = "kasparov_holdout.json"
STOCKFISH_CACHE    = "stockfish_cache.json"
RESULTS_JSON       = "retrieval_eval_results.json"
PERQUERY_CSV       = "retrieval_eval_perquery_{mode}.csv"
K_VALUES           = (1, 5, 10, 20)
RANDOM_SUBSET_SIZE = 200
RANDOM_TRIALS      = 5

ALL_MODES = [
    ("fc2",      False),
    ("concat12", False),
    ("fc1",      False),
]


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_holdout(path: str = HOLDOUT_JSON) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def load_db(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_query_positions(pgn_path: str, holdout_indices: list[int]) -> list[dict]:
    """Extract Kasparov-to-move positions from held-out games."""
    holdout_set = set(holdout_indices)
    queries: list[dict] = []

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
            try:
                for move in game.mainline_moves():
                    kasparov_to_move = (
                        (board.turn == chess.WHITE and kasparov_white)
                        or (board.turn == chess.BLACK and not kasparov_white)
                    )
                    if kasparov_to_move and not board.is_game_over():
                        try:
                            queries.append({
                                "fen": board.fen(),
                                "actual_move_uci": move.uci(),
                                "actual_move_san": board.san(move),
                                "game_idx": raw_idx,
                                "move_number": board.fullmove_number,
                            })
                        except Exception:
                            pass
                    board.push(move)
            except Exception as e:
                print(f"  [warn] game {raw_idx}: {e}")
            raw_idx += 1

    return queries


# ----------------------------------------------------------------------
# Embedding + similarity
# ----------------------------------------------------------------------
def embed_queries(queries: list[dict], mode: str, clamp: bool) -> np.ndarray:
    return np.stack([
        get_embedding(q["fen"], mode=mode, clamp=clamp) for q in queries
    ]).astype(np.float32)


def normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def topk_indices_batch(query_centered: np.ndarray,
                       db_centered: np.ndarray,
                       k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (Nq, k_max) top-k indices and similarities.
    Mean-centering has already been applied to both inputs.
    """
    qn = normalize_rows(query_centered)
    dn = normalize_rows(db_centered)

    Nq, Ndb = qn.shape[0], dn.shape[0]
    batch_size = max(1, int(1.5e7 / Ndb))

    all_idx = np.empty((Nq, k_max), dtype=np.int32)
    all_sim = np.empty((Nq, k_max), dtype=np.float32)

    for start in range(0, Nq, batch_size):
        end = min(start + batch_size, Nq)
        sims = qn[start:end] @ dn.T
        idx_part = np.argpartition(-sims, k_max - 1, axis=1)[:, :k_max]
        rows = np.arange(end - start)[:, None]
        topk_sims = sims[rows, idx_part]
        order = np.argsort(-topk_sims, axis=1)
        all_idx[start:end] = idx_part[rows, order]
        all_sim[start:end] = topk_sims[rows, order]

    return all_idx, all_sim


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def compute_metrics(topk_idx: np.ndarray,
                    db_moves: list[str],
                    actual_moves: list[str],
                    k_values: tuple[int, ...]) -> dict:
    Nq = len(actual_moves)
    db_moves_arr = np.array(db_moves)

    metrics: dict = {}

    for k in k_values:
        hits = sum(
            1 for i in range(Nq)
            if actual_moves[i] in db_moves_arr[topk_idx[i, :k]]
        )
        metrics[f"hit@{k}"] = hits / Nq

    mrr_sum = 0.0
    ranks: list[int] = []
    for i in range(Nq):
        matches = np.where(db_moves_arr[topk_idx[i]] == actual_moves[i])[0]
        if len(matches) > 0:
            r = int(matches[0]) + 1
            mrr_sum += 1.0 / r
            ranks.append(r)
    metrics["mrr"] = mrr_sum / Nq
    metrics["mean_first_rank"] = float(np.mean(ranks)) if ranks else float("nan")
    metrics["n_queries_with_hit"] = len(ranks)

    for k in (10, 20):
        if k > topk_idx.shape[1]:
            continue
        agreements = []
        for i in range(Nq):
            nm = db_moves_arr[topk_idx[i, :k]]
            _, counts = np.unique(nm, return_counts=True)
            agreements.append(counts.max() / k)
        metrics[f"agreement@{k}"] = float(np.mean(agreements))

    return metrics


# ----------------------------------------------------------------------
# Per-query diagnostics
# ----------------------------------------------------------------------
def build_perquery_records(
        queries: list[dict],
        topk_idx: np.ndarray,
        topk_sim: np.ndarray,
        db_moves: list[str],
        db_fens: set[str],
        sf_cache: dict | None = None,
        k_agree: int = 10) -> list[dict]:
    """
    One record per query. `db_fens` is the set of exact FEN strings stored
    in the DB — used to flag whether the query position has an exact
    historical match.
    """
    db_moves_arr = np.array(db_moves)
    records: list[dict] = []

    for i, q in enumerate(queries):
        actual = q["actual_move_uci"]
        idxs = topk_idx[i]
        sims = topk_sim[i]
        neighbor_moves = db_moves_arr[idxs]

        top1_move = neighbor_moves[0]
        top1_hit  = int(top1_move == actual)
        top20_hit = int(actual in neighbor_moves)

        top_k_moves = neighbor_moves[:k_agree]
        values, counts = np.unique(top_k_moves, return_counts=True)
        n_agreeing = int(counts.max())

        fen_in_db = int(q["fen"] in db_fens)

        sf_top1 = None
        if sf_cache is not None:
            sf_top1 = sf_cache.get(q["fen"])

        record = {
            "game_idx": q["game_idx"],
            "move_number": q["move_number"],
            "side": "w" if q["fen"].split()[1] == "w" else "b",
            "query_fen": q["fen"],
            "fen_in_db": fen_in_db,
            "actual_move": actual,
            "retrieval_top1_move": top1_move,
            "top1_similarity": float(sims[0]),
            "top1_hit": top1_hit,
            "top20_hit": top20_hit,
            f"n_neighbors_agreeing_at_{k_agree}": n_agreeing,
            "sf_top1_move": sf_top1 if sf_top1 is not None else "",
            "sf_hit": int(sf_top1 == actual) if sf_top1 is not None else "",
            "top1_is_sf_approved": (
                int(top1_move == sf_top1) if sf_top1 is not None else ""
            ),
        }
        records.append(record)

    return records


def compute_crosstabs(records: list[dict],
                      hit_key: str = "top1_hit") -> dict:
    """
    Cross-tab retrieval success vs Stockfish success over the given records.
    Only counts records that have a Stockfish value.
    """
    rows_with_sf = [r for r in records if r["sf_top1_move"] != ""]
    if not rows_with_sf:
        return {}

    both = sum(1 for r in rows_with_sf
               if r[hit_key] and r["sf_hit"])
    ret_only = sum(1 for r in rows_with_sf
                   if r[hit_key] and not r["sf_hit"])
    sf_only = sum(1 for r in rows_with_sf
                  if not r[hit_key] and r["sf_hit"])
    neither = sum(1 for r in rows_with_sf
                  if not r[hit_key] and not r["sf_hit"])

    n = len(rows_with_sf)
    return {
        "hit_key": hit_key,
        "n_queries_with_sf": n,
        "both_hit": both,
        "retrieval_only": ret_only,
        "sf_only": sf_only,
        "neither": neither,
        "both_hit_frac": both / n,
        "retrieval_only_frac": ret_only / n,
        "sf_only_frac": sf_only / n,
        "neither_frac": neither / n,
    }


def stratified_crosstabs(records: list[dict],
                         hit_key: str = "top1_hit") -> dict:
    """
    Compute cross-tabs separately for FEN-matched and FEN-unmatched queries.
    Returns a dict with both sub-tables, plus a summary of where the
    ret-only hits actually live.
    """
    fen_matched   = [r for r in records if r["fen_in_db"] == 1]
    fen_unmatched = [r for r in records if r["fen_in_db"] == 0]

    ct_matched   = compute_crosstabs(fen_matched,   hit_key=hit_key)
    ct_unmatched = compute_crosstabs(fen_unmatched, hit_key=hit_key)

    total_ret_only = ((ct_matched.get("retrieval_only", 0) or 0)
                      + (ct_unmatched.get("retrieval_only", 0) or 0))

    return {
        "hit_key": hit_key,
        "n_total": len(records),
        "n_fen_matched": len(fen_matched),
        "n_fen_unmatched": len(fen_unmatched),
        "ct_fen_matched": ct_matched,
        "ct_fen_unmatched": ct_unmatched,
        "total_retrieval_only": total_ret_only,
        "retrieval_only_from_fen_matched":
            ct_matched.get("retrieval_only", 0) if ct_matched else 0,
        "retrieval_only_from_fen_unmatched":
            ct_unmatched.get("retrieval_only", 0) if ct_unmatched else 0,
    }


def distance_accuracy_curve(records: list[dict],
                            hit_key: str = "top1_hit",
                            n_bins: int = 10) -> list[dict]:
    sims = np.array([r["top1_similarity"] for r in records])
    hits = np.array([r[hit_key] for r in records])

    lo, hi = float(sims.min()), float(sims.max())
    edges = np.linspace(lo, hi, n_bins + 1)

    curve = []
    for b in range(n_bins):
        mask = (sims >= edges[b]) & (sims < edges[b + 1])
        if b == n_bins - 1:
            mask = mask | (sims == edges[b + 1])
        n = int(mask.sum())
        if n == 0:
            continue
        curve.append({
            "bin_lo": float(edges[b]),
            "bin_hi": float(edges[b + 1]),
            "n": n,
            "accuracy": float(hits[mask].mean()),
        })
    return curve


def write_perquery_csv(records: list[dict], path: str) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)


def print_crosstabs(ct: dict, label: str = "top-1") -> None:
    if not ct:
        print("    (no Stockfish data; skipped)")
        return
    n = ct["n_queries_with_sf"]
    print(f"    Retrieval({label}) × Stockfish on {n} queries:")
    print(f"                  SF hit     SF miss")
    print(f"      Ret hit     {ct['both_hit']:6d}    {ct['retrieval_only']:6d}")
    print(f"      Ret miss    {ct['sf_only']:6d}    {ct['neither']:6d}")
    print(f"    → ret-only {ct['retrieval_only_frac']*100:.2f}%   "
          f"both {ct['both_hit_frac']*100:.2f}%")


def print_stratified(strat: dict, label: str = "top-1") -> None:
    """
    Print the FEN-stratified cross-tabs plus the headline breakdown.
    This is the diagnostic that tells us whether ret-only hits are real
    or FEN-lookup artifacts.
    """
    if not strat or not strat.get("ct_fen_matched"):
        print(f"    (no stratified data for {label})")
        return

    print(f"\n    === STRATIFIED CROSS-TABS ({label}) ===")
    print(f"    FEN-matched queries: {strat['n_fen_matched']}   "
          f"FEN-unmatched: {strat['n_fen_unmatched']}")

    print(f"\n    -- FEN-MATCHED (query exact position is in the DB) --")
    print_crosstabs(strat["ct_fen_matched"], label=f"{label}, FEN-matched")

    print(f"\n    -- FEN-UNMATCHED (query position NOT exactly in the DB) --")
    print_crosstabs(strat["ct_fen_unmatched"], label=f"{label}, FEN-unmatched")

    total = strat["total_retrieval_only"]
    if total > 0:
        m = strat["retrieval_only_from_fen_matched"]
        u = strat["retrieval_only_from_fen_unmatched"]
        print(f"\n    -- RET-ONLY HIT BREAKDOWN --")
        print(f"    Total ret-only hits:    {total}")
        print(f"    From FEN-matched:       {m}  ({m/total*100:.1f}%)")
        print(f"    From FEN-unmatched:     {u}  ({u/total*100:.1f}%)")
        print(f"    → {u/total*100:.1f}% of our 'style signal' is on "
              f"queries where the exact position was NOT in the DB")
    else:
        print(f"\n    -- No ret-only hits found --")


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------
def random_baseline(db_moves: list[str],
                    actual_moves: list[str],
                    k_values: tuple[int, ...],
                    seed: int = 0) -> dict:
    rng = random.Random(seed)
    Ndb = len(db_moves)
    Nq = len(actual_moves)

    subset_idx = list(range(Nq))
    rng.shuffle(subset_idx)
    subset_idx = subset_idx[:min(RANDOM_SUBSET_SIZE, Nq)]

    acc = {k: 0.0 for k in k_values}
    for _ in range(RANDOM_TRIALS):
        for k in k_values:
            hits = 0
            for qi in subset_idx:
                sampled = [db_moves[rng.randrange(Ndb)] for _ in range(k)]
                if actual_moves[qi] in sampled:
                    hits += 1
            acc[k] += hits / len(subset_idx)

    return {f"hit@{k}": acc[k] / RANDOM_TRIALS for k in k_values}


def fen_lookup_baseline(db_positions: list[dict],
                        queries: list[dict]) -> dict:
    fen_to_moves = defaultdict(list)
    for pos in db_positions:
        fen_to_moves[pos["fen"]].append(pos["move_uci"])

    n_matched = n_hit = 0
    for q in queries:
        moves = fen_to_moves.get(q["fen"])
        if not moves:
            continue
        n_matched += 1
        most_common = Counter(moves).most_common(1)[0][0]
        if most_common == q["actual_move_uci"]:
            n_hit += 1

    return {
        "n_queries_with_exact_fen_match": n_matched,
        "fen_match_rate": n_matched / len(queries),
        "fen_lookup_hit@1": n_hit / n_matched if n_matched else float("nan"),
    }


def stockfish_baseline(queries: list[dict],
                       stockfish_path: str,
                       depth: int = 10,
                       cache_path: str = STOCKFISH_CACHE) -> dict:
    if chess.engine is None:
        raise RuntimeError("python-chess.engine not available; "
                           "`pip install python-chess`")

    cache: dict[str, str | None] = {}
    if Path(cache_path).exists():
        with open(cache_path, "r") as f:
            cache = json.load(f)
        print(f"  [stockfish] loaded {len(cache)} cached evals")

    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)

    t0 = time.time()
    n_new = 0
    for q in queries:
        if q["fen"] in cache:
            continue
        board = chess.Board(q["fen"])
        try:
            info = engine.analyse(board, chess.engine.Limit(depth=depth))
            best = info["pv"][0].uci() if info.get("pv") else None
            cache[q["fen"]] = best
        except Exception as e:
            print(f"  [warn] stockfish on {q['fen']}: {e}")
            cache[q["fen"]] = None
        n_new += 1
        if n_new % 100 == 0:
            print(f"  [stockfish] {n_new} new evals, {time.time() - t0:.1f}s")

    engine.quit()

    with open(cache_path, "w") as f:
        json.dump(cache, f)

    hits = 0
    n_valid = 0
    for q in queries:
        sf_move = cache.get(q["fen"])
        if sf_move is None:
            continue
        n_valid += 1
        if sf_move == q["actual_move_uci"]:
            hits += 1

    return {
        "stockfish_top1_match": hits / n_valid if n_valid else float("nan"),
        "stockfish_n_valid": n_valid,
        "stockfish_depth": depth,
    }


# ----------------------------------------------------------------------
# Per-mode evaluation
# ----------------------------------------------------------------------
def evaluate_one(db_path: str,
                 queries: list[dict],
                 mode: str,
                 clamp: bool,
                 stockfish_path: str | None = None,
                 sf_depth: int = 10,
                 max_queries: int | None = None,
                 skip_random: bool = False,
                 skip_fen: bool = False) -> dict:
    print(f"\n{'=' * 72}")
    print(f"mode={mode}  clamp={clamp}  DB={db_path}")
    print(f"{'=' * 72}")

    db = load_db(db_path)
    db_positions = db["positions"]
    db_embs      = db["embeddings"]
    mean         = db["mean"]
    db_moves     = [p["move_uci"] for p in db_positions]
    db_fens      = {p["fen"] for p in db_positions}

    if max_queries:
        queries = queries[:max_queries]

    print(f"  DB: {len(db_positions)} positions, dim={db_embs.shape[1]}")
    print(f"  Queries: {len(queries)}")

    t0 = time.time()
    query_embs = embed_queries(queries, mode=mode, clamp=clamp)
    print(f"  embedded queries in {time.time() - t0:.1f}s")

    db_centered      = db_embs    - mean
    query_centered   = query_embs - mean

    k_max = max(K_VALUES)
    t0 = time.time()
    topk_idx, topk_sim = topk_indices_batch(query_centered, db_centered, k_max)
    print(f"  top-{k_max} search in {time.time() - t0:.1f}s")

    actual_moves = [q["actual_move_uci"] for q in queries]
    metrics = compute_metrics(topk_idx, db_moves, actual_moves, K_VALUES)

    print(f"\n  --- Retrieval metrics ---")
    for k in K_VALUES:
        print(f"    Hit@{k:<3d}      = {metrics[f'hit@{k}']:.4f}")
    print(f"    MRR          = {metrics['mrr']:.4f}")
    print(f"    Mean rank    = {metrics['mean_first_rank']:.2f}")
    print(f"    Queries with any hit in top-{k_max}: "
          f"{metrics['n_queries_with_hit']}/{len(queries)}")
    for k in (10, 20):
        if f"agreement@{k}" in metrics:
            print(f"    Agreement@{k:<2d} = {metrics[f'agreement@{k}']:.4f}")

    print(f"\n  --- Baselines ---")

    rnd = None
    if not skip_random:
        rnd = random_baseline(db_moves, actual_moves, K_VALUES, seed=0)
        for k in K_VALUES:
            print(f"    Random Hit@{k:<3d} = {rnd[f'hit@{k}']:.4f}")

    fen_base = None
    if not skip_fen:
        fen_base = fen_lookup_baseline(db_positions, queries)
        print(f"    FEN-exact match rate = {fen_base['fen_match_rate']:.4f}  "
              f"({fen_base['n_queries_with_exact_fen_match']}/{len(queries)})")
        if not np.isnan(fen_base["fen_lookup_hit@1"]):
            print(f"    FEN-lookup Hit@1     = {fen_base['fen_lookup_hit@1']:.4f}")

    sf = None
    if stockfish_path:
        sf = stockfish_baseline(queries, stockfish_path, depth=sf_depth)
        print(f"    Stockfish(d={sf['stockfish_depth']}) top-1 match = "
              f"{sf['stockfish_top1_match']:.4f}  "
              f"({sf['stockfish_n_valid']} valid)")

    # --------------------------------------------------------------
    # Per-query diagnostics
    # --------------------------------------------------------------
    sf_cache_for_records = None
    if stockfish_path and Path(STOCKFISH_CACHE).exists():
        with open(STOCKFISH_CACHE, "r") as f:
            sf_cache_for_records = json.load(f)

    records = build_perquery_records(
        queries, topk_idx, topk_sim, db_moves, db_fens,
        sf_cache=sf_cache_for_records, k_agree=10,
    )

    csv_path = PERQUERY_CSV.format(mode=mode)
    write_perquery_csv(records, csv_path)
    print(f"\n  --- Per-query diagnostics ---")
    print(f"    wrote {csv_path}  ({len(records)} rows)")

    # Aggregate cross-tabs (top-1 and top-20) — kept for reference
    ct_top1_agg  = compute_crosstabs(records, hit_key="top1_hit")
    ct_top20_agg = compute_crosstabs(records, hit_key="top20_hit")
    if ct_top1_agg:
        print(f"\n    -- AGGREGATE CROSS-TABS --")
        print_crosstabs(ct_top1_agg,  label="top-1")
        print_crosstabs(ct_top20_agg, label="top-20")

    # Stratified cross-tabs — the diagnostic
    strat_top1  = stratified_crosstabs(records, hit_key="top1_hit")
    strat_top20 = stratified_crosstabs(records, hit_key="top20_hit")
    print_stratified(strat_top1,  label="top-1")
    print_stratified(strat_top20, label="top-20")

    # Distance-accuracy curves
    curve_top1  = distance_accuracy_curve(records, hit_key="top1_hit",  n_bins=10)
    curve_top20 = distance_accuracy_curve(records, hit_key="top20_hit", n_bins=10)

    if curve_top1:
        print(f"\n    Similarity → top-1 accuracy:")
        print(f"      {'bin':>18s}  {'n':>6s}  {'accuracy':>9s}")
        for c in curve_top1:
            print(f"      [{c['bin_lo']:.3f}, {c['bin_hi']:.3f}]  "
                  f"{c['n']:6d}  {c['accuracy']:9.4f}")

    return {
        "mode": mode,
        "clamp": clamp,
        "db_path": db_path,
        "n_queries": len(queries),
        "retrieval": metrics,
        "random_baseline": rnd,
        "fen_baseline": fen_base,
        "stockfish_baseline": sf,
        "crosstabs_top1_aggregate":  ct_top1_agg,
        "crosstabs_top20_aggregate": ct_top20_agg,
        "stratified_top1":  strat_top1,
        "stratified_top20": strat_top20,
        "distance_accuracy_curve_top1":  curve_top1,
        "distance_accuracy_curve_top20": curve_top20,
    }


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="fc2")
    parser.add_argument("--clamp", default="false")
    parser.add_argument("--db", default=None)
    parser.add_argument("--pgn", default=None)
    parser.add_argument("--stockfish", default=None,
                        help="Path to Stockfish binary (optional)")
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--all", action="store_true",
                        help="Evaluate all three modes sequentially")
    args = parser.parse_args()

    holdout = load_holdout()
    pgn_path = args.pgn or holdout["pgn_path"]

    print(f"Loading query positions from held-out games ...")
    queries = load_query_positions(pgn_path, holdout["holdout_raw_indices"])
    print(f"  {len(queries)} query positions from "
          f"{len(holdout['holdout_raw_indices'])} held-out games")

    if args.all:
        targets = ALL_MODES
    else:
        targets = [(args.mode, args.clamp.lower() == "true")]

    all_results = []
    for mode, clamp in targets:
        db_path = args.db or f"kasparov_db_{mode}_{'c' if clamp else 'r'}.pkl"
        if not Path(db_path).exists():
            print(f"\n[skip] {db_path} not found")
            continue
        r = evaluate_one(
            db_path, queries,
            mode=mode, clamp=clamp,
            stockfish_path=args.stockfish,
            sf_depth=args.sf_depth,
            max_queries=args.max_queries,
        )
        all_results.append(r)

    with open(RESULTS_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[saved] {RESULTS_JSON}")

    if len(all_results) > 1:
        print(f"\n{'=' * 72}")
        print("SUMMARY")
        print(f"{'=' * 72}")
        print(f"{'mode':10s} {'Hit@1':>8s} {'Hit@5':>8s} {'Hit@10':>8s} "
              f"{'Hit@20':>8s} {'MRR':>8s} {'Agr@10':>8s}")
        for r in all_results:
            m = r["retrieval"]
            print(f"{r['mode']:10s} {m['hit@1']:8.4f} {m['hit@5']:8.4f} "
                  f"{m['hit@10']:8.4f} {m['hit@20']:8.4f} "
                  f"{m['mrr']:8.4f} {m['agreement@10']:8.4f}")

        # Headline number from the diagnostic
        print(f"\n{'=' * 72}")
        print("RET-ONLY HIT BREAKDOWN (the diagnostic)")
        print(f"{'=' * 72}")
        print(f"{'mode':10s} {'total':>8s} {'from FEN':>10s} "
              f"{'from nonFEN':>13s} {'% real signal':>15s}")
        for r in all_results:
            s = r["stratified_top1"]
            total = s["total_retrieval_only"]
            m = s["retrieval_only_from_fen_matched"]
            u = s["retrieval_only_from_fen_unmatched"]
            pct = (u / total * 100) if total else 0.0
            print(f"{r['mode']:10s} {total:8d} {m:10d} {u:13d} "
                  f"{pct:14.1f}%")


if __name__ == "__main__":
    main()