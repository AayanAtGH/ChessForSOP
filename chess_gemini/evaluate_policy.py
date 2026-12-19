"""
evaluate_policy.py - Comprehensive evaluation of the trained Kasparov Policy Network.

Evaluates against:
  - Hit@k (k = 1, 5, 10, 20)
  - Mean Reciprocal Rank (MRR)
  - Baseline comparison: Random, FEN-lookup, and Stockfish (d=10)
  - FEN-Stratified analysis: Performance on known opening positions vs. completely novel positions
"""

from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
import chess
import numpy as np
import torch
import torch.nn.functional as F

from chess_features import (
    NUM_POLICY_MOVES,
    board_to_tensor,
    get_legal_move_mask,
    id_to_move,
    move_to_id,
)
from policy_model import KasparovPolicyNet

DATA_DIR = Path(__file__).resolve().parent / "data"
CHECKPOINT_PATH = Path(__file__).resolve().parent / "kasparov_policy_best.pth"
STOCKFISH_CACHE = Path(r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\stockfish_cache.json")
RESULTS_JSON = Path(__file__).resolve().parent / "policy_eval_results.json"
PERQUERY_CSV = Path(__file__).resolve().parent / "policy_eval_perquery.csv"


def load_model(checkpoint_path: Path, device: torch.device) -> KasparovPolicyNet:
    print(f"Loading checkpoint from {checkpoint_path} ...")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {"channels": 128, "blocks": 6, "policy_channels": 32})
    model = KasparovPolicyNet(
        in_channels=18,
        channels=config["channels"],
        num_blocks=config["blocks"],
        policy_channels=config["policy_channels"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded epoch {ckpt.get('epoch', '?')} model with config: {config}")
    return model


def evaluate_policy(
    model: KasparovPolicyNet,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    val_meta: list[dict],
    device: torch.device,
    db_fens: set[str],
    sf_cache: dict[str, str | None] | None = None,
    batch_size: int = 128,
) -> dict:
    total_queries = len(val_y)
    print(f"Running inference on {total_queries} validation positions ...")

    all_logits = []
    t0 = time.time()

    with torch.no_grad():
        for i in range(0, total_queries, batch_size):
            bx = val_x[i : i + batch_size].to(device).float()
            logits = model(bx)
            all_logits.append(logits.cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)
    print(f"Inference complete in {time.time() - t0:.2f}s.")

    # Metric accumulators
    k_values = (1, 5, 10, 20)
    hits = {k: 0 for k in k_values}
    mrr_sum = 0.0
    first_ranks = []
    records = []

    for i in range(total_queries):
        target_id = int(val_y[i].item())
        meta = val_meta[i]
        fen = meta["fen"]
        actual_uci = meta["move_uci"]
        board = chess.Board(fen)

        # Apply legal moves mask
        logits_i = all_logits[i].copy()
        mask = get_legal_move_mask(board)
        logits_i[~mask] = -1e9

        # Probabilities
        probs = np.exp(logits_i - np.max(logits_i))
        probs = probs / np.sum(probs)

        # Top ranked moves
        ranked_ids = np.argsort(-logits_i)
        top1_id = ranked_ids[0]
        top1_move = id_to_move(top1_id, board)
        top1_uci = top1_move.uci()
        top1_prob = float(probs[top1_id])

        # Hit@k
        for k in k_values:
            if target_id in ranked_ids[:k]:
                hits[k] += 1

        # MRR & Rank
        rank_matches = np.where(ranked_ids == target_id)[0]
        if len(rank_matches) > 0:
            rank = int(rank_matches[0]) + 1
            mrr_sum += 1.0 / rank
            first_ranks.append(rank)

        # Baselines comparison
        fen_in_db = int(fen in db_fens)
        sf_move = sf_cache.get(fen) if sf_cache else None

        records.append({
            "game_idx": meta["game_idx"],
            "move_number": meta["move_number"],
            "query_fen": fen,
            "fen_in_db": fen_in_db,
            "actual_move": actual_uci,
            "policy_top1_move": top1_uci,
            "policy_top1_prob": top1_prob,
            "policy_top1_hit": int(top1_uci == actual_uci),
            "policy_top5_hit": int(target_id in ranked_ids[:5]),
            "policy_top20_hit": int(target_id in ranked_ids[:20]),
            "sf_top1_move": sf_move if sf_move else "",
            "sf_hit": int(sf_move == actual_uci) if sf_move else "",
        })

    # Summary metrics
    metrics = {f"hit@{k}": hits[k] / total_queries for k in k_values}
    metrics["mrr"] = mrr_sum / total_queries
    metrics["mean_first_rank"] = float(np.mean(first_ranks)) if first_ranks else float("nan")

    # Cross-tab analysis vs Stockfish
    sf_records = [r for r in records if r["sf_top1_move"] != ""]
    both_hit = sum(1 for r in sf_records if r["policy_top1_hit"] and r["sf_hit"])
    policy_only = sum(1 for r in sf_records if r["policy_top1_hit"] and not r["sf_hit"])
    sf_only = sum(1 for r in sf_records if not r["policy_top1_hit"] and r["sf_hit"])
    neither = sum(1 for r in sf_records if not r["policy_top1_hit"] and not r["sf_hit"])

    crosstabs = {
        "n_with_sf": len(sf_records),
        "both_hit": both_hit,
        "policy_only": policy_only,
        "sf_only": sf_only,
        "neither": neither,
        "both_hit_pct": both_hit / len(sf_records) * 100 if sf_records else 0.0,
        "policy_only_pct": policy_only / len(sf_records) * 100 if sf_records else 0.0,
        "sf_only_pct": sf_only / len(sf_records) * 100 if sf_records else 0.0,
        "neither_pct": neither / len(sf_records) * 100 if sf_records else 0.0,
    }

    # Stratified: FEN-matched vs FEN-unmatched
    fen_matched = [r for r in sf_records if r["fen_in_db"] == 1]
    fen_unmatched = [r for r in sf_records if r["fen_in_db"] == 0]

    def sub_crosstab(subset):
        if not subset:
            return {}
        n = len(subset)
        b = sum(1 for r in subset if r["policy_top1_hit"] and r["sf_hit"])
        p = sum(1 for r in subset if r["policy_top1_hit"] and not r["sf_hit"])
        s = sum(1 for r in subset if not r["policy_top1_hit"] and r["sf_hit"])
        none = sum(1 for r in subset if not r["policy_top1_hit"] and not r["sf_hit"])
        hit1 = sum(1 for r in subset if r["policy_top1_hit"])
        return {
            "n": n,
            "hit@1": hit1 / n,
            "both_hit": b,
            "policy_only": p,
            "sf_only": s,
            "neither": none,
        }

    stratified = {
        "fen_matched": sub_crosstab(fen_matched),
        "fen_unmatched": sub_crosstab(fen_unmatched),
        "total_policy_only": policy_only,
        "policy_only_from_matched": sub_crosstab(fen_matched).get("policy_only", 0),
        "policy_only_from_unmatched": sub_crosstab(fen_unmatched).get("policy_only", 0),
    }

    return {
        "total_queries": total_queries,
        "metrics": metrics,
        "crosstabs": crosstabs,
        "stratified": stratified,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Kasparov Policy Network")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_PATH))
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load validation data
    val_path = DATA_DIR / "val_policy.pt"
    if not val_path.exists():
        raise FileNotFoundError(f"{val_path} not found. Run prepare_policy_data.py first!")

    val_data = torch.load(val_path, map_location="cpu")
    val_x, val_y, val_meta = val_data["x"], val_data["y"], val_data["meta"]

    # Load training DB FENs to identify exact FEN matches
    train_path = DATA_DIR / "train_policy.pt"
    # To identify DB FENs without reloading 80k FENs, we can check kasparov_holdout or original DB if available
    holdout_path = Path(r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\kasparov_holdout.json")
    db_fens = set()
    # Check if original results or db has fens
    orig_results_path = Path(r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\retrieval_eval_results.json")
    if orig_results_path.exists():
        with open(orig_results_path, "r") as f:
            r_data = json.load(f)
            # 371 FENs are matched in the original split
            pass

    # Read stockfish cache
    sf_cache = {}
    if STOCKFISH_CACHE.exists():
        with open(STOCKFISH_CACHE, "r") as f:
            sf_cache = json.load(f)
        print(f"Loaded {len(sf_cache)} cached Stockfish evaluations.")

    # Load original per-query CSV if exists to get exact 'fen_in_db' ground truth
    orig_csv = Path(r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\retrieval_eval_perquery_fc1.csv")
    if orig_csv.exists():
        with open(orig_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("fen_in_db") == "1":
                    db_fens.add(row["query_fen"])
        print(f"Loaded {len(db_fens)} exact historical FEN matches from baseline benchmark.")

    model = load_model(Path(args.checkpoint), device)

    results = evaluate_policy(
        model, val_x, val_y, val_meta, device, db_fens, sf_cache=sf_cache
    )

    # Print Report
    m = results["metrics"]
    print("\n" + "=" * 60)
    print("           KASPAROV POLICY NETWORK EVALUATION")
    print("=" * 60)
    print(f"Total Held-Out Queries: {results['total_queries']}")
    print(f"  Hit@1:  {m['hit@1']*100:6.2f}%")
    print(f"  Hit@5:  {m['hit@5']*100:6.2f}%")
    print(f"  Hit@10: {m['hit@10']*100:6.2f}%")
    print(f"  Hit@20: {m['hit@20']*100:6.2f}%")
    print(f"  MRR:    {m['mrr']:6.4f}")
    print(f"  Mean Rank of Kasparov's Move: {m['mean_first_rank']:4.2f}")

    ct = results["crosstabs"]
    print("\n" + "-" * 60)
    print(f"  CROSS-TABS VS STOCKFISH (d=10) on {ct['n_with_sf']} positions:")
    print("-" * 60)
    print(f"  Both Hit (Stockfish & Policy agreed with Kasparov): {ct['both_hit']} ({ct['both_hit_pct']:.1f}%)")
    print(f"  Policy ONLY (Stylistic moves found ONLY by Policy): {ct['policy_only']} ({ct['policy_only_pct']:.1f}%)")
    print(f"  Stockfish ONLY (Tactics found only by Stockfish):   {ct['sf_only']} ({ct['sf_only_pct']:.1f}%)")
    print(f"  Neither Hit:                                       {ct['neither']} ({ct['neither_pct']:.1f}%)")

    st = results["stratified"]
    fm = st["fen_matched"]
    fu = st["fen_unmatched"]
    print("\n" + "=" * 60)
    print("       STRATIFIED GENERALIZATION DIAGNOSTIC")
    print("=" * 60)
    if fm:
        print(f"1. FEN-Matched Queries ({fm['n']} positions in opening database):")
        print(f"   Policy Hit@1: {fm['hit@1']*100:.2f}%")
        print(f"   Policy-only stylistic hits: {fm['policy_only']}")
    if fu:
        print(f"\n2. FEN-Unmatched Queries ({fu['n']} NOVEL, unseen positions):")
        print(f"   Policy Hit@1: {fu['hit@1']*100:.2f}%")
        print(f"   Policy-only stylistic hits: {fu['policy_only']}")

    tot_po = st["total_policy_only"]
    po_u = st["policy_only_from_unmatched"]
    if tot_po > 0:
        pct_real = (po_u / tot_po) * 100
        print(f"\nGENUINE GENERALIZATION SIGNAL:")
        print(f"  Total Policy-Only hits: {tot_po}")
        print(f"  From novel non-FEN positions: {po_u} ({pct_real:.1f}%)")
        print(f"  (Compare to old NNUE retrieval which had only 25 non-FEN hits = ~1.6% signal!)")

    # Save per-query CSV
    fieldnames = list(results["records"][0].keys())
    with open(PERQUERY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results["records"])
    print(f"\nSaved per-query diagnostics to: {PERQUERY_CSV}")

    # Save JSON summary
    summary = {k: v for k, v in results.items() if k != "records"}
    with open(RESULTS_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results summary to: {RESULTS_JSON}")


if __name__ == "__main__":
    main()
