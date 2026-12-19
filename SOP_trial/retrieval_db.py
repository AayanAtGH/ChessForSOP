"""
retrieval_db.py — build a Kasparov position retrieval database.

Reads the Kasparov PGN, keeps only positions where Kasparov is to move,
computes the retrieval embedding (via retrieval_embed.get_embedding) for
each, and saves the whole thing as a single .pkl.

The train/test split is computed once and cached in a JSON file so that
all embedding modes share the exact same held-out games. This is what
makes the ablation comparison fair.

Usage
-----
    python retrieval_db.py --mode fc2      --clamp false
    python retrieval_db.py --mode concat12 --clamp false
    python retrieval_db.py --mode fc1      --clamp false

Outputs
-------
    kasparov_db_{mode}_{c|r}.pkl    database (one per embedding mode)
    kasparov_holdout.json            train/test split, shared across modes
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from retrieval_embed import get_embedding, VALID_MODES


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
DEFAULT_PGN = r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\Kasparov.pgn"
DEFAULT_SEED = 42
DEFAULT_N_HOLDOUT = 50
HOLDOUT_JSON = "kasparov_holdout.json"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def is_kasparov_game(game: chess.pgn.Game) -> bool:
    white = game.headers.get("White", "")
    black = game.headers.get("Black", "")
    return "Kasparov" in white or "Kasparov" in black


def kasparov_plays_white(game: chess.pgn.Game) -> bool:
    return "Kasparov" in game.headers.get("White", "")


def db_filename(mode: str, clamp: bool) -> str:
    return f"kasparov_db_{mode}_{'c' if clamp else 'r'}.pkl"


# ----------------------------------------------------------------------
# Hold-out split — computed once, shared across all DB modes
# ----------------------------------------------------------------------
def load_or_create_holdout(pgn_path: str, seed: int, n_holdout: int,
                           rebuild: bool = False) -> dict:
    """
    Return a dict describing the held-out game split.

    If a cached split exists with matching config, reuse it. Otherwise
    scan the PGN, sample `n_holdout` Kasparov games at random (seeded),
    and save.

    `kasparov_raw_indices` and `holdout_raw_indices` are PGN-raw game
    indices (0-based, in file order), NOT indices among Kasparov games.
    """
    json_path = Path(HOLDOUT_JSON)
    if json_path.exists() and not rebuild:
        with open(json_path, "r") as f:
            data = json.load(f)
        if (data.get("pgn_path") == pgn_path
                and data.get("seed") == seed
                and data.get("n_holdout") == n_holdout):
            print(f"[holdout] loaded existing split from {json_path}")
            print(f"[holdout] {data['n_kasparov_games']} Kasparov games, "
                  f"{n_holdout} held out")
            return data
        print("[holdout] existing split does not match current config; "
              "rebuilding")

    print("[holdout] scanning PGN to enumerate Kasparov games ...")
    kasparov_raw_indices: list[int] = []
    with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
        raw_idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            if is_kasparov_game(game):
                kasparov_raw_indices.append(raw_idx)
            raw_idx += 1

    if len(kasparov_raw_indices) < n_holdout:
        raise RuntimeError(
            f"only {len(kasparov_raw_indices)} Kasparov games found, "
            f"cannot hold out {n_holdout}"
        )

    rng = random.Random(seed)
    holdout = sorted(rng.sample(kasparov_raw_indices, n_holdout))

    data = {
        "pgn_path": pgn_path,
        "seed": seed,
        "n_holdout": n_holdout,
        "n_kasparov_games": len(kasparov_raw_indices),
        "kasparov_raw_indices": kasparov_raw_indices,
        "holdout_raw_indices": holdout,
    }
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[holdout] {len(kasparov_raw_indices)} Kasparov games, "
          f"{n_holdout} held out → {json_path}")
    return data


# ----------------------------------------------------------------------
# Main DB build
# ----------------------------------------------------------------------
def build_db(pgn_path: str, mode: str, clamp: bool, holdout: dict,
             max_games: int | None = None) -> dict:
    holdout_set = set(holdout["holdout_raw_indices"])

    positions: list[dict] = []
    embeddings: list[np.ndarray] = []

    n_games_processed = 0
    n_games_skipped_holdout = 0
    t0 = time.time()

    with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
        raw_idx = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            if not is_kasparov_game(game):
                raw_idx += 1
                continue

            if raw_idx in holdout_set:
                n_games_skipped_holdout += 1
                raw_idx += 1
                continue

            if max_games is not None and n_games_processed >= max_games:
                break

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            result = game.headers.get("Result", "*")
            event = game.headers.get("Event", "Unknown")
            kasparov_white = kasparov_plays_white(game)

            board = game.board()
            try:
                for move in game.mainline_moves():
                    kasparov_to_move = (
                        (board.turn == chess.WHITE and kasparov_white)
                        or (board.turn == chess.BLACK and not kasparov_white)
                    )

                    if kasparov_to_move and not board.is_game_over():
                        fen = board.fen()
                        try:
                            san = board.san(move)
                            emb = get_embedding(fen, mode=mode, clamp=clamp)
                            positions.append({
                                "fen": fen,
                                "move_uci": move.uci(),
                                "move_san": san,
                                "game_idx": raw_idx,
                                "move_number": board.fullmove_number,
                                "side_to_move": "w" if board.turn else "b",
                                "result": result,
                                "event": event,
                                "white": white,
                                "black": black,
                            })
                            embeddings.append(emb)
                        except Exception as e:
                            print(f"  [warn] skipped position "
                                  f"(game {raw_idx}, {fen}): {e}")

                    board.push(move)
            except Exception as e:
                print(f"  [warn] aborted game {raw_idx}: {e}")

            n_games_processed += 1
            raw_idx += 1

            if n_games_processed % 50 == 0:
                elapsed = time.time() - t0
                print(f"  {n_games_processed} games, "
                      f"{len(positions)} positions, {elapsed:.1f}s")

    print(f"\n[done] {n_games_processed} games → {len(positions)} positions")
    print(f"       skipped {n_games_skipped_holdout} held-out games")
    print(f"       total time: {time.time() - t0:.1f}s")

    if not embeddings:
        raise RuntimeError("no positions collected; check PGN path and filters")

    emb_arr = np.stack(embeddings).astype(np.float32)
    mean = emb_arr.mean(axis=0).astype(np.float32)

    return {
        "positions": positions,
        "embeddings": emb_arr,          # raw, NOT mean-centered
        "mean": mean,                   # corpus mean for centering at query time
        "mode": mode,
        "clamp": clamp,
        "pgn_path": pgn_path,
        "n_games": n_games_processed,
        "n_positions": len(positions),
        "seed": holdout["seed"],
        "holdout_raw_indices": holdout["holdout_raw_indices"],
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mode", choices=VALID_MODES, default="fc2")
    parser.add_argument("--clamp", choices=["true", "false"], default="false")
    parser.add_argument("--pgn", default=DEFAULT_PGN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-holdout", type=int, default=DEFAULT_N_HOLDOUT)
    parser.add_argument("--rebuild-holdout", action="store_true",
                        help="Force recompute of the held-out split JSON")
    parser.add_argument("--max-games", type=int, default=None,
                        help="Debug: cap number of Kasparov games processed")
    args = parser.parse_args()

    clamp = args.clamp.lower() == "true"

    if not Path(args.pgn).exists():
        raise SystemExit(f"PGN not found: {args.pgn}")

    holdout = load_or_create_holdout(
        args.pgn, seed=args.seed, n_holdout=args.n_holdout,
        rebuild=args.rebuild_holdout,
    )

    print(f"\n[build] mode={args.mode}  clamp={clamp}")
    db = build_db(args.pgn, mode=args.mode, clamp=clamp,
                  holdout=holdout, max_games=args.max_games)

    out_path = db_filename(args.mode, clamp)
    with open(out_path, "wb") as f:
        pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[build] saved {out_path}  "
          f"({db['n_positions']} positions, dim={db['embeddings'].shape[1]})")


if __name__ == "__main__":
    main()