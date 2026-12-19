"""
prepare_policy_data.py - Parse Kasparov's PGN and build training/validation datasets for the Policy Network.

Splits positions using the exact holdout set from kasparov_holdout.json to prevent data leakage
and ensure fair comparison with previous experiments.
"""

from __future__ import annotations
import json
import time
from pathlib import Path
import chess
import chess.pgn
import numpy as np
import torch

from chess_features import board_to_tensor, move_to_id

# Paths
DEFAULT_PGN = r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\Kasparov.pgn"
HOLDOUT_JSON = r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\kasparov_holdout.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "data"


def is_kasparov_game(game: chess.pgn.Game) -> bool:
    white = game.headers.get("White", "")
    black = game.headers.get("Black", "")
    return "Kasparov" in white or "Kasparov" in black


def kasparov_plays_white(game: chess.pgn.Game) -> bool:
    return "Kasparov" in game.headers.get("White", "")


def extract_positions(
    pgn_path: str = DEFAULT_PGN,
    holdout_path: str = HOLDOUT_JSON,
    max_games: int | None = None
):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(holdout_path, "r", encoding="utf-8") as f:
        holdout_data = json.load(f)
    holdout_set = set(holdout_data["holdout_raw_indices"])

    print(f"Loaded holdout split: {len(holdout_set)} held-out games.")
    print(f"Reading PGN from {pgn_path} ...")

    train_x_list = []
    train_y_list = []

    val_x_list = []
    val_y_list = []
    val_meta = []

    t0 = time.time()
    raw_idx = 0
    kasparov_games = 0

    with open(pgn_path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            if not is_kasparov_game(game):
                raw_idx += 1
                continue

            kasparov_games += 1
            is_holdout = raw_idx in holdout_set
            kasparov_white = kasparov_plays_white(game)
            board = game.board()

            try:
                for move in game.mainline_moves():
                    kasparov_to_move = (
                        (board.turn == chess.WHITE and kasparov_white)
                        or (board.turn == chess.BLACK and not kasparov_white)
                    )

                    if kasparov_to_move and not board.is_game_over():
                        tensor = board_to_tensor(board)
                        target_id = move_to_id(move)

                        if is_holdout:
                            val_x_list.append(tensor)
                            val_y_list.append(target_id)
                            val_meta.append({
                                "fen": board.fen(),
                                "move_uci": move.uci(),
                                "move_san": board.san(move),
                                "game_idx": raw_idx,
                                "move_number": board.fullmove_number,
                            })
                        else:
                            train_x_list.append(tensor)
                            train_y_list.append(target_id)

                    board.push(move)
            except Exception as e:
                print(f"  [warn] error in game {raw_idx}: {e}")

            raw_idx += 1
            if max_games is not None and kasparov_games >= max_games:
                break

            if kasparov_games % 200 == 0:
                elapsed = time.time() - t0
                print(f"  Processed {kasparov_games} Kasparov games ({len(train_x_list)} train, {len(val_x_list)} val positions) in {elapsed:.1f}s")

    print(f"\nFinished parsing {kasparov_games} games in {time.time() - t0:.1f}s.")
    print(f"Total training positions:   {len(train_x_list)}")
    print(f"Total validation positions: {len(val_x_list)}")

    # Convert to PyTorch tensors (uint8 for X to save disk/RAM, long for y)
    print("Converting to tensors and saving to disk...")
    
    train_x = torch.from_numpy(np.stack(train_x_list)).to(torch.uint8)
    train_y = torch.tensor(train_y_list, dtype=torch.long)
    torch.save({"x": train_x, "y": train_y}, OUTPUT_DIR / "train_policy.pt")
    print(f"Saved: {OUTPUT_DIR / 'train_policy.pt'} ({train_x.shape})")

    val_x = torch.from_numpy(np.stack(val_x_list)).to(torch.uint8)
    val_y = torch.tensor(val_y_list, dtype=torch.long)
    torch.save({"x": val_x, "y": val_y, "meta": val_meta}, OUTPUT_DIR / "val_policy.pt")
    print(f"Saved: {OUTPUT_DIR / 'val_policy.pt'} ({val_x.shape})")

    print("Dataset preparation complete!")


if __name__ == "__main__":
    extract_positions()
