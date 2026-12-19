"""
play_kasparov.py - Interactive CLI to query Kasparov's move predictions for any chess position.

Usage:
    python play_kasparov.py --fen "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w kq - 0 8"
    python play_kasparov.py  (interactive prompt)
"""

from __future__ import annotations
import argparse
from pathlib import Path
import chess
import torch

from policy_model import KasparovPolicyNet

CHECKPOINT_PATH = Path(__file__).resolve().parent / "kasparov_policy_best.pth"


def inspect_position(model: KasparovPolicyNet, fen: str, top_k: int = 5):
    try:
        board = chess.Board(fen)
    except Exception as e:
        print(f"Error parsing FEN: {e}")
        return

    print("\n" + "=" * 55)
    print(board)
    print("=" * 55)
    print(f"Side to move: {'White' if board.turn == chess.WHITE else 'Black'}")
    print(f"FEN: {fen}\n")

    best_move, best_prob, scored_moves = model.predict_move(board)

    print(f"Top {min(top_k, len(scored_moves))} moves Kasparov would play:")
    for rank, (move, prob) in enumerate(scored_moves[:top_k], start=1):
        san = board.san(move)
        bar = "#" * int(prob * 40)
        marker = " <== TOP CHOICE" if rank == 1 else ""
        print(f"  {rank}. {san:<7s} ({move.uci():<5s}) : {prob*100:5.1f}%  {bar}{marker}")


def main():
    parser = argparse.ArgumentParser(description="Query Kasparov Policy Network")
    parser.add_argument("--fen", type=str, default=None, help="Input FEN string")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top moves to show")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not CHECKPOINT_PATH.exists():
        print(f"Error: checkpoint {CHECKPOINT_PATH} not found. Run train_policy.py first!")
        return

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = ckpt.get("config", {"channels": 128, "blocks": 6, "policy_channels": 32})
    model = KasparovPolicyNet(
        in_channels=18,
        channels=config["channels"],
        num_blocks=config["blocks"],
        policy_channels=config["policy_channels"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.fen:
        inspect_position(model, args.fen, top_k=args.top_k)
    else:
        # Default interesting Kasparov positions
        test_positions = [
            ("Starting Position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            ("King's Indian Defense", "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3"),
            ("Sicilian Najdorf (Kasparov's signature weapon)", "r1bqkb1r/5ppp/p1np4/1p1Np3/4P3/N3B3/PPP2PPP/R2QKB1R b KQkq - 0 10"),
        ]
        for name, fen in test_positions:
            print(f"\n--- {name} ---")
            inspect_position(model, fen, top_k=args.top_k)


if __name__ == "__main__":
    main()
