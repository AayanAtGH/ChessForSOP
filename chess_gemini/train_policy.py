"""
train_policy.py - Train the Kasparov Policy Network using supervised learning.

Loads the preprocessed training and validation tensors, trains with CrossEntropyLoss and AdamW,
and records Hit@1, Hit@5, and MRR metrics on the held-out validation set at each epoch.
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import chess
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from chess_features import NUM_POLICY_MOVES, get_legal_move_mask, id_to_move, move_to_id
from policy_model import KasparovPolicyNet

DATA_DIR = Path(__file__).resolve().parent / "data"
CHECKPOINT_DIR = Path(__file__).resolve().parent


def evaluate_validation(
    model: nn.Module,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    val_meta: list[dict],
    device: torch.device,
    batch_size: int = 128,
    val_masks: np.ndarray | None = None,
) -> dict:
    """
    Evaluate the model on the held-out validation set.
    Calculates both raw accuracy and legal-masked Hit@1, Hit@5, and MRR.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    total_samples = len(val_y)
    raw_hits1 = 0
    legal_hits1 = 0
    legal_hits5 = 0
    mrr_sum = 0.0

    all_logits = []

    with torch.no_grad():
        for i in range(0, total_samples, batch_size):
            bx = val_x[i : i + batch_size].to(device)
            by = val_y[i : i + batch_size].to(device)

            logits = model(bx)
            loss = criterion(logits, by)
            total_loss += loss.item()

            preds = logits.argmax(dim=-1)
            raw_hits1 += (preds == by).sum().item()
            all_logits.append(logits.cpu().numpy())

    all_logits = np.concatenate(all_logits, axis=0)

    # Compute legal-masked metrics
    for idx in range(total_samples):
        target_id = int(val_y[idx].item())

        logits_i = all_logits[idx].copy()
        if val_masks is not None:
            mask = val_masks[idx]
        else:
            meta = val_meta[idx]
            board = chess.Board(meta["fen"])
            mask = get_legal_move_mask(board)
        logits_i[~mask] = -1e9  # Mask illegal moves

        # Sort legal moves descending
        ranked_ids = np.argsort(-logits_i)

        # Hit@1
        if ranked_ids[0] == target_id:
            legal_hits1 += 1

        # Hit@5
        if target_id in ranked_ids[:5]:
            legal_hits5 += 1

        # MRR
        rank_matches = np.where(ranked_ids == target_id)[0]
        if len(rank_matches) > 0:
            rank = rank_matches[0] + 1
            mrr_sum += 1.0 / rank

    return {
        "val_loss": total_loss / total_samples,
        "raw_hit@1": raw_hits1 / total_samples,
        "legal_hit@1": legal_hits1 / total_samples,
        "legal_hit@5": legal_hits5 / total_samples,
        "mrr": mrr_sum / total_samples,
    }


def train(args):
    # Setup device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using training device: {device}")

    # Set threads for CPU
    if device.type == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
        print(f"PyTorch CPU threads: {torch.get_num_threads()}")

    # Load data
    train_path = DATA_DIR / "train_policy.pt"
    val_path = DATA_DIR / "val_policy.pt"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found in {DATA_DIR}. Run prepare_policy_data.py first!"
        )

    print(f"Loading training data from {train_path} ...")
    train_data = torch.load(train_path, map_location="cpu", weights_only=False)
    train_x, train_y = train_data["x"].float(), train_data["y"]

    print(f"Loading validation data from {val_path} ...")
    val_data = torch.load(val_path, map_location="cpu", weights_only=False)
    val_x, val_y, val_meta = val_data["x"].float(), val_data["y"], val_data["meta"]

    print(f"Train size: {len(train_x)} positions | Val size: {len(val_x)} positions")
    print("Precomputing validation legal move masks ...")
    val_masks = np.stack([get_legal_move_mask(chess.Board(m["fen"])) for m in val_meta])

    # DataLoader
    dataset = TensorDataset(train_x, train_y)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    # Initialize model
    model = KasparovPolicyNet(
        in_channels=18,
        channels=args.channels,
        num_blocks=args.blocks,
        policy_channels=args.policy_channels,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Optimizer, Loss, Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    best_hit1 = 0.0
    history = []

    print(f"\nStarting training for {args.epochs} epochs (batch_size={args.batch_size}) ...\n")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches = 0
        t_epoch_start = time.time()

        for bx, by in loader:
            bx = bx.to(device).float()
            by = by.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        scheduler.step()
        train_loss = epoch_loss / batches
        epoch_dur = time.time() - t_epoch_start
        current_lr = scheduler.get_last_lr()[0]

        # Validation evaluation
        val_metrics = evaluate_validation(
            model, val_x, val_y, val_meta, device=device, batch_size=args.batch_size, val_masks=val_masks
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": current_lr,
            "duration": epoch_dur,
            **val_metrics,
        })

        is_best = val_metrics["legal_hit@1"] > best_hit1
        best_marker = " * BEST *" if is_best else ""

        print(
            f"Epoch [{epoch:2d}/{args.epochs:2d}] ({epoch_dur:5.1f}s) "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | "
            f"Legal Hit@1: {val_metrics['legal_hit@1']*100:5.2f}% | "
            f"Legal Hit@5: {val_metrics['legal_hit@5']*100:5.2f}% | "
            f"MRR: {val_metrics['mrr']:.4f}{best_marker}"
        )

        # Save checkpoints
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": {
                "channels": args.channels,
                "blocks": args.blocks,
                "policy_channels": args.policy_channels,
            },
            "val_metrics": val_metrics,
        }

        torch.save(checkpoint, CHECKPOINT_DIR / "kasparov_policy_last.pth")

        if is_best:
            best_hit1 = val_metrics["legal_hit@1"]
            torch.save(checkpoint, CHECKPOINT_DIR / "kasparov_policy_best.pth")

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time/60:.2f} minutes.")
    print(f"Best Validation Legal Hit@1: {best_hit1*100:.2f}%")

    with open(CHECKPOINT_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {CHECKPOINT_DIR / 'training_history.json'}")


def main():
    parser = argparse.ArgumentParser(description="Train Kasparov Policy Network")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--channels", type=int, default=128, help="ResNet backbone channels")
    parser.add_argument("--blocks", type=int, default=6, help="Number of Residual Blocks")
    parser.add_argument("--policy-channels", type=int, default=32, help="Policy head 1x1 conv channels")
    parser.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cpu', 'cuda', 'xpu'")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
