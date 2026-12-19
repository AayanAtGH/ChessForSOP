"""
policy_model.py - Residual Convolutional Neural Network (ResNet) with Policy Head for Move Prediction.

Architecture:
  - Input: (B, 18, 8, 8) board representation
  - Initial Conv: 18 -> channels (128) with 3x3 kernel, BatchNorm, ReLU
  - Residual Backbone: N Residual Blocks (default 6) with skip connections
  - Policy Head: Conv 1x1 (128 -> policy_channels), BatchNorm, ReLU, Flatten, Linear -> 4228 logits
"""

from __future__ import annotations
import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_features import (
    NUM_POLICY_MOVES,
    board_to_tensor,
    get_legal_move_mask,
    id_to_move,
    move_to_id,
)


class ResidualBlock(nn.Module):
    """A standard 2-layer residual block with skip connection."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual, inplace=True)
        return out


class KasparovPolicyNet(nn.Module):
    """
    Maia-style Residual Policy Network for predicting Kasparov's move choices.
    """
    def __init__(
        self,
        in_channels: int = 18,
        channels: int = 128,
        num_blocks: int = 6,
        policy_channels: int = 32,
        num_moves: int = NUM_POLICY_MOVES,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.num_moves = num_moves

        # 1. Input Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # 2. Residual Backbone
        self.blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_blocks)
        ])

        # 3. Policy Head
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, policy_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(policy_channels),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(policy_channels * 8 * 8, num_moves)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape (Batch, 18, 8, 8)
        Returns:
            logits: Tensor of shape (Batch, num_moves)
        """
        out = self.stem(x)
        for block in self.blocks:
            out = block(out)
        out = self.policy_conv(out)
        out = out.flatten(start_dim=1)
        logits = self.policy_fc(out)
        return logits

    @torch.no_grad()
    def predict_move(
        self,
        board: chess.Board,
        device: torch.device | None = None,
        legal_only: bool = True,
        temperature: float = 1.0,
    ) -> tuple[chess.Move, float, list[tuple[chess.Move, float]]]:
        """
        Inference helper for a single position.
        Returns:
            (best_move, best_prob, top_moves_list)
        """
        self.eval()
        tensor = board_to_tensor(board)
        x = torch.from_numpy(tensor).unsqueeze(0).float()
        if device is not None:
            x = x.to(device)

        logits = self(x).squeeze(0)

        if legal_only and not board.is_game_over():
            mask = get_legal_move_mask(board)
            mask_tensor = torch.from_numpy(mask)
            if device is not None:
                mask_tensor = mask_tensor.to(device)
            # Mask out illegal moves
            logits[~mask_tensor] = -1e9

        if temperature != 1.0 and temperature > 0:
            logits = logits / temperature

        probs = F.softmax(logits, dim=-1)

        # Get legal moves and their probabilities
        scored_moves = []
        for m in board.legal_moves:
            mid = move_to_id(m)
            p = float(probs[mid].item())
            scored_moves.append((m, p))

        scored_moves.sort(key=lambda item: item[1], reverse=True)
        best_move, best_prob = scored_moves[0] if scored_moves else (None, 0.0)

        return best_move, best_prob, scored_moves
