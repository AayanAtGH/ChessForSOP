"""
chess_features.py - Feature extraction and move encoding for the Kasparov Policy Network.

Converts python-chess Board objects into (18, 8, 8) spatial tensors and
encodes chess moves into discrete vocabulary IDs (4228 possible moves).
"""

from __future__ import annotations
import chess
import numpy as np
import torch

NUM_STANDARD_MOVES = 4096  # from_sq * 64 + to_sq (standard moves & Queen promotions)

# ----------------------------------------------------------------------
# Move Vocabulary: Standard moves (0..4095) + Underpromotions (4096..4227)
# ----------------------------------------------------------------------
_UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
_UNDERPROMO_TO_ID: dict[tuple[int, int, int], int] = {}
_ID_TO_UNDERPROMO: dict[int, tuple[int, int, int]] = {}

def _build_move_vocab():
    current_id = NUM_STANDARD_MOVES
    for promo in _UNDERPROMO_PIECES:
        # White underpromotions: rank 6 -> rank 7 (7th to 8th rank)
        for from_file in range(8):
            for to_file in (from_file - 1, from_file, from_file + 1):
                if 0 <= to_file < 8:
                    from_sq = chess.square(from_file, 6)
                    to_sq = chess.square(to_file, 7)
                    key = (from_sq, to_sq, promo)
                    _UNDERPROMO_TO_ID[key] = current_id
                    _ID_TO_UNDERPROMO[current_id] = key
                    current_id += 1
        # Black underpromotions: rank 1 -> rank 0 (2nd to 1st rank)
        for from_file in range(8):
            for to_file in (from_file - 1, from_file, from_file + 1):
                if 0 <= to_file < 8:
                    from_sq = chess.square(from_file, 1)
                    to_sq = chess.square(to_file, 0)
                    key = (from_sq, to_sq, promo)
                    _UNDERPROMO_TO_ID[key] = current_id
                    _ID_TO_UNDERPROMO[current_id] = key
                    current_id += 1

_build_move_vocab()
NUM_POLICY_MOVES = NUM_STANDARD_MOVES + len(_UNDERPROMO_TO_ID)  # exactly 4228


def move_to_id(move: chess.Move) -> int:
    """Map a chess.Move to an integer ID in [0, NUM_POLICY_MOVES - 1]."""
    if move.promotion is not None and move.promotion != chess.QUEEN:
        key = (move.from_square, move.to_square, move.promotion)
        if key in _UNDERPROMO_TO_ID:
            return _UNDERPROMO_TO_ID[key]
    return move.from_square * 64 + move.to_square


def id_to_move(move_id: int, board: chess.Board | None = None) -> chess.Move:
    """
    Map an integer ID back to a chess.Move.
    If board is provided, accurately marks Queen promotions when a pawn reaches the 8th/1st rank.
    """
    if move_id >= NUM_STANDARD_MOVES:
        from_sq, to_sq, promo = _ID_TO_UNDERPROMO[move_id]
        return chess.Move(from_sq, to_sq, promotion=promo)

    from_sq = move_id // 64
    to_sq = move_id % 64
    promotion = None

    if board is not None:
        piece = board.piece_at(from_sq)
        if piece is not None and piece.piece_type == chess.PAWN:
            if (piece.color == chess.WHITE and chess.square_rank(to_sq) == 7) or \
               (piece.color == chess.BLACK and chess.square_rank(to_sq) == 0):
                promotion = chess.QUEEN
    else:
        # Fallback heuristic: moving into back rank
        if chess.square_rank(to_sq) in (0, 7) and chess.square_rank(from_sq) in (1, 6):
            promotion = chess.QUEEN

    return chess.Move(from_sq, to_sq, promotion=promotion)


# ----------------------------------------------------------------------
# Board to (18, 8, 8) Tensor
# ----------------------------------------------------------------------
def board_to_tensor(board: chess.Board) -> np.ndarray:
    """
    Convert a chess.Board into an (18, 8, 8) float32 numpy array.
    Planes:
      0-5:   White pieces (P, N, B, R, Q, K)
      6-11:  Black pieces (P, N, B, R, Q, K)
      12:    Turn (1.0 for White, 0.0 for Black)
      13-16: Castling rights (White K, White Q, Black k, Black q)
      17:    En-passant target square (1.0 on ep square if available)
    """
    tensor = np.zeros((18, 8, 8), dtype=np.float32)

    # 1. Piece positions
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    for p_idx, p_type in enumerate(piece_types):
        for sq in board.pieces(p_type, chess.WHITE):
            tensor[p_idx, chess.square_rank(sq), chess.square_file(sq)] = 1.0
        for sq in board.pieces(p_type, chess.BLACK):
            tensor[p_idx + 6, chess.square_rank(sq), chess.square_file(sq)] = 1.0

    # 2. Side to move
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    # 3. Castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[16, :, :] = 1.0

    # 4. En-passant square
    if board.ep_square is not None:
        tensor[17, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0

    return tensor


def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a boolean mask of shape (NUM_POLICY_MOVES,) with True for legal moves."""
    mask = np.zeros(NUM_POLICY_MOVES, dtype=bool)
    for m in board.legal_moves:
        mask[move_to_id(m)] = True
    return mask
