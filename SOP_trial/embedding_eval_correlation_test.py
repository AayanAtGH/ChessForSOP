"""
Test: does accumulator (embedding) distance correlate with actual eval delta?

Flow:
  1. Load positions from a PGN file
  2. Generate all legal one-move children for each position
  3. Get Stockfish eval for every position (parents + children)
  4. Get your NNUE accumulator embedding for every position
  5. Compute embedding_distance vs eval_delta for every (parent, child) pair
  6. Spearman-correlate the two series
  7. Print the worst collisions (embedding says "similar", Stockfish says "very different")
  8. Run a small hand-built adversarial set (hanging piece / mate-in-1) separately

Install:
    pip install python-chess numpy scipy

You also need a Stockfish binary on disk. Either:
    apt install stockfish        # puts it on PATH as `stockfish`
or download a release from https://stockfishchess.org/download/ and point
STOCKFISH_PATH at the binary.

Nothing else is required unless your own NNUE loader needs its own libs
(e.g. torch, if you're running your PyTorch-trained model directly rather
than the exported quantized C++ weights). Add that import where marked below.
"""

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
from scipy.stats import spearmanr

from model import ChessNNUE
from preprocess import fen_to_tensor

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
STOCKFISH_PATH = r"C:\stockfish\stockfish-windows-x86-64-avx2.exe"          # path to Stockfish binary
PGN_PATH = r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\games.pgn"    # any PGN corpus of real games
NUM_PARENT_POSITIONS = 300            # how many parent positions to sample
STOCKFISH_DEPTH = 14                  # fixed depth for ALL evals — keep consistent
MATE_SCORE_CP = 2000                  # clip mate scores to this many centipawns
WEIGHTS_PATH = "nnue_weights.pth"     # matches train.py's output filename


# ----------------------------------------------------------------------
# Load your trained model once, on CPU, for inference
# ----------------------------------------------------------------------
_model = ChessNNUE()
_model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
_model.eval()


# ----------------------------------------------------------------------
# STEP 4: your embedding function
# ----------------------------------------------------------------------
def get_my_embedding(board: chess.Board) -> np.ndarray:
    """
    Return the accumulator for this position, as a 1D numpy array.

    This matches your C++ Accumulator struct exactly: it's the raw,
    UNCLAMPED output of fc1 (768/781 -> 512). Your nnue.cpp stores this
    same raw value in Accumulator.values — the clipped_relu is only
    applied later, when consuming l1[i] into layer 2 — so we replicate
    that here rather than pulling a post-clamp/post-relu activation.
    """
    fen = board.fen()
    features = fen_to_tensor(fen)                       # 781-length list
    x = torch.tensor([features], dtype=torch.float32)   # shape [1, 781]

    with torch.no_grad():
        #accumulator = _model.fc1(x)                     # raw fc1 output, no clamp
        accumulator = torch.clamp(_model.fc1(x), 0.0, 1.0)  #clamp

    return accumulator.squeeze(0).numpy()


# ----------------------------------------------------------------------
# STEP 3: Stockfish eval, from White's perspective, mate-clipped
# ----------------------------------------------------------------------
def get_stockfish_eval(engine: chess.engine.SimpleEngine, board: chess.Board) -> float:
    info = engine.analyse(board, chess.engine.Limit(depth=STOCKFISH_DEPTH))
    score = info["score"].white().score(mate_score=MATE_SCORE_CP)
    return float(score)


# ----------------------------------------------------------------------
# STEP 1: pull parent positions from a PGN file
# ----------------------------------------------------------------------
def load_parent_positions(pgn_path: str, n: int) -> list[chess.Board]:
    positions = []
    with open(pgn_path) as f:
        while len(positions) < n:
            game = chess.pgn.read_game(f)
            if game is None:
                break  # ran out of games in the file
            board = game.board()
            for move in game.mainline_moves():
                board.push(move)
                # skip near-terminal positions (few legal replies left)
                if board.is_game_over():
                    continue
                positions.append(board.copy())
                if len(positions) >= n:
                    break
    return positions


# ----------------------------------------------------------------------
# STEP 2: generate all legal one-move children of a position
# ----------------------------------------------------------------------
def get_children(board: chess.Board) -> list[chess.Board]:
    children = []
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        children.append(child)
    return children


# ----------------------------------------------------------------------
# distance helpers
# ----------------------------------------------------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ----------------------------------------------------------------------
# STEPS 5-7: main correlation test over natural (parent, child) pairs
# ----------------------------------------------------------------------
def run_correlation_test():
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

    print(f"Loading {NUM_PARENT_POSITIONS} parent positions from {PGN_PATH} ...")
    parents = load_parent_positions(PGN_PATH, NUM_PARENT_POSITIONS)
    print(f"Loaded {len(parents)} parent positions.")

    # cache evals/embeddings so repeated positions aren't recomputed
    eval_cache: dict[str, float] = {}
    emb_cache: dict[str, np.ndarray] = {}

    def cached_eval(board: chess.Board) -> float:
        key = board.fen()
        if key not in eval_cache:
            eval_cache[key] = get_stockfish_eval(engine, board)
        return eval_cache[key]

    def cached_emb(board: chess.Board) -> np.ndarray:
        key = board.fen()
        if key not in emb_cache:
            emb_cache[key] = get_my_embedding(board)
        return emb_cache[key]

    embedding_distances = []
    eval_deltas = []
    pair_records = []  # for step 7: (parent_fen, child_fen, emb_dist, eval_delta)

    for i, parent in enumerate(parents):
        try:
            parent_eval = cached_eval(parent)
            parent_emb = cached_emb(parent)
        except Exception as e:
            print(f"  skipping parent {i} (eval/embed failed: {e})")
            continue

        for child in get_children(parent):
            try:
                child_eval = cached_eval(child)
                child_emb = cached_emb(child)
            except Exception as e:
                continue

            emb_dist = 1.0 - cosine_similarity(parent_emb, child_emb)
            eval_delta = abs(parent_eval - child_eval)

            embedding_distances.append(emb_dist)
            eval_deltas.append(eval_delta)
            pair_records.append((parent.fen(), child.fen(), emb_dist, eval_delta))

        if (i + 1) % 25 == 0:
            print(f"  processed {i + 1}/{len(parents)} parent positions "
                  f"({len(embedding_distances)} pairs so far)")

    engine.quit()

    embedding_distances = np.array(embedding_distances)
    eval_deltas = np.array(eval_deltas)

    # STEP 6: correlate
    corr, p_value = spearmanr(embedding_distances, eval_deltas)
    print("\n=== RESULTS ===")
    print(f"Pairs tested:        {len(embedding_distances)}")
    print(f"Spearman correlation: {corr:.4f}  (p={p_value:.2e})")
    print("  -> want this reasonably high and positive.")
    print("     Near 0 or negative means embedding distance doesn't track")
    print("     eval distance at all — the distortion problem is present.")

    # STEP 7: worst collisions — embedding says "similar", eval says "very different"
    # normalize both series 0-1 so they're comparable, then rank by
    # (low embedding distance) + (high eval delta)
    ed_norm = (embedding_distances - embedding_distances.min()) / (
        np.ptp(embedding_distances) + 1e-9
    )
    ev_norm = (eval_deltas - eval_deltas.min()) / (np.ptp(eval_deltas) + 1e-9)
    collision_score = ev_norm - ed_norm  # high = big eval jump, small embedding move
    worst_idx = np.argsort(collision_score)[::-1][:15]

    print("\n=== TOP 15 COLLISIONS (embedding blind to a real eval swing) ===")
    for idx in worst_idx:
        parent_fen, child_fen, emb_dist, eval_delta = pair_records[idx]
        print(f"  emb_dist={emb_dist:.4f}  eval_delta={eval_delta:.0f}cp")
        print(f"    parent: {parent_fen}")
        print(f"    child:  {child_fen}")


# ----------------------------------------------------------------------
# STEP 8: small hand-built adversarial set
# ----------------------------------------------------------------------
# Fill these in with actual (parent_fen, child_fen) pairs where the move
# is "visually quiet" but changes the evaluation sharply — e.g. undefending
# a piece elsewhere on the board, or allowing a mate-in-1. These should NOT
# come from your PGN corpus; construct them by hand or with a script that
# searches for exactly this pattern (small eval before, huge eval after a
# move on a distant, non-capturing square).
ADVERSARIAL_PAIRS = [
    # ("<parent_fen>", "<child_fen>"),
    # Pair 1: Nd5 is defended by the e4 pawn and attacked by Nf6 — safe.
    # White plays the quiet e4-e5 push. Nothing near the knight moved,
    # but its defender just left — Nd5 is now hanging for free.
    (
        "4k3/8/5n2/3N4/4P3/8/8/4K3 w - - 0 1",   # parent: knight defended
        "4k3/8/5n2/3NP3/8/8/8/4K3 b - - 0 1",    # child: knight hanging
    ),
    # Pair 2: a single knight hop, Nb5-c7+, forks the black king and
    # rook simultaneously. Looks like a routine knight move, swings
    # the position from roughly equal to White winning material.
    (
        "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1",      # parent: before the fork
        "r3k3/2N5/8/8/8/8/8/4K3 b - - 0 1",      # child: fork landed, check
    ),
]


def run_adversarial_test():
    if not ADVERSARIAL_PAIRS:
        print("No adversarial pairs defined yet — fill in ADVERSARIAL_PAIRS.")
        return

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    print("\n=== ADVERSARIAL PAIRS ===")
    for parent_fen, child_fen in ADVERSARIAL_PAIRS:
        parent = chess.Board(parent_fen)
        child = chess.Board(child_fen)

        parent_eval = get_stockfish_eval(engine, parent)
        child_eval = get_stockfish_eval(engine, child)
        eval_delta = abs(parent_eval - child_eval)

        parent_emb = get_my_embedding(parent)
        child_emb = get_my_embedding(child)
        emb_dist = 1.0 - cosine_similarity(parent_emb, child_emb)

        flag = "  <-- LOOKS BROKEN (high sim, big eval swing)" if emb_dist < 0.1 and eval_delta > 300 else ""
        print(f"  emb_dist={emb_dist:.4f}  eval_delta={eval_delta:.0f}cp{flag}")

    engine.quit()



from use_model import evaluate_position

parent_fen, child_fen = ADVERSARIAL_PAIRS[0]  # the hanging-knight pair
my_parent_eval = evaluate_position(parent_fen)
my_child_eval = evaluate_position(child_fen)
print(f"My net:    parent={my_parent_eval:.1f}cp  child={my_child_eval:.1f}cp  delta={abs(my_parent_eval - my_child_eval):.1f}cp")



if __name__ == "__main__":
    run_correlation_test()
    run_adversarial_test()
