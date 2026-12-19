# build_kasparov_db.py

import chess.pgn
import chess
import numpy as np
from pathlib import Path
import pickle

# Your existing imports
from model import ChessNNUE
from preprocess import fen_to_tensor
import torch

class KasparovDB:
    def __init__(self, weights_path="nnue_weights.pth"):
        print("Loading NNUE model...")
        self.model = ChessNNUE()
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()
        self.positions = []
        self.embeddings = []
        print("Model loaded.")
    
    def get_embedding(self, board):
        """Get accumulator embedding (512-dim) for a position."""
        fen = board.fen()
        features = fen_to_tensor(fen)
        x = torch.tensor([features], dtype=torch.float32)
        with torch.no_grad():
            emb = torch.clamp(self.model.fc1(x), 0.0, 1.0)
        return emb.squeeze(0).numpy()
    
    def load_pgn(self, pgn_path, max_games=None, verbose=True):
        """Load Kasparov's games and compute embeddings for each position."""
        print(f"Loading PGN from: {pgn_path}")
        
        with open(pgn_path, 'r', encoding='utf-8') as f:
            games_loaded = 0
            positions_loaded = 0
            
            while max_games is None or games_loaded < max_games:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                
                # Get game metadata
                white = game.headers.get('White', '')
                black = game.headers.get('Black', '')
                
                # Only process games Kasparov played
                if 'Kasparov' not in white and 'Kasparov' not in black:
                    continue
                
                result = game.headers.get('Result', '*')
                event = game.headers.get('Event', 'Unknown')
                
                board = game.board()
                move_count = 0
                
                for move in game.mainline_moves():
                    # Store SAN before pushing the move
                    move_san = board.san(move)
                    move_uci = move.uci()
                    
                    # Push the move
                    board.push(move)
                    move_count += 1
                    
                    # Skip terminal positions
                    if board.is_game_over():
                        continue
                    
                    try:
                        # Compute embedding
                        emb = self.get_embedding(board)
                        
                        # Store position info
                        self.positions.append({
                            'fen': board.fen(),
                            'move': move_uci,
                            'move_san': move_san,
                            'game_id': games_loaded,
                            'move_number': move_count,
                            'result': result,
                            'event': event,
                            'white': white,
                            'black': black
                        })
                        self.embeddings.append(emb)
                        positions_loaded += 1
                    except Exception as e:
                        # Skip positions that cause errors (e.g., invalid FEN)
                        if verbose:
                            print(f"  Warning: Skipped position at move {move_count}: {e}")
                        continue
                
                games_loaded += 1
                
                # Progress indicator
                if verbose and games_loaded % 10 == 0:
                    print(f"  Loaded {games_loaded} games, {positions_loaded} positions")
        
        print(f"\nDone! Loaded {games_loaded} games, {positions_loaded} positions total.")
        return len(self.positions)
    
    def save(self, filepath="kasparov_db.pkl"):
        """Save database to disk."""
        print(f"Saving database to {filepath}...")
        with open(filepath, 'wb') as f:
            pickle.dump({
                'positions': self.positions,
                'embeddings': self.embeddings
            }, f)
        print("Saved.")
    
    def load(self, filepath="kasparov_db.pkl"):
        """Load database from disk."""
        print(f"Loading database from {filepath}...")
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.positions = data['positions']
            self.embeddings = data['embeddings']
        print(f"Loaded {len(self.positions)} positions.")
    
    def search(self, query_fen, k=10):
        """Find top-k similar positions by cosine similarity."""
        try:
            query_board = chess.Board(query_fen)
            query_emb = self.get_embedding(query_board)
        except Exception as e:
            print(f"Error processing query FEN: {e}")
            return []
        
        # Brute force cosine similarity
        similarities = []
        for i, emb in enumerate(self.embeddings):
            try:
                sim = np.dot(query_emb, emb) / (np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-9)
                similarities.append((sim, i))
            except:
                continue
        
        similarities.sort(reverse=True)
        
        results = []
        for sim, idx in similarities[:k]:
            results.append({
                'position': self.positions[idx],
                'similarity': float(sim)
            })
        return results


def diagnose_database():
    """Check what positions are actually stored."""
    # Check if file exists first
    if not Path("kasparov_db.pkl").exists():
        print("Database file not found. Run the main script first to create it.")
        return
    
    db = KasparovDB()
    db.load("kasparov_db.pkl")
    
    print(f"\nTotal positions: {len(db.positions)}")
    
    if len(db.positions) == 0:
        print("Database is empty!")
        return
    
    # Check first 10 positions
    print("\n=== First 10 positions in database ===")
    for i in range(min(10, len(db.positions))):
        pos = db.positions[i]
        print(f"{i+1}. FEN: {pos['fen'][:50]}...")
        print(f"   Move: {pos.get('move_san', 'unknown')}")
        print(f"   Game {pos['game_id']}, Move {pos.get('move_number', '?')}")
        print()
    
    # Count unique FENs
    unique_fens = set()
    for pos in db.positions:
        unique_fens.add(pos['fen'])
    
    print(f"\nUnique positions: {len(unique_fens)} out of {len(db.positions)}")
    
    # Check embedding diversity
    embeddings = db.embeddings
    print(f"\nEmbedding stats:")
    print(f"  Mean: {np.mean(embeddings):.6f}")
    print(f"  Std: {np.std(embeddings):.6f}")
    print(f"  Min: {np.min(embeddings):.6f}")
    print(f"  Max: {np.max(embeddings):.6f}")
    
    # Check similarity between first two positions
    if len(embeddings) >= 2:
        try:
            sim = np.dot(embeddings[0], embeddings[1]) / (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))
            print(f"\nSimilarity between position 1 and 2: {sim:.6f}")
        except:
            print("\nCould not compute similarity between first two positions.")



    # ----------------------Add this after the similarity check in diagnose_database()--------------

    print("\n=== Detailed look at positions 1 and 2 ===")
    pos1 = db.positions[0]
    pos2 = db.positions[1]
    print(f"Position 1: {pos1['fen']}")
    print(f"  Move: {pos1['move_san']} (Game {pos1['game_id']}, Move {pos1['move_number']})")
    print(f"Position 2: {pos2['fen']}")
    print(f"  Move: {pos2['move_san']} (Game {pos2['game_id']}, Move {pos2['move_number']})")

    # Compute similarity manually
    emb1 = db.embeddings[0]
    emb2 = db.embeddings[1]
    sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    print(f"\nManual similarity check: {sim:.6f}")

    # Check how many zeros in each embedding
    print(f"Embedding 1: {np.sum(emb1 == 0)} zeros out of {len(emb1)}")
    print(f"Embedding 2: {np.sum(emb2 == 0)} zeros out of {len(emb2)}")

    #--------------------------------------------------------------------------------------------

     # Very different positions
    test_cases = [
        ("Starting position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        ("King's Indian", "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3"),
        ("Endgame", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"),
        ("Sicilian Dragon", "rnbqkb1r/pp2pp1p/3p1np1/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    ]
    
    print("\n=== Testing Different Position Types ===\n")
    for name, fen in test_cases:
        results = db.search(fen, k=3)
        print(f"{name}:")
        for i, r in enumerate(results, 1):
            print(f"  {i}. Similarity: {r['similarity']:.4f}")
            print(f"     FEN: {r['position']['fen'][:40]}...")
            print(f"     Move: {r['position']['move_san']}")
        print()
        
    
    # # Show some search results for a test position
    # print("\n=== Search test with starting position ===")
    # test_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    # results = db.search(test_fen, k=3)
    # if results:
    #     for i, r in enumerate(results, 1):
    #         print(f"{i}. Similarity: {r['similarity']:.4f}")
    #         print(f"   FEN: {r['position']['fen'][:50]}...")
    #         print(f"   Move: {r['position'].get('move_san', 'unknown')}")
    # else:
    #     print("No results found.")


        


def test_with_different_positions():
    """Test search with positions NOT from Kasparov's games."""
    if not Path("kasparov_db.pkl").exists():
        print("Database file not found. Run the main script first to create it.")
        return
    
    db = KasparovDB()
    db.load("kasparov_db.pkl")
    
    if len(db.positions) == 0:
        print("Database is empty!")
        return
    
    # Test positions from different openings
    test_positions = [
        # King's Indian Defense - sharp, tactical
        "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
        
        # Ruy Lopez - quiet, positional
        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        
        # Sicilian Dragon - very sharp
        "rnbqkb1r/pp2pp1p/3p1np1/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
        
        # Endgame position
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
        
        # Random middle game
        "r1b1k2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w kq - 0 8"
    ]
    
    print("\n=== Testing with diverse positions ===\n")
    for fen in test_positions:
        results = db.search(fen, k=3)
        if results:
            print(f"Query: {fen[:40]}...")
            print(f"Top similarity: {results[0]['similarity']:.4f}")
            print(f"Position: {results[0]['position']['fen'][:40]}...")
            print(f"Kasparov played: {results[0]['position'].get('move_san', 'unknown')}")
            print()
        else:
            print(f"Query: {fen[:40]}... - No results found")
            print()


# Run it
if __name__ == "__main__":
    # Check if database already exists
    if Path("kasparov_db.pkl").exists():
        print("Database found. Running diagnostics...")
        diagnose_database()
        test_with_different_positions()
    else:
        print("No database found. Building new database...")
        
        # Build the database
        db = KasparovDB()
        
        # Path to Kasparov PGN
        pgn_path = r"C:\Users\Asus\Desktop\CodingPrac\CHESS\SOP_trial\Kasparov.pgn"
        
        if not Path(pgn_path).exists():
            print(f"ERROR: PGN file not found at {pgn_path}")
            print("Please download from: https://www.pgnmentor.com/players/Kasparov.zip")
            exit(1)
        
        # Load games (start with 100 games for testing)
        try:
            db.load_pgn(pgn_path, max_games=100)
        except Exception as e:
            print(f"Error loading PGN: {e}")
            print("Check that the PGN file is valid and not corrupted.")
            exit(1)
        
        if len(db.positions) == 0:
            print("No positions were loaded. Check that the PGN contains Kasparov games.")
            exit(1)
        
        # Save for later use
        db.save("kasparov_db.pkl")
        
        # Test the search
        print("\n=== Quick search test ===")
        test_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        results = db.search(test_fen, k=5)
        if results:
            for r in results:
                print(f"Similarity: {r['similarity']:.3f}")
                print(f"  FEN: {r['position']['fen']}")
                print(f"  Move: {r['position'].get('move_san', r['position']['move'])}")
                print()
        else:
            print("No results found.")
        
        # Run diagnostics
        diagnose_database()
        test_with_different_positions()