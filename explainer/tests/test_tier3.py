"""
test_tier3.py — unit & integration tests for Tier 3 historical precedent retrieval.

Run from CHESS/:
    .\\chess-nnue-env\\Scripts\\python.exe -m explainer.tests.test_tier3
"""

from __future__ import annotations

import chess
import numpy as np

from ..config import KASPAROV_DB_PATHS
from ..schemas import EvalScore, HistoricalPrecedent, PositionDossier, TacticalReport
from ..tier2_concepts.hardcoded import HardcodedConceptExtractor
from ..tier3_retrieval import PrecedentRetriever, embed_fen
from ..tier3_retrieval.pgn_index import PGNContinuationStore
from ..tier3_retrieval.similarity import (
    classify_match_type,
    concept_similarity,
    pawn_structure_similarity,
)
from ..tier4_synthesis.move_verifier import verify
from ..tier4_synthesis.prompt_builder import render_dossier


def test_embedder_matches_precomputed_db():
    """Verify embed_fen reproduces SOP_trial/kasparov_db_concat12_r.pkl numerically."""
    r = PrecedentRetriever(mode="hybrid", embedding_mode="concat12")
    assert r._ensure_loaded(), "Expected SOP_trial/kasparov_db_concat12_r.pkl to load"
    sample = r._positions[1234]
    vec = embed_fen(sample["fen"], mode="concat12", clamp=False)
    assert vec.shape == (640,)
    # Check cosine similarity with the stored centered vector == 1.0
    centered = vec - r._mean
    centered = centered / np.linalg.norm(centered)
    cos = float(np.dot(centered, r._db_norm[1234]))
    assert cos > 0.9999, f"Expected exact match to stored DB vector, got cos={cos}"


def test_pgn_index_fetches_exact_continuation():
    """Byte-offset PGN store should fetch exact headers and legal multi-ply continuation."""
    r = PrecedentRetriever(mode="hybrid", embedding_mode="concat12")
    assert r._ensure_loaded()
    sample = r._positions[500]
    store = PGNContinuationStore()
    headers, cont_san, cont_moves = store.fetch_continuation(
        sample["game_idx"], sample["fen"], max_plies=6
    )
    assert headers, "Expected PGN headers for game_idx"
    assert headers["white"] == sample["white"]
    assert headers["black"] == sample["black"]
    assert len(cont_san) >= 1
    assert cont_san[0] == sample["move_san"], f"First move mismatch: {cont_san[0]} != {sample['move_san']}"
    assert len(cont_san) == len(cont_moves)


def test_pawn_and_concept_similarity_properties():
    ext = HardcodedConceptExtractor()
    iqp_a = chess.Board("r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10")
    iqp_b = chess.Board("r2q1rk1/pp1nbppp/2p2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQR1K1 w - - 0 12")
    endgame = chess.Board("8/8/4k3/8/8/4K3/4P3/8 w - - 0 40")

    assert pawn_structure_similarity(iqp_a, iqp_a) == 1.0
    sim_similar = pawn_structure_similarity(iqp_a, iqp_b)
    sim_diff = pawn_structure_similarity(iqp_a, endgame)
    assert sim_similar > 0.85, f"Expected high pawn similarity for IQP pair, got {sim_similar}"
    assert sim_diff < 0.35, f"Expected low pawn similarity vs endgame, got {sim_diff}"

    rep_a = ext.extract(iqp_a)
    rep_b = ext.extract(iqp_b)
    c_self, shared_self = concept_similarity(rep_a, rep_a)
    assert abs(c_self - 1.0) < 1e-6
    assert "white.isolated_queen_pawn" in shared_self
    c_pair, shared_pair = concept_similarity(rep_a, rep_b)
    assert c_pair > 0.3
    assert "white.isolated_queen_pawn" in shared_pair

    assert classify_match_type(iqp_a, iqp_a, 1.0) == "exact_position"
    assert classify_match_type(iqp_a, iqp_b, sim_similar) == "same_pawn_structure"
    assert classify_match_type(iqp_a, endgame, sim_diff) == "latent_analogy"


def test_hybrid_retriever_iqp_and_deduplication():
    """Hybrid retrieval returns distinct games, matching side-to-move, with shared IQP concepts."""
    r = PrecedentRetriever(mode="hybrid", embedding_mode="concat12", top_k=3)
    iqp_board = chess.Board("r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10")
    precs = r.retrieve(iqp_board)

    assert len(precs) == 3, f"Expected 3 precedents, got {len(precs)}"
    # Distinct games
    game_ids = [p.game_idx for p in precs]
    assert len(set(game_ids)) == len(game_ids), f"Duplicate games returned: {game_ids}"
    # Matching side to move & sorted by similarity
    for p in precs:
        assert p.side_to_move == "white"
        assert p.game_label
        assert len(p.continuation_san) >= 1
        assert 0.0 <= p.similarity <= 1.0
        assert p.match_type in ("exact_position", "same_pawn_structure", "latent_analogy")
    assert precs[0].similarity >= precs[1].similarity >= precs[2].similarity
    # At least one top precedent shares IQP structure
    assert any("isolated_queen_pawn" in k for p in precs for k in p.shared_concepts), (
        f"Expected IQP in shared concepts, got {[p.shared_concepts for p in precs]}"
    )


def test_retrieval_modes_and_off():
    board = chess.Board("r1bqkb1r/pp2pppp/2np1n2/6B1/3NP3/2N5/PPP2PPP/R2QKB1R b KQkq - 0 7")
    r_off = PrecedentRetriever(mode="off")
    assert r_off.retrieve(board) == []

    r_lat = PrecedentRetriever(mode="latent_only", top_k=2)
    lat_precs = r_lat.retrieve(board)
    assert len(lat_precs) == 2
    assert all(p.side_to_move == "black" for p in lat_precs)

    r_sym = PrecedentRetriever(mode="symbolic_only", top_k=2)
    sym_precs = r_sym.retrieve(board)
    assert len(sym_precs) == 2


def test_move_verifier_allows_precedent_moves_and_catches_fakes():
    """Tier 4 MoveVerifier must accept verified precedent continuation moves and reject fakes."""
    board = chess.Board("r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10")
    ext = HardcodedConceptExtractor()
    concepts = ext.extract(board)
    tactical = TacticalReport(
        fen=board.fen(),
        side_to_move="white",
        engine_name="TestEngine",
        depth=12,
        evaluation=EvalScore(cp=25),
        candidate_lines=[],
        threat=None,
    )
    prec = HistoricalPrecedent(
        game_label="Kasparov, Gary vs. Karpov, Anatoly (1985, Wch, ECO D35)",
        fen=board.fen(),
        similarity=0.88,
        master_move_san="Re1",
        continuation_san=["Re1", "Bg4", "Be3", "Qd7"],
        result="1-0",
        match_type="same_pawn_structure",
        latent_similarity=0.84,
        concept_similarity=0.91,
        pawn_similarity=0.93,
        shared_concepts=["white.isolated_queen_pawn"],
        move_legal_in_query=True,
    )
    dossier = PositionDossier(
        fen=board.fen(),
        side_to_move="white",
        tactical=tactical,
        concepts=concepts,
        top_concepts=[],
        precedents=[prec],
        metadata={"tier3_retrieval": "hybrid(concat12)"},
    )

    # Prompt rendering includes precedent details
    rendered = render_dossier(dossier)
    assert "Kasparov, Gary vs. Karpov, Anatoly (1985" in rendered
    assert "10. Re1 Bg4 11. Be3 Qd7" in rendered

    # Real precedent moves pass verification
    ok_res = verify("In Kasparov vs. Karpov (1985), White played 10. Re1 Bg4 11. Be3 Qd7.", dossier)
    assert ok_res.ok, f"Expected valid precedent moves to pass, illegal={ok_res.illegal}"

    # Hallucinated move is still caught
    bad_res = verify("White can play 10. Qa8+ winning immediately.", dossier)
    assert not bad_res.ok and "Qa8" in bad_res.illegal, f"Expected Qa8 flagged, got {bad_res}"


if __name__ == "__main__":
    import sys
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
