"""
Unit tests for the deterministic parts (no engine / no LLM needed).

Run from the CHESS/ folder:
    python -m pytest explainer/tests -q
or  python -m explainer.tests.test_concepts
"""

from __future__ import annotations

import chess

from explainer.core.move_parser import find_moves
from explainer.tier2_concepts import compute_concept_delta, get_extractor
from explainer.tier2_concepts.concept_catalog import QUALIFIED_KEYS

EXTRACTOR = get_extractor("hardcoded")


def present(fen: str) -> dict[str, list[str]]:
    rep = EXTRACTOR.extract(chess.Board(fen))
    return {c.qualified_key: c.squares for c in rep.present()}


def test_every_concept_reported_for_both_sides():
    rep = EXTRACTOR.extract(chess.Board())
    assert sorted(c.qualified_key for c in rep.concepts) == sorted(QUALIFIED_KEYS)


def test_starting_position_is_quiet():
    p = present(chess.STARTING_FEN)
    for bad in ("white.isolated_pawn", "white.pinned_piece", "white.hanging_piece", "black.fork"):
        assert bad not in p


def test_isolated_queen_pawn():
    p = present("r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10")
    assert p["white.isolated_queen_pawn"] == ["d4"]
    assert p["black.isolated_queen_pawn"] == ["d5"]


def test_absolute_pin():
    p = present("4k3/8/8/1b6/8/3N4/4K3/8 w - - 0 1")
    assert p["white.pinned_piece"] == ["d3"]


def test_knight_fork():
    p = present("r3k3/2N5/8/8/8/8/8/4K3 b - - 0 1")
    assert p["white.fork"] == ["c7"]


def test_passed_and_doubled_pawns():
    assert present("4k3/8/8/3P4/8/8/8/4K3 w - - 0 1")["white.passed_pawn"] == ["d5"]
    p = present("4k3/8/8/8/8/2P5/2P5/4K3 w - - 0 1")
    assert p["white.doubled_pawns"] == ["c2", "c3"]


def test_hanging_piece():
    assert present("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1")["black.hanging_piece"] == ["d5"]


def test_back_rank_weakness():
    p = present("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert "black.back_rank_weakness" in p
    assert "white.back_rank_weakness" not in p      # black has no heavy pieces


def test_outpost():
    assert present("4k3/pp3ppp/3p4/3N4/4P3/8/PPP2PPP/4K3 w - - 0 1")["white.outpost"] == ["d5"]


def test_skewer():
    assert "black.skewered_piece" in present("8/8/4K3/8/8/8/8/R2k3r b - - 0 1")


def test_concept_delta_detects_disappearance():
    board = chess.Board("4k3/8/8/8/3n4/8/8/3RK3 b - - 0 1")
    delta = compute_concept_delta(EXTRACTOR, board, [board.parse_san("Nc6")])
    changes = {c.qualified_key: c.change for c in delta.changes}
    assert changes.get("black.hanging_piece") == "disappeared"


def test_move_parser_intercepts_what_if():
    board = chess.Board()
    found = find_moves("what if I play e4?", board)
    assert found and found[0].san == "e4" and found[0].by_side_to_move
    assert not find_moves("tell me about the e4 square", board)  # bare square, no trigger
    opp = find_moves("what if they play Nf6", board)
    assert opp and opp[0].san == "Nf6" and not opp[0].by_side_to_move


def test_relative_pin_richter_rauzer():
    # In Richter-Rauzer after ...exd5 or with e7 empty, Bg5 pins Nf6 against Qd8
    fen = "r1bqkb1r/pp3ppp/2np1n2/4p1B1/3NP3/2N5/PPP2PPP/R2QKB1R w KQkq - 0 7"
    p = present(fen)
    assert p.get("black.pinned_piece") == ["f6"]
    assert "white.open_file_near_king" not in p


def test_svm_nnue_backend_runs_and_agrees_on_iqp():
    svm = get_extractor("svm_nnue")
    fen = "r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10"
    rep = svm.extract(chess.Board(fen))
    assert rep.backend == "svm_nnue"
    present_keys = {c.qualified_key for c in rep.present()}
    assert "white.isolated_queen_pawn" in present_keys
    assert "black.isolated_queen_pawn" in present_keys


def test_svm_lc0_backend_localizes_iqp_and_richter_rauzer():
    svm_lc0 = get_extractor("svm_lc0")
    iqp_fen = "r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10"
    rep = svm_lc0.extract(chess.Board(iqp_fen))
    assert rep.backend == "svm_lc0"
    by_k = {c.qualified_key: c for c in rep.present()}
    assert "white.isolated_queen_pawn" in by_k
    assert "d4" in by_k["white.isolated_queen_pawn"].squares
    assert "black.isolated_queen_pawn" in by_k
    assert "d5" in by_k["black.isolated_queen_pawn"].squares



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
