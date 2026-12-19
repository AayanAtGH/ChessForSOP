"""
main.py — command-line entry point.

Examples (run from the CHESS/ folder):

    # one-shot explanation, hardcoded concepts, Gemini
    python -m explainer.main --fen "<FEN>" --question "Explain this position"

    # same position, SVM-probe concepts (train first: python -m explainer.tier2_concepts.svm.train_probes)
    python -m explainer.main --fen "<FEN>" --concept-backend svm

    # interactive coaching session, offline template "LLM"
    python -m explainer.main --interactive --llm template

    # just dump the dossier JSON (no LLM)
    python -m explainer.main --fen "<FEN>" --dump-dossier dossier.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import chess

from . import config as C
from .config import ExplainerConfig
from .core import DialogueManager, DossierBuilder
from .terminal_ui import (
    render_all_concepts,
    render_ascii_board,
    render_precedents,
    render_tactical,
    render_top_concepts,
    run_interactive_menu,
)
from .tier1_tactical import EngineWrapper, TacticalProber
from .tier2_concepts import BACKENDS, get_extractor
from .tier3_retrieval import RETRIEVAL_MODES, get_retriever
from .tier4_synthesis import LLMCoach, make_client


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="explainer", description="Neuro-symbolic chess position explainer")
    pos = ap.add_argument_group("position")
    pos.add_argument("--fen", default=chess.STARTING_FEN, help="position to analyse")
    pos.add_argument("--moves", default="", help="moves (SAN/UCI, space separated) played from --fen; "
                                                  "the last one is explained via a concept delta")

    t2 = ap.add_argument_group("tier 2 (concepts)")
    t2.add_argument("--concept-backend", choices=BACKENDS, default="hardcoded",
                    help="hardcoded = exact rules; svm_lc0 = Lc0 10x128 probes; svm_nnue = NNUE probes; svm = best available")
    t2.add_argument("--probes", type=Path, default=None, help="optional override path to trained SVM probe bundle")
    t2.add_argument("--top-k", type=int, default=C.DEFAULT_TOP_K_CONCEPTS)

    t3 = ap.add_argument_group("tier 3 (historical precedent retrieval)")
    t3.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES, default=C.DEFAULT_RETRIEVAL_MODE,
                    help="hybrid = NNUE latent + concept + pawn rerank; latent_only = NNUE cosine only; "
                         "symbolic_only = concept + pawn rerank; off = disable Tier 3")
    t3.add_argument("--retrieval-embedding", choices=("concat12", "fc1", "fc2"),
                    default=C.DEFAULT_RETRIEVAL_EMBEDDING,
                    help="NNUE embedding DB to search (default: concat12)")
    t3.add_argument("--top-k-precedents", type=int, default=C.DEFAULT_TOP_K_PRECEDENTS)
    t3.add_argument("--retrieval-db", type=Path, default=None, help="optional override path to retrieval .pkl")
    t3.add_argument("--retrieval-pgn", type=Path, default=None, help="optional override path to master PGN")

    t1 = ap.add_argument_group("tier 1 (engine)")
    t1.add_argument("--engine-path", default=None, help="UCI engine binary (default: Stockfish, then chess_restruc.exe)")
    t1.add_argument("--depth", type=int, default=C.DEFAULT_DEPTH)
    t1.add_argument("--multipv", type=int, default=C.DEFAULT_MULTIPV)
    t1.add_argument("--threat-depth", type=int, default=C.THREAT_PROBE_DEPTH)

    t4 = ap.add_argument_group("tier 4 (LLM)")
    t4.add_argument("--llm", choices=("gemini", "template"), default=C.DEFAULT_LLM_PROVIDER)
    t4.add_argument("--model", default=C.DEFAULT_LLM_MODEL)
    t4.add_argument("--temperature", type=float, default=C.DEFAULT_TEMPERATURE)
    t4.add_argument("--elo", type=int, default=C.DEFAULT_ELO, help="student rating; adapts tone and depth")

    run = ap.add_argument_group("run mode")
    run.add_argument("--question", default=None,
                     help="one-shot question for the coach (if omitted and no print flags are set, launches interactive menu)")
    run.add_argument("--interactive", "-i", action="store_true",
                     help="launch the interactive terminal menu")
    run.add_argument("--print-board", action="store_true", help="print the ASCII chess board and exit")
    run.add_argument("--print-top-concepts", action="store_true", help="print top prioritized concepts and exit")
    run.add_argument("--print-all-concepts", action="store_true", help="print all detected concepts and exit")
    run.add_argument("--print-tactics", action="store_true", help="print Tier 1 engine lines & threats and exit")
    run.add_argument("--print-precedents", action="store_true", help="print Tier 3 historical master precedents and exit")
    run.add_argument("--dump-dossier", type=Path, default=None, help="write the dossier JSON and exit")
    run.add_argument("--show-prompt", action="store_true", help="print the prompt sent to the LLM")
    run.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def build_board(fen: str, moves: str) -> chess.Board:
    board = chess.Board(fen)
    for tok in moves.split():
        try:
            mv = board.parse_san(tok)
        except ValueError:
            mv = chess.Move.from_uci(tok)
            if mv not in board.legal_moves:
                raise SystemExit(f"Illegal move in --moves: {tok}")
        board.push(mv)
    return board


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = ExplainerConfig(
        concept_backend=args.concept_backend, engine_path=args.engine_path,
        depth=args.depth, multipv=args.multipv, threat_depth=args.threat_depth,
        counterfactual_depth=args.depth, top_k_concepts=args.top_k, svm_probes_path=args.probes,
        retrieval_mode=args.retrieval_mode, retrieval_embedding=args.retrieval_embedding,
        top_k_precedents=args.top_k_precedents, retrieval_db_path=args.retrieval_db,
        retrieval_pgn_path=args.retrieval_pgn,
        llm_provider=args.llm, llm_model=args.model, temperature=args.temperature,
        elo=args.elo, verbose=args.verbose,
    )
    board = build_board(args.fen, args.moves)

    extractor = get_extractor(cfg.concept_backend, cfg.svm_probes_path)
    retriever = get_retriever(
        mode=cfg.retrieval_mode,
        embedding_mode=cfg.retrieval_embedding,
        db_path=cfg.retrieval_db_path,
        pgn_path=cfg.retrieval_pgn_path,
        top_k=cfg.top_k_precedents,
    )
    with EngineWrapper(cfg.resolve_engine_path()) as engine:
        builder = DossierBuilder(TacticalProber(engine, cfg), extractor, cfg, retriever=retriever)

        if args.dump_dossier:
            dossier = builder.build(board)
            args.dump_dossier.write_text(json.dumps(dossier.to_dict(), indent=2), encoding="utf-8")
            print(f"Dossier written to {args.dump_dossier}")
            return 0

        # Quick non-interactive inspection flags
        any_print_flag = (
            args.print_board or args.print_top_concepts
            or args.print_all_concepts or args.print_tactics or args.print_precedents
        )
        if any_print_flag and not args.interactive and args.question is None:
            if args.print_board:
                print(render_ascii_board(board))
            if (args.print_tactics or args.print_top_concepts
                    or args.print_all_concepts or args.print_precedents):
                dossier = builder.build(board)
                if args.print_tactics:
                    print("\n" + render_tactical(dossier))
                if args.print_top_concepts:
                    print("\n" + render_top_concepts(dossier))
                if args.print_all_concepts:
                    print("\n" + render_all_concepts(dossier))
                if args.print_precedents:
                    print("\n" + render_precedents(dossier))
            return 0

        client = make_client(cfg.llm_provider, cfg.llm_model)
        coach = LLMCoach(client, cfg)
        dm = DialogueManager(builder, coach, cfg, board)
        llm_label = f"{client.name} ({cfg.llm_model})" if client.name == "gemini" else client.name
        print(
            f"[engine: {engine.name} | concepts: {extractor.name} | "
            f"tier3: {retriever.name} | llm: {llm_label} | elo: {cfg.elo}]"
        )

        # One-shot mode if --question was explicitly passed without --interactive
        if args.question is not None and not args.interactive:
            if args.print_board:
                print(render_ascii_board(board) + "\n")
            print(dm.handle(args.question))
            if args.show_prompt:
                print("\n" + "=" * 70 + "\n" + dm.last_prompt)
            return 0

        # Default: launch the interactive terminal menu
        return run_interactive_menu(dm, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
