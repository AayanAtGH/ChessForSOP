"""
terminal_ui.py — Interactive text menu and single-key command interface.

Lets the user quickly inspect any layer of the 4-tier explainer from the
terminal using single-character hotkeys, slash commands, or direct natural
language questions.
"""

from __future__ import annotations

import json
import chess

from .config import ExplainerConfig
from .core.dialogue_manager import DialogueManager
from .core.move_parser import parse_single_move
from .schemas import ConceptDelta, PositionDossier
from .tier2_concepts import get_extractor
from .tier2_concepts.concept_catalog import spec
from .tier3_retrieval import RETRIEVAL_MODES
from .tier4_synthesis.prompt_builder import eval_to_words, numbered_line


# ======================================================================
# ASCII Board & Section Renderers
# ======================================================================
def render_ascii_board(board: chess.Board) -> str:
    """Render the board using English letters (P, N, B, R, Q, K / p, n, b, r, q, k)."""
    lines = ["    +------------------------+"]
    for rank in range(7, -1, -1):
        row = []
        for file in range(8):
            piece = board.piece_at(chess.square(file, rank))
            row.append(piece.symbol() if piece else ".")
        lines.append(f"  {rank + 1} |  {'  '.join(row)} |")
    lines.append("    +------------------------+")
    lines.append("       a  b  c  d  e  f  g  h")

    stm = "White (upper-case)" if board.turn == chess.WHITE else "Black (lower-case)"
    castling = []
    if board.has_kingside_castling_rights(chess.WHITE):
        castling.append("K")
    if board.has_queenside_castling_rights(chess.WHITE):
        castling.append("Q")
    if board.has_kingside_castling_rights(chess.BLACK):
        castling.append("k")
    if board.has_queenside_castling_rights(chess.BLACK):
        castling.append("q")
    castling_str = "".join(castling) or "-"
    ep_str = chess.square_name(board.ep_square) if board.ep_square is not None else "-"

    lines.append(f"\n  FEN          : {board.fen()}")
    lines.append(f"  Side to move : {stm}")
    lines.append(f"  Move number  : {board.fullmove_number}   Castling: {castling_str}   En passant: {ep_str}")
    if board.is_check():
        lines.append("  Status       : IN CHECK")
    if board.move_stack:
        prev = chess.Board(board.root().fen())
        san_hist = []
        for mv in board.move_stack:
            san_hist.append(prev.san(mv))
            prev.push(mv)
        lines.append(f"  Move history : {' '.join(san_hist)}")
    return "\n".join(lines)


def render_top_concepts(dossier: PositionDossier) -> str:
    lines = [
        f"=== TOP PRIORITIZED CONCEPTS (top {len(dossier.top_concepts)}, backend: {dossier.concepts.backend}) ==="
    ]
    if not dossier.top_concepts:
        lines.append("  (No active concepts detected in this position.)")
        return "\n".join(lines)

    for idx, p in enumerate(dossier.top_concepts, start=1):
        c = p.concept
        sq = f"  squares={c.squares}" if c.squares else ""
        conf = f"  conf={c.confidence:.2f}" if c.source.startswith("svm") else ""
        lines.append(f"  {idx}. [{p.salience:4.2f}] {c.side.upper():5s} | {c.key} ({c.category}){sq}{conf}")
        if c.detail:
            lines.append(f"       Detail  : {c.detail}")
        lines.append(f"       Meaning : {spec(c.key).description}")
        if p.reasons:
            lines.append(f"       Salience: {', '.join(p.reasons)}")
    return "\n".join(lines)


def render_all_concepts(dossier: PositionDossier) -> str:
    rep = dossier.concepts
    present = rep.present()
    lines = [
        f"=== ALL DETECTED CONCEPTS ({len(present)} present / {len(rep.concepts)} total, backend: {rep.backend}) ==="
    ]
    by_cat: dict[str, list] = {}
    for c in present:
        by_cat.setdefault(c.category, []).append(c)

    if not present:
        lines.append("  (No active concepts in this position.)")
    else:
        for cat, items in by_cat.items():
            lines.append(f"\n  [{cat.upper()}]")
            for c in items:
                sq = f" {c.squares}" if c.squares else ""
                conf = f" (conf={c.confidence:.2f})" if c.source.startswith("svm") else ""
                det = f" -> {c.detail}" if c.detail else ""
                lines.append(f"    - {c.side.capitalize():5s} {c.key}{sq}{conf}{det}")

    if rep.metrics:
        lines.append("\n  [METRICS]")
        lines.append(f"    Phase: {rep.metrics.get('phase', '?')}")
        for side in ("white", "black"):
            if side in rep.metrics:
                kv = ", ".join(f"{k}={v}" for k, v in rep.metrics[side].items())
                lines.append(f"    {side.capitalize():5s}: {kv}")
    for w in rep.warnings:
        lines.append(f"  ! {w}")
    return "\n".join(lines)


def render_tactical(dossier: PositionDossier) -> str:
    t = dossier.tactical
    lines = [
        f"=== TIER 1: TACTICAL REPORT ({t.engine_name}, depth {t.depth}) ===",
        f"  Evaluation : {t.evaluation.text} ({eval_to_words(t.evaluation)}) [White POV]",
        f"  Turn       : {t.side_to_move.capitalize()}" + (" (IN CHECK)" if t.is_check else ""),
    ]
    if t.is_game_over:
        lines.append(f"  Game Over  : {t.game_over_reason}")
        return "\n".join(lines)

    lines.append("\n  [Candidate Moves (Multi-PV)]")
    for c in t.candidate_lines:
        motifs = f"  [{', '.join(c.motifs)}]" if c.motifs else ""
        lines.append(f"    PV {c.rank}: {c.move_san:6s} ({c.score.text:>6s}){motifs}")
        lines.append(f"          {numbered_line(dossier.fen, c.pv_san[:8])}")

    lines.append("\n  [Opponent Threat (Null-Move Probe)]")
    th = t.threat
    if th and th.has_threat:
        flipped = chess.Board(dossier.fen)
        flipped.push(chess.Move.null())
        lines.append(f"    THREAT DETECTED: {th.threat_move_san} (gains ~{th.magnitude_cp / 100:.2f} pawns)")
        lines.append(f"    Line: {numbered_line(flipped.fen(), th.threat_pv_san)}")
    else:
        lines.append(f"    None ({th.note if th else 'not probed'})")
    return "\n".join(lines)


def render_delta_view(delta: ConceptDelta | None) -> str:
    if delta is None:
        return "=== CONCEPT DELTA ===\n  No previous move on the board stack yet. Play a move (`p`) first."
    lines = [f"=== CONCEPT DELTA AFTER {' -> '.join(delta.moves_san)} ==="]
    if not delta.changes:
        lines.append("  No binary/threshold concept flips detected on this move.")
    else:
        for ch in delta.changes:
            sq = ""
            if ch.squares_before or ch.squares_after:
                sq = f" ({ch.squares_before} -> {ch.squares_after})"
            det = f" : {ch.detail}" if ch.detail else ""
            lines.append(f"  - [{ch.change.upper():12s}] {ch.qualified_key}{sq}{det}")
    if delta.metric_changes:
        lines.append("\n  [Metric shifts]")
        for k, v in delta.metric_changes.items():
            lines.append(f"    {k}: {v['before']} -> {v['after']}")
    return "\n".join(lines)


def render_precedents(dossier: PositionDossier) -> str:
    mode = dossier.metadata.get("tier3_retrieval", "off")
    lines = [f"=== TIER 3: HISTORICAL MASTER PRECEDENTS (mode: {mode}) ==="]
    if not dossier.precedents:
        if mode == "off":
            lines.append("  Tier 3 retrieval is currently disabled (use `v hybrid` to enable).")
        else:
            lines.append("  No closely analogous master precedent found above similarity threshold.")
        return "\n".join(lines)

    for idx, p in enumerate(dossier.precedents, start=1):
        mtype = p.match_type.replace("_", " ").upper()
        lines.append(
            f"\n  {idx}. {p.game_label}  [{p.result}]"
        )
        lines.append(
            f"     Match      : {mtype}  |  Score={p.similarity:.3f} "
            f"(latent={p.latent_similarity:.3f}, concepts={p.concept_similarity:.3f}, pawns={p.pawn_similarity:.3f})"
        )
        if p.continuation_san:
            motifs = f"  [{', '.join(p.continuation_motifs)}]" if p.continuation_motifs else ""
            lines.append(f"     Master line: {numbered_line(p.fen, p.continuation_san)}{motifs}")
        if p.shared_concepts:
            shared = ", ".join(k.replace(".", " ").replace("_", " ") for k in p.shared_concepts[:6])
            lines.append(f"     Shared     : {shared}")
        if p.continuation_effects:
            lines.append(f"     Plan delta : {'; '.join(p.continuation_effects)}")
        if p.matches_engine_top_pv:
            align = f"{p.master_move_san} is LEGAL here and matches Stockfish's top choices"
        elif p.move_legal_in_query:
            align = f"{p.master_move_san} is LEGAL in the current position"
        else:
            align = f"thematic analogy ({p.master_move_san} is from the historical board)"
        lines.append(f"     Alignment  : {align}")
        lines.append(f"     Hist FEN   : {p.fen}")
    return "\n".join(lines)


# ======================================================================
# Menu Text
# ======================================================================
MENU_BANNER = """
+--------------------------------------------------------------------------+
|                    CHESS POSITION EXPLAINER - MENU                       |
+--------------------------------------------------------------------------+
|  [b] Show chess board (P,p,R,r,N,n...)   [t] Top prioritized concepts    |
|  [c] LLM commentary for this position    [a] All present concepts + info |
|  [e] Engine lines & threat (Tier 1)      [d] Concept delta (last move)   |
|  [g] Master game precedents (Tier 3)     [v] Switch Tier 3 retrieval     |
|  [w] What-if / test a candidate move     [s] Switch (hard / nnue / lc0)  |
|  [p] Play a move on the board            [u] Undo last move              |
|  [f] Load a new FEN                      [j] Dump full dossier (JSON)    |
|  [r] Show last LLM prompt                [m] Show this menu              |
|  [q] Quit                                                                |
+--------------------------------------------------------------------------+
|  Tip: You can also type any question directly (e.g. "Why is d4 weak?"    |
|       or "What if I play Nxe4?") or use shortcuts like `p e4`, `w Nxe4`. |
+--------------------------------------------------------------------------+"""


def status_bar(dm: DialogueManager, cfg: ExplainerConfig) -> str:
    stm = "White" if dm.board.turn == chess.WHITE else "Black"
    t3 = dm.builder.retriever.name if dm.builder.retriever else "off"
    return (
        f"[Turn: {stm} (move {dm.board.fullmove_number}) | "
        f"Tier2: {dm.builder.extractor.name} | "
        f"Tier3: {t3} | "
        f"Tier4: {dm.coach.client.name} | Elo: {cfg.elo}]"
    )


# ======================================================================
# Interactive Loop
# ======================================================================
def _ask_coach(dm: DialogueManager, question: str) -> None:
    try:
        print(dm.handle(question))
    except Exception as exc:
        print(f"  ! Error generating response: {exc}")
        print("  ! Tip: Check GEMINI_API_KEY, --model <id> (or $env:GEMINI_MODEL), or switch to --llm template.")


def run_interactive_menu(dm: DialogueManager, cfg: ExplainerConfig) -> int:
    print(MENU_BANNER)
    print("\n" + render_ascii_board(dm.board))

    while True:
        print("\n" + status_bar(dm, cfg))
        try:
            raw = input("cmd / question (m=menu)> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue

        low = raw.lower()
        cmd, _, arg = raw.partition(" ")
        cmd_low = cmd.lower()
        arg = arg.strip()

        # ---- Quit ----
        if low in ("q", "quit", "exit", "/quit", "/exit"):
            break

        # ---- Menu / Help ----
        if low in ("m", "h", "?", "menu", "help", "/help"):
            print(MENU_BANNER)
            continue

        # ---- [b] Board ----
        if low in ("b", "board", "/board"):
            print("\n" + render_ascii_board(dm.board))
            continue

        # ---- [c] LLM Commentary for current position ----
        if low in ("c", "commentary", "explain", "/explain"):
            question = (
                "Explain this position to me. Who stands better and why? "
                "What are the main plans, threats, and candidate moves for both sides?"
            )
            print("\n[Generating coach commentary...]\n")
            _ask_coach(dm, question)
            continue

        # ---- [t] Top prioritized concepts ----
        if low in ("t", "top", "/top"):
            dossier = dm.ensure_dossier()
            print("\n" + render_top_concepts(dossier))
            continue

        # ---- [a] All concepts occurring in the position ----
        if low in ("a", "all", "concepts", "/concepts"):
            dossier = dm.ensure_dossier()
            print("\n" + render_all_concepts(dossier))
            continue

        # ---- [e] Engine / Tactical report ----
        if low in ("e", "engine", "eval", "tactics", "/tactics"):
            dossier = dm.ensure_dossier()
            print("\n" + render_tactical(dossier))
            continue

        # ---- [d] Concept delta of the last move ----
        if low in ("d", "delta", "/delta"):
            dossier = dm.ensure_dossier()
            print("\n" + render_delta_view(dossier.last_move_delta))
            continue

        # ---- [g] Tier 3 historical master precedents ----
        if low in ("g", "games", "precedents", "/precedents"):
            dossier = dm.ensure_dossier()
            print("\n" + render_precedents(dossier))
            continue

        # ---- [v] Switch Tier 3 retrieval mode ----
        if cmd_low in ("v", "retrieval", "/retrieval"):
            if dm.builder.retriever is None:
                print("  ! No Tier 3 retriever configured.")
                continue
            raw_arg = arg.lower()
            if raw_arg in RETRIEVAL_MODES:
                target = raw_arg
            elif raw_arg:
                print(f"  ! Unknown retrieval mode. Choose from: {', '.join(RETRIEVAL_MODES)}.")
                continue
            else:
                cur = dm.builder.retriever.mode
                idx = (RETRIEVAL_MODES.index(cur) + 1) % len(RETRIEVAL_MODES) if cur in RETRIEVAL_MODES else 0
                target = RETRIEVAL_MODES[idx]
            dm.builder.retriever.mode = target
            cfg.retrieval_mode = target
            dm.dossier = None
            print(f"  Switched Tier 3 retrieval mode to: {dm.builder.retriever.name}  (options: {' | '.join(RETRIEVAL_MODES)})")
            continue

        # ---- [w] What-if counterfactual move ----
        if cmd_low in ("w", "whatif", "/whatif"):
            move_str = arg
            if not move_str:
                try:
                    move_str = input("  Enter candidate move to test (SAN or UCI, e.g. Nxe4): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    continue
            if not move_str:
                continue
            print(f"\n[Probing counterfactual move: {move_str}...]\n")
            _ask_coach(dm, f"What if I play {move_str}?")
            continue

        # ---- [p] Play a move on the board ----
        if cmd_low in ("p", "play", "/play"):
            move_str = arg
            if not move_str:
                try:
                    move_str = input("  Enter move to play (SAN or UCI): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    continue
            if not move_str:
                continue
            mv = parse_single_move(move_str, dm.board)
            if mv is None:
                print(f"  ! '{move_str}' is not a legal move in this position.")
                continue
            print(dm.handle(f"/play {move_str}"))
            print("\n" + render_ascii_board(dm.board))
            continue

        # ---- [u] Undo last move ----
        if low in ("u", "undo", "/undo"):
            print(dm.handle("/undo"))
            print("\n" + render_ascii_board(dm.board))
            continue

        # ---- [f] Load a new FEN ----
        if cmd_low in ("f", "fen", "/fen"):
            fen_str = arg
            if not fen_str:
                try:
                    fen_str = input("  Enter FEN string (or 'start' for starting position): ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    continue
            if not fen_str:
                continue
            if fen_str.lower() in ("start", "startpos"):
                fen_str = chess.STARTING_FEN
            print(dm.handle(f"/fen {fen_str}"))
            print("\n" + render_ascii_board(dm.board))
            continue

        # ---- [s] Switch concept backend (hardcoded / svm_nnue / svm_lc0) ----
        if cmd_low in ("s", "switch", "backend", "/backend"):
            aliases = {
                "hard": "hardcoded",
                "hardcoded": "hardcoded",
                "nnue": "svm_nnue",
                "svm_nnue": "svm_nnue",
                "lc0": "svm_lc0",
                "svm_lc0": "svm_lc0",
                "svm": "svm",
            }
            cycle = ("hardcoded", "svm_nnue", "svm_lc0")
            raw_arg = arg.lower()
            if raw_arg in aliases:
                target = aliases[raw_arg]
            elif raw_arg:
                print("  ! Unknown backend. Choose: hardcoded (hard), svm_nnue (nnue), svm_lc0 (lc0).")
                continue
            else:
                current = dm.builder.extractor.name
                try:
                    next_idx = (cycle.index(current) + 1) % len(cycle)
                except ValueError:
                    next_idx = 0
                target = cycle[next_idx]
            try:
                new_ext = get_extractor(target, cfg.svm_probes_path if raw_arg == "svm" else None)
                dm.builder.extractor = new_ext
                cfg.concept_backend = new_ext.name
                dm.dossier = None  # invalidate cached dossier so next query uses new backend
                print(f"  Switched Tier 2 concept backend to: {new_ext.name}  (options: hardcoded | svm_nnue | svm_lc0)")
            except Exception as exc:
                print(f"  ! Could not switch to '{target}': {exc}")
            continue

        # ---- [j] Dump full dossier JSON ----
        if low in ("j", "json", "dossier", "/dossier"):
            print("\n" + json.dumps(dm.ensure_dossier().to_dict(), indent=2))
            continue

        # ---- [r] Show last LLM prompt ----
        if low in ("r", "prompt", "/prompt"):
            print("\n" + (dm.last_prompt or "(No prompt has been sent to the LLM yet. Press 'c' or ask a question first.)"))
            continue

        # ---- Free-text question to the Coach ----
        print()
        _ask_coach(dm, raw)

    return 0
