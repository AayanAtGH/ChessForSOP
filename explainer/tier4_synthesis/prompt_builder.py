"""
prompt_builder.py — turns a PositionDossier (+ dialogue state) into prompts.

The prompt is rebuilt from scratch on every turn (the LLM is stateless):

    SYSTEM   : role + grounding rules + Elo-adapted style
    DOSSIER  : current position ground truth (Tier 1 + Tier 2 [+ Tier 3])
    COUNTERFACTUALS : engine-verified analyses of moves asked about so far
    FOCUS    : the counterfactual triggered by *this* user message (if any)
    HISTORY  : last N dialogue turns (sliding window)
    QUESTION : the user's current message
"""

from __future__ import annotations

from typing import Optional

import chess

from ..schemas import ConceptDelta, CounterfactualReport, EvalScore, PositionDossier
from ..tier2_concepts.concept_catalog import spec


# ======================================================================
# Small formatting helpers
# ======================================================================
def eval_to_words(score: EvalScore) -> str:
    if score.mate is not None:
        side = "White" if score.mate > 0 else "Black"
        return f"{side} has a forced mate in {abs(score.mate)}"
    cp = score.cp
    side = "White" if cp > 0 else "Black"
    a = abs(cp)
    if a < 30:
        return "the position is roughly equal"
    if a < 80:
        return f"{side} is slightly better"
    if a < 180:
        return f"{side} is clearly better"
    if a < 400:
        return f"{side} is winning"
    return f"{side} is completely winning"


def numbered_line(fen: str, sans: list[str]) -> str:
    """'Nf3 Nc6 Bb5' -> '12. Nf3 Nc6 13. Bb5' using the FEN's move counter."""
    if not sans:
        return ""
    b = chess.Board(fen)
    num, white = b.fullmove_number, b.turn == chess.WHITE
    parts = []
    for i, s in enumerate(sans):
        if white:
            parts.append(f"{num}. {s}")
        else:
            parts.append(f"{num}... {s}" if i == 0 else s)
            num += 1
        white = not white
    return " ".join(parts)


def _concept_label(qkey: str) -> str:
    side, key = qkey.split(".", 1)
    return f"{side.capitalize()} {key.replace('_', ' ')}"


def render_delta(delta: ConceptDelta, title: str) -> str:
    if not delta or not delta.changes:
        return f"{title}: no significant conceptual change."
    lines = [f"{title} ({' '.join(delta.moves_san)}):"]
    symbol = {"appeared": "+", "disappeared": "-", "strengthened": "↑", "weakened": "↓", "relocated": "~"}
    for ch in delta.changes:
        extra = f" — {ch.detail}" if ch.detail else ""
        lines.append(f"  {symbol.get(ch.change, '*')} {ch.change}: {_concept_label(ch.qualified_key)}{extra}")
    for k, v in list(delta.metric_changes.items())[:6]:
        lines.append(f"  · {k}: {v['before']} → {v['after']}")
    return "\n".join(lines)


# ======================================================================
# System prompt
# ======================================================================
_ELO_BANDS = [
    (1000, "beginner",
     "Use simple everyday language. Define every chess term you use. Focus on 1–2 key ideas. "
     "Show at most 2–3 moves of any variation.", "120–180 words"),
    (1600, "club player",
     "Name concepts and give a one-line definition the first time. Use short variations "
     "(up to 4–6 plies) and connect them to plans.", "150–250 words"),
    (2000, "advanced player",
     "Be concise and precise; use standard terminology without definitions. Compare the "
     "candidate lines and explain the decisive differences.", "150–300 words"),
    (10_000, "expert",
     "Be dense and technical. Discuss nuances between candidate lines, move-order subtleties "
     "and long-term structural consequences.", "200–350 words"),
]


def elo_band(elo: int) -> tuple[str, str, str]:
    for limit, name, style, length in _ELO_BANDS:
        if elo < limit:
            return name, style, length
    return _ELO_BANDS[-1][1:]


def build_system_prompt(elo: int) -> str:
    band, style, length = elo_band(elo)
    return f"""You are a patient, insightful chess coach talking to a {band} (rated about {elo}).

GROUNDING RULES — these are non-negotiable:
1. The POSITION DOSSIER and COUNTERFACTUAL ANALYSES are computed by a chess engine and an exact rule-based analyser. Treat them as ground truth.
2. Only mention concrete moves and variations that appear in those sections. Never invent moves, variations, piece locations or evaluations. If the student asks about something not covered, say that it has not been analysed.
3. Never contradict the engine evaluation; translate it into words.
4. Explain WHY: connect the prioritised concepts (pawn structure, piece activity, king safety, tactics) to the engine's moves and the opponent's threat.
5. Write moves exactly in the SAN given (e.g. Nf3, exd5, O-O). Refer to pieces in words ("the knight on e5"), not as move-like tokens.
6. If HISTORICAL PRECEDENTS are listed in the dossier, you may weave 1–2 relevant master precedents into your strategic explanation using ONLY the exact game labels, continuations, shared concepts, and plan effects provided. Never invent games, years, players, or moves, and clearly distinguish thematic historical moves from moves legal on the current board. If no precedents are listed, do not cite specific games or players.

STYLE: {style}
LENGTH: about {length}. Use short paragraphs or bullets; no headings unless helpful."""


# ======================================================================
# Dossier rendering
# ======================================================================
def render_dossier(d: PositionDossier) -> str:
    t = d.tactical
    m = d.concepts.metrics
    out = ["=== POSITION DOSSIER (ground truth) ===",
           f"FEN: {d.fen}",
           f"Side to move: {d.side_to_move.capitalize()}   Phase: {m.get('phase', '?')}"]
    w_mat = m.get("white", {}).get("material")
    b_mat = m.get("black", {}).get("material")
    if w_mat is not None:
        out.append(f"Material points: White {w_mat}, Black {b_mat}")
    if t.is_game_over:
        out.append(f"GAME OVER: {t.game_over_reason}")
        return "\n".join(out)

    out.append(f"Engine ({t.engine_name}, depth {t.depth}) evaluation: {t.evaluation.text} "
               f"— {eval_to_words(t.evaluation)} (positive = good for White)")
    if t.is_check:
        out.append(f"{d.side_to_move.capitalize()} is in check.")

    out.append("\n[Candidate moves — engine Multi-PV]")
    for c in t.candidate_lines:
        motifs = f" [{', '.join(c.motifs)}]" if c.motifs else ""
        out.append(f"{c.rank}. {c.move_san} ({c.score.text}){motifs}: {numbered_line(d.fen, c.pv_san[:8])}")

    out.append("\n[Opponent's threat — null-move probe]")
    th = t.threat
    if th and th.has_threat:
        flipped = chess.Board(d.fen)
        flipped.push(chess.Move.null())
        opp = "Black" if d.side_to_move == "white" else "White"
        out.append(f"If {d.side_to_move.capitalize()} passed, {opp} would play {th.threat_move_san} "
                   f"(gaining about {th.magnitude_cp / 100:.1f} pawns): "
                   f"{numbered_line(flipped.fen(), th.threat_pv_san)}")
    else:
        out.append(f"No significant threat ({th.note if th else 'not probed'}).")

    out.append(f"\n[Key concepts — prioritised, backend: {d.concepts.backend}]")
    for p in d.top_concepts:
        c = p.concept
        sq = f" [{', '.join(c.squares)}]" if c.squares else ""
        conf = f" (confidence {c.confidence:.2f})" if c.source.startswith("svm") else ""
        out.append(f"- {c.side.capitalize()} · {c.key.replace('_', ' ')}{sq}{conf}: {c.detail}")
        out.append(f"    meaning: {spec(c.key).description}")
        out.append(f"    why it matters here: {', '.join(p.reasons[1:]) or 'structural factor'}")

    top_keys = {p.concept.qualified_key for p in d.top_concepts}
    others = [c.qualified_key for c in d.concepts.present() if c.qualified_key not in top_keys]
    if others:
        out.append("Other present concepts: " + ", ".join(_concept_label(k) for k in others))
    for w in d.concepts.warnings:
        out.append(f"(note: {w})")

    if d.last_move_delta:
        out.append("\n[What the last move changed]")
        out.append(render_delta(d.last_move_delta, "Concept delta after the last move"))

    if d.precedents:
        t3_mode = d.metadata.get("tier3_retrieval", "hybrid")
        out.append(f"\n[Historical precedents — Tier 3 case-based retrieval, mode: {t3_mode}]")
        for idx, p in enumerate(d.precedents, start=1):
            match_lbl = p.match_type.replace("_", " ")
            out.append(
                f"{idx}. {p.game_label} [result {p.result}] — "
                f"similarity {p.similarity:.2f} ({match_lbl}; "
                f"latent {p.latent_similarity:.2f}, concepts {p.concept_similarity:.2f}, pawns {p.pawn_similarity:.2f})"
            )
            if p.continuation_san:
                line_str = numbered_line(p.fen, p.continuation_san)
                motifs = f" [{', '.join(p.continuation_motifs)}]" if p.continuation_motifs else ""
                out.append(f"   Historical continuation: {line_str}{motifs}")
            if p.shared_concepts:
                shared_txt = ", ".join(_concept_label(k) for k in p.shared_concepts[:5])
                out.append(f"   Shared concepts: {shared_txt}")
            if p.continuation_effects:
                out.append(f"   Verified plan effects: {'; '.join(p.continuation_effects)}")
            if p.matches_engine_top_pv:
                out.append(f"   Board alignment: {p.master_move_san} is legal here AND matches the engine's top candidates.")
            elif p.move_legal_in_query:
                out.append(f"   Board alignment: {p.master_move_san} is legal in the current position (compare against engine PV).")
            else:
                out.append(f"   Board alignment: structural/thematic analogy ({p.master_move_san} is from the historical board, not legal here).")
    else:
        t3_mode = d.metadata.get("tier3_retrieval", "off")
        if t3_mode == "off":
            out.append("\n[Historical precedents] Disabled (Tier 3 retrieval set to off).")
        else:
            out.append("\n[Historical precedents] No closely analogous master precedent found above similarity threshold.")
    return "\n".join(out)


def render_counterfactual(cf: CounterfactualReport, fen: str, hypothetical_pass: bool = False) -> str:
    who = cf.played_by.capitalize()
    header = f"=== COUNTERFACTUAL ANALYSIS: {who} plays {cf.move_san} ==="
    lines = [header]
    if hypothetical_pass:
        lines.append("(Hypothetical: assumes the side to move passes, so it is the opponent's move.)")
    lines.append(f"Engine verdict: {cf.quality.upper()} — "
                 + ("this is the engine's top move." if cf.cp_loss == 0
                    else f"loses about {cf.cp_loss / 100:.2f} pawns compared with {cf.best_move_san}."))
    lines.append(f"Evaluation after {cf.move_san}: {cf.score_after.text} ({eval_to_words(cf.score_after)}); "
                 f"best move {cf.best_move_san} keeps {cf.best_score.text}.")
    if cf.refutation_pv_san:
        lines.append(f"Engine's best continuation: {numbered_line(fen, [cf.move_san] + cf.refutation_pv_san)}")
    if cf.motifs:
        lines.append(f"Motifs of the move: {', '.join(cf.motifs)}")
    if cf.concept_delta:
        lines.append(render_delta(cf.concept_delta, "Concept changes after the move and the best reply"))
    return "\n".join(lines)


def render_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return ""
    lines = ["=== CONVERSATION SO FAR ==="]
    for role, text in history:
        lines.append(f"{'Student' if role == 'user' else 'Coach'}: {text}")
    return "\n".join(lines)


def build_turn_prompt(dossier: PositionDossier, user_msg: str,
                      history: list[tuple[str, str]],
                      focus: Optional[tuple[CounterfactualReport, str, bool]] = None) -> str:
    """
    focus = (counterfactual, fen_it_was_played_from, hypothetical_pass) for the
    move the student asked about in *this* message.
    """
    parts = [render_dossier(dossier)]

    focus_uci = focus[0].move_uci if focus else None
    previous = [cf for cf in dossier.counterfactuals if cf.move_uci != focus_uci]
    if previous:
        parts.append("=== EARLIER COUNTERFACTUALS (already discussed) ===\n" + "\n".join(
            f"- {cf.played_by.capitalize()} {cf.move_san}: {cf.quality}, eval {cf.score_after.text}, "
            f"line {' '.join([cf.move_san] + cf.refutation_pv_san[:5])}" for cf in previous))

    if focus:
        cf, fen, hypothetical = focus
        parts.append(render_counterfactual(cf, fen, hypothetical))

    hist = render_history(history)
    if hist:
        parts.append(hist)

    task = ("Answer the student's question about the proposed move using the COUNTERFACTUAL ANALYSIS: "
            "state the verdict, show the key line, and explain conceptually why it works or fails "
            "compared with the engine's best move."
            if focus else
            "Answer the student's question using the dossier. If they ask for a general explanation, cover: "
            "who stands better and why, the main plans for both sides, the key tactical points (including "
            "the opponent's threat), and the recommended move with its idea.")
    parts.append(f"=== STUDENT'S QUESTION ===\n{user_msg}\n\n=== YOUR TASK ===\n{task}")
    return "\n\n".join(parts)
