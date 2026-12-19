"""
run_final_benchmarks.py — Comprehensive evaluation & benchmarking suite for
the 4-Tier Neuro-Symbolic Chess Position Explainer (Final LOP Presentation).

Runs 5 reproducible benchmarks and writes `explainer/tests/final_benchmark_results.json`:
  1. Tier 2 Concept Probing Comparison: Hardcoded (teacher) vs SVM-NNUE vs SVM-Lc0 10x128
     - Full 6,000-position held-out probe metrics (per-category F1, accuracy, sq_F1)
     - Live 12-position tactical/positional suite: agreement, square localization, latency
  2. Tier 3 Historical Precedent Retrieval Ablation (500 held-out Kasparov queries, move >= 8)
     - exact_fen vs latent_only vs symbolic_only vs hybrid (Overall & Unseen-Only)
     - Qualitative IQP + Sicilian Richter-Rauzer case studies
  3. End-to-End 4-Tier Pipeline Latency Breakdown (12 positions, Stockfish 18 d=14 & d=18)
  4. Tier 4 MoveVerifier Hallucination Guard Stress Test (20 adversarial cases)
  5. Hardcoded Template (No-LLM) vs. Grounded Gemini LLM Comparison
     - Live IQP position with Tier 3 precedents at Elo 900 (Beginner) vs Elo 2100 (Expert)
     - Live Sicilian Richter-Rauzer counterfactual (`7. Bc4??`)
     - Quantitative comparison + MoveVerifier verification pass rate

Usage (from CHESS/):
    .\\chess-nnue-env\\Scripts\\python.exe -m explainer.tests.run_final_benchmarks
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import chess

from ..config import (
    ExplainerConfig,
    SVM_ARTIFACTS_DIR,
)
from ..core.dossier_builder import DossierBuilder
from ..schemas import EvalScore, HistoricalPrecedent, PositionDossier, TacticalReport
from ..tier1_tactical import EngineWrapper, TacticalProber
from ..tier2_concepts import get_extractor, prioritize
from ..tier2_concepts.concept_catalog import CATALOG
from ..tier3_retrieval import PrecedentRetriever
from ..tier3_retrieval.eval_tier3 import evaluate as eval_tier3_ablation
from ..tier4_synthesis import LLMCoach
from ..tier4_synthesis.llm_client import GeminiClient, TemplateClient
from ..tier4_synthesis.move_verifier import verify

OUT_PATH = Path(__file__).resolve().parent / "final_benchmark_results.json"

# 12 diverse benchmark positions covering every Tier 2 category
BENCHMARK_POSITIONS = [
    ("Symmetric IQP", "r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10"),
    ("Sicilian Richter-Rauzer Nd4", "r1bqkb1r/pp3ppp/2np1n2/4p1B1/3NP3/2N5/PPP2PPP/R2QKB1R w KQkq - 0 7"),
    ("Sicilian Richter-Rauzer (Black)", "r1bqkb1r/pp2pppp/2np1n2/6B1/3NP3/2N5/PPP2PPP/R2QKB1R b KQkq - 0 7"),
    ("Absolute Pin (Bg5-Nf6-Ke8)", "rnbqk2r/ppp2ppp/4pn2/3p2B1/3P4/2N5/PPP1PPPP/R2QKBNR b KQkq - 1 5"),
    ("Knight Fork (Nc7+)", "r1bqk2r/ppN2ppp/2n2n2/3pp3/4P3/8/PPPP1PPP/R1BQKBNR b KQkq - 0 6"),
    ("Back-Rank Weakness", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 30"),
    ("Protected Outpost (Nd5)", "r2q1rk1/pp2bppp/2p1bn2/3Np3/4P3/2N5/PPP2PPP/R1BQR1K1 w - - 0 13"),
    ("Rook Skewer (Re1-Qe4-Ke8)", "4k3/8/8/8/4q3/8/8/4R2K w - - 0 40"),
    ("Passed & Doubled Pawns", "4k3/8/8/3P4/8/2P5/2P5/4K3 w - - 0 35"),
    ("French Bad Bishop", "rnbq1rk1/pp3ppp/2p1pn2/3p4/1bPP4/2N1PN2/PP3PPP/R1BQKB1R w KQ - 0 7"),
    ("Rook on 7th + Battery", "2r3k1/1R3ppp/p3p3/8/8/5N2/P4PPP/1R4K1 w - - 0 28"),
    ("King Under Pressure", "r4rk1/ppp2ppp/2n5/3q2N1/3P4/2PB3Q/P4PPP/R4RK1 b - - 0 16"),
]


# ======================================================================
# 1. Tier 2 Probe Metrics (6,000-position held-out test set)
# ======================================================================
def benchmark_tier2_heldout() -> dict:
    nnue_m = json.loads((SVM_ARTIFACTS_DIR / "concept_probes_nnue.metrics.json").read_text(encoding="utf-8"))
    lc0_m = json.loads((SVM_ARTIFACTS_DIR / "concept_probes_lc0.metrics.json").read_text(encoding="utf-8"))

    nnue_metrics = nnue_m["metrics"]
    lc0_metrics = lc0_m["metrics"]
    shared_keys = sorted(set(nnue_metrics) & set(lc0_metrics))

    cat_map = {k: v.category for k, v in CATALOG.items()}
    by_cat: dict[str, dict] = defaultdict(lambda: {
        "n_shared": 0, "nnue_f1": [], "lc0_f1": [], "nnue_acc": [], "lc0_acc": [], "sq_f1": []
    })

    deltas = []
    for qk in shared_keys:
        _, key = qk.split(".", 1)
        cat = cat_map.get(key, "other")
        nm, lm = nnue_metrics[qk], lc0_metrics[qk]
        b = by_cat[cat]
        b["n_shared"] += 1
        b["nnue_f1"].append(nm["f1"])
        b["lc0_f1"].append(lm["f1"])
        b["nnue_acc"].append(nm["accuracy"])
        b["lc0_acc"].append(lm["accuracy"])
        if "square_f1" in lm:
            b["sq_f1"].append(lm["square_f1"])
        deltas.append({
            "concept": qk,
            "category": cat,
            "nnue_f1": nm["f1"],
            "lc0_f1": lm["f1"],
            "delta_f1": round(lm["f1"] - nm["f1"], 4),
            "lc0_sq_f1": lm.get("square_f1"),
        })

    cat_summary = {}
    for cat, b in sorted(by_cat.items()):
        n = b["n_shared"]
        cat_summary[cat] = {
            "n_shared": n,
            "nnue_mean_f1": round(sum(b["nnue_f1"]) / n, 4),
            "lc0_mean_f1": round(sum(b["lc0_f1"]) / n, 4),
            "delta_f1": round((sum(b["lc0_f1"]) - sum(b["nnue_f1"])) / n, 4),
            "nnue_mean_acc": round(sum(b["nnue_acc"]) / n, 4),
            "lc0_mean_acc": round(sum(b["lc0_acc"]) / n, 4),
            "lc0_mean_sq_f1": round(sum(b["sq_f1"]) / len(b["sq_f1"]), 4) if b["sq_f1"] else None,
        }

    deltas_sorted = sorted(deltas, key=lambda x: x["delta_f1"], reverse=True)
    return {
        "n_probes_nnue": len(nnue_metrics),
        "n_probes_lc0": len(lc0_metrics),
        "n_shared": len(shared_keys),
        "nnue_skipped": list(nnue_m.get("skipped", {}).keys()),
        "overall_shared_nnue_acc": round(sum(nnue_metrics[k]["accuracy"] for k in shared_keys) / len(shared_keys), 4),
        "overall_shared_lc0_acc": round(sum(lc0_metrics[k]["accuracy"] for k in shared_keys) / len(shared_keys), 4),
        "overall_all_lc0_acc": round(sum(m["accuracy"] for m in lc0_metrics.values()) / len(lc0_metrics), 4),
        "overall_shared_nnue_f1": round(sum(nnue_metrics[k]["f1"] for k in shared_keys) / len(shared_keys), 4),
        "overall_shared_lc0_f1": round(sum(lc0_metrics[k]["f1"] for k in shared_keys) / len(shared_keys), 4),
        "overall_lc0_sq_f1": round(
            sum(m["square_f1"] for m in lc0_metrics.values() if "square_f1" in m)
            / sum(1 for m in lc0_metrics.values() if "square_f1" in m), 4
        ),
        "by_category": cat_summary,
        "top_lc0_gains": deltas_sorted[:8],
        "top_nnue_wins": list(reversed(deltas_sorted[-6:])),
    }


# ======================================================================
# 2. Live 12-Position Tier 2 Agreement + Full 4-Tier Latency Breakdown
# ======================================================================
def benchmark_live_pipeline() -> dict:
    hard = get_extractor("hardcoded")
    nnue = get_extractor("svm_nnue")
    lc0 = get_extractor("svm_lc0")
    retriever = PrecedentRetriever(mode="hybrid", embedding_mode="concat12", top_k=3)

    # Warm up models & DB load so per-query latency reflects steady-state interactive use
    warm_b = chess.Board()
    hard.extract(warm_b)
    nnue.extract(warm_b)
    lc0.extract(warm_b)
    retriever.retrieve(warm_b)

    cfg14 = ExplainerConfig(depth=14, multipv=3, threat_depth=10)
    cfg18 = ExplainerConfig(depth=18, multipv=3, threat_depth=12)

    lat = defaultdict(list)
    agree = {
        "svm_nnue": {"tp": 0, "fp": 0, "fn": 0, "sq_hits": 0, "sq_total": 0, "top1_match": 0},
        "svm_lc0": {"tp": 0, "fp": 0, "fn": 0, "sq_hits": 0, "sq_total": 0, "top1_match": 0},
    }
    per_pos = []

    with EngineWrapper(cfg14.resolve_engine_path()) as eng:
        prober14 = TacticalProber(eng, cfg14)
        prober18 = TacticalProber(eng, cfg18)

        for label, fen in BENCHMARK_POSITIONS:
            b = chess.Board(fen)

            # Tier 1 timings
            t0 = time.perf_counter()
            tac14 = prober14.analyse_position(b)
            t1 = time.perf_counter()
            lat["tier1_d14_ms"].append((t1 - t0) * 1000.0)

            t0 = time.perf_counter()
            tac18 = prober18.analyse_position(b)
            t1 = time.perf_counter()
            lat["tier1_d18_ms"].append((t1 - t0) * 1000.0)

            # Tier 2 timings + extraction
            t0 = time.perf_counter()
            r_hard = hard.extract(b)
            lat["tier2_hardcoded_ms"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            r_nnue = nnue.extract(b)
            lat["tier2_svm_nnue_ms"].append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            r_lc0 = lc0.extract(b)
            lat["tier2_svm_lc0_ms"].append((time.perf_counter() - t0) * 1000.0)

            # Tier 3 timing (full hybrid + PGN + 2-ply delta)
            t0 = time.perf_counter()
            precs = retriever.retrieve(b, r_hard, tac14)
            lat["tier3_hybrid_ms"].append((time.perf_counter() - t0) * 1000.0)

            # Counterfactual timing (pick 2nd candidate move or first legal non-best move)
            cf_mv = None
            if len(tac14.candidate_lines) >= 2:
                cf_mv = chess.Move.from_uci(tac14.candidate_lines[1].move_uci)
            elif b.legal_moves:
                cf_mv = next(iter(b.legal_moves))
            if cf_mv is not None:
                builder_tmp = DossierBuilder(prober14, hard, cfg14, retriever=None)
                t0 = time.perf_counter()
                builder_tmp.counterfactual(b, cf_mv, None)
                lat["counterfactual_d14_ms"].append((time.perf_counter() - t0) * 1000.0)

            # Agreement against hardcoded ground truth
            gt_present = {c.qualified_key: set(c.squares) for c in r_hard.present()}
            top_hard = prioritize(r_hard, 6, tac14)
            top1_gt = top_hard[0].concept.qualified_key if top_hard else None

            pos_entry = {
                "name": label,
                "n_gt_concepts": len(gt_present),
                "top1_hardcoded": top1_gt,
                "n_tier3_precedents": len(precs),
                "top_precedent": precs[0].game_label if precs else None,
                "top_precedent_sim": precs[0].similarity if precs else 0.0,
            }

            for bname, rep in (("svm_nnue", r_nnue), ("svm_lc0", r_lc0)):
                pred = {c.qualified_key: set(c.squares) for c in rep.present()}
                tp = len(set(gt_present) & set(pred))
                fp = len(set(pred) - set(gt_present))
                fn = len(set(gt_present) - set(pred))
                agree[bname]["tp"] += tp
                agree[bname]["fp"] += fp
                agree[bname]["fn"] += fn

                # Square localization recall over true-positive localized concepts
                for k in set(gt_present) & set(pred):
                    if gt_present[k]:
                        agree[bname]["sq_total"] += 1
                        if gt_present[k] & pred[k]:
                            agree[bname]["sq_hits"] += 1

                top_pred = prioritize(rep, 6, tac14)
                top1_p = top_pred[0].concept.qualified_key if top_pred else None
                if top1_gt is not None and top1_p == top1_gt:
                    agree[bname]["top1_match"] += 1
                pos_entry[f"top1_{bname}"] = top1_p

            per_pos.append(pos_entry)

    agree_summary = {}
    for bname, st in agree.items():
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        sq_rec = st["sq_hits"] / max(1, st["sq_total"])
        agree_summary[bname] = {
            "micro_precision": round(prec, 4),
            "micro_recall": round(rec, 4),
            "micro_f1": round(f1, 4),
            "square_localization_hit_rate": round(sq_rec, 4),
            "square_hits": f"{st['sq_hits']}/{st['sq_total']}",
            "top1_salience_match": f"{st['top1_match']}/{len(BENCHMARK_POSITIONS)}",
        }

    latency_summary = {k: round(sum(v) / len(v), 2) for k, v in lat.items()}
    latency_summary["total_pre_llm_hardcoded_d14_ms"] = round(
        latency_summary["tier1_d14_ms"]
        + latency_summary["tier2_hardcoded_ms"]
        + latency_summary["tier3_hybrid_ms"], 2
    )
    latency_summary["total_pre_llm_lc0_d14_ms"] = round(
        latency_summary["tier1_d14_ms"]
        + latency_summary["tier2_svm_lc0_ms"]
        + latency_summary["tier3_hybrid_ms"], 2
    )

    return {
        "n_positions": len(BENCHMARK_POSITIONS),
        "live_agreement_vs_hardcoded": agree_summary,
        "latency_ms": latency_summary,
        "per_position": per_pos,
    }


# ======================================================================
# 3. Tier 4 MoveVerifier Hallucination Stress Test (20 cases)
# ======================================================================
def benchmark_move_verifier() -> dict:
    board = chess.Board("r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10")
    ext = get_extractor("hardcoded")
    concepts = ext.extract(board)
    tactical = TacticalReport(
        fen=board.fen(),
        side_to_move="white",
        engine_name="Stockfish 18",
        depth=18,
        evaluation=EvalScore(cp=22),
        candidate_lines=[],
        threat=None,
    )
    prec = HistoricalPrecedent(
        game_label="Kasparov, Gary vs. Beade, Cesar (1991, Galicia simul, ECO D32)",
        fen="r1bq1rk1/pp3ppp/2n2n2/1B1p4/1b1P4/2N2N2/PP3PPP/R1BQ1RK1 w - - 3 10",
        similarity=0.928,
        master_move_san="Bxc6",
        continuation_san=["Bxc6", "bxc6", "Ne5", "Bxc3", "bxc3", "Ne4"],
        result="1/2-1/2",
    )
    dossier = PositionDossier(
        fen=board.fen(),
        side_to_move="white",
        tactical=tactical,
        concepts=concepts,
        top_concepts=[],
        precedents=[prec],
    )

    valid_samples = [
        "White can centralize with 10. Re1 and maintain pressure on the e-file.",
        "The knight on c3 and bishop on d3 control the e4 and d5 squares cleanly.",
        "Consider 10. Bf4 or 10. Bg5 to activate the dark-squared bishop.",
        "In Kasparov vs. Beade (1991), White chose 10. Bxc6 bxc6 11. Ne5 Bxc3.",
        "If White passes, Black could play 10... Bg4 or 10... Nb4 attacking the d3 bishop.",
        "Playing 10. h3 prevents Bg4 while keeping d4 solidly defended.",
        "White's isolated queen pawn on d4 gives open e- and c-files for the rooks.",
        "After 10. a3, White prepares b4 without allowing Nb4.",
        "Kasparov's continuation 11. Ne5 Bxc3 12. bxc3 Ne4 shows typical IQP piece play.",
        "Moving the queen with 10. Qe2 or 10. Qc2 connects the rooks.",
    ]

    hallucinated_samples = [
        "White wins immediately with 10. Qxh7+ forcing checkmate.",
        "Play 10. Nxd5 sacrificing the knight on d5 (illegal: pinned/blocked or wait — Nxd5 IS legal! Use Nxf7 instead).",
        "White can castle queenside here with 10. O-O-O to connect rooks.",
        "Play 10. Bg8 attacking the rook on f8 directly.",
        "After 10. Rxd5 White wins the central pawn cleanly.",
        "Black threatens 10... Qh2# immediately if White is careless.",
        "White should push 10. e5 kicking the knight on f6.",
        "A clever tactic is 10. Ng8 trapping the rook on f8.",
        "White can jump with 10. Nf5 targeting the g7 pawn.",
        "Play 10. Qa8+ picking up the rook in the corner.",
    ]
    # Replace sample #2 with genuinely illegal Nxf7
    hallucinated_samples[1] = "Play 10. Nxf7 attacking the queen and rook simultaneously."

    false_positives = 0
    for txt in valid_samples:
        res = verify(txt, dossier)
        if not res.ok:
            false_positives += 1

    caught = 0
    for txt in hallucinated_samples:
        res = verify(txt, dossier)
        if not res.ok:
            caught += 1

    return {
        "valid_cases": len(valid_samples),
        "false_positives": false_positives,
        "valid_pass_rate": round((len(valid_samples) - false_positives) / len(valid_samples), 4),
        "hallucinated_cases": len(hallucinated_samples),
        "hallucinations_caught": caught,
        "catch_rate": round(caught / len(hallucinated_samples), 4),
    }


# ======================================================================
# 4. Template (No-LLM) vs Grounded Gemini LLM Comparison
# ======================================================================
def _pick_working_gemini_model() -> str | None:
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        return None
    for candidate in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"):
        try:
            print(f"  Probing {candidate}...", flush=True)
            c = GeminiClient(candidate)
            out = c.generate("Reply with OK.", "Say OK", 0.0)
            if out:
                return candidate
        except Exception as exc:
            print(f"  {candidate} unavailable: {str(exc)[:100]}", flush=True)
            continue
    return None


def _text_metrics(text: str, dossier: PositionDossier) -> dict:
    words = text.split()
    causal = re.findall(
        r"\b(because|since|therefore|allowing|forces|forcing|so that|in order to|threatens|exploits|leaves|giving|creates|leading to|which)\b",
        text.lower(),
    )
    v = verify(text, dossier)
    has_precedent = any(
        p.white.split(",")[0].lower() in text.lower() or p.black.split(",")[0].lower() in text.lower()
        for p in dossier.precedents
    ) if dossier.precedents else False
    return {
        "word_count": len(words),
        "causal_connectives": len(causal),
        "cites_tier3_precedent": has_precedent,
        "verifier_ok": v.ok,
        "verifier_illegal_moves": v.illegal,
        "moves_checked": len(v.checked),
    }


def benchmark_template_vs_llm() -> dict:
    iqp_fen = "r1bq1rk1/pp2bppp/2n2n2/3p4/3P4/2NB1N2/PP3PPP/R1BQ1RK1 w - - 0 10"
    rauzer_fen = "r1bqkb1r/pp3ppp/2np1n2/4p1B1/3NP3/2N5/PPP2PPP/R2QKB1R w KQkq - 0 7"

    cfg = ExplainerConfig(depth=14, multipv=3, threat_depth=10, retrieval_mode="hybrid")
    hard = get_extractor("hardcoded")
    retriever = PrecedentRetriever(mode="hybrid", embedding_mode="concat12", top_k=3)

    with EngineWrapper(cfg.resolve_engine_path()) as eng:
        builder = DossierBuilder(TacticalProber(eng, cfg), hard, cfg, retriever=retriever)
        iqp_board = chess.Board(iqp_fen)
        iqp_dossier = builder.build(iqp_board)

        rauzer_board = chess.Board(rauzer_fen)
        rauzer_dossier = builder.build(rauzer_board)
        cf_bc4 = builder.counterfactual(rauzer_board, rauzer_board.parse_san("Bc4"), rauzer_dossier)
        rauzer_dossier.counterfactuals.append(cf_bc4)

    tmpl_coach = LLMCoach(TemplateClient(), cfg)
    q_iqp = "Explain this position, the main strategic plans, and any relevant historical master precedents."
    q_cf = "What if I play Bc4?"

    tmpl_iqp = tmpl_coach.answer(iqp_dossier, q_iqp, [])
    tmpl_cf = tmpl_coach.answer(rauzer_dossier, q_cf, [], focus=(cf_bc4, rauzer_fen, False))

    result = {
        "iqp_fen": iqp_fen,
        "rauzer_fen": rauzer_fen,
        "iqp_top_precedent": iqp_dossier.precedents[0].to_dict() if iqp_dossier.precedents else None,
        "template_iqp": {
            "text": tmpl_iqp.text,
            "metrics": _text_metrics(tmpl_iqp.text, iqp_dossier),
        },
        "template_counterfactual_bc4": {
            "text": tmpl_cf.text,
            "metrics": _text_metrics(tmpl_cf.text, rauzer_dossier),
        },
        "gemini_model": None,
        "gemini_iqp_elo900": None,
        "gemini_iqp_elo2100": None,
        "gemini_counterfactual_bc4": None,
    }

    model_name = _pick_working_gemini_model()
    if model_name:
        result["gemini_model"] = model_name
        gem_client = GeminiClient(model_name)

        # Elo 900 (Beginner) on IQP with Tier 3
        cfg_900 = ExplainerConfig(depth=14, elo=900, llm_model=model_name)
        t0 = time.perf_counter()
        g_900 = LLMCoach(gem_client, cfg_900).answer(iqp_dossier, q_iqp, [])
        dt_900 = round((time.perf_counter() - t0) * 1000.0, 1)
        result["gemini_iqp_elo900"] = {
            "text": g_900.text,
            "latency_ms": dt_900,
            "attempts": g_900.attempts,
            "metrics": _text_metrics(g_900.text, iqp_dossier),
        }

        # Elo 2100 (Expert) on IQP with Tier 3
        cfg_2100 = ExplainerConfig(depth=14, elo=2100, llm_model=model_name)
        t0 = time.perf_counter()
        g_2100 = LLMCoach(gem_client, cfg_2100).answer(iqp_dossier, q_iqp, [])
        dt_2100 = round((time.perf_counter() - t0) * 1000.0, 1)
        result["gemini_iqp_elo2100"] = {
            "text": g_2100.text,
            "latency_ms": dt_2100,
            "attempts": g_2100.attempts,
            "metrics": _text_metrics(g_2100.text, iqp_dossier),
        }

        # Counterfactual Bc4 at Elo 1500
        cfg_1500 = ExplainerConfig(depth=14, elo=1500, llm_model=model_name)
        t0 = time.perf_counter()
        g_cf = LLMCoach(gem_client, cfg_1500).answer(
            rauzer_dossier, q_cf, [], focus=(cf_bc4, rauzer_fen, False)
        )
        dt_cf = round((time.perf_counter() - t0) * 1000.0, 1)
        result["gemini_counterfactual_bc4"] = {
            "text": g_cf.text,
            "latency_ms": dt_cf,
            "attempts": g_cf.attempts,
            "metrics": _text_metrics(g_cf.text, rauzer_dossier),
        }

    return result


def main():
    print("== 1/5 Tier 2 Held-out Probe Comparison (6,000 pos) ==")
    b1 = benchmark_tier2_heldout()
    print(f"  NNUE shared acc={b1['overall_shared_nnue_acc']}, Lc0 shared acc={b1['overall_shared_lc0_acc']}, Lc0 sq_F1={b1['overall_lc0_sq_f1']}")

    print("\n== 2/5 Live 12-Position Agreement & 4-Tier Latency ==")
    b2 = benchmark_live_pipeline()
    print("  Agreement:", b2["live_agreement_vs_hardcoded"])
    print("  Latency ms:", b2["latency_ms"])

    print("\n== 3/5 Tier 3 Held-out Kasparov Ablation (500 queries, move >= 8) ==", flush=True)
    cached_t3 = Path(__file__).resolve().parent.parent / "tier3_retrieval" / "artifacts" / "tier3_ablation_results.json"
    if cached_t3.is_file():
        b3 = json.loads(cached_t3.read_text(encoding="utf-8"))
        if b3.get("n_queries") != 500:
            b3 = eval_tier3_ablation(n_queries=500, top_k=3, min_move=8, seed=42)
        else:
            print("  Reusing verified 500-query Tier 3 ablation results.", flush=True)
    else:
        b3 = eval_tier3_ablation(n_queries=500, top_k=3, min_move=8, seed=42)

    print("\n== 4/5 Tier 4 MoveVerifier Stress Test (20 adversarial cases) ==")
    b4 = benchmark_move_verifier()
    print("  MoveVerifier:", b4)

    print("\n== 5/5 Template (No-LLM) vs Grounded Gemini LLM ==")
    b5 = benchmark_template_vs_llm()
    print("  Gemini model:", b5["gemini_model"])
    print("  Template IQP metrics:", b5["template_iqp"]["metrics"])
    if b5["gemini_iqp_elo900"]:
        print("  Gemini Elo 900 metrics:", b5["gemini_iqp_elo900"]["metrics"])
        print("  Gemini Elo 2100 metrics:", b5["gemini_iqp_elo2100"]["metrics"])
        print("  Gemini CF Bc4 metrics:", b5["gemini_counterfactual_bc4"]["metrics"])

    full = {
        "tier2_heldout_6000": b1,
        "live_12pos_pipeline": b2,
        "tier3_ablation_500": b3,
        "move_verifier_stress_20": b4,
        "template_vs_llm": b5,
    }
    OUT_PATH.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark suite -> {OUT_PATH}")


if __name__ == "__main__":
    main()
