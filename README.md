# ChessForSOP — Engine, Kasparov Style Modeling & 4-Tier Chess Commentary

**Author:** Mohd Aayan Ansari (`2024A7PS0576P`)  
**Supervisor:** Dr. Ankan Pal  
**Institution:** Birla Institute of Technology and Science, Pilani  
**Course:** MATH F366 (LOP) · August 2026 – December 2026

This repository brings together three connected stages of chess AI research and systems engineering:

1. **Multithreaded C++ Chess Engine + Custom NNUE** (`src/`, `include/`, `makefile`, `ChessGithub/`) — bitboard engine with Lazy-SMP-style multithreading, transposition tables, and a 781→512→128→32→1 PyTorch-trained NNUE evaluator.
2. **Kasparov Bot — Human Chess Style Modeling** (`SOP_trial/` & `chess_gemini/`) — Phase 1 empirical refutation of value-trained NNUE embedding retrieval, followed by Phase 2 supervised move prediction via a 6-block 2D Residual Policy Network (10.46M parameters, 4,228 legal-masked moves).
3. **4-Tier Neuro-Symbolic Chess Position Explainer & Commentary Engine** (`explainer/`) — real-time coaching architecture combining Stockfish 18 Multi-PV & null-move threat probing (Tier 1), runtime-swappable symbolic bitboard + dual neural linear SVM probes on NNUE and Lc0 10×128 SE-ResNet with per-square localization (Tier 2), hybrid neuro-symbolic Kasparov game precedent retrieval (Tier 3), and Elo-calibrated Gemini LLM synthesis guarded by a deterministic SAN hallucination verifier (Tier 4).

---

## Repository Structure

```text
ChessForSOP/
├── include/ , src/ , makefile      # Project 1: Multithreaded C++ bitboard chess engine + NNUE
├── ChessGithub/                    # Earlier SOP engine prototypes, NNUE training, Neo4j scripts
├── SOP_trial/                      # Project 2 (Phase 1): NNUE training, retrieval DB, refutation benchmark
│   ├── model.py, preprocess.py, train.py, export_bin.py, use_model.py
│   ├── retrieval_embed.py, retrieval_db.py, retrieval_eval.py
│   ├── embedding_eval_correlation_test.py, build_kasparov_db.py
│   ├── Kasparov.pgn                # 2,128 Garry Kasparov games (79,804 train / 1,895 held-out positions)
│   ├── kasparov_holdout.json       # Fixed seed-42 50-game held-out split shared across all experiments
│   ├── nnue_weights.pth            # Trained 470K-parameter ChessNNUE weights
│   └── retrieval_eval_results.json # Full Phase 1 ablation & stratified diagnostic logs
├── chess_gemini/                   # Project 2 (Phase 2): Supervised 6-Block 2D ResNet Policy Network
│   ├── chess_features.py           # 18×8×8 spatial board encoding & 4,228-move vocabulary + legal mask
│   ├── policy_model.py             # KasparovPolicyNet (6-block ResNet, 10,460,868 parameters)
│   ├── prepare_policy_data.py      # Builds train_policy.pt / val_policy.pt using kasparov_holdout.json
│   ├── train_policy.py             # 15-epoch AdamW + CosineAnnealingLR training loop
│   ├── evaluate_policy.py          # Held-out Hit@k, MRR, Stockfish cross-tabs & FEN stratification
│   ├── play_kasparov.py            # Interactive CLI for querying Kasparov move distributions
│   ├── policy_eval_results.json, training_history.json
│   └── plots/                      # Comparison, generalization, training-curve & architecture plots
├── explainer/                      # Project 3: 4-Tier Neuro-Symbolic Chess Position Explainer
│   ├── main.py, config.py, schemas.py, terminal_ui.py
│   ├── core/                       # DossierBuilder, MoveParser (what-if interception), DialogueManager
│   ├── tier1_tactical/             # Stockfish 18 UCI wrapper, Multi-PV, null-move threats, even-ply motifs
│   ├── tier2_concepts/             # 64-key concept catalog, ConceptDelta (Δc), Salience Prioritizer
│   │   ├── hardcoded/              # Exact bitboard & ray-casting rules (0.79 ms; ground-truth teacher)
│   │   └── svm/                    # LinearSVC probes on NNUE (672-d) & Lc0 10×128 SE-ResNet (S1+S3)
│   ├── tier3_retrieval/            # Hybrid NNUE × Tier-2 concept × pawn-skeleton Kasparov retrieval
│   ├── tier4_synthesis/            # Elo-adaptive PromptBuilder, Gemini/Template clients, MoveVerifier
│   └── tests/                      # Unit tests (14/14) & full 5-part benchmark suite
├── report/                         # Final academic project report PDF
└── requirements.txt
```

---

## Key Results Summary

### 1. Kasparov Bot — NNUE Retrieval Refutation vs. 6-Block ResNet Policy Net (1,895 Held-Out Queries)

| Model | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | Unseen Hit@1 (n=1,524) | Novel Model-Only Hits (vs. SF d=10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Baseline | 0.40% | 1.30% | 2.70% | 5.40% | — | — | — |
| Stockfish (depth=10) | 56.15% | — | — | — | — | 57.35% | — |
| Phase 1: NNUE `fc2` (unclamped) | 16.89% | 24.49% | 28.92% | 34.20% | 0.2063 | 3.74% | 19 / 137 (13.9% real) |
| Phase 1: NNUE `concat12` (unclamped) | 17.31% | 28.13% | 32.66% | 38.58% | 0.2213 | 4.92% | 23 / 130 (17.7% real) |
| Phase 1: NNUE `fc1` (best retrieval) | 18.15% | 26.81% | 31.56% | 37.57% | 0.2240 | 5.32% | 25 / 136 (18.4% real) |
| **Phase 2: 6-Block ResNet Policy Net** | **29.76%** | **56.89%** | **70.08%** | **85.96%** | **0.4307** | **18.96%** | **95 / 224 (42.4% real)** |

*Phase 1 revealed that ~82% of NNUE retrieval's Stockfish-missed hits came from exact opening FEN memorization; pivoting to a supervised 2D ResNet Policy Network delivered +64.0% overall Hit@1, >2.1× Hit@5, 3.57× unseen Hit@1, and 3.80× genuine novel stylistic hits.*

### 2. 4-Tier Chess Commentary Explainer Benchmarks

- **Tier 2 Concept Probing (6,000 held-out positions & 12-position live suite):**
  - **Hardcoded Bitboards:** 100% precision/localization, **0.79 ms**/pos (serves as ground-truth teacher).
  - **SVM-NNUE (61/64 probes, 672-d):** 91.13% shared accuracy, 0.0% square localization, leads scalar material counting (0.867 vs. 0.781 F1), 14.8 ms/pos.
  - **SVM-Lc0 10×128 SE-ResNet (64/64 probes, Combined S1+S3):** **91.87% shared accuracy (92.22% all 64)**, **+0.204 F1 gain on tactics** (`hanging_piece` 0.582→0.928, `pawn_lever` 0.526→0.992), **97.8% live square localization (44/45)**, 49.1 ms/pos.
- **Tier 3 Hybrid Historical Precedent Retrieval (500 held-out games, move ≥ 8; 463 unseen):**
  - Mean-centered NNUE `concat12` reranked by Tier 2 concepts + pawn skeleton boosts unseen **Concept Alignment@3 by +39.5%** (0.312→0.436) and **unseen Hit@1 by +29.4%** (3.67%→4.75%) while running **2.7× faster** than symbolic-only retrieval (42.4 ms vs. 112.9 ms).
- **Tier 4 Grounded Synthesis & Hallucination Guard:**
  - Total pre-LLM pipeline completes in **248 ms** (hardcoded) / **296 ms** (SVM-Lc0) at Stockfish d=14.
  - `MoveVerifier` achieves **100% catch rate (10/10)** on adversarial illegal moves with **0% false positives (10/10)** on valid grounded responses including Tier 3 master continuations, and **50/50 verified move tokens (0 retries)** across live Gemini Elo 900, Elo 2100, and counterfactual runs.

---

## Setup & Reproduction

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate large binary files excluded from Git (>100 MB)
#    a) Phase 1 & Tier 3 NNUE retrieval databases (SOP_trial/kasparov_db_*.pkl)
cd SOP_trial
python retrieval_db.py --mode concat12 --clamp false
python retrieval_db.py --mode fc1 --clamp false
cd ..

#    b) Phase 2 ResNet Policy dataset & weights (chess_gemini/data/*.pt, kasparov_policy_best.pth)
cd chess_gemini
python prepare_policy_data.py
python train_policy.py --epochs 15 --batch-size 128 --lr 1e-3
python evaluate_policy.py
cd ..

# 3. Run the 4-Tier Chess Position Explainer (interactive CLI)
#    Set GEMINI_API_KEY for Gemini Tier 4, or pass --llm template for offline mode.
python -m explainer.main --concept-backend hardcoded --llm template
python -m explainer.main --concept-backend svm_lc0 --elo 1500 \
  --fen "r1bqkb1r/pp3ppp/2np1n2/4p1B1/3NP3/2N5/PPP2PPP/R2QKB1R w KQkq - 0 7"

# 4. Run Explainer Unit Tests
python -m explainer.tests.test_concepts
python -m explainer.tests.test_tier3
```

---

## Credits & Attribution

- The bare-bone bitboard move generation and search structure of the original C++ engine (`src/`, `include/`, `ChessGithub/bbc*.cpp`) builds upon Maksim Korzh's (CodeMonkeyKing) open-source BBC chess engine, refactored into a thread-safe struct-based multithreaded engine with NNUE evaluation.
- Pretrained Leela Chess Zero weights (`lc0_10x128.pb.gz`) are parsed directly via `explainer/tier2_concepts/svm/lc0_net.py` for Tier 2 linear concept probing.
