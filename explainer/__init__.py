"""
Chess Position Explainer — neuro-symbolic, multi-tier.

    tier1_tactical   engine ground truth (Multi-PV, null-move threats, counterfactuals)
    tier2_concepts   concepts: hardcoded rules OR SVM probes on NNUE activations
    tier3_retrieval  historical precedents — to be done later / left out for now
    tier4_synthesis  grounded LLM coach with move verification
    core             dossier builder + dialogue manager
"""
