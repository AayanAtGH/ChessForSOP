"""Tier 3 — neuro-symbolic latent case-based retrieval of historical master games."""

from .embedder import EMBEDDING_MODES, embed_fen
from .precedent_retriever import RETRIEVAL_MODES, PrecedentRetriever, get_retriever

__all__ = [
    "EMBEDDING_MODES",
    "RETRIEVAL_MODES",
    "PrecedentRetriever",
    "embed_fen",
    "get_retriever",
]
