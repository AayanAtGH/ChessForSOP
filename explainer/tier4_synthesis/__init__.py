"""Tier 4 — LLM synthesis (grounded, Elo-adaptive, move-verified)."""

from .llm_client import LLMClient, make_client
from .llm_coach import CoachResponse, LLMCoach

__all__ = ["LLMClient", "make_client", "LLMCoach", "CoachResponse"]
