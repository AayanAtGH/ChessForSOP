"""
llm_coach.py — Tier 4 orchestration: prompt -> LLM -> verify -> (retry).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from ..config import MAX_VERIFICATION_RETRIES, ExplainerConfig
from ..schemas import CounterfactualReport, PositionDossier
from .llm_client import LLMClient
from .move_verifier import VerificationResult, verify
from .prompt_builder import build_system_prompt, build_turn_prompt

log = logging.getLogger(__name__)


@dataclass
class CoachResponse:
    text: str
    prompt: str
    system: str
    verification: VerificationResult
    attempts: int


class LLMCoach:
    def __init__(self, client: LLMClient, cfg: ExplainerConfig):
        self.client = client
        self.cfg = cfg

    def answer(self, dossier: PositionDossier, user_msg: str,
               history: list[tuple[str, str]],
               focus: Optional[tuple[CounterfactualReport, str, bool]] = None) -> CoachResponse:
        system = build_system_prompt(self.cfg.elo)
        prompt = build_turn_prompt(dossier, user_msg, history, focus)
        context = {"dossier": dossier, "focus": focus}

        text = self.client.generate(system, prompt, self.cfg.temperature, context)
        result = verify(text, dossier)
        attempts = 1

        while not result.ok and attempts <= MAX_VERIFICATION_RETRIES:
            log.info("verifier rejected moves %s; regenerating", result.illegal)
            correction = (
                f"\n\n=== CORRECTION ===\nYour previous answer mentioned moves that are NOT in the "
                f"dossier or are illegal: {', '.join(result.illegal)}. Rewrite the answer using only "
                f"moves that appear in the dossier / counterfactual sections."
            )
            text = self.client.generate(system, prompt + correction, self.cfg.temperature, context)
            result = verify(text, dossier)
            attempts += 1

        if not result.ok:
            text += ("\n\n⚠ Note: these moves in the answer could not be verified by the engine "
                     f"and should be ignored: {', '.join(result.illegal)}")
        return CoachResponse(text=text, prompt=prompt, system=system,
                             verification=result, attempts=attempts)
