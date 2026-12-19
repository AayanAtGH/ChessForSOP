"""
llm_client.py — provider-agnostic LLM interface.

    LLMClient.generate(system, prompt, temperature, context) -> str

* GeminiClient   — Google Gemini via the `google-genai` SDK (needs GEMINI_API_KEY).
* TemplateClient — offline, deterministic renderer that writes a plain
                   explanation straight from the dossier. Useful for testing
                   the pipeline without an API key, and as a baseline.

Add a new provider by subclassing LLMClient and registering it in make_client().
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

log = logging.getLogger(__name__)


class LLMClient(ABC):
    name = "abstract"

    @abstractmethod
    def generate(self, system: str, prompt: str, temperature: float,
                 context: Optional[dict] = None) -> str:
        ...


# ----------------------------------------------------------------------
class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, model: str, api_key: Optional[str] = None):
        from google import genai            # lazy import
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.")
        self._client = genai.Client(api_key=key)
        self._types = types
        self.model = model

    def generate(self, system: str, prompt: str, temperature: float,
                 context: Optional[dict] = None) -> str:
        cfg = self._types.GenerateContentConfig(system_instruction=system, temperature=temperature)
        max_attempts = 3
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                return (resp.text or "").strip()
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                transient = any(tok in msg for tok in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))
                if transient and attempt < max_attempts:
                    delay = 1.5 * (2 ** (attempt - 1))
                    log.warning("Gemini transient error (%s); retrying in %.1fs (%d/%d)...",
                                msg.splitlines()[0], delay, attempt, max_attempts)
                    time.sleep(delay)
                    continue
                break

        msg = str(last_exc)
        hint = ""
        if "404" in msg or "not found" in msg.lower():
            try:
                avail = [
                    m.name.removeprefix("models/")
                    for m in self._client.models.list()
                    if "gemini" in (m.name or "").lower()
                ][:12]
                if avail:
                    hint = f" Available models for this key: {', '.join(avail)}."
            except Exception:
                pass
        elif "503" in msg or "UNAVAILABLE" in msg:
            hint = " Transient server overload after retries — press 'c' again in a few seconds, or try a lighter model via --model."
        raise RuntimeError(f"Gemini API error for model '{self.model}': {msg}.{hint}") from last_exc


# ----------------------------------------------------------------------
class TemplateClient(LLMClient):
    """No-LLM fallback: verbalises the dossier with fixed templates."""

    name = "template"

    def generate(self, system: str, prompt: str, temperature: float,
                 context: Optional[dict] = None) -> str:
        from .prompt_builder import eval_to_words, numbered_line   # avoid import cycle

        ctx = context or {}
        d = ctx.get("dossier")
        if d is None:
            return "(template client needs a dossier in context)"
        focus = ctx.get("focus")
        t = d.tactical
        out = []

        if focus:
            cf, fen, _ = focus
            verdict = "the engine's top choice" if cf.cp_loss == 0 else \
                f"a {cf.quality} (about {cf.cp_loss / 100:.1f} pawns worse than {cf.best_move_san})"
            out.append(f"{cf.move_san} is {verdict}. After it, {eval_to_words(cf.score_after)} "
                       f"({cf.score_after.text}).")
            if cf.refutation_pv_san:
                out.append(f"Best play continues {numbered_line(fen, [cf.move_san] + cf.refutation_pv_san[:5])}.")
            if cf.concept_delta and cf.concept_delta.changes:
                bits = [f"{c.change} {c.qualified_key.replace('.', ' ').replace('_', ' ')}"
                        for c in cf.concept_delta.changes[:4]]
                out.append("Conceptually: " + "; ".join(bits) + ".")
            return "\n".join(out)

        if t.is_game_over:
            return f"The game is over ({t.game_over_reason})."
        out.append(f"Evaluation {t.evaluation.text}: {eval_to_words(t.evaluation)}.")
        if t.candidate_lines:
            best = t.candidate_lines[0]
            out.append(f"The engine recommends {best.move_san}: {numbered_line(d.fen, best.pv_san[:6])}.")
            if len(t.candidate_lines) > 1:
                alts = ", ".join(f"{c.move_san} ({c.score.text})" for c in t.candidate_lines[1:])
                out.append(f"Alternatives: {alts}.")
        if t.threat and t.threat.has_threat:
            out.append(f"Watch out: the opponent threatens {t.threat.threat_move_san}.")
        if d.top_concepts:
            out.append("Key features:")
            for p in d.top_concepts:
                c = p.concept
                out.append(f"  - {c.side.capitalize()} {c.key.replace('_', ' ')}"
                           + (f": {c.detail}" if c.detail else ""))
        if d.precedents:
            top_p = d.precedents[0]
            cont = numbered_line(top_p.fen, top_p.continuation_san[:4]) if top_p.continuation_san else top_p.master_move_san
            shared = ", ".join(k.replace(".", " ").replace("_", " ") for k in top_p.shared_concepts[:3])
            out.append(
                f"Historical precedent ({top_p.match_type.replace('_', ' ')}, sim {top_p.similarity:.2f}): "
                f"{top_p.game_label} continued {cont}"
                + (f" — shared concepts: {shared}." if shared else ".")
            )
        return "\n".join(out)


# ----------------------------------------------------------------------
def make_client(provider: str, model: str) -> LLMClient:
    provider = provider.lower()
    if provider == "template":
        return TemplateClient()
    if provider == "gemini":
        try:
            return GeminiClient(model)
        except Exception as exc:   # missing key / SDK — degrade gracefully
            log.warning("Gemini unavailable (%s); falling back to the offline template client.", exc)
            return TemplateClient()
    raise ValueError(f"Unknown LLM provider {provider!r}; choose 'gemini' or 'template'.")
