"""Pluggable LLM backend for the reasoning agent.

Same contract as the rest of the DS4CABS tooling: ``propose(system, user,
fallback) -> dict``. The agent computes a rule-based draft; the backend may
refine it. ``auto`` uses Claude when available (``anthropic`` +
``ANTHROPIC_API_KEY``), otherwise a deterministic mock that returns the draft.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional


class LLMBackend:
    name = "base"

    def propose(self, system: str, user: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class MockBackend(LLMBackend):
    name = "mock"

    def propose(self, system: str, user: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        return dict(fallback)


class AnthropicBackend(LLMBackend):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 1500) -> None:
        import anthropic  # noqa: F401

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        from anthropic import Anthropic

        self._client = Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def propose(self, system: str, user: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        draft = json.dumps(fallback, indent=2, default=str)
        prompt = (f"{user}\n\nDraft (refine and improve, keep the same JSON keys):\n{draft}\n\n"
                  "Respond with a SINGLE JSON object, no markdown fences.")
        try:
            resp = self._client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text")
            parsed = _extract_json(text)
            if not parsed:
                return dict(fallback)
            return {k: parsed.get(k, fallback[k]) for k in fallback}
        except Exception:
            return dict(fallback)


def get_backend(name: str = "auto", model: str = "claude-sonnet-4-6") -> LLMBackend:
    name = (name or "auto").lower()
    if name == "mock":
        return MockBackend()
    if name in ("auto", "anthropic", "claude"):
        try:
            return AnthropicBackend(model=model)
        except Exception:
            if name == "auto":
                return MockBackend()
            raise
    raise ValueError(f"unknown backend {name!r}")


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    i, j = text.find("{"), text.rfind("}")
    if i == -1 or j <= i:
        return None
    try:
        obj = json.loads(text[i:j + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
