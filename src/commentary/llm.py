"""Thin LLM client layer shared by distillation, evaluation and the judge.

* AnthropicChat      - optional evaluator via the official Anthropic SDK (key from ANTHROPIC_API_KEY).
* OpenAICompatChat   - any OpenAI-compatible /v1/chat/completions endpoint: llama.cpp llama-server,
                        Ollama, vLLM (local or GPU), or a hosted provider (OpenAI, Gemini, Groq...).

Keys are only ever read from the environment / a gitignored .env file.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

# USD per 1M tokens (input, output), standard real-time pricing. Source: Anthropic model table as of
# 2026-11-03 (claude-api skill cache). Batch API = 50% of these. Re-check before quoting in public.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        pass


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    stop_reason: Optional[str] = None
    model: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class AnthropicChat:
    provider = "anthropic"

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 2048, use_fallbacks: bool = True):
        import anthropic  # optional dependency

        load_env()
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens  # thinking tokens count toward max_tokens on current models
        self.use_fallbacks = use_fallbacks and model in FALLBACK_MODELS

    def request_params(self, system: str, user: str, json_schema: Optional[dict] = None) -> dict[str, Any]:
        """Plain Messages params (also valid inside a Message Batch request)."""
        output_config: dict[str, Any] = {"effort": self.effort}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
        }

    @staticmethod
    def parse_message(msg: Any) -> Completion:
        if msg.stop_reason == "refusal":
            return Completion(text="", stop_reason="refusal", model=msg.model)
        text = next((b.text for b in msg.content if b.type == "text"), "")
        return Completion(
            text=text,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            stop_reason=msg.stop_reason,
            model=msg.model,
        )

    def complete(self, system: str, user: str, json_schema: Optional[dict] = None) -> Completion:
        params = self.request_params(system, user, json_schema)
        t0 = time.perf_counter()
        if self.use_fallbacks:
            # Server-side refusal fallback (beta): on a policy decline the API re-runs on a fallback model.
            msg = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
        else:
            msg = self.client.messages.create(**params)
        c = self.parse_message(msg)
        c.latency_ms = (time.perf_counter() - t0) * 1000
        return c


class OpenAICompatChat:
    provider = "openai-compat"

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, max_tokens: int = 96, temperature: float = 0.0, timeout: float = 120.0, *, trust_env: bool = True):
        load_env()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout, trust_env=trust_env)

    def complete_messages(self, messages: list[dict[str, str]], **overrides: Any) -> Completion:
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, "temperature": self.temperature, "stream": False}
        body.update(overrides)
        t0 = time.perf_counter()
        resp = self.http.post("/chat/completions", json=body)
        latency = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        extra = {}
        if "timings" in data:  # llama.cpp server exposes prompt/decode speeds
            extra["timings"] = data["timings"]
        return Completion(
            text=data["choices"][0]["message"].get("content") or "",
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=latency,
            stop_reason=data["choices"][0].get("finish_reason"),
            model=data.get("model", self.model),
            extra=extra,
        )

    def complete(self, system: str, user: str, json_schema: Optional[dict] = None) -> Completion:
        overrides: dict[str, Any] = {}
        if json_schema is not None:
            overrides["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "schema": json_schema}}
        return self.complete_messages([{"role": "system", "content": system}, {"role": "user", "content": user}], **overrides)


def cost_usd(model: str, input_tokens: int, output_tokens: int, batch: bool = False, prices: Optional[tuple[float, float]] = None) -> Optional[float]:
    p = prices or PRICES_PER_MTOK.get(model)
    if p is None:
        return None
    usd = input_tokens / 1e6 * p[0] + output_tokens / 1e6 * p[1]
    return usd * (0.5 if batch else 1.0)
