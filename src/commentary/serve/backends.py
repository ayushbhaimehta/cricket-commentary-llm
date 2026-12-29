"""Model backends for the serving layer.

The API process does not run the model itself. It talks to a model server over the OpenAI-compatible
chat-completions protocol, which llama.cpp's `llama-server` (CPU, GGUF), Ollama and vLLM (GPU) all
implement. Swapping CPU <-> GPU serving is a config change (LLM_BASE_URL), not a code change.
The address can also be the API gateway's (gateway/proxies/llm-v1), which speaks the same protocol.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import httpx

from ..prompt import build_messages
from ..template import template_line


log = logging.getLogger("commentary")

DEFAULT_ROUTE = "own"  # what `X-LLM-Route` means when there is no model gateway in between

# The most tokens one call can plausibly use. These counts are charged to the client's quota, so a wrong one must not
# use up a day's tokens at once or give some back. Our own model has room for 1,024 tokens per request.
MAX_TOKENS_OWN, MAX_TOKENS_OTHER = 1024, 4096


@dataclass
class GenResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0  # as the model server counts it: some models add thinking tokens to neither of the other two
    model: str = ""  # the name in the model's own answer, "" if it gave none
    route: str = DEFAULT_ROUTE  # own | vertex | vertex-failover, set by the model gateway
    bad_token_count: bool = False  # a count was not believable and is 0 here

    @property
    def failed_over(self) -> bool:
        """The gateway used another model than the one asked for."""
        return self.route.endswith("failover")


def _count(value: Any, limit: int) -> Optional[int]:
    """A token count from the answer: 0 if it is not there, None if it is not believable."""
    if value is None:
        return 0
    whole = isinstance(value, int) and not isinstance(value, bool) or isinstance(value, float) and value.is_integer()
    return int(value) if whole and 0 <= value <= limit else None


def _name(value: Any) -> str:
    """A model name that is safe to send on in a response header."""
    return re.sub(r"[^A-Za-z0-9._:/@-]", "", value)[:100] if isinstance(value, str) else ""


def _route(value: Optional[str]) -> str:
    return value if value and re.fullmatch(r"[a-z0-9-]{1,40}", value) else DEFAULT_ROUTE


class Backend(Protocol):
    name: str
    model_label: str

    async def generate(self, event: Any, temperature: Optional[float] = None, request_id: Optional[str] = None) -> GenResult: ...

    async def healthy(self) -> bool: ...

    async def aclose(self) -> None: ...


class TemplateBackend:
    """Deterministic factual lines, no model. For integration tests and as a stand-in before deployment."""

    name = "template"

    def __init__(self, model_label: str = "template-v1"):
        self.model_label = model_label

    async def generate(self, event: Any, temperature: Optional[float] = None, request_id: Optional[str] = None) -> GenResult:
        return GenResult(text=template_line(event))

    async def healthy(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class OpenAICompatBackend:
    name = "openai-compat"

    def __init__(
        self,
        base_url: str,
        model: str,
        model_label: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 80,
        timeout_s: float = 30.0,
        api_key: Optional[str] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_s, connect=3.0),
            headers=headers,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            transport=transport,
        )
        self.model = model
        self.model_label = model_label or model
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def generate(self, event: Any, temperature: Optional[float] = None, request_id: Optional[str] = None) -> GenResult:
        body = {
            "model": self.model,
            "messages": build_messages(event),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = {"X-Request-Id": request_id} if request_id else {}
        r = await self.client.post("/chat/completions", json=body, headers=headers)
        r.raise_for_status()
        data = r.json()
        try:
            text = data["choices"][0]["message"].get("content")
        except (AttributeError, IndexError, KeyError, TypeError) as e:
            # e.g. an empty `choices` list: a backend error like any other, not a crash
            raise ValueError("the model server's answer is not a chat completion") from e
        if not isinstance(text, (str, type(None))):  # null is a legal answer without text; the fact check refuses it
            raise ValueError(f"the model server's answer has {type(text).__name__} content, not text")
        text = (text or "").encode("utf-8", "ignore").decode()  # half a character cannot be sent on
        res = GenResult(text, model=_name(data.get("model")), route=_route(r.headers.get("X-LLM-Route")))
        self._add_usage(res, data.get("usage"), request_id)
        return res

    @staticmethod
    def _add_usage(res: GenResult, usage: Any, request_id: Optional[str]) -> None:
        if usage is None:
            return
        limit = MAX_TOKENS_OWN if res.route == DEFAULT_ROUTE else MAX_TOKENS_OTHER
        given = usage if isinstance(usage, dict) else {}
        prompt, completion, total = (_count(given.get(k), limit) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if given is not usage or None in (prompt, completion, total):
            res.bad_token_count = True
            log.warning("token counts from the model server are not believable (request %s, route %s): %.120r", request_id, res.route, usage)
        res.input_tokens, res.output_tokens = prompt or 0, completion or 0
        res.total_tokens = total or res.input_tokens + res.output_tokens

    async def healthy(self) -> bool:
        try:
            r = await self.client.get("/models", timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self.client.aclose()
