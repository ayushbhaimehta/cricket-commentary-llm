"""FastAPI server implementing the shared commentary contract.

    POST /v1/commentary   Event JSON -> {"text", "latency_ms", "model"}
                          optional ?temperature=0..1.5 (default: GEN_TEMPERATURE, 0 = greedy)
    GET  /health          liveness + whether the model backend is reachable
    GET  /stats           in-process counters (requests, guardrail outcomes, latency)

Run (after starting llama-server on :8081, see README):
    commentary-serve            # or: uvicorn commentary.serve.app:app --port 8000

Config (env or .env): COMMENTARY_BACKEND=openai|template, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, MODEL_LABEL,
GUARDRAIL=on|off, GEN_TEMPERATURE, LLM_TIMEOUT_S, FALLBACK_ON_ERROR=on|off, HOST, PORT.

On Cloud Run the container needs no extra settings: PORT is set there, and HOST defaults to 0.0.0.0 (see bind_address).

Guardrail: every model line is run through the same rule-based fact checker used in evaluation.
If it fails (e.g. says FOUR on a SIX), we regenerate once with some sampling temperature; if that
also fails we return a deterministic template line, so the caller never shows a wrong fact on air.
The outcome is reported in the `X-Guardrail` response header (pass | retry | fallback |
backend_error), keeping the JSON body exactly as the contract defines it.

For the API gateway in front (gateway/DESIGN.md), also in headers only: X-LLM-Prompt-Tokens, X-LLM-Completion-Tokens,
X-LLM-Total-Tokens (both tries together), X-LLM-Model, X-LLM-Route. X-Request-Id is kept if well formed, otherwise made,
sent on to the model server and returned.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import statistics
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..eval.factcheck import check
from ..llm import load_env
from ..prompt import postprocess
from ..schema import CommentaryResponse, Event, Health
from ..template import template_line
from .backends import DEFAULT_ROUTE, Backend, GenResult, OpenAICompatBackend, TemplateBackend

log = logging.getLogger("commentary")


@dataclass
class Answer:
    """One line and what it cost. Filled in as we go, so the tokens are known even if a later step fails."""

    llm_model: str  # the model that used the tokens, also when the line itself is the template
    text: str = ""
    model: str = ""  # who wrote the line, as shown to the client
    outcome: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    route: str = DEFAULT_ROUTE

    def add(self, res: GenResult, label: str) -> None:
        self.prompt_tokens += res.input_tokens
        self.completion_tokens += res.output_tokens
        self.total_tokens += res.total_tokens
        self.route = res.route
        # after a failover the configured label would name a model that did not write this
        self.llm_model = (res.model or res.route) if res.failed_over else label

    def headers(self) -> dict[str, str]:
        return {
            "X-LLM-Prompt-Tokens": str(self.prompt_tokens),
            "X-LLM-Completion-Tokens": str(self.completion_tokens),
            "X-LLM-Total-Tokens": str(self.total_tokens),
            "X-LLM-Model": self.llm_model,
            "X-LLM-Route": self.route,
        }


class CommentaryService:
    def __init__(
        self, backend: Backend, guardrail: bool = True, fallback_on_error: bool = True, retry_temperature: float = 0.7, health_ttl_s: float = 10.0
    ):
        self.backend = backend
        self.guardrail = guardrail
        self.fallback_on_error = fallback_on_error
        self.retry_temperature = retry_temperature
        self.counters: Counter[str] = Counter()
        self.latencies: deque[float] = deque(maxlen=1000)
        self.health_ttl_s = health_ttl_s
        self._health_check: Optional[asyncio.Task[bool]] = None
        self._health_expires = 0.0

    async def healthy(self) -> bool:
        """Whether the backend can be reached, asked at most once per `health_ttl_s`.

        /health is open to everyone and each check is a call to the model gateway on this service's own limit. All callers
        share one check. It is a task of its own, so a caller who hangs up does not cancel it and cause another.
        """
        if self._health_check is None or (self._health_check.done() and time.monotonic() >= self._health_expires):
            self._health_check = asyncio.create_task(self._check_health())
        return await asyncio.shield(self._health_check)

    async def _check_health(self) -> bool:
        try:
            return await self.backend.healthy()
        except Exception as e:  # kept like any other answer, or every caller would start a new check
            log.warning("health check failed: %r", e)
            return False
        finally:
            self._health_expires = time.monotonic() + self.health_ttl_s

    def new_answer(self) -> Answer:
        return Answer(llm_model=self.backend.model_label)

    async def commentate(
        self, event: Event, temperature: Optional[float] = None, request_id: Optional[str] = None, answer: Optional[Answer] = None
    ) -> Answer:
        """Fills in and returns `answer`; pass your own to keep the token counts if this raises.

        temperature=None uses the backend's default."""
        answer = answer or self.new_answer()

        async def attempt(temp: Optional[float]) -> bool:
            res = await self.backend.generate(event, temperature=temp, request_id=request_id)
            answer.add(res, self.backend.model_label)
            if res.bad_token_count:
                self.counters["bad_token_count"] += 1
            answer.text, answer.model = postprocess(res.text), answer.llm_model
            return not self.guardrail or check(event, answer.text).fact_ok

        try:
            if await attempt(temperature):
                answer.outcome = "pass" if self.guardrail else "off"
                return answer
            self.counters["guardrail_first_fail"] += 1
            if await attempt(self.retry_temperature):
                answer.outcome = "retry"
                return answer
            answer.outcome = "fallback"
        except (httpx.HTTPError, KeyError, ValueError) as e:
            log.warning("backend error (request %s): %r", request_id, e)
            # A 429 here is this service's own budget at the model gateway. The client's limit is enforced at the front
            # door, before the request gets here, so passing the 429 on would blame a client that did nothing wrong.
            # So it gives a template line like any other backend error, and is counted apart because the cure is a
            # bigger budget, not a repair.
            if rate_limited(e):
                self.counters["backend_rate_limited"] += 1
            if not self.fallback_on_error:
                raise
            answer.outcome = "backend_error"
        answer.text, answer.model = template_line(event), "template-fallback"
        return answer

    def stats(self) -> dict[str, Any]:
        lat = sorted(self.latencies)
        return {
            "counters": dict(self.counters),
            "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
            "latency_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else None,
            "window": len(lat),
        }


def rate_limited(e: Exception) -> bool:
    return isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429


def request_id_from(value: Optional[str]) -> str:
    """The caller's id if it is safe to log and pass on, otherwise a new one."""
    return value if value and re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value) else uuid.uuid4().hex


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() in ("1", "on", "true", "yes")


def service_from_env() -> CommentaryService:
    load_env()
    kind = os.environ.get("COMMENTARY_BACKEND", "openai")
    if kind == "template":
        backend: Backend = TemplateBackend(os.environ.get("MODEL_LABEL", "template-v1"))
    else:
        backend = OpenAICompatBackend(
            base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8081/v1"),
            model=os.environ.get("LLM_MODEL", "cricket-commentary-qwen3-4b-q4_k_m"),
            model_label=os.environ.get("MODEL_LABEL"),
            temperature=float(os.environ.get("GEN_TEMPERATURE", "0.0")),
            timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "30")),
            # stripped: a secret stored with a final newline would make an illegal header
            api_key=os.environ.get("LLM_API_KEY", "").strip() or None,
        )
    return CommentaryService(backend, guardrail=_flag("GUARDRAIL", "on"), fallback_on_error=_flag("FALLBACK_ON_ERROR", "on"))


def create_app(service: Optional[CommentaryService] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or service_from_env()
        yield
        await app.state.service.backend.aclose()

    app = FastAPI(title="Cricket Commentary LLM", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def keep_request_id(request: Request, call_next):
        # here and not in the endpoint, so that rejected requests carry the id too
        request.state.request_id = request_id_from(request.headers.get("X-Request-Id"))
        response = await call_next(request)
        response.headers["X-Request-Id"] = request.state.request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_event(request: Request, exc: RequestValidationError) -> Response:
        try:
            return await request_validation_exception_handler(request, exc)
        except ValueError:  # the answer repeats the wrong value, and this one cannot be written as JSON (NaN, half a character)
            detail = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
            return JSONResponse({"detail": detail}, status_code=422)

    @app.post("/v1/commentary", response_model=CommentaryResponse)
    async def commentary(
        event: Event,
        request: Request,
        response: Response,
        temperature: Optional[float] = Query(None, ge=0.0, le=1.5, description="Sampling temperature for this line; omit for the server default"),
    ) -> CommentaryResponse:
        svc: CommentaryService = app.state.service
        t0 = time.perf_counter()
        answer = svc.new_answer()
        try:
            await svc.commentate(event, temperature, request.state.request_id, answer)
        except httpx.TimeoutException:
            svc.counters["backend_timeout"] += 1
            raise HTTPException(status_code=504, detail="model backend timed out", headers=answer.headers())
        except (httpx.HTTPError, KeyError, ValueError) as e:
            if rate_limited(e):  # counted in commentate; 503 because it passes by itself and is not the client's limit
                raise HTTPException(status_code=503, detail="model backend is over its rate limit", headers=answer.headers())
            svc.counters["backend_error"] += 1
            raise HTTPException(status_code=502, detail=f"model backend error: {type(e).__name__}", headers=answer.headers())
        latency_ms = int(round((time.perf_counter() - t0) * 1000))
        svc.counters["requests"] += 1
        svc.counters[f"guardrail_{answer.outcome}"] += 1
        svc.latencies.append(latency_ms)
        response.headers.update(answer.headers())
        response.headers["X-Guardrail"] = answer.outcome
        response.headers["X-Backend"] = svc.backend.name
        return CommentaryResponse(text=answer.text, latency_ms=latency_ms, model=answer.model)

    @app.get("/health", response_model=Health)
    async def health() -> Health:
        svc: CommentaryService = app.state.service
        ok = await svc.healthy()
        return Health(status="ok" if ok else "degraded", model=svc.backend.model_label, backend=svc.backend.name, backend_reachable=ok)

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return app.state.service.stats()

    return app


app = create_app()


def bind_address() -> tuple[str, int]:
    """Local runs stay on this machine. A Cloud Run container must listen on 0.0.0.0; Cloud Run sets PORT and K_SERVICE."""
    default_host = "0.0.0.0" if os.environ.get("K_SERVICE") else "127.0.0.1"
    return os.environ.get("HOST") or default_host, int(os.environ.get("PORT") or "8000")


def main() -> None:
    import uvicorn

    load_env()
    logging.basicConfig(level=logging.INFO)
    host, port = bind_address()
    uvicorn.run("commentary.serve.app:app", host=host, port=port)


if __name__ == "__main__":
    main()
