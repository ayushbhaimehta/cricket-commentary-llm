"""The caller's side: a plain HTTP client, the tokens, and the bodies the tests send. Standard library only."""

from __future__ import annotations

import base64
import http.client
import json
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Union

Body = Union[bytes, str, dict, list, None]

EVENT: dict[str, Any] = {
    "match_context": {"batting_team": "Team A", "bowling_team": "Team B", "over": "12.3", "score": "98/3", "batter": "Batter One", "bowler": "Bowler One"},
    "delivery": {"speed_kmh": 138.5, "line": "outside off", "length": "good", "shot": "cover drive", "outcome": "4"},
}


def chat(model: str = "cricket-commentary", content: str = "Event: four runs through the covers.", **extra: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "system", "content": "You write one line."}, {"role": "user", "content": content}], "max_tokens": 60, **extra}


def dumps(body: Any) -> bytes:
    return json.dumps(body, ensure_ascii=False).encode()


@dataclass
class Answer:
    status: int
    headers: list[tuple[str, str]]
    body: bytes
    seconds: float

    def header(self, name: str) -> Optional[str]:
        return next((v for k, v in self.headers if k.lower() == name.lower()), None)

    def json(self) -> Any:
        return json.loads(self.body)

    @property
    def code(self) -> Optional[str]:
        """The gateway's error code, or None if the body is not in the gateway's error shape."""
        try:
            return self.json()["error"]["code"]
        except (ValueError, KeyError, TypeError):
            return None

    @property
    def oauth_error(self) -> Optional[str]:
        """The error of the token endpoint, which answers in the shape of RFC 6749: {"error": "invalid_client", ...}."""
        try:
            error = self.json()["error"]
        except (ValueError, KeyError, TypeError):
            return None
        return error if isinstance(error, str) else None

    @property
    def route(self) -> Optional[str]:
        return self.header("X-LLM-Route")

    def __str__(self) -> str:
        return f"HTTP {self.status} {self.headers} {self.body[:600]!r} after {self.seconds:.2f} s"


class Client:
    """One connection per call, so a test never depends on what an earlier one left open."""

    def __init__(self, base_url: str, timeout_s: float = 130.0):
        url = urllib.parse.urlsplit(base_url)
        self.connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        self.host, self.port, self.timeout_s = url.hostname or "127.0.0.1", url.port or (443 if url.scheme == "https" else 80), timeout_s

    def send(self, method: str, path: str, body: Body = None, headers: Optional[Mapping[str, str]] = None, content_type: Optional[str] = "application/json") -> Answer:
        data = body.encode() if isinstance(body, str) else dumps(body) if isinstance(body, (dict, list)) else body
        sent = {"Accept": "application/json", **({"Content-Type": content_type} if data is not None and content_type else {}), **(headers or {})}
        conn = self.connection(self.host, self.port, timeout=self.timeout_s)
        start = time.perf_counter()
        try:
            conn.request(method, path, body=data, headers=sent)
            reply = conn.getresponse()
            payload = reply.read()
            return Answer(reply.status, reply.getheaders(), payload, time.perf_counter() - start)
        finally:
            conn.close()

    def patient(self, *args: Any, **kwargs: Any) -> Answer:
        """send(), but wait and ask again when the answer is `rate_limited`.

        Spike arrest is there to stop bursts and has nothing to do with the quota a test counts. The design says a refused call
        spends nothing, so asking again must not change any count; if it does, the quota tests fail, as they should.
        """
        for _ in range(40):
            answer = self.send(*args, **kwargs)
            if not (answer.status == 429 and (answer.code == "rate_limited" or answer.oauth_error == "temporarily_unavailable")):
                return answer
            time.sleep(0.25)
        raise AssertionError(f"still rate_limited after 10 seconds of patience: {answer}")

    # the gateway's operations -----------------------------------------------------------------------------------------------------

    def token(self, client_id: str, secret: str, form: Optional[dict[str, str]] = None, headers: Optional[dict[str, str]] = None) -> Answer:
        body = urllib.parse.urlencode(form if form is not None else {"grant_type": "client_credentials"})
        return self.patient("POST", "/oauth/v1/token", body, {"Authorization": basic(client_id, secret), **(headers or {})}, "application/x-www-form-urlencoded")

    def line(self, token: Optional[str], body: Body = None, headers: Optional[dict[str, str]] = None) -> Answer:
        return self.patient("POST", "/commentary/v1/lines", EVENT if body is None else body, {**bearer(token), **(headers or {})})

    def complete(self, api_key: Optional[str], body: Body = None, headers: Optional[dict[str, str]] = None) -> Answer:
        return self.patient("POST", "/llm/v1/chat/completions", chat() if body is None else body, {**bearer(api_key), **(headers or {})})


def bearer(value: Optional[str]) -> dict[str, str]:
    return {} if value is None else {"Authorization": f"Bearer {value}"}


def basic(user: str, password: str) -> str:
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()
