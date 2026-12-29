"""The gateway under test: emulator, stubs, test data and a client in one object, and the checks every error answer has to pass."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from client import EVENT, Answer, Client, chat
from emulator import Emulator, EmulatorError, workspace_root
from stubs import BACKEND_SECRET, PORTS, Stub, Stubs
from testdata import App, TestData

SKIP_S = 30  # DESIGN.md: how long the own model is left alone after a failure

# What must never reach a caller: Apigee's own fault format, Java, and where the backends are.
LEAKS = (
    r'"fault"', r"faultstring", r"errorcode", r"\bsteps\.[a-z]", r"\bpolicies\.[a-z]", r"\bmessaging\.[a-z]", r"\bprotocol\.http",
    r"apigee", r"Exception\b", r"\bat (com|java|org|io)\.", r"Traceback", r"host\.docker\.internal", r"127\.0\.0\.1", r"localhost",
    r"\.run\.app", r"googleapis\.com", r"aiplatform", r"TargetEndpoint", r"ProxyEndpoint", r"/v1/commentary", re.escape(BACKEND_SECRET),
    *(rf"\b{port}\b" for port in PORTS.values()),
)

# The emulator's message processor puts these on every answer after the proxy is done with it, also for a proxy without a single
# policy (tried with one that only has a target). No policy can remove them, so they say nothing about the bundles.
EMULATOR_HEADERS = "x-apigee-"


def visible_headers(answer: Answer) -> list[tuple[str, str]]:
    return [(k, v) for k, v in answer.headers if not k.lower().startswith(EMULATOR_HEADERS)]


class Gateway:
    def __init__(self, emulator: Emulator, stubs: Stubs, data: TestData, workspace: Path):
        self.emulator, self.stubs, self.data, self.workspace = emulator, stubs, data, workspace
        self.client = Client(emulator.base_url)
        self._tokens: dict[str, tuple[str, float]] = {}
        self._own_failed = True  # an earlier run may have ended in the pause; the flag is in the gateway and outlives a reset
        apigee = workspace_root(workspace) / "src" / "main" / "apigee"
        # File names only: enough to know a policy's name when one turns up in an answer.
        self.policy_names = sorted({p.stem for p in apigee.rglob("policies/*.xml")})

    # setting up -------------------------------------------------------------------------------------------------------------------

    def install(self) -> None:
        self.load_and_deploy()
        self._wait_until_reachable()

    def load_and_deploy(self) -> None:
        """Order as in Google's sample script: empty the emulator, load the test data, then deploy."""
        self.emulator.wait()
        self.emulator.reset()
        self.emulator.load(self.data.files())
        self.data.read_credentials(self.emulator.resources("developerapps"))
        self.emulator.deploy(self.workspace)

    def _wait_until_reachable(self, seconds: float = 60) -> None:
        end, last = time.monotonic() + seconds, "no answer"
        while time.monotonic() < end:
            before = self.stubs.api.count
            try:
                answer = self.client.send("GET", "/commentary/v1/health")
                if answer.status == 200 and self.stubs.api.count > before:
                    return
                last = str(answer)
            except OSError as e:
                last = repr(e)
            time.sleep(1)
        raise EmulatorError(
            f"GET /commentary/v1/health did not get through to the stub within {seconds:.0f} s. Last answer: {last}\n"
            f"The stubs listen on {self.stubs.api.host}. If the container cannot reach that through host.docker.internal, set GATEWAY_STUB_HOST."
        )

    def ready(self) -> "Gateway":
        """Called before each test: normal stubs, and the own model in use again if an earlier test made it fail."""
        self.stubs.reset()
        self.wait_for_own_model()
        self.stubs.reset()
        return self

    # clients ----------------------------------------------------------------------------------------------------------------------

    def app(self, name: str) -> App:
        return self.data.apps[name]

    def new_token(self, name: str) -> str:
        app = self.app(name)
        answer = self.client.token(app.client_id, app.secret)
        assert answer.status == 200, f"no token for the client {name}: HTTP {answer.status} {answer.body[:500]!r}"
        return answer.json()["access_token"]

    def token(self, name: str = "front") -> str:
        """A token for this client, asked for once and used again while it has 10 minutes left."""
        token, until = self._tokens.get(name, ("", 0.0))
        if time.time() > until:
            token = self.new_token(name)
            self._tokens[name] = (token, time.time() + 20 * 60)
        return token

    def line(self, app: str = "front", body: Any = None, headers: Optional[dict[str, str]] = None) -> Answer:
        return self.client.line(self.token(app), body, headers)

    def line_with(self, token: Optional[str], body: Any = None, headers: Optional[dict[str, str]] = None) -> Answer:
        """The same call with a token made by the test."""
        return self.client.line(token, body, headers)

    def complete(self, app: str = "llm", body: Any = None, headers: Optional[dict[str, str]] = None) -> Answer:
        return self.client.complete(self.app(app).client_id, body, headers)

    # the own model's 30 seconds off -----------------------------------------------------------------------------------------------

    def break_own_model(self, how: str) -> None:
        """how: a status such as "500", or "timeout", "refused", "not_json" or "wrong_json"."""
        self.own_model_may_be_skipped()
        if how == "timeout":
            self.stubs.own.set(mode="hang")
        elif how == "refused":
            self.stubs.own.refuse()
        elif how in ("not_json", "wrong_json"):
            self.stubs.own.set(mode=how)
        else:
            self.stubs.own.set(mode="error", status=int(how))

    def own_model_may_be_skipped(self) -> None:
        """The next test then waits until the pause is over."""
        self._own_failed = True

    def wait_for_own_model(self, seconds: float = SKIP_S + 20) -> None:
        if not self._own_failed:
            return
        self.stubs.own.set()
        end = time.monotonic() + seconds
        while (answer := self.complete()).route != "own":
            if time.monotonic() > end:
                raise AssertionError(f"the own model is still skipped {seconds:.0f} s after its failure: {answer}")
            time.sleep(1)
        self._own_failed = False

    # checks -----------------------------------------------------------------------------------------------------------------------

    def assert_clean(self, answer: Answer) -> None:
        """DESIGN.md: "No stack traces, policy names or backend addresses in any answer." Headers count as well."""
        text = "\n".join([answer.body.decode(errors="replace"), *(f"{k}: {v}" for k, v in visible_headers(answer))])
        found = [p for p in LEAKS if re.search(p, text, re.I)]
        found += [n for n in self.policy_names if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text)]
        assert not found, f"the answer gives away {found}: {answer}"

    def assert_error(self, answer: Answer, status: int, code: str) -> None:
        """The one shape of every error the gateway makes itself."""
        assert (answer.status, answer.code) == (status, code), f"expected {status} {code}, got {answer}"
        assert (answer.header("Content-Type") or "").split(";")[0].strip() == "application/json", f"{answer}"
        body = answer.json()
        assert set(body) == {"error"} and set(body["error"]) == {"code", "message", "request_id"}, f"another shape: {answer}"
        assert isinstance(body["error"]["message"], str) and body["error"]["message"].strip(), f"no message: {answer}"
        assert body["error"]["request_id"], f"no request id: {answer}"
        assert body["error"]["request_id"] == answer.header("X-Request-Id"), f"body and header name different requests: {answer}"
        retry_after = answer.header("Retry-After")
        if status == 429:
            assert retry_after and retry_after.isdigit() and int(retry_after) >= 1, f"a 429 needs Retry-After in whole seconds: {answer}"
        self.assert_clean(answer)

    def assert_oauth_error(self, answer: Answer, status: int, code: str) -> None:
        """POST /oauth/v1/token answers in the shape of RFC 6749, which OAuth libraries expect."""
        assert answer.status == status, f"expected {status} {code}, got {answer}"
        assert (answer.header("Content-Type") or "").split(";")[0].strip() == "application/json", f"{answer}"
        body = answer.json()
        assert set(body) == {"error", "error_description"} and body["error"] == code and body["error_description"], f"expected {code}, got {answer}"
        assert "no-store" in (answer.header("Cache-Control") or ""), f"{answer}"
        assert answer.header("X-Request-Id"), f"{answer}"
        if status == 401:
            assert (answer.header("WWW-Authenticate") or "").startswith("Basic"), f"{answer}"
        self.assert_clean(answer)

    def assert_nothing_passed_on(self) -> None:
        got = [f"{s.name}: {r.method} {r.path}" for s in self.stubs.all for r in s.received]
        assert not got, f"the refused request reached a backend: {got}"


def accepted_until(send, code: str, most: int = 12) -> int:
    """Call until the gateway refuses with `code`; how many calls were answered before that."""
    for done in range(most + 1):
        answer = send()
        if answer.status == 429 and answer.code == code:
            return done
        assert answer.status == 200, f"call {done + 1}: {answer}"
    raise AssertionError(f"never refused with {code} in {most + 1} calls")


def carries(stub: Stub, secret: str) -> list[str]:
    """Where a value turned up in what the stub received: header names, "path" or "body"."""
    found = []
    for r in stub.received:
        found += [k for k, v in r.headers if secret in v]
        found += ["path"] if secret in r.path else []
        found += ["body"] if secret.encode() in r.body else []
    return found


def short_name(model: str) -> str:
    """Vertex AI's OpenAI-compatible endpoint wants `google/gemini-...`; the design writes `gemini-*`."""
    return model.removeprefix("google/")


def new_id() -> str:
    return str(uuid.uuid4())


__all__ = ["EVENT", "SKIP_S", "Answer", "Gateway", "accepted_until", "carries", "chat", "new_id", "short_name", "visible_headers"]
