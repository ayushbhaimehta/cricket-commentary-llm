"""Stand-ins for the backends, so a test can decide how a backend behaves and see what reached it.

    commentary-api  127.0.0.1:18081   POST /v1/commentary, GET /health
    own-llm         127.0.0.1:18082   POST .../chat/completions
    vertex-ai       127.0.0.1:18083   POST .../chat/completions
    backup-llm      127.0.0.1:18084   POST .../chat/completions   (used instead of vertex-ai with build.py local --own-backup)

Standard library only. They listen on the loopback address, so nothing on the local network can reach them. The gateway's container
still can: on Docker Desktop (Windows and Mac) host.docker.internal leads to the host's own localhost. On Linux it leads to the
Docker bridge instead, so there they listen on the bridge's address, which other machines cannot reach either (`bind_address`).

    python gateway/tests/stubs.py        run them all by hand, normal answers, one printed line per request
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

PORTS = {"commentary-api": 18081, "own-llm": 18082, "vertex-ai": 18083, "backup-llm": 18084}
MODES = ("normal", "slow", "hang", "error", "not_json", "wrong_json")
LINE = "Driven through the covers for four."
# A stub's error answer carries this text, so a test can tell whether the gateway passed a backend's words on.
BACKEND_SECRET = "stub-internal-detail-do-not-pass-on"


@dataclass
class Received:
    method: str
    path: str
    headers: list[tuple[str, str]]
    body: bytes
    at: float

    def header(self, name: str) -> Optional[str]:
        return next((v for k, v in self.headers if k.lower() == name.lower()), None)

    def json(self) -> Any:
        return json.loads(self.body)


@dataclass
class Behaviour:
    mode: str = "normal"
    status: int = 200  # for mode "error"
    message: Optional[str] = None  # for mode "error"; None = a text that must not reach a client, with the stub's address in it
    delay_s: float = 0.0  # for mode "slow"
    prompt_tokens: int = 140
    completion_tokens: int = 40
    model: Optional[str] = None  # None = the stub's own default
    route: str = "own"  # commentary-api only: the X-LLM-Route it reports
    guardrail: str = "pass"  # commentary-api only
    health: str = "ok"  # commentary-api only: "ok" or "degraded"
    text: str = LINE
    extra_headers: dict[str, str] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets two programs hold one port at the same time, and requests go to either of them.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 128

    def __init__(self, *args: Any):
        self.open_sockets: set[socket.socket] = set()
        super().__init__(*args)

    def process_request(self, request, client_address):
        self.open_sockets.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        self.open_sockets.discard(request)
        super().shutdown_request(request)

    def drop_connections(self) -> None:
        """Without this a kept-alive connection would still be answered after the port is closed."""
        for sock in list(self.open_sockets):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def handle_error(self, request, client_address):  # a gateway that gives up on a hanging stub is expected here
        pass


class Stub:
    def __init__(self, name: str, port: Optional[int] = None, host: Optional[str] = None, verbose: bool = False):
        self.name = name
        self.port = PORTS[name] if port is None else port
        self.host = host or bind_address()
        self.verbose = verbose
        self.behaviour = Behaviour()
        self._received: list[Received] = []
        self._lock = threading.Lock()
        self._release = threading.Event()  # lets hanging requests go when the behaviour changes
        self._server: Optional[_Server] = None

    # life cycle -------------------------------------------------------------------------------------------------------------------

    def start(self) -> "Stub":
        if self._server is None:
            self._server = _Server((self.host, self.port), self._handler())
            self.port = self._server.server_address[1]
            threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, name=f"stub-{self.name}", daemon=True).start()
        return self

    def stop(self) -> None:
        """Close the port: from now on a connection is refused."""
        self._release.set()
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()
            server.drop_connections()

    refuse = stop

    def __enter__(self) -> "Stub":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()

    @property
    def listening(self) -> bool:
        return self._server is not None

    # what a test uses -------------------------------------------------------------------------------------------------------------

    def set(self, **changes: Any) -> None:
        """New behaviour from the defaults, e.g. set(mode="error", status=503). The port is opened again if it was closed."""
        behaviour = Behaviour(**changes)
        if behaviour.mode not in MODES:
            raise ValueError(f"unknown mode {behaviour.mode!r}, one of {MODES}")
        self._release.set()
        self._release = threading.Event()
        self.behaviour = behaviour
        self.start()

    def reset(self) -> None:
        self.set()
        with self._lock:
            self._received.clear()

    @property
    def received(self) -> list[Received]:
        with self._lock:
            return list(self._received)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._received)

    @property
    def last(self) -> Received:
        received = self.received
        if not received:
            raise AssertionError(f"nothing reached the {self.name} stub")
        return received[-1]

    # answers ----------------------------------------------------------------------------------------------------------------------

    def _handler(stub) -> type[BaseHTTPRequestHandler]:  # noqa: N805 - `self` is the request handler below
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = f"stub-{stub.name}"
            sys_version = ""
            timeout = 150

            def _handle(self) -> None:
                body = self._read_body()
                request = Received(self.command, self.path, list(self.headers.items()), body, time.time())
                with stub._lock:
                    stub._received.append(request)
                if stub.verbose:
                    print(f"{stub.name}: {self.command} {self.path} {len(body)} bytes", flush=True)
                behaviour, release = stub.behaviour, stub._release
                if behaviour.mode == "slow":
                    release.wait(behaviour.delay_s)
                elif behaviour.mode == "hang":
                    release.wait(140)
                    self.close_connection = True
                    return
                status, headers, payload = stub.answer(request, behaviour)
                self.send_response(status)
                for key, value in {**headers, **behaviour.extra_headers}.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)

            def _read_body(self) -> bytes:
                if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                    chunks = []
                    while size := int(self.rfile.readline().split(b";")[0].strip() or b"0", 16):
                        chunks.append(self.rfile.read(size))
                        self.rfile.readline()
                    while self.rfile.readline().strip():  # trailers
                        pass
                    return b"".join(chunks)
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = _handle

            def log_message(self, *args: Any) -> None:
                pass

        return Handler

    def answer(self, request: Received, b: Behaviour) -> tuple[int, dict[str, str], bytes]:
        as_json = {"Content-Type": "application/json"}
        if b.mode == "error":
            text = b.message or f"{BACKEND_SECRET} {self.name} at {self.host}:{self.port}"
            return b.status, as_json, json.dumps({"detail": text, "error": {"message": text, "type": "stub", "code": b.status}}).encode()
        if b.mode == "not_json":
            return 200, {"Content-Type": "text/html"}, f"<html><body>{BACKEND_SECRET}</body></html>".encode()
        if b.mode == "wrong_json":
            return 200, as_json, b'{"unexpected": true}'
        if self.name == "commentary-api":
            return self._commentary(request, b, as_json)
        return self._completion(request, b, as_json)

    def _commentary(self, request: Received, b: Behaviour, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        path = request.path.split("?")[0]
        if request.method == "GET" and path == "/health":
            # more than a client may see: the gateway reduces this to the status
            health = {"status": b.health, "model": "qwen3-4b", "backend": "openai", "backend_reachable": b.health == "ok"}
            return 200, headers, json.dumps(health).encode()
        if request.method != "POST" or path != "/v1/commentary":
            return 404, headers, b'{"detail": "Not Found"}'
        model = b.model or "cricket-commentary"
        headers |= {
            "X-Guardrail": b.guardrail,
            "X-Backend": "openai",  # the application really sends this one, and a client has no use for it
            "X-LLM-Prompt-Tokens": str(b.prompt_tokens),
            "X-LLM-Completion-Tokens": str(b.completion_tokens),
            "X-LLM-Total-Tokens": str(b.total_tokens),
            "X-LLM-Model": model,
            "X-LLM-Route": b.route,
        }
        return 200, headers, json.dumps({"text": b.text, "latency_ms": 12, "model": model}, ensure_ascii=False).encode()

    def _completion(self, request: Received, b: Behaviour, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if request.method != "POST" or not request.path.split("?")[0].endswith("/chat/completions"):
            return 404, headers, b'{"error": {"message": "Not Found", "code": 404}}'
        model = b.model or {"own-llm": "cricket-commentary", "backup-llm": "backup-model"}.get(self.name, "google/gemini-stub-answer")
        return 200, headers, json.dumps({
            "id": "chatcmpl-stub", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": LINE}}],
            "usage": {"prompt_tokens": b.prompt_tokens, "completion_tokens": b.completion_tokens, "total_tokens": b.total_tokens},
        }).encode()


class Stubs:
    """All of them, started and stopped together."""

    def __init__(self, ports: Optional[dict[str, int]] = None, host: Optional[str] = None, verbose: bool = False):
        ports = ports or PORTS
        self.api, self.own, self.vertex, self.backup = (Stub(name, ports[name], host, verbose) for name in PORTS)
        self.all = (self.api, self.own, self.vertex, self.backup)

    def __enter__(self) -> "Stubs":
        try:
            for stub in self.all:
                stub.start()
        except OSError:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_: Any) -> None:
        for stub in self.all:
            stub.stop()

    def reset(self) -> None:
        for stub in self.all:
            stub.reset()

    @property
    def total(self) -> int:
        return sum(stub.count for stub in self.all)


def bind_address() -> str:
    """Reachable from the container and from this computer, not from the network."""
    if chosen := os.environ.get("GATEWAY_STUB_HOST"):
        return chosen
    if not sys.platform.startswith("linux"):
        return "127.0.0.1"
    try:  # Docker Engine on Linux: the bridge's own address on this machine
        out = subprocess.run(
            ["docker", "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        socket.inet_aton(out)
        return out
    except (OSError, subprocess.SubprocessError):
        return "127.0.0.1"


def main() -> None:
    with Stubs(verbose=True) as stubs:
        for stub in stubs.all:
            print(f"{stub.name} on {stub.host}:{stub.port}", flush=True)
        print("Ctrl+C stops them.", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
