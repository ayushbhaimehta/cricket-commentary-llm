"""Try the deployed MCP server (commentary-mcp-v1) the way an AI agent would.

It checks that a call without a token is refused, signs in at oauth-v1, opens an MCP session, lists the tools, calls
create_commentary_line for one ball and prints the answer. Standard library only.

    GATEWAY_BASE_URL       https://api.example.com   (host name of the environment group, no path)
    GATEWAY_CLIENT_ID      key of an app that has commentary-mcp AND commentary-free or commentary-partner
    GATEWAY_CLIENT_SECRET  its secret

    python gateway/tests/mcp_client.py                  # MCP 2025-11-25: initialize, tools/list, tools/call
    python gateway/tests/mcp_client.py --stateless      # MCP 2026-07-28: server/discover, tools/list, tools/call
    python gateway/tests/mcp_client.py --wait 300       # right after a deployment the path answers 404 for some minutes

Exit code: 0 everything worked, 1 a step failed, 2 a setting is missing.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

TOKEN_PATH = "/oauth/v1/token"
MCP_PATH = "/mcp/commentary/v1"
TOOL = "create_commentary_line"
SCOPE = "commentary.write"
# Versions that Apigee lists as supported. 2026-07-28 has no session: every request carries its own details.
SESSION_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
STATELESS_VERSION = "2026-07-28"
CLIENT_INFO = {"name": "commentary-mcp-check", "version": "1.0.0"}

# Invented teams and players, so nothing real ends up in a log.
SAMPLE_EVENT = {
    "match_context": {
        "batting_team": "Example Town", "bowling_team": "Sample City", "over": "12.3", "score": "98/3",
        "batter": "A Batter", "bowler": "B Bowler",
    },
    "delivery": {"speed_kmh": 138, "line": "outside off", "length": "full", "shot": "cover drive", "outcome": "4"},
}


class CheckFailed(Exception):
    """A step did not give the answer it should."""


class NotFound(CheckFailed):
    """HTTP 404: wrong address, or Google has not finished setting up the MCP server."""


def until_found(step, give_up: float):
    """Repeat a step while it ends in 404. Both sides need this after a deployment: the proxy may already refuse a call without a
    token while Google's MCP server behind it still answers 404."""
    while True:
        try:
            return step()
        except NotFound:
            left = give_up - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(5.0, max(0.1, left)))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never carry the secret or the token to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], str]:
    """POST and return (status, headers in lower case, text). HTTP errors are returned, not raised."""
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with OPENER.open(request, timeout=timeout) as answer:
            status, got, raw = answer.status, answer.headers, answer.read()
    except urllib.error.HTTPError as error:
        with error:
            status, got, raw = error.code, error.headers, error.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        raise CheckFailed(f"cannot reach {url}: {getattr(error, 'reason', error)}") from None
    return status, {k.lower(): v for k, v in got.items()}, raw.decode("utf-8", "replace")


def sign_in(base_url: str, client_id: str, secret: str, timeout: float) -> str:
    basic = base64.b64encode(f"{client_id}:{secret}".encode()).decode()
    form = urllib.parse.urlencode({"grant_type": "client_credentials", "scope": SCOPE}).encode()
    headers = {"Authorization": f"Basic {basic}", "Content-Type": "application/x-www-form-urlencoded"}
    status, _, text = post(base_url + TOKEN_PATH, form, headers, timeout)
    if status != 200:
        raise CheckFailed(f"sign-in: HTTP {status}")
    try:
        return json.loads(text)["access_token"]
    except (ValueError, KeyError, TypeError):
        raise CheckFailed("sign-in: HTTP 200, but no access_token in the answer") from None


def read_message(content_type: str, text: str, request_id: int) -> dict:
    """The server may answer with one JSON object or with an event stream; find the reply to our request."""
    if content_type.startswith("text/event-stream"):
        blocks = text.replace("\r\n", "\n").split("\n\n")
        data = ["\n".join(ln[5:].strip() for ln in b.split("\n") if ln.startswith("data:")) for b in blocks]
        candidates = [d for d in data if d]
    else:
        candidates = [text]
    for candidate in candidates:
        try:
            message = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(message, dict) and message.get("id") == request_id and ("result" in message or "error" in message):
            return message
    raise CheckFailed(f"no JSON-RPC reply to request {request_id} in: {text[:300]!r}")


class McpClient:
    def __init__(self, url: str, token: str, stateless: bool, timeout: float):
        self.url, self.token, self.stateless, self.timeout = url, token, stateless, timeout
        self.version = STATELESS_VERSION if stateless else None  # with a session: known after initialize
        self.session_id: str | None = None
        self.last_id = 0

    def send(self, method: str, params: dict | None = None, notification: bool = False) -> dict | None:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-Request-Id": str(uuid.uuid4()),
        }
        params = dict(params or {})
        if self.version:
            headers["MCP-Protocol-Version"] = self.version
        if self.stateless:
            headers["Mcp-Method"] = method
            if method == "tools/call":
                headers["Mcp-Name"] = params["name"]
            params["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": STATELESS_VERSION,
                "io.modelcontextprotocol/clientCapabilities": {},
                "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            }
        elif self.session_id:
            headers["MCP-Session-Id"] = self.session_id
        body: dict = {"jsonrpc": "2.0", "method": method}
        if params:
            body["params"] = params
        if not notification:
            self.last_id += 1
            body["id"] = self.last_id
        status, got, text = post(self.url, json.dumps(body).encode(), headers, self.timeout)
        if not 200 <= status < 300:
            raise (NotFound if status == 404 else CheckFailed)(f"{method}: HTTP {status}: {text[:300]}")
        if notification:
            return None
        message = read_message(got.get("content-type", "").lower(), text, self.last_id)
        if "error" in message:
            raise CheckFailed(f"{method}: JSON-RPC error {json.dumps(message['error'])[:300]}")
        if method == "initialize":
            self.session_id = got.get("mcp-session-id")
        return message["result"]

    def open(self) -> str:
        if self.stateless:
            offered = self.send("server/discover").get("supportedVersions", [])
            if STATELESS_VERSION not in offered:
                raise CheckFailed(f"the server offers {offered}, not {STATELESS_VERSION}")
            return STATELESS_VERSION
        wanted = {"protocolVersion": SESSION_VERSIONS[0], "capabilities": {}, "clientInfo": CLIENT_INFO}
        version = self.send("initialize", wanted).get("protocolVersion")
        if version not in SESSION_VERSIONS:
            raise CheckFailed(f"the server chose protocol version {version!r}, which this client does not know")
        self.version = version
        self.send("notifications/initialized", notification=True)
        return version

    def tools(self) -> list[dict]:
        found, cursor = [], None
        while True:
            page = self.send("tools/list", {"cursor": cursor} if cursor else {})
            found += page.get("tools", [])
            cursor = page.get("nextCursor")
            if not cursor:
                return found


def shape_arguments(schema: dict, event: dict) -> dict:
    """Fit the event to the tool's own schema.

    Apigee builds that schema from the OpenAPI file. It may offer the fields of the request body directly, or put the
    whole body under one name of its choosing, so the name is read from the schema and never assumed.
    """
    fields = schema.get("properties", {})
    if all(key in fields for key in event):
        return event
    required = schema.get("required") or list(fields)
    wrappers = [n for n in required if n not in event and fields.get(n, {}).get("type", "object") == "object"]
    if len(wrappers) == 1:
        return {wrappers[0]: event}
    raise CheckFailed(f"cannot fit the event to the tool's input schema; its fields are {sorted(fields)}")


def check_refused_without_token(url: str, timeout: float) -> None:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode()
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    status, _, text = post(url, body, headers, timeout)
    if status != 401:
        problem = f"a call without a token must give HTTP 401, but gave {status}: {text[:300]}"
        raise (NotFound if status == 404 else CheckFailed)(problem)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Try the deployed commentary MCP server.")
    parser.add_argument("--keys", type=Path, help="private file written by make_apps.py --mcp")
    parser.add_argument("--stateless", action="store_true", help=f"use MCP {STATELESS_VERSION} (no session)")
    parser.add_argument("--event", help="JSON file with one event; default: an invented ball")
    parser.add_argument("--timeout", type=float, default=90.0, help="seconds per request")
    parser.add_argument("--wait", type=float, default=0.0, help="keep trying this many seconds while the path gives 404")
    args = parser.parse_args(argv)

    names = ("GATEWAY_BASE_URL", "GATEWAY_CLIENT_ID", "GATEWAY_CLIENT_SECRET")
    source = os.environ
    if args.keys:
        names = ("GATEWAY_BASE_URL", "MCP_ID", "MCP_SECRET")
        try:
            rows = (s.partition("=") for s in args.keys.read_text(encoding="utf-8").splitlines())
            source = {name: value for name, sep, value in rows if sep and name in names}
        except OSError:
            parser.error("Cannot read the private MCP keys file")
    base_url, client_id, secret = (source.get(n, "").strip() for n in names)
    missing = [n for n, v in zip(names, (base_url, client_id, secret)) if not v]
    if missing:
        print("set " + ", ".join(missing), file=sys.stderr)
        return 2
    base_url = base_url.rstrip("/")
    parts = urllib.parse.urlsplit(base_url)
    local = not args.keys and parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")
    if (not local and parts.scheme != "https") or not parts.hostname or parts.username is not None or parts.path or parts.query or parts.fragment:
        print("GATEWAY_BASE_URL must be a bare HTTPS origin (HTTP allowed for local test credentials)", file=sys.stderr)
        return 2

    try:
        event = SAMPLE_EVENT
        if args.event:
            with open(args.event, encoding="utf-8") as handle:
                event = json.load(handle)
        url = base_url + MCP_PATH
        give_up = time.monotonic() + args.wait
        until_found(lambda: check_refused_without_token(url, args.timeout), give_up)
        print("no token       refused with 401")
        client = McpClient(url, sign_in(base_url, client_id, secret, args.timeout), args.stateless, args.timeout)
        print("sign-in        ok")
        print(f"MCP version    {until_found(client.open, give_up)}")
        tools = client.tools()
        print(f"tools          {', '.join(t.get('name', '?') for t in tools) or 'none'}")
        tool = next((t for t in tools if t.get("name") == TOOL), None)
        if tool is None:
            raise CheckFailed(f"{TOOL} is not offered: does the app have the product commentary-mcp?")
        result = client.send("tools/call", {"name": TOOL, "arguments": shape_arguments(tool.get("inputSchema", {}), event)})
        text = "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        # A refusal by commentary-v1 (over quota, not allowed) arrives as HTTP 200 with isError, not as 4xx.
        if result.get("isError"):
            raise CheckFailed(f"{TOOL} failed: {text[:500]}")
        print(f"answer         {text}")
    except (CheckFailed, OSError, ValueError) as error:
        print(f"FAILED         {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
