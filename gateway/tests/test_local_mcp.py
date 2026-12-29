"""Checks for the optional local MCP SDK, independent of managed Apigee MCP."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
import httpx  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from client import EVENT  # noqa: E402
from local_mcp import BASE, server  # noqa: E402
from stdio_check import TOOL  # noqa: E402


def invoke(handler, data=EVENT):
    app = server("local-test", "disposable", transport=httpx.MockTransport(handler))
    return asyncio.run(app.call_tool(TOOL, data))


def test_tool_signs_in_and_posts_one_ball():
    calls = []

    def reply(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            assert request.headers["Authorization"].startswith("Basic ")
            assert b"scope=commentary.write" in request.content
            return httpx.Response(200, json={"access_token": "test-only"})
        assert request.headers["Authorization"] == "Bearer test-only"
        assert json.loads(request.content) == EVENT
        return httpx.Response(200, headers={"X-Guardrail": "pass", "X-Internal": "sensitive"},
                              json={"text": "Four!", "latency_ms": 123, "model": "test-model", "private": "sensitive"})

    _, result = invoke(reply)
    assert calls == [BASE + "/oauth/v1/token", BASE + "/commentary/v1/lines"]
    assert result == {"text": "Four!", "latency_ms": 123, "model": "test-model", "guardrail": "pass"}


@pytest.mark.parametrize("status", [302, 401, 403, 429, 503])
def test_tool_refuses_redirects_and_hides_error_bodies(status):
    calls = []

    def reply(request):
        calls.append(str(request.url))
        if status in (403, 429, 503) and len(calls) == 1:
            return httpx.Response(200, json={"access_token": "test-only"})
        return httpx.Response(status, headers={"Location": "https://example.invalid"}, text="sensitive")

    with pytest.raises(ToolError, match=f"HTTP {status}") as exc:
        invoke(reply)
    assert all(url.startswith(BASE + "/") for url in calls)
    assert len(calls) == (1 if status in (302, 401) else 2)
    assert not any(s in str(exc.value) for s in ("disposable", "sensitive", "test-only"))


def test_bad_ball_never_reaches_gateway():
    with pytest.raises(ToolError):
        invoke(lambda request: pytest.fail("unexpected gateway call"), {"match_context": {}, "delivery": {}})
