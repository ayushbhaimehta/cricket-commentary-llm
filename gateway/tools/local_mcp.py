"""A local MCP stdio server for one agent. Only the loopback emulator receives credentials."""

import os
import sys
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from commentary.schema import CommentaryResponse, Delivery, MatchContext  # noqa: E402

BASE = "http://127.0.0.1:8998"


class Line(CommentaryResponse):
    guardrail: str


def server(client_id: str, secret: str, *, transport=None) -> FastMCP:
    if not client_id or not secret:
        raise ValueError("The local gateway app needs a client ID and secret")
    mcp = FastMCP("Cricket commentary", log_level="WARNING")

    @mcp.tool()
    def create_commentary_line(match_context: MatchContext, delivery: Delivery) -> Line:
        """Write one English line for one cricket ball. Supply the score and over before the delivery."""
        # One short-lived client per call. No cookies or reusable credentials pass to the MCP client.
        try:
            with httpx.Client(base_url=BASE, timeout=90, transport=transport, trust_env=False, follow_redirects=False) as api:
                token = api.post("/oauth/v1/token", auth=(client_id, secret),
                                 data={"grant_type": "client_credentials", "scope": "commentary.write"})
                token.raise_for_status()
                bearer = token.json()["access_token"]
                response = api.post("/commentary/v1/lines", headers={"Authorization": f"Bearer {bearer}"},
                                    json={"match_context": match_context.model_dump(mode="json", exclude_none=True),
                                          "delivery": delivery.model_dump(mode="json", exclude_none=True)})
                response.raise_for_status()
                body = CommentaryResponse.model_validate(response.json())
                return Line(**body.model_dump(), guardrail=response.headers["X-Guardrail"])
        except httpx.HTTPStatusError as error:
            raise ValueError(f"Gateway returned HTTP {error.response.status_code}") from None
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            raise ValueError("The local gateway is unavailable or returned an invalid response") from None

    return mcp


if __name__ == "__main__":
    server(os.getenv("GATEWAY_CLIENT_ID", ""), os.getenv("GATEWAY_CLIENT_SECRET", "")).run(transport="stdio")
