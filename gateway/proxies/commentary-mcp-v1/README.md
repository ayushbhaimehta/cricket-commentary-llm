# commentary-mcp-v1: the commentary API as a tool for AI agents

An agent connects to `https://HOST/mcp/commentary/v1`, sees one tool, `create_commentary_line`, and calls it with one ball.
Google's managed MCP server speaks the protocol; this proxy only decides who gets in.

```
agent -> commentary-mcp-v1 -> Google's MCP server -> commentary-v1 -> commentary API
         token, tool list      JSON-RPC to REST       token, request and token limits
```

The tool call comes back in through `commentary-v1` with the agent's own token, so one line costs an agent exactly what it
costs any other client. This proxy therefore counts only `tools/list` and `server/discover` (60 a minute each). An app needs
two products: `commentary-mcp` for the tool, and `commentary-free` or `commentary-partner` for the lines.

## Try it locally

From the repository root, run `python gateway/tests/local_trial.py --mcp` with the optional `mcp` dependency and
both local models. The SDK starts a separate stdio server, discovers the tool, calls it and checks the model's
answer against the event. Only the REST proxy runs in the emulator. Google's managed tool discovery, product
filtering, header forwarding and the proxy's discovery quota still require a live evaluation.

## Try the managed proxy

In the private evaluation toolbox, `make_apps.py --mcp` adds an agent key with exactly the `commentary-mcp`
and `commentary-free` products. Pass `--keys /root/gateway-apps.env` to the commands below to use that key.
Without the file, the client reads credentials from the environment.

```bash
export GATEWAY_BASE_URL=https://api.example.com GATEWAY_CLIENT_ID=... GATEWAY_CLIENT_SECRET=...
python gateway/tests/mcp_client.py              # MCP 2025-11-25, with initialize
python gateway/tests/mcp_client.py --stateless  # MCP 2026-07-28, no session
```

For another MCP client, choose "Streamable HTTP", give it the address above and the header `Authorization: Bearer <token>`.
Get the token (30 minutes) with:

```bash
curl -u "$GATEWAY_CLIENT_ID:$GATEWAY_CLIENT_SECRET" -d grant_type=client_credentials "$GATEWAY_BASE_URL/oauth/v1/token"
```

Good to know:

- When `commentary-v1` refuses a call (over quota, bad event), the agent gets HTTP 200 with `isError: true` and the gateway's
  error as text. `Retry-After` does not reach it. That is how Apigee's MCP server reports every failed call.
- The tool's input schema comes from `gateway/openapi/commentary.yaml`. Apigee may put the event under a wrapper name, so read
  the schema from `tools/list` instead of assuming it.
- There is no CORS policy: agents call this from a server, not from a browser page.
- Clients that sign in by themselves from the 401 answer are not supported: `oauth-v1` has no metadata document and no user
  sign-in. Give the client a token.

## Before deploying

Apigee runtime 1-18-0-apigee-8 or later (needed for a base path other than `/mcp`), a Comprehensive environment, and API hub
with this project attached. Apigee hybrid allows only `/mcp`. In the OpenAPI file, the host in `servers` must be the host name
of the environment group. After "deployed", the path can answer 404 for a few minutes: use `--wait 300`.

## Not tested

Everything on Google's side needs a Google Cloud organisation: the managed MCP server does not exist in the Apigee emulator.
So these come from the documentation and have not been seen working here: importing this bundle, the tool built from the OpenAPI
file, hiding of tools that a product does not include, the agent's token reaching `commentary-v1`, and the sign-in metadata.
`mcp_client.py` was run against a small stand-in server only.
