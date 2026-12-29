# API gateway: shared design

The contract every part of `gateway/`, `infra/terraform/` and the CI follows. Names here are fixed: change them here first.

## The split

| Apigee decides | The application decides |
|---|---|
| who may call, how often, how many tokens, which model, what is logged | whether the line is right (fact check, one retry, template line), the prompt, the event schema |

## The two gateways in the path

```
client or AI agent
   |  OAuth 2.0 client credentials -> JWT access token
   v
[Apigee] commentary-v1  /commentary/v1     per-client limits: requests and tokens
   |  Google ID token (only Apigee's service account may invoke)
   v
commentary API (Cloud Run)                 schema, prompt, fact check, retry, template line
   |  API key of the service itself, sent as "Authorization: Bearer <key>"
   v
[Apigee] llm-v1  /llm/v1                   prompt size limit, service token budget, routing, failover
   |-- own model: fine-tuned Qwen3-4B on llama.cpp (Cloud Run), Google ID token
   '-- backup: Gemini on Vertex AI with a Google access token, or base Qwen on Cloud Run with a Google ID token
```

Why two. The client's limit must be enforced at the front door: if it were enforced only at `llm-v1`, the application
would turn the 429 into a template line and the client would never learn it is over quota. `llm-v1` protects the models
from the services that call them, whichever service that is.

## Proxies

| Name | Base path | Operations |
|---|---|---|
| `oauth-v1` | `/oauth/v1` | `POST /token` (client_credentials, client id and secret in HTTP Basic) |
| `commentary-v1` | `/commentary/v1` | `POST /lines` -> backend `POST /v1/commentary`; `GET /health` -> backend `GET /health` (no token needed, body reduced to status) |
| `llm-v1` | `/llm/v1` | `POST /chat/completions`, `GET /models` (OpenAI-compatible) |
| `commentary-mcp-v1` | `/mcp/commentary/v1` | MCP Discovery proxy: tool `create_commentary_line` = `POST /commentary/v1/lines` |

Any other path or verb: 404 / 405 from the gateway, never passed on.

Shared flows: `sf-request-id-v1` (keep a well-formed inbound `X-Request-Id`, else create one), `sf-errors-v1` (one error
shape), `sf-log-v1` (Cloud Logging, metadata only: never prompts, lines, player names, tokens or keys).

## Access tokens

- `OAuthV2` with `GenerateJWTAccessToken` / `VerifyJWTAccessToken`, RS256, 30 minutes.
- Apigee's OAuth grant omits the audience. `GenerateJWT` signs a bearer containing that grant, with issuer
  `urn:cricket:oauth:v1` and audience `urn:cricket:commentary:v1`. The REST and MCP paths serve this same API.
  Both run `VerifyJWT` before OAuth checks the embedded grant, product and scope. The subject and client ID must
  match the grant's client. The shorter remaining lifetime applies. The grant alone cannot open either path.
  Keep the environment signing key exclusive to this gateway, since the grant is readable by the client.
- Keys: environment KVM `gateway-keys`, entries `jwt-private-key`, `jwt-public-key`. Never in the repo. The local
  tests generate a throwaway pair at run time.
- Scopes: `commentary.write` (POST /lines).
- A token cannot be revoked during its 30 minutes. Apigee keeps the keys up to 5 minutes, and there is one key pair at a time: after a
  key change clients have to fetch a new token.

## API products

| Product | Proxy | Requests | Tokens |
|---|---|---|---|
| `commentary-free` | commentary-v1 | 10 / minute | 20,000 / day (about 110 lines) |
| `commentary-partner` | commentary-v1 | 300 / minute | 1,000,000 / day |
| `llm-internal` | llm-v1 | 3,000 / minute | 5,000,000 / day |

- `llm-internal` allows at least twice what all clients may send together, because the application may ask the model twice for one
  ball. Its token budget is the ceiling for everybody: five partners at their full plan use it up. Raise it with the number of clients.
- `commentary-free` and `llm-internal` keys are approved by hand: limits are counted per key, so automatic approval would let one
  developer collect allowances.
- A product without limits is limited, not unlimited: 5 requests a minute and 1,000 tokens a day.
- Limits per calling address, before any key or token is looked at: `/lines` and the MCP path 50 per second, `/llm` 100, `/token` and
  `/health` 10. Agents may all arrive from Google's own addresses and then share one limit.

A normal request is about 140 prompt + 40 output = 180 tokens. Limits live in the product, not in the policy, as product-level
`quota*` and `llmQuota*` fields. Not per model: after a failover the answer names another model and would count somewhere else.
Which models a service may ask for is the product attribute `llm-models` (exact names, comma separated).
`llm-internal` also needs an `llmOperationGroup` whose `llmTokenQuota` repeats the same limit: after VerifyAPIKey, LLMTokenQuota refuses every call
without one (measured). A prompt may have about 1,000 tokens; `PromptTokenLimit` is set to 10,000 per minute for that, because it lets
through a tenth of its rate at once (measured in the emulator).

## Token counting

The application adds these response headers; `commentary-v1` counts from them and removes them before answering the client:

`X-LLM-Prompt-Tokens`, `X-LLM-Completion-Tokens`, `X-LLM-Total-Tokens` (summed over the retry), `X-LLM-Model`, `X-LLM-Route`.

`llm-v1` counts from the model's own answer, `$.usage.total_tokens`. Both proxies count under one fixed model name, so tokens of the
backup model come out of the same budget; the model that really answered goes to the log.
Clients see `X-Request-Id`, `X-Guardrail`, and on a 429 `Retry-After`. Other headers of the backend are removed by an allow-list.

## Routing in `llm-v1`

- `model: cricket-commentary` -> own model. `model: gemini-*` -> Vertex AI, only if the product allows that model.
- Failover: own model answers 5xx, 408 or 429 (Cloud Run has no free instance), sends something that is not a chat completion, times
  out or cannot be reached -> the same request goes once to Gemini.
- The own model is then skipped for 30 seconds (a cache flag per environment, so callers do not all wait): at once after a 5xx, no
  connection or an unusable answer, after the second timeout within 30 seconds, and never for 408 or 429. One slow ball must not
  move everybody to the backup.
- An answer of the own model is unusable without a believable `usage.total_tokens`: a whole number from 1 to 1,024 (its slot size).
- 400, 413 and 422 from the own model are the caller's mistake: 400 `invalid_request`, no failover. 401, 403 and 404 mean the
  gateway itself is set up wrongly: 502 `upstream_error`, no failover, so the mistake is not hidden. The same goes for a missing
  audience. A failed Google sign-in cannot be told from an unreachable model (measured: Apigee gives no reason once
  `continueOnError` is set), so it does fail over: after a deployment the first answer must say `X-LLM-Route: own`, and a steady
  `vertex-failover` in the log means something is broken.
- Time budget: own model 3 s connect + 15 s answer, then Gemini 2 s + 8 s. Together 28 s, inside the application's 30 s.
  `commentary-v1` waits longer than 60 s, because the application may ask the model twice.
- The request is rebuilt from an allow-list: `model`, `messages` (string content only), `max_tokens`, `temperature`, `stop`, `seed`.
  `max_completion_tokens` is read as `max_tokens`. Everything else that changes cost or meaning is refused by name with a 400.
- `cricket-commentary` allows at most 150 `max_tokens` (a longer answer would time out), `gemini-*` 1,024.
  `reasoning_effort` is set by the gateway only.
- Spike arrest per key: 60 per second for chat, 10 for `/models`, counted apart, so health checks cannot starve chat.
- Backup model: `gemini-3.5-flash-lite` with the least thinking, because thinking tokens count against `max_tokens`.
- Response header `X-LLM-Route`: `own`, `vertex` (asked for) or `vertex-failover`.
- Without Gemini, the backup can be a second model of our own: the KVM entries `backup-llm-audience` (`none` = Gemini) and
  `backup-llm-model` choose it, and the target server is `backup-llm`. The rules above stay the same, with `X-LLM-Route`:
  `backup-failover`, 3 s to connect and up to 20 s for the answer. Together at most 29 s, inside the application's 30 s.
  No product may ask for Gemini by name then: `build.py bundle --free-trial` takes it out of `llm-models`
  and adds two demo products with small limits.
- The application still fact-checks a failover line, and must report the model that really wrote it.

## Errors made by the gateway

```json
{"error": {"code": "token_quota_exceeded", "message": "...", "request_id": "..."}}
```

| Status | code |
|---|---|
| 400 | `invalid_request` (schema), `prompt_too_large` |
| 401 | `invalid_token`, `invalid_client`, `invalid_api_key` |
| 403 | `insufficient_scope`, `not_allowed_for_product` |
| 404 / 405 | `not_found` / `method_not_allowed` |
| 429 | `rate_limited` (spike arrest), `request_quota_exceeded`, `token_quota_exceeded`, with `Retry-After` |
| 502 / 503 / 504 | `upstream_error` / `upstream_unavailable` / `upstream_timeout` |

No stack traces, policy names or backend addresses in any answer.

`POST /oauth/v1/token` is the one exception: OAuth libraries expect the RFC 6749 shape there,
`{"error": "invalid_client", "error_description": "..."}` (also `invalid_request`, `unsupported_grant_type`, `invalid_scope`), with
`Cache-Control: no-store` on every answer and `WWW-Authenticate: Basic` on a 401. The request id is in the `X-Request-Id` header.
A 429 or 5xx there uses the same shape with `temporarily_unavailable` or `server_error`.

A body that is too large, not JSON or has unknown query parameters is 400 `invalid_request`. Faults of the gateway itself are 502
`upstream_error`; the log has the cause. An answer that failed is not charged to the client, but its tokens are logged.

## Configuration names

- Environments: `test`, `prod` (a trial organisation has exactly two).
- Target servers: `commentary-api`, `own-llm`, `vertex-ai`, `backup-llm`.
- Environment KVM `gateway-config`: `gcp-project`, `vertex-location`, `vertex-model`, `commentary-api-audience`, `own-llm-audience`,
  `backup-llm-audience`, `backup-llm-model`.
- Service accounts: `apigee-runtime` (invokes both Cloud Run services, calls Vertex AI, writes logs), `commentary-api`,
  `commentary-llm`, `gateway-deployer` (CI, through Workload Identity Federation, no key files).
- Cloud Run services: `commentary-api`, `commentary-llm` and, without Gemini, `commentary-llm-backup`; IAM-protected, no public invoker.

## Left out on purpose

- **Semantic caching:** two balls can differ only in four or six runs, so a near match can return a wrong fact. Measured in
  `reports/semantic_cache/`, not deployed.
- **Streaming:** a line is about 40 tokens and is fact-checked whole before anyone sees it.
- **Model Armor:** the input is a closed schema with short fields, not free text.

## Where things live

```
gateway/proxies/<name>/apiproxy/        gateway/sharedflows/<name>/sharedflowbundle/
gateway/products/*.json                 gateway/openapi/commentary.yaml   (3.0.3, generated; the build tool makes the cut-down
                                                                          copies that OASValidation and MCP accept)
gateway/tools/                          build, lint, local bundle, deploy
gateway/tests/                          stub backends and tests against the Apigee emulator
infra/terraform/                        .github/workflows/
scripts/export_openapi.py               scripts/semantic_cache_test.py
```

The emulator has no Google identity, so `gateway/tools` makes a local copy of the bundles without the Google sign-in and Cloud
Logging parts and with local target servers. What that leaves untested is listed in `gateway/README.md`.
