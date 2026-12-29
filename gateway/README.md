# API gateway (Apigee X)

Two gateways in one: a front door for clients of the commentary API, and an LLM gateway directly in front of the models.
Apigee decides who may call, how much and which model. The application still decides whether a line is right.

```
client or AI agent
   |  OAuth 2.0 client credentials -> JWT access token
   v
commentary-v1   sign-in, schema check, requests and tokens per client
   v
commentary API  prompt, fact check, retry, template line
   |  its own API key
   v
llm-v1          prompt size, token budget, routing, failover
   |-- own model: fine-tuned Qwen3-4B
   '-- backup: base Qwen3-4B in trial mode, Gemini on Vertex AI in standard mode
```

| Part | What it does |
|---|---|
| [`proxies/oauth-v1`](proxies/oauth-v1) | issues access tokens (RS256, 30 minutes) |
| [`proxies/commentary-v1`](proxies/commentary-v1) | front door: `VerifyJWTAccessToken`, `OASValidation`, `Quota`, `LLMTokenQuota` |
| [`proxies/llm-v1`](proxies/llm-v1) | OpenAI-compatible LLM gateway: `PromptTokenLimit`, `LLMTokenQuota`, routing, failover |
| [`proxies/commentary-mcp-v1`](proxies/commentary-mcp-v1/README.md) | the API as an MCP tool for AI agents |
| [`products`](products) | plans: free, partner, internal services, MCP |
| [`tools`](tools), [`tests`](tests) | checks, bundles, deployment with rollback; tests against Google's emulator |
| [`../infra/terraform`](../infra/terraform/README.md) | the Google Cloud platform, its cost and the steps |

Why it is built this way, and every name and limit: [`DESIGN.md`](DESIGN.md).

## Two-model demo without a cloud account

From the repository root, use the project Python environment and run `python gateway/tests/local_trial.py --mcp`.
The optional `mcp` extra adds a local Python SDK session over stdio. Remove the flag to run only the REST demo.
It starts a fresh emulator, exercises the actual demo products, runs both Qwen models in sequence and cleans up.
The [guide](../infra/terraform/FREE_TRIAL.md) covers prerequisites, interpreting the output and the optional cloud steps.
The regular emulator suite still uses stubs so it can simulate failures and timeouts.

| Check | [Local trial run](tests/local_trial.json) |
|---|---|
| Correctly signed-in calls with the primary | 12/12 model lines passed the outcome check, median 2.71 seconds end to end |
| Wrong client secret or missing access token | HTTP 401 |
| Request quota | 5 served, next 10 refused with HTTP 429 and Retry-After |
| Token quota | 7 served, next 10 refused with HTTP 429 and Retry-After |
| Primary stopped | Base Qwen wrote 3/3 lines and all passed the outcome check |
| Primary restarted | One new call returned to the fine-tuned model |
| Local MCP session | Tool discovery and one authenticated tool call succeeded, and the primary's line passed the outcome check |

The same three deliveries were reused during failover. This checks routing and factual consistency on a small sample.
The local runner loads one model at a time, so the figures exclude loading the backup.

The token endpoint signs an audience-bound bearer around the Apigee grant. REST and MCP check the same issuer,
audience, client identity and scope. The emulator tests reject a missing or different audience and a bare grant.
Deploy the issuer and both consumers together and request a fresh token after updating. Use separate keys per environment.

## What was measured

On a laptop, in Google's Apigee emulator 2.0.4 (29 December 2026). These are not numbers from Google Cloud.

| | Result |
|---|---|
| Calls over the request limit that were blocked | 100 of 100; none within the limit was blocked by mistake |
| Calls over the token limit that were blocked | 56 of 56; none by mistake |
| Added delay | about 20 to 30 ms at the median, 41 ms at p95 (300 calls) |
| Real balls through both gateways and the real model | 12 of 12 answered and right by the fact checker, median 2.3 s |
| Own model stopped in the standard setup | a Gemini stand-in answered and an answer that failed the fact check became the template line |
| Semantic caching, replayed on 20 matches | at Google's tutorial threshold 74% of the reused lines were wrong, so it is [not used](../reports/semantic_cache/report.md) |

The call that crosses the token limit is still served, because its cost is known only afterwards.
Raw results: [`tests/results.json`](tests/results.json), [`tests/end_to_end.json`](tests/end_to_end.json).

Three things only a running gateway showed:
- After `VerifyAPIKey`, `LLMTokenQuota` refuses every call unless the product has an `llmOperationGroup`.
- `PromptTokenLimit` lets through a tenth of its rate at once: for 1,000 tokens a prompt the rate must be 10,000 a minute.
- With `continueOnError`, a failed Google sign-in looks exactly like an unreachable model.

## Tests

```bash
python gateway/tools/build.py check                 # bundles, names, secrets, debug mask
pytest gateway/tests/test_tools.py                  # build and deployment scripts, against stand-ins
pytest gateway/tests --emulator=start               # the real proxies in the emulator (Docker, 2 GB), about 11 minutes
pytest gateway/tests --emulator=start -m "not waits"  # the same without the tests that wait
pytest gateway/tests/test_own_backup.py --backup=own --emulator=start  # start with a fresh emulator
python gateway/tests/emulator.py start             # for the next two commands
python gateway/tests/measure.py                     # delay and limits
python gateway/tests/end_to_end.py                  # with the real model (another 3.5 GB)
python gateway/tests/emulator.py stop
python gateway/tests/local_trial.py                 # two real models, manages its own emulator
```

## Not tested

Nothing here has run on Google Cloud. The emulator has no Google identity, so these come from the documentation only:

- signing in to Cloud Run and Vertex AI, and real answers from Gemini
- Cloud Logging and the debug mask
- the managed MCP proxy, which needs Google's MCP server. The separate local stdio tool exercises the REST gateway.
- quotas counted across several gateway instances, and TLS
- live deployment and rollback on Google Cloud. Local checks cover the dry run, simulated rollback and Terraform mock-provider tests
- whether an evaluation organisation runs the token policies at all: Google does not say, so try that first

`python gateway/tools/build.py local --out DIR` prints exactly what the local copy leaves out. The emulator also adds `X-Apigee-*`
headers to every answer, which the tests ignore.
