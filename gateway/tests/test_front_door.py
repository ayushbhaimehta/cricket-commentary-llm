"""commentary-v1: what gets through to the commentary API, unchanged, and what does not."""

import copy
import json

import pytest

from client import EVENT, dumps
from harness import new_id, visible_headers
from stubs import LINE

LINES = "/commentary/v1/lines"


def event(**changes):
    """The normal event with some fields replaced: match_context__over="x" or delivery__outcome=None. `...` removes the field."""
    body = copy.deepcopy(EVENT)
    for path, value in changes.items():
        part, _, name = path.partition("__")
        holder, key = (body[part], name) if name else (body, part)
        if value is ...:
            del holder[key]
        else:
            holder[key] = value
    return body


# the good way through -------------------------------------------------------------------------------------------------------------


@pytest.mark.design("`POST /lines` -> backend `POST /v1/commentary`")
def test_happy_path(gw):
    answer = gw.line()
    assert answer.status == 200
    assert answer.json() == {"text": LINE, "latency_ms": 12, "model": "cricket-commentary"}
    assert [(r.method, r.path) for r in gw.stubs.api.received] == [("POST", "/v1/commentary")]
    assert gw.stubs.total == 1


@pytest.mark.design("whether the line is right (fact check, one retry, template line), the prompt, the event schema")
@pytest.mark.parametrize("name", ["as usual", "odd spacing", "not ASCII", "unknown fields", "nulls", "shortest", "contract v1.1"])
def test_the_body_is_passed_on_byte_for_byte(gw, name):
    """The application owns the schema and ignores fields it does not know, so the gateway must neither refuse nor tidy them."""
    minimal = {"match_context": {"batting_team": "A", "bowling_team": "B", "over": "0.0", "score": "0/0"}, "delivery": {"outcome": "dot"}}
    body = {
        "as usual": dumps(EVENT),
        "odd spacing": json.dumps(EVENT, indent=3).replace("\n", "\r\n").encode() + b"\n",
        "not ASCII": dumps(event(match_context__batter="Zoë Ångström 李")),
        "unknown fields": dumps(event(replay_id=7, delivery__spin_rpm=2400)),
        "nulls": dumps(event(match_context__batter=None, delivery__speed_kmh=None, delivery__line=None, delivery__shot=None)),
        "shortest": dumps(minimal),
        "contract v1.1": dumps(event(delivery__outcome="wicket", delivery__wicket_type="run out", delivery__dismissed="Batter Two", delivery__runs=1, delivery__boundary=False)),
    }[name]
    answer = gw.line(body=body)
    assert answer.status == 200, f"{answer}"
    assert gw.stubs.api.last.body == body
    assert (gw.stubs.api.last.header("Content-Type") or "").startswith("application/json")


# what is refused ------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("`invalid_request` (schema), `prompt_too_large`")
@pytest.mark.parametrize("body", [
    pytest.param(b"", id="empty"),
    pytest.param(b"{", id="not JSON"),
    pytest.param(b"[]", id="a list"),
    pytest.param(b'"text"', id="a text"),
    pytest.param(dumps({}), id="empty object"),
    pytest.param(dumps(event(delivery=...)), id="no delivery"),
    pytest.param(dumps(event(delivery__outcome=...)), id="no outcome"),
    pytest.param(dumps(event(delivery__outcome="8")), id="unknown outcome"),
    pytest.param(dumps(event(delivery__outcome=4)), id="outcome is a number"),
    pytest.param(dumps(event(delivery__line="somewhere")), id="unknown line"),
    pytest.param(dumps(event(delivery__speed_kmh=500)), id="too fast"),
    pytest.param(dumps(event(delivery__runs=1.5)), id="half a run"),
    pytest.param(dumps(event(match_context__over="twelve")), id="over is a word"),
    pytest.param(dumps(event(match_context__score="98-3")), id="score with a dash"),
    pytest.param(dumps(event(match_context__batting_team="")), id="team without a name"),
    pytest.param(dumps(event(match_context__batting_team="A" * 81)), id="name too long"),
])
def test_schema_errors_stop_at_the_gateway(gw, body):
    gw.assert_error(gw.line(body=body), 400, "invalid_request")
    gw.assert_nothing_passed_on()


@pytest.mark.design("A body that is too large, not JSON or has unknown query parameters is 400 `invalid_request`.")
def test_body_far_too_large(gw):
    """1 MB in a field the schema allows, because it is unknown. A normal event has about 300 bytes. The design gives no figure."""
    gw.assert_error(gw.line(body=event(note="x" * 1_000_000)), 400, "invalid_request")
    gw.assert_nothing_passed_on()


@pytest.mark.design("A body that is too large, not JSON or has unknown query parameters is 400 `invalid_request`.")
@pytest.mark.parametrize("query", ["debug=1", "temperature=0.5"])
def test_unknown_query_parameter(gw, query):
    answer = gw.client.patient("POST", f"{LINES}?{query}", EVENT, {"Authorization": f"Bearer {gw.token()}"})
    gw.assert_error(answer, 400, "invalid_request")
    gw.assert_nothing_passed_on()


@pytest.mark.design("Any other path or verb: 404 / 405 from the gateway, never passed on.")
@pytest.mark.parametrize("path", ["", "/", "/line", "/lines/1", "/stats", "/docs", "/openapi.json", "/v1/commentary", "/health/x", "/lines/../stats", "/%2e%2e/stats"])
def test_unknown_path(gw, path):
    answer = gw.client.patient("GET", f"/commentary/v1{path}", None, {"Authorization": f"Bearer {gw.token()}"})
    gw.assert_error(answer, 404, "not_found")
    gw.assert_nothing_passed_on()


@pytest.mark.design("Any other path or verb: 404 / 405 from the gateway, never passed on.")
@pytest.mark.parametrize("method,path", [("GET", "/lines"), ("PUT", "/lines"), ("DELETE", "/lines"), ("PATCH", "/lines"), ("POST", "/health"), ("DELETE", "/health")])
def test_wrong_verb(gw, method, path):
    body = EVENT if method in ("POST", "PUT", "PATCH") else None
    answer = gw.client.patient(method, f"/commentary/v1{path}", body, {"Authorization": f"Bearer {gw.token()}"})
    gw.assert_error(answer, 405, "method_not_allowed")
    gw.assert_nothing_passed_on()


@pytest.mark.design("Any other path or verb: 404 / 405 from the gateway, never passed on.")
@pytest.mark.parametrize("method,path,status,code", [
    ("GET", "/oauth/v1/token", 405, "method_not_allowed"), ("POST", "/oauth/v1/other", 404, "not_found"),
    ("GET", "/llm/v1/chat/completions", 405, "method_not_allowed"), ("POST", "/llm/v1/models", 405, "method_not_allowed"),
    ("POST", "/llm/v1/completions", 404, "not_found"), ("POST", "/llm/v1/embeddings", 404, "not_found"), ("GET", "/llm/v1/slots", 404, "not_found"),
])
def test_the_other_proxies_do_the_same(gw, method, path, status, code):
    answer = gw.client.patient(method, path, {} if method == "POST" else None, {"Authorization": f"Bearer {gw.app('llm').client_id}"})
    gw.assert_error(answer, status, code)
    gw.assert_nothing_passed_on()


# health ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("`GET /health` -> backend `GET /health` (no token needed, body reduced to status)")
@pytest.mark.parametrize("health", ["ok", "degraded"])
def test_health_needs_no_token_and_says_only_the_status(gw, health):
    gw.stubs.api.set(health=health)
    answer = gw.client.patient("GET", "/commentary/v1/health")
    assert answer.status == 200
    assert answer.json() == {"status": health}
    assert [(r.method, r.path) for r in gw.stubs.api.received] == [("GET", "/health")]


# headers --------------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("Clients see `X-Request-Id`, `X-Guardrail`, and on a 429 `Retry-After`.")
def test_client_sees_only_the_headers_meant_for_it(gw):
    """The stub sends what the application really sends: X-Guardrail, X-Backend and the five X-LLM-* headers."""
    gw.stubs.api.set(guardrail="retry")
    answer = gw.line()
    assert answer.status == 200 and answer.header("X-Guardrail") == "retry" and answer.header("X-Request-Id")
    extra = sorted(k for k, _ in visible_headers(answer) if k.lower().startswith("x-") and k.lower() not in ("x-request-id", "x-guardrail"))
    assert not extra, f"internal headers reached the client: {extra}"


@pytest.mark.design("Clients see `X-Request-Id`, `X-Guardrail`, and on a 429 `Retry-After`.")
@pytest.mark.parametrize("where", ["lines", "health", "error"])
def test_a_header_the_application_gets_later_stays_inside_too(gw, where):
    """The design lists what a client sees, so anything new has to be let out on purpose."""
    gw.stubs.api.set(mode="error" if where == "error" else "normal", status=500, extra_headers={"X-Debug-Host": "internal-1"})
    answer = gw.client.patient("GET", "/commentary/v1/health") if where == "health" else gw.line()
    assert answer.status == (502 if where == "error" else 200)
    assert answer.header("X-Debug-Host") is None and "internal-1" not in str(answer.headers)
    assert answer.header("X-Guardrail") == ("pass" if where == "lines" else None)


@pytest.mark.design("`POST /lines` -> backend `POST /v1/commentary`")
def test_the_answer_arrives_whole(gw):
    """Not ASCII on purpose: the length is counted in bytes, not in letters."""
    gw.stubs.api.set(text="Zoë drives – four! 李")
    answer = gw.line()
    assert answer.json()["text"] == "Zoë drives – four! 李"
    assert int(answer.header("Content-Length")) == len(answer.body)
    assert (answer.header("Content-Type") or "").startswith("application/json")


@pytest.mark.design("`commentary-v1` counts from them and removes them before answering the client")
@pytest.mark.parametrize("name", ["X-LLM-Prompt-Tokens", "X-LLM-Completion-Tokens", "X-LLM-Total-Tokens", "X-LLM-Model", "X-LLM-Route"])
def test_token_headers_are_removed(gw, name):
    assert gw.line().header(name) is None


@pytest.mark.design("The application adds these response headers")
@pytest.mark.parametrize("name", ["X-LLM-Prompt-Tokens", "X-LLM-Completion-Tokens", "X-LLM-Total-Tokens", "X-LLM-Model", "X-LLM-Route"])
def test_a_client_cannot_send_them(gw, name):
    assert gw.line(headers={name: "7654321"}).status == 200
    assert gw.stubs.api.last.header(name) is None


@pytest.mark.beyond_design("Cloud Run and Google's identity proxy give these headers a meaning; a backend must not get them from a stranger")
@pytest.mark.parametrize("name", [
    "X-Serverless-Authorization", "X-Goog-Authenticated-User-Email", "X-Goog-Authenticated-User-Id", "X-Goog-Iap-Jwt-Assertion",
    "X-Client-Id", "X-App-Id", "X-Developer-Id", "X-Developer-Email", "X-Api-Product",
])
def test_a_client_cannot_claim_an_identity(gw, name):
    assert gw.line(headers={name: "forged-by-client"}).status == 200
    assert gw.stubs.api.last.header(name) != "forged-by-client"


# the request id -------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("(keep a well-formed inbound `X-Request-Id`, else create one)")
def test_a_good_request_id_is_kept(gw):
    mine = new_id()
    assert gw.line(headers={"X-Request-Id": mine}).header("X-Request-Id") == mine
    assert gw.stubs.api.last.header("X-Request-Id") == mine, "the backend logs another id than the client sees"


@pytest.mark.design("(keep a well-formed inbound `X-Request-Id`, else create one)")
def test_without_one_each_call_gets_its_own(gw):
    first, second = gw.line().header("X-Request-Id"), gw.line().header("X-Request-Id")
    assert first and second and first != second
    assert [r.header("X-Request-Id") for r in gw.stubs.api.received] == [first, second]


@pytest.mark.design("(keep a well-formed inbound `X-Request-Id`, else create one)")
@pytest.mark.parametrize("bad", ["", "a" * 500, "id with spaces", "<script>alert(1)</script>", '"},"severity":"ERROR","x":{"', "{request.header.authorization}"],
                         ids=["empty", "500 long", "spaces", "html", "breaks a JSON log", "a template"])
def test_a_bad_request_id_is_replaced(gw, bad):
    answer = gw.line(headers={"X-Request-Id": bad})
    given = answer.header("X-Request-Id")
    assert answer.status == 200 and given
    assert not bad or bad not in given
    assert gw.stubs.api.last.header("X-Request-Id") == given


@pytest.mark.design("(keep a well-formed inbound `X-Request-Id`, else create one)")
def test_an_error_names_the_same_request(gw):
    mine = new_id()
    answer = gw.line(body=b"{", headers={"X-Request-Id": mine})
    gw.assert_error(answer, 400, "invalid_request")
    assert answer.json()["error"]["request_id"] == mine
