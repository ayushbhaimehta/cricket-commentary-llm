"""Errors that start behind the gateway: the caller gets the gateway's own words, never the backend's.

`assert_error` checks the whole shape, and every refusal test in the other files uses it as well.
"""

import pytest

from client import chat


@pytest.mark.design("`upstream_error` / `upstream_unavailable` / `upstream_timeout`")
@pytest.mark.parametrize("behaviour,status,code", [
    pytest.param({"mode": "error", "status": 500}, 502, "upstream_error", id="500"),
    pytest.param({"mode": "error", "status": 502}, 502, "upstream_error", id="502"),
    pytest.param(None, 503, "upstream_unavailable", id="refused"),
    pytest.param({"mode": "hang"}, 504, "upstream_timeout", id="no answer", marks=pytest.mark.waits),
])
def test_commentary_api_fails(gw, behaviour, status, code):
    if behaviour is None:
        gw.stubs.api.refuse()
    else:
        gw.stubs.api.set(**behaviour)
    answer = gw.line()
    gw.assert_error(answer, status, code)
    if code == "upstream_timeout":
        assert answer.seconds > 60, f"gave up after {answer.seconds:.0f} s, but the application may ask the model twice"


@pytest.mark.design("`invalid_request` (schema), `prompt_too_large`")
def test_commentary_api_finds_a_schema_error_the_gateway_missed(gw):
    """FastAPI says 422. For the client it is the same mistake as one the gateway finds itself."""
    gw.stubs.api.set(mode="error", status=422)
    gw.assert_error(gw.line(), 400, "invalid_request")


@pytest.mark.design("`upstream_error` / `upstream_unavailable` / `upstream_timeout`")
def test_commentary_api_says_503(gw):
    """The table allows two readings: the backend made an error, or it is unavailable. Status and code must belong together."""
    gw.stubs.api.set(mode="error", status=503)
    answer = gw.line()
    assert (answer.status, answer.code) in {(502, "upstream_error"), (503, "upstream_unavailable")}, f"{answer}"
    gw.assert_error(answer, answer.status, answer.code)


@pytest.mark.design("No stack traces, policy names or backend addresses in any answer.")
@pytest.mark.parametrize("behaviour", [{"mode": "error", "status": 500}, None], ids=["500", "refused"])
def test_health_when_the_backend_is_down(gw, behaviour):
    if behaviour is None:
        gw.stubs.api.refuse()
    else:
        gw.stubs.api.set(**behaviour)
    answer = gw.client.patient("GET", "/commentary/v1/health")
    assert answer.status >= 500, f"{answer}"
    gw.assert_error(answer, answer.status, answer.code)


@pytest.mark.design("No stack traces, policy names or backend addresses in any answer.")
@pytest.mark.parametrize("mode", ["not_json", "wrong_json"])
def test_commentary_api_answers_nonsense(gw, mode):
    """Nothing in the design says what a client gets then; it must not be a look inside."""
    gw.stubs.api.set(mode=mode)
    answer = gw.line()
    if answer.status >= 400:
        gw.assert_error(answer, 502, "upstream_error")
    elif mode == "wrong_json":
        gw.assert_clean(answer)


@pytest.mark.design("`upstream_error` / `upstream_unavailable` / `upstream_timeout`")
@pytest.mark.parametrize("behaviour,status,code", [
    pytest.param({"mode": "error", "status": 500}, 502, "upstream_error", id="500"),
    pytest.param(None, 503, "upstream_unavailable", id="refused"),
])
def test_vertex_fails_when_asked_by_name(gw, behaviour, status, code):
    """No failover in this direction: the caller asked for this model."""
    if behaviour is None:
        gw.stubs.vertex.refuse()
    else:
        gw.stubs.vertex.set(**behaviour)
    gw.assert_error(gw.complete(body=chat(gw.data.gemini)), status, code)
    assert gw.stubs.own.count == 0


@pytest.mark.beyond_design("DESIGN.md speaks of paths below the base paths; for an address that belongs to no proxy Apigee answers itself")
def test_an_address_outside_every_proxy(gw):
    answer = gw.client.send("GET", "/nothing/here")
    assert answer.status == 404, f"{answer}"
    gw.assert_nothing_passed_on()
