"""What llm-v1 does when the own model fails, and what it does not take for a failure.

After a failure the own model is skipped for 30 seconds, for every caller. So each test that makes it fail has to wait until that is
over before the next one can start: these tests run last and take most of the suite's time.
"""

import time

import pytest

from client import chat
from harness import SKIP_S, accepted_until, short_name
from stubs import LINE


@pytest.mark.waits
@pytest.mark.design("Failover: own model answers 5xx, 408 or 429 (Cloud Run has no free instance), sends something that is not a chat completion, times out or cannot be reached")
@pytest.mark.parametrize("how,pause", [("500", True), ("503", True), ("not_json", True), ("wrong_json", True), ("refused", True), ("408", False), ("429", False)])
def test_the_same_request_goes_once_to_gemini(gw, how, pause):
    gw.break_own_model(how)
    body = chat(content="Event: a six over long on.", temperature=0.2)
    answer = gw.complete(body=body)
    assert answer.status == 200, f"{answer}"
    assert answer.route == "vertex-failover"
    assert answer.json()["choices"][0]["message"]["content"] == LINE
    assert short_name(answer.json()["model"]) == "gemini-stub-answer", "the caller must learn which model really wrote it"
    assert gw.stubs.vertex.count == 1, "once, not more"
    assert gw.stubs.own.count == (0 if how == "refused" else 1), "the own model must not be asked a second time"
    got = gw.stubs.vertex.last.json()
    assert short_name(got["model"]) == short_name(gw.data.config["vertex-model"])
    assert got["messages"] == body["messages"] and got["temperature"] == 0.2
    # the pause: "at once after a 5xx, no connection or an unusable answer ... never for 408 or 429"
    gw.stubs.own.reset()
    assert gw.complete().route == ("vertex-failover" if pause else "own")
    assert gw.stubs.own.count == (0 if pause else 1)


@pytest.mark.waits
@pytest.mark.design("after the second timeout within 30 seconds, and never for 408 or 429. One slow ball must not move everybody to the backup.")
def test_one_timeout_is_forgiven_the_second_starts_the_pause(gw):
    gw.break_own_model("timeout")
    first = gw.complete()
    assert first.route == "vertex-failover" and first.status == 200, f"{first}"
    assert 14 <= first.seconds <= 28, f"{first.seconds:.1f} s; the design gives the own model 15 s and everything 28 s"
    assert gw.stubs.own.count == 1 and gw.stubs.vertex.count == 1
    gw.stubs.own.set()
    assert gw.complete().route == "own", "one slow answer moved everybody to the backup"
    gw.break_own_model("timeout")
    assert gw.complete().route == "vertex-failover"
    gw.stubs.own.reset()
    assert gw.complete().route == "vertex-failover" and gw.stubs.own.count == 0


@pytest.mark.waits
@pytest.mark.design("An answer of the own model is unusable without a believable `usage.total_tokens`: a whole number from 1 to 1,024 (its slot size).")
@pytest.mark.parametrize("prompt,completion", [(0, 0), (1000, 25), (900_000, 100_000)], ids=["0", "1025", "a million"])
def test_an_unbelievable_token_count(gw, prompt, completion):
    """In the last case the product allows 300 tokens. Only the backup's 180 may be charged, so a second call is still served."""
    gw.own_model_may_be_skipped()
    gw.stubs.own.set(prompt_tokens=prompt, completion_tokens=completion)
    app = "llm-tokens-unbelievable" if prompt == 900_000 else "llm"
    first = gw.complete(app)
    assert first.route == "vertex-failover" and first.json()["usage"]["total_tokens"] == 180, f"{first}"
    assert gw.complete(app).status == 200


@pytest.mark.waits
@pytest.mark.design("Backup model: `gemini-3.5-flash-lite` with the least thinking, because thinking tokens count against `max_tokens`.")
def test_the_backup_model_is_told_not_to_think_much(gw):
    """`minimal` is the lowest reasoning_effort for Gemini 3: docs.cloud.google.com, Vertex AI, "OpenAI compatibility"."""
    gw.break_own_model("500")
    assert gw.complete().route == "vertex-failover"
    assert gw.stubs.vertex.last.json().get("reasoning_effort") == "minimal"


@pytest.mark.waits
@pytest.mark.design("The own model is then skipped for 30 seconds (a cache flag per environment, so callers do not all wait)")
def test_the_own_model_is_left_alone_for_30_seconds_and_then_used_again(gw):
    """The own model is well again at once, but nobody asks it. The calls in between must not make the pause longer."""
    gw.break_own_model("500")
    assert gw.complete().route == "vertex-failover"
    failed = time.monotonic()
    gw.stubs.own.reset()

    while (answer := gw.complete()).route != "own":
        paused = time.monotonic() - failed
        assert answer.route == "vertex-failover" and answer.status == 200, f"{answer}"
        assert gw.stubs.own.count == 0, f"asked again after only {paused:.0f} s"
        assert paused < SKIP_S + 15, f"still skipped after {paused:.0f} s"
        time.sleep(2)
    assert SKIP_S - 3 <= time.monotonic() - failed <= SKIP_S + 10
    assert gw.stubs.own.count == 1


@pytest.mark.waits
@pytest.mark.design("The own model is then skipped for 30 seconds")
def test_asking_for_gemini_by_name_is_still_vertex_during_the_pause(gw):
    gw.break_own_model("500")
    assert gw.complete().route == "vertex-failover"
    assert gw.complete(body=chat(gw.data.gemini)).route == "vertex"


@pytest.mark.waits
@pytest.mark.design("`llm-v1` counts from the model's own answer, `$.usage.total_tokens`.")
def test_tokens_are_counted_once_on_the_failover_path(gw):
    """300 a call, 1000 allowed: 4 calls. The first goes through the failure itself, the others through the pause after it."""
    gw.break_own_model("503")
    gw.stubs.vertex.set(prompt_tokens=250, completion_tokens=50)
    routes = []

    def call():
        answer = gw.complete("llm-tokens-once-failover")
        routes.append(answer.route)
        return answer

    assert accepted_until(call, "token_quota_exceeded") == 4
    assert routes[:4] == ["vertex-failover"] * 4
    assert gw.stubs.own.count == 1 and gw.stubs.vertex.count == 4


@pytest.mark.waits
@pytest.mark.design("Response header `X-LLM-Route`: `own`, `vertex` (asked for) or `vertex-failover`.")
def test_the_route_cannot_be_forged_on_the_failover_path(gw):
    gw.break_own_model("500")
    gw.stubs.vertex.set(extra_headers={"X-LLM-Route": "own"})
    for _ in range(2):  # through the failure, then through the pause
        answer = gw.complete(headers={"X-LLM-Route": "own"})
        assert [v for k, v in answer.headers if k.lower() == "x-llm-route"] == ["vertex-failover"]


@pytest.mark.waits
@pytest.mark.design("the same request goes once to Gemini")
def test_when_gemini_fails_too_the_caller_is_told(gw):
    gw.break_own_model("500")
    gw.stubs.vertex.set(mode="error", status=500)
    gw.assert_error(gw.complete(), 502, "upstream_error")
    assert gw.stubs.vertex.count == 1


@pytest.mark.design("400, 413 and 422 from the own model are the caller's mistake: 400 `invalid_request`, no failover.")
@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_callers_mistake_is_no_reason_to_switch(gw, status):
    no_failover(gw, status, 400, "invalid_request")


@pytest.mark.design("401, 403 and 404 mean the gateway itself is set up wrongly: 502 `upstream_error`, no failover, so the mistake is not hidden.")
@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_wrong_setup_is_not_hidden(gw, status):
    no_failover(gw, status, 502, "upstream_error")


def no_failover(gw, status: int, wanted: int, code: str) -> None:
    gw.own_model_may_be_skipped()  # it must not be, but if it is, the next test should not suffer
    gw.stubs.own.set(mode="error", status=status)
    gw.assert_error(gw.complete(), wanted, code)
    assert (gw.stubs.own.count, gw.stubs.vertex.count) == (1, 0)
    gw.stubs.own.set()
    assert gw.complete().route == "own", f"a {status} started the 30 second pause"
