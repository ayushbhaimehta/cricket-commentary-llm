"""The backup is a second model of our own instead of Gemini: the free trial set-up (infra/terraform/FREE_TRIAL.md).

    pytest gateway/tests/test_own_backup.py --backup=own

Only what differs from the ordinary set-up is tested here; the rest of the suite covers what they share.
"""

import pytest

from client import chat
from harness import accepted_until
from stubs import LINE
from testdata import wait_for_room

pytestmark = pytest.mark.own_backup


@pytest.mark.beyond_design("The trial products must work with the same proxies as the regular products.")
@pytest.mark.parametrize("app,allowed,code", [
    ("demo-requests", 5, "request_quota_exceeded"),
    ("demo-tokens", 6, "token_quota_exceeded"),  # 6 x 180 tokens crosses 1,000
])
def test_demo_products_enforce_their_own_limits(gw, app, allowed, code):
    wait_for_room()
    assert accepted_until(lambda: gw.line(app), code) == allowed
    answer = gw.line(app)
    assert (answer.status, answer.code) == (429, code) and answer.header("Retry-After")
    assert gw.stubs.api.count == allowed


@pytest.mark.design("`X-LLM-Route`: `backup-failover`")
def test_the_own_model_still_comes_first(gw):
    answer = gw.complete()
    assert (answer.status, answer.route) == (200, "own"), f"{answer}"
    assert (gw.stubs.own.count, gw.stubs.backup.count, gw.stubs.vertex.count) == (1, 0, 0)


@pytest.mark.design("No product may ask for Gemini by name then")
def test_nobody_can_ask_for_gemini(gw):
    gw.assert_error(gw.complete(body=chat("gemini-3.5-flash-lite")), 403, "not_allowed_for_product")
    models = gw.client.send("GET", "/llm/v1/models", headers={"Authorization": f"Bearer {gw.app('llm').client_id}"})
    assert [m["id"] for m in models.json()["data"]] == ["cricket-commentary"]
    assert gw.stubs.vertex.count == 0


@pytest.mark.waits
@pytest.mark.design("the backup can be a second model of our own")
@pytest.mark.parametrize("how,pause", [("503", True), ("refused", True), ("not_json", True), ("429", False)])
def test_the_second_model_takes_over(gw, how, pause):
    gw.break_own_model(how)
    body = chat(content="Event: a six over long on.", temperature=0.2)
    answer = gw.complete(body=body, headers={"X-LLM-Route": "own"})
    assert (answer.status, answer.route) == (200, "backup-failover"), f"{answer}"
    assert answer.json()["choices"][0]["message"]["content"] == LINE
    assert answer.json()["model"] == "backup-model", "the caller must learn which model really wrote it"
    assert (gw.stubs.backup.count, gw.stubs.vertex.count) == (1, 0)
    got = gw.stubs.backup.last
    assert got.path == "/v1/chat/completions"
    assert got.json()["model"] == gw.data.config["backup-llm-model"]
    assert got.json()["messages"] == body["messages"] and got.json()["temperature"] == 0.2
    assert "reasoning_effort" not in got.json(), "that is only for Gemini"
    assert got.header("Authorization") is None and got.header("X-LLM-Route") is None, "nothing of the caller but the body"
    gw.stubs.own.reset()
    assert gw.complete().route == ("backup-failover" if pause else "own")


@pytest.mark.waits
@pytest.mark.design("the backup can be a second model of our own")
def test_a_slow_backup_still_fits_after_a_timeout(gw):
    """15 s for the own model, then 8 s for the backup. The application waits 30 s, so the gateway may not take longer."""
    gw.break_own_model("timeout")
    gw.stubs.backup.set(mode="slow", delay_s=8)
    answer = gw.complete()
    assert (answer.status, answer.route) == (200, "backup-failover"), f"{answer}"
    assert 22 <= answer.seconds < 29, f"{answer.seconds:.1f} s"


@pytest.mark.waits
@pytest.mark.design("Together at most 29 s, inside the application's 30 s.")
def test_two_models_that_never_answer(gw):
    gw.break_own_model("timeout")
    gw.stubs.backup.set(mode="hang")
    answer = gw.complete()
    assert answer.status in (502, 503, 504) and answer.seconds < 30, f"{answer}"
    gw.assert_clean(answer)


@pytest.mark.waits
@pytest.mark.design("the backup can be a second model of our own")
def test_when_both_fail_the_caller_is_told(gw):
    gw.break_own_model("500")
    gw.stubs.backup.set(mode="error", status=500)
    gw.assert_error(gw.complete(), 502, "upstream_error")
    assert (gw.stubs.backup.count, gw.stubs.vertex.count) == (1, 0)


@pytest.mark.waits
@pytest.mark.design("`llm-v1` counts from the model's own answer, `$.usage.total_tokens`.")
def test_tokens_of_the_backup_are_counted_once(gw):
    """300 a call, 1000 allowed: 4 calls."""
    gw.break_own_model("503")
    gw.stubs.backup.set(prompt_tokens=250, completion_tokens=50)
    assert accepted_until(lambda: gw.complete("llm-tokens-once-failover"), "token_quota_exceeded") == 4
    assert gw.stubs.backup.count == 4
