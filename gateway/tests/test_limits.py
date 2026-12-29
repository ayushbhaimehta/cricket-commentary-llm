"""Request and token limits at both gateways.

Most tests use copies of the real products with limits of a few calls per hour (testdata.py), and every client here is used by one
test only. A normal stub answer costs 180 tokens, so with 300 tokens two calls pass and the third is refused.
"""

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from client import EVENT, basic, bearer, chat
from harness import accepted_until
from testdata import PRODUCTS, limit, llm_operations, real_products, wait_for_room


@pytest.fixture(autouse=True)
def room(request):
    if "gw" in request.fixturenames:
        wait_for_room()


def wait_for_a_new_minute(needed_s: float) -> None:
    left = 60 - time.time() % 60
    if left < needed_s:
        time.sleep(left + 0.5)


# the numbers ----------------------------------------------------------------------------------------------------------------------


def design_limits(product: str) -> list[tuple[int, int, str]]:
    """The product's row in the table of DESIGN.md: requests, then tokens, each as (how many, interval, unit)."""
    text = (PRODUCTS.parent / "DESIGN.md").read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith(f"| `{product}` |"))
    return [(int(count.replace(",", "")), 1, unit) for count, unit in re.findall(r"([\d,]+) / (minute|hour|day)", row)]


@pytest.mark.parametrize("product", [
    pytest.param("commentary-free", marks=pytest.mark.design("| `commentary-free` | commentary-v1 |")),
    pytest.param("commentary-partner", marks=pytest.mark.design("| `commentary-partner` | commentary-v1 |")),
    pytest.param("llm-internal", marks=pytest.mark.design("| `llm-internal` | llm-v1 |")),
])
def test_the_products_hold_the_limits_of_the_design(product):
    """Needs no emulator: compares gateway/products/ with the table in DESIGN.md."""
    real = real_products()[product]
    assert [limit(real, "requests"), limit(real, "tokens")] == design_limits(product)


@pytest.mark.design("`llm-internal` also needs an `llmOperationGroup` whose `llmTokenQuota` repeats the same limit")
def test_the_two_token_limits_of_llm_internal_are_the_same():
    real = real_products()["llm-internal"]
    stated = [o["llmTokenQuota"] for o in llm_operations(real)]
    assert [(int(q["limit"]), int(q["interval"]), q["timeUnit"]) for q in stated] == [limit(real, "tokens")]


@pytest.mark.design("`commentary-free` and `llm-internal` keys are approved by hand")
@pytest.mark.parametrize("product", ["commentary-free", "llm-internal"])
def test_nobody_gets_a_key_without_approval(product):
    assert real_products()[product]["approvalType"] == "manual"


@pytest.mark.parametrize("app", [
    pytest.param("real-free", marks=pytest.mark.design("| `commentary-free` | commentary-v1 |")),
    pytest.param("real-partner", marks=pytest.mark.design("| `commentary-partner` | commentary-v1 |")),
    pytest.param("real-llm", marks=pytest.mark.design("| `llm-internal` | llm-v1 |")),
])
def test_each_real_product_works_as_it_is(gw, app):
    """The file from gateway/products, not a copy with other limits: a product that opens nothing must not hide behind the copies."""
    answer = gw.complete(app) if app == "real-llm" else gw.line(app)
    assert answer.status == 200, f"{answer}"
    assert gw.stubs.total == 1
    if app == "real-llm":
        assert answer.route == "own"
        gemini = gw.complete(app, chat(gw.data.gemini))
        assert (gemini.status, gemini.route) == (200, "vertex"), f"{gemini}"
        listed = gw.client.patient("GET", "/llm/v1/models", None, bearer(gw.app(app).client_id))
        assert listed.status == 200, f"{listed}"


# commentary-v1 --------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("Limits live in the product, not in the policy, as product-level `quota*` and `llmQuota*` fields.")
def test_request_limit_and_each_client_has_its_own(gw):
    for _ in range(3):
        assert gw.line("front-requests-a").status == 200
    refused = gw.line("front-requests-a")
    gw.assert_error(refused, 429, "request_quota_exceeded")
    assert int(refused.header("Retry-After")) <= 3600
    assert gw.stubs.api.count == 3, "a refused call reached the backend"
    assert gw.line("front-requests-b").status == 200, "one client used up another client's limit"


@pytest.mark.design("| `commentary-free` | commentary-v1 |")
def test_the_real_free_product_unchanged(gw):
    gw.token("front-free")
    wait_for_a_new_minute(25)
    assert accepted_until(lambda: gw.line("front-free"), "request_quota_exceeded", most=100) == design_limits("commentary-free")[0][0]


@pytest.mark.design("`commentary-v1` counts from them and removes them before answering the client")
def test_token_limit_and_each_client_has_its_own(gw):
    assert gw.line("front-tokens-a").status == 200  # 180 of 300
    assert gw.line("front-tokens-a").status == 200  # 360: over, but nobody can know before the answer
    refused = gw.line("front-tokens-a")
    gw.assert_error(refused, 429, "token_quota_exceeded")
    assert int(refused.header("Retry-After")) <= 3600
    assert gw.stubs.api.count == 2, "a refused call reached the backend"
    assert gw.line("front-tokens-b").status == 200, "one client used up another client's tokens"


@pytest.mark.design("`X-LLM-Total-Tokens` (summed over the retry)")
def test_the_number_in_the_header_is_what_counts(gw):
    """One answer that cost 400 tokens uses up 300, although it is a single call with an ordinary body."""
    gw.stubs.api.set(prompt_tokens=280, completion_tokens=120, guardrail="retry")
    assert gw.line("front-tokens-big").status == 200
    gw.assert_error(gw.line("front-tokens-big"), 429, "token_quota_exceeded")


@pytest.mark.design("`commentary-v1` counts from them and removes them before answering the client")
def test_a_client_cannot_lower_its_count(gw):
    forged = {"X-LLM-Total-Tokens": "-100000", "X-LLM-Prompt-Tokens": "0", "X-LLM-Completion-Tokens": "0"}
    assert accepted_until(lambda: gw.line("front-tokens-spoof", headers=forged), "token_quota_exceeded") == 2


@pytest.mark.design("`commentary-v1` counts from them and removes them before answering the client")
def test_tokens_are_counted_once(gw):
    """300 a call, 1000 allowed: calls 1 to 4 pass. Counted twice, only two would."""
    gw.stubs.api.set(prompt_tokens=250, completion_tokens=50)
    assert accepted_until(lambda: gw.line("front-tokens-once"), "token_quota_exceeded") == 4


@pytest.mark.design("An answer that failed is not charged to the client, but its tokens are logged.")
def test_a_failed_answer_costs_the_client_no_tokens(gw):
    """Three failures that name 180 tokens each would use up 300. Afterwards the client still has its two calls."""
    gw.stubs.api.set(mode="error", status=500, extra_headers={"X-LLM-Total-Tokens": "180", "X-LLM-Prompt-Tokens": "140", "X-LLM-Completion-Tokens": "40"})
    for _ in range(3):
        gw.assert_error(gw.line("front-tokens-failed"), 502, "upstream_error")
    gw.stubs.api.set()
    assert accepted_until(lambda: gw.line("front-tokens-failed"), "token_quota_exceeded") == 2


@pytest.mark.waits
@pytest.mark.design("with `Retry-After`")
def test_retry_after_is_true_and_a_refused_call_spends_nothing(gw):
    """4 requests an hour, 100 tokens a minute. One call uses up the tokens, then five are refused. If refused calls counted as
    requests, the hour would be used up too, and the call after the wait would fail with the other code."""
    gw.token("front-short")
    wait_for_a_new_minute(15)
    assert gw.line("front-short").status == 200
    for _ in range(5):
        refused = gw.line("front-short")
        gw.assert_error(refused, 429, "token_quota_exceeded")
    wait = int(refused.header("Retry-After"))
    assert 1 <= wait <= 60
    time.sleep(wait + 0.5)
    after = gw.line("front-short")
    assert after.status == 200, f"called again after the {wait} s the gateway asked for: {after}"
    assert gw.stubs.api.count == 2


@pytest.mark.design("`rate_limited` (spike arrest), `request_quota_exceeded`, `token_quota_exceeded`, with `Retry-After`")
def test_a_burst_is_either_served_or_told_to_slow_down(gw):
    """The design gives no rate, so this cannot say how many must be refused, only how."""
    token = gw.token()
    with ThreadPoolExecutor(40) as pool:
        answers = list(pool.map(lambda _: gw.client.send("POST", "/commentary/v1/lines", EVENT, bearer(token)), range(120)))
    refused = [a for a in answers if a.status != 200]
    for answer in refused:
        gw.assert_error(answer, 429, "rate_limited")
    assert gw.stubs.api.count == len(answers) - len(refused)
    if not refused:
        pytest.skip("120 calls from 40 threads did not set off the spike arrest, so its answer was not seen")


def flood(gw, path: str, body, headers: dict[str, str], calls: int, content_type: str = "application/json"):
    with ThreadPoolExecutor(40) as pool:
        return list(pool.map(lambda _: gw.client.send("POST", path, body, headers, content_type), range(calls)))


@pytest.mark.design("Limits per calling address, before any key or token is looked at")
@pytest.mark.parametrize("path", ["/commentary/v1/lines", "/llm/v1/chat/completions"])
def test_a_flood_of_wrong_tokens_is_stopped_before_they_are_looked_at(gw, path):
    answers = flood(gw, path, EVENT, bearer("wrong"), 240)
    refused = [a for a in answers if a.status == 429]
    assert {a.status for a in answers} <= {401, 429}, f"{next(a for a in answers if a.status not in (401, 429))}"
    assert refused, f"{len(answers)} calls with a wrong token from one address, and every one was checked"
    for answer in refused:
        gw.assert_error(answer, 429, "rate_limited")
    gw.assert_nothing_passed_on()


@pytest.mark.design("Limits per calling address, before any key or token is looked at")
def test_a_flood_of_wrong_secrets_is_stopped_too(gw):
    answers = flood(gw, "/oauth/v1/token", "grant_type=client_credentials", {"Authorization": basic("nobody", "x")}, 60, "application/x-www-form-urlencoded")
    refused = [a for a in answers if a.status == 429]
    assert {a.status for a in answers} <= {401, 429} and refused
    for answer in refused:
        gw.assert_oauth_error(answer, 429, "temporarily_unavailable")
        assert answer.header("Retry-After")


# llm-v1 ---------------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("| `llm-internal` | llm-v1 |")
def test_llm_request_limit_and_each_service_has_its_own(gw):
    for _ in range(3):
        assert gw.complete("llm-requests-a").status == 200
    gw.assert_error(gw.complete("llm-requests-a"), 429, "request_quota_exceeded")
    assert gw.stubs.own.count == 3 and gw.stubs.vertex.count == 0
    assert gw.complete("llm-requests-b").status == 200


@pytest.mark.design("`llm-v1` counts from the model's own answer, `$.usage.total_tokens`.")
def test_llm_token_limit_and_each_service_has_its_own(gw):
    assert accepted_until(lambda: gw.complete("llm-tokens-a"), "token_quota_exceeded") == 2
    refused = gw.complete("llm-tokens-a")
    gw.assert_error(refused, 429, "token_quota_exceeded")
    assert int(refused.header("Retry-After")) <= 3600
    assert gw.stubs.own.count == 2 and gw.stubs.vertex.count == 0, "a refused call reached a model"
    assert gw.complete("llm-tokens-b").status == 200


@pytest.mark.design("`llm-v1` counts from the model's own answer, `$.usage.total_tokens`.")
def test_llm_tokens_are_counted_once(gw):
    gw.stubs.own.set(prompt_tokens=250, completion_tokens=50)
    assert accepted_until(lambda: gw.complete("llm-tokens-once"), "token_quota_exceeded") == 4


@pytest.mark.design("Spike arrest per key: 60 per second for chat, 10 for `/models`, counted apart, so health checks cannot starve chat.")
def test_many_calls_for_the_list_of_models_do_not_block_chat(gw):
    """About 40 lists a second for 3 seconds: over the limit for lists, under the 100 a second for the address. Chat is not patient here."""
    key, stop, lists = bearer(gw.app("llm").client_id), threading.Event(), []

    def ask_for_lists():
        while not stop.wait(0.02):
            lists.append(gw.client.send("GET", "/llm/v1/models", None, key).status)

    asking = threading.Thread(target=ask_for_lists)
    asking.start()
    try:
        chats = []
        for _ in range(15):
            chats.append(gw.client.send("POST", "/llm/v1/chat/completions", chat(), key))
            time.sleep(0.2)
    finally:
        stop.set()
        asking.join()
    assert 429 in lists, f"{len(lists)} calls did not reach the limit for lists, so this proves nothing"
    assert [a.status for a in chats] == [200] * 15, f"{next(a for a in chats if a.status != 200)}"


# a product without limits ---------------------------------------------------------------------------------------------------------


@pytest.mark.waits
@pytest.mark.design("A product without limits is limited, not unlimited: 5 requests a minute and 1,000 tokens a day.")
@pytest.mark.parametrize("gateway", ["front", "llm"])
def test_a_product_without_a_request_limit(gw, gateway):
    if gateway == "front":
        gw.token("front-no-limits-requests")
    wait_for_a_new_minute(20)
    call = gw.line if gateway == "front" else gw.complete
    assert accepted_until(lambda: call(f"{gateway}-no-limits-requests"), "request_quota_exceeded") == 5


@pytest.mark.waits
@pytest.mark.design("A product without limits is limited, not unlimited: 5 requests a minute and 1,000 tokens a day.")
@pytest.mark.parametrize("gateway", ["front", "llm"])
def test_a_product_without_a_token_limit(gw, gateway):
    """300 tokens a call: after the fourth 1,200 are used, one call before the 5 requests are."""
    gw.stubs.api.set(prompt_tokens=250, completion_tokens=50)
    gw.stubs.own.set(prompt_tokens=250, completion_tokens=50)
    if gateway == "front":
        gw.token("front-no-limits-tokens")
    wait_for_a_new_minute(20)
    call = gw.line if gateway == "front" else gw.complete
    assert accepted_until(lambda: call(f"{gateway}-no-limits-tokens"), "token_quota_exceeded") == 4
