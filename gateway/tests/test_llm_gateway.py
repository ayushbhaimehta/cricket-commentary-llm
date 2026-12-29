"""llm-v1: who may call, what may be asked, and which model gets it. What happens when a model fails is in test_failover.py."""

import pytest

from client import basic, chat, dumps
from harness import carries, short_name
from stubs import LINE

CHAT = "/llm/v1/chat/completions"


# the service's key ----------------------------------------------------------------------------------------------------------------


@pytest.mark.design('API key of the service itself, sent as "Authorization: Bearer <key>"')
def test_good_key(gw):
    answer = gw.complete()
    assert answer.status == 200
    assert answer.json()["choices"][0]["message"]["content"] == LINE
    assert answer.json()["usage"]["total_tokens"] == 180, "the caller needs the usage to report it"


@pytest.mark.design("`invalid_token`, `invalid_client`, `invalid_api_key`")
@pytest.mark.parametrize("case", ["none", "empty", "unknown", "Basic", "own header", "in the address"])
def test_no_usable_key(gw, case):
    key = gw.app("llm").client_id
    headers = {
        "none": {}, "empty": {"Authorization": "Bearer "}, "unknown": {"Authorization": f"Bearer {key}x"},
        "Basic": {"Authorization": basic(key, "")}, "own header": {"X-Api-Key": key}, "in the address": {},
    }[case]
    path = f"{CHAT}?apikey={key}&key={key}" if case == "in the address" else CHAT
    gw.assert_error(gw.client.patient("POST", path, chat(), headers), 401, "invalid_api_key")
    gw.assert_nothing_passed_on()


@pytest.mark.design("`insufficient_scope`, `not_allowed_for_product`")
def test_key_of_a_commentary_client(gw):
    """A customer of commentary-v1 must not reach the models behind it."""
    gw.assert_error(gw.complete("front"), 403, "not_allowed_for_product")
    gw.assert_nothing_passed_on()


@pytest.mark.design('API key of the service itself, sent as "Authorization: Bearer <key>"')
@pytest.mark.parametrize("model", ["own", "vertex"])
def test_the_key_is_not_forwarded(gw, model):
    key = gw.app("llm").client_id
    answer = gw.complete(body=chat() if model == "own" else chat(gw.data.gemini))
    assert answer.status == 200, f"{answer}"
    assert gw.stubs.total == 1
    for stub in gw.stubs.all:
        assert not carries(stub, key)
    assert key not in str(answer)


# what may be asked ----------------------------------------------------------------------------------------------------------------


@pytest.mark.design("The request is rebuilt from an allow-list: `model`, `messages` (string content only), `max_tokens`, `temperature`, `stop`, `seed`.")
@pytest.mark.parametrize("extra", [{"seed": 3, "stop": ["\n"]}, {"stream": False}], ids=["every allowed field", "as our application asks"])
def test_the_request_reaches_the_own_model_unchanged(gw, extra):
    body = chat(temperature=0.7, **extra)
    answer = gw.complete(body=body)
    assert answer.status == 200, f"{answer}"
    got = gw.stubs.own.last
    assert got.method == "POST" and got.path.split("?")[0].endswith("/v1/chat/completions")
    sent_on = got.json()
    assert sent_on.pop("stream", False) is False  # the gateway may say so itself; anything else it adds would be a surprise
    assert sent_on == {k: v for k, v in body.items() if k != "stream"}


@pytest.mark.design("`POST /chat/completions`, `GET /models` (OpenAI-compatible)")
def test_list_of_models(gw):
    answer = gw.client.patient("GET", "/llm/v1/models", None, {"Authorization": f"Bearer {gw.app('llm').client_id}"})
    assert answer.status == 200, f"{answer}"
    body = answer.json()
    assert body["object"] == "list" and "cricket-commentary" in [m["id"] for m in body["data"]]
    assert all(m["object"] == "model" for m in body["data"])


@pytest.mark.design("`POST /chat/completions`, `GET /models` (OpenAI-compatible)")
def test_list_of_models_needs_the_key_too(gw):
    gw.assert_error(gw.client.patient("GET", "/llm/v1/models"), 401, "invalid_api_key")


@pytest.mark.design("`invalid_request` (schema), `prompt_too_large`")
@pytest.mark.parametrize("split", [1, 50], ids=["one long message", "many messages"])
def test_prompt_too_large(gw, split):
    """200,000 characters, about 50,000 tokens. A normal prompt has 140; the design gives no figure for the limit."""
    body = chat(messages=[{"role": "user", "content": "cover drive " * (200_000 // 12 // split)}] * split)
    gw.assert_error(gw.complete(body=body), 400, "prompt_too_large")
    gw.assert_nothing_passed_on()


@pytest.mark.design("A normal request is about 140 prompt + 40 output = 180 tokens.")
def test_ordinary_prompts_one_after_the_other(gw):
    """The limit is for one prompt. If it were a budget over time, the later ones would be refused."""
    answers = [gw.complete(body=chat(content="runs " * 140)) for _ in range(8)]
    assert [a.status for a in answers] == [200] * 8, f"{next(a for a in answers if a.status != 200)}"


@pytest.mark.design("A prompt may have about 1,000 tokens")
@pytest.mark.parametrize("tokens,fits", [(420, True), (900, True), (1200, False)])
def test_the_size_of_a_prompt(gw, tokens, fits):
    """ "runs " is one token in the gateway's count (seen in a trace: promptTokenLimit.prompt.token.count)."""
    answer = gw.complete(body=chat(content="runs " * tokens))
    if fits:
        assert answer.status == 200, f"{answer}"
    else:
        gw.assert_error(answer, 400, "prompt_too_large")
        gw.assert_nothing_passed_on()


@pytest.mark.design("**Streaming:** a line is about 40 tokens and is fact-checked whole before anyone sees it.")
def test_streaming_is_refused(gw):
    gw.assert_error(gw.complete(body=chat(stream=True)), 400, "invalid_request")
    gw.assert_nothing_passed_on()


@pytest.mark.design("`invalid_request` (schema), `prompt_too_large`")
@pytest.mark.parametrize("body", [
    pytest.param(b"", id="empty"),
    pytest.param(b"{", id="not JSON"),
    pytest.param(b"[]", id="a list"),
    pytest.param(dumps({"messages": chat()["messages"]}), id="no model"),
    pytest.param(dumps({"model": "cricket-commentary"}), id="no messages"),
    pytest.param(dumps(chat(messages="hello")), id="messages is a text"),
    pytest.param(dumps(chat(model=7)), id="model is a number"),
])
def test_broken_requests(gw, body):
    gw.assert_error(gw.complete(body=body), 400, "invalid_request")
    gw.assert_nothing_passed_on()


# which model ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.design("a whole number from 1 to 1,024 (its slot size)")
@pytest.mark.parametrize("prompt,completion", [(1, 0), (1000, 24)], ids=["1", "1024"])
def test_token_counts_that_can_be_true(gw, prompt, completion):
    gw.own_model_may_be_skipped()
    gw.stubs.own.set(prompt_tokens=prompt, completion_tokens=completion)
    assert gw.complete().route == "own"


@pytest.mark.design("Response header `X-LLM-Route`: `own`, `vertex` (asked for) or `vertex-failover`.")
def test_own_model(gw):
    answer = gw.complete()
    assert answer.route == "own" and answer.json()["model"] == "cricket-commentary"
    assert (gw.stubs.own.count, gw.stubs.vertex.count) == (1, 0)


@pytest.mark.design("`model: gemini-*` -> Vertex AI, only if the product allows that model.")
def test_gemini_when_the_product_allows_it(gw):
    asked = gw.data.gemini
    answer = gw.complete(body=chat(asked))
    assert answer.status == 200, f"{answer}"
    assert answer.route == "vertex"
    assert (gw.stubs.own.count, gw.stubs.vertex.count) == (0, 1)
    got = gw.stubs.vertex.last
    assert short_name(got.json()["model"]) == asked
    assert got.json()["messages"] == chat()["messages"]
    assert f"/projects/{gw.data.config['gcp-project']}/" in got.path and f"/locations/{gw.data.config['vertex-location']}/" in got.path
    assert got.path.split("?")[0].endswith("/chat/completions")


@pytest.mark.design("`model: gemini-*` -> Vertex AI, only if the product allows that model.")
def test_gemini_when_the_product_does_not_allow_it(gw):
    gw.assert_error(gw.complete("llm-own-only", chat(gw.data.gemini)), 403, "not_allowed_for_product")
    gw.assert_nothing_passed_on()


@pytest.mark.design("the product attribute `llm-models` (exact names, comma separated)")
@pytest.mark.parametrize("change", [lambda m: m + "-preview", lambda m: m[:-1]], ids=["longer", "shorter"])
def test_model_names_must_match_exactly(gw, change):
    gw.assert_error(gw.complete(body=chat(change(gw.data.gemini))), 403, "not_allowed_for_product")
    gw.assert_nothing_passed_on()


@pytest.mark.design("`cricket-commentary` allows at most 150 `max_tokens` (a longer answer would time out), `gemini-*` 1,024.")
@pytest.mark.parametrize("own,most", [(True, 150), (False, 1024)], ids=["own model", "gemini"])
def test_the_most_tokens_that_may_be_asked_for(gw, own, most):
    model = "cricket-commentary" if own else gw.data.gemini
    assert gw.complete(body=chat(model, max_tokens=most)).status == 200
    gw.stubs.reset()
    gw.assert_error(gw.complete(body=chat(model, max_tokens=most + 1)), 400, "invalid_request")
    gw.assert_nothing_passed_on()


@pytest.mark.design("`max_completion_tokens` is read as `max_tokens`.")
@pytest.mark.parametrize("sent", [
    {}, {"max_completion_tokens": 4000}, {"max_completion_tokens": -1}, {"max_tokens": 60, "max_completion_tokens": -1},
    {"max_tokens": 60, "max_completion_tokens": 4000}, {"max_tokens": -1}, {"max_tokens": 0}, {"max_tokens": None}, {"max_tokens": "4000"}, {"max_tokens": 1.5e9},
], ids=str)
def test_no_way_around_max_tokens(gw, sent):
    """For llama.cpp -1 and a missing number mean "as long as you like". Refused or capped are both right."""
    body = {k: v for k, v in chat().items() if k != "max_tokens"} | sent
    answer = gw.complete(body=body)
    if answer.status != 200:
        gw.assert_error(answer, 400, "invalid_request")
        gw.assert_nothing_passed_on()
        return
    got = gw.stubs.own.last.json()
    asked = [got[k] for k in ("max_tokens", "max_completion_tokens", "n_predict") if k in got]
    assert asked and all(type(n) is int and 1 <= n <= 150 for n in asked), f"the own model was asked for {asked or 'any number of'} tokens"


@pytest.mark.design("Everything else that changes cost or meaning is refused by name with a 400.")
@pytest.mark.parametrize("field,value", [
    ("n", 5), ("n_predict", -1), ("tools", [{"type": "function", "function": {"name": "f"}}]), ("response_format", {"type": "json_object"}),
    ("logit_bias", {"1": 5}), ("reasoning_effort", "high"), ("extra_body", {"google": {}}), ("chat_template_kwargs", {"enable_thinking": True}), ("grammar", "root ::= x"),
])
def test_other_fields_are_refused_by_name(gw, field, value):
    answer = gw.complete(body=chat(**{field: value}))
    gw.assert_error(answer, 400, "invalid_request")
    assert field in answer.json()["error"]["message"], f"the caller has to guess which field it was: {answer}"
    gw.assert_nothing_passed_on()


@pytest.mark.design("`messages` (string content only)")
@pytest.mark.parametrize("part", [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}, {"type": "text", "text": "hello"}], ids=["picture", "text part"])
def test_message_parts_are_refused_and_do_not_hurt_the_others(gw, part):
    """If a picture reached the text model and failed there, one caller could send everybody to the backup."""
    gw.own_model_may_be_skipped()
    gw.assert_error(gw.complete(body=chat(messages=[{"role": "user", "content": [part]}])), 400, "invalid_request")
    gw.assert_nothing_passed_on()
    assert gw.complete().route == "own"


@pytest.mark.design("`model: cricket-commentary` -> own model.")
@pytest.mark.parametrize("model", ["gpt-example", "cricket-commentary-2", "Cricket-Commentary", "", "../gemini", "my-gemini-model", "gemini-", "gemini-*", "cricket-commentary,gemini-3.5-flash-lite"])
def test_unknown_model(gw, model):
    """The design names two kinds of model and no code for others, so any refusal that fits its table will do."""
    answer = gw.complete(body=chat(model))
    assert (answer.status, answer.code) in {(400, "invalid_request"), (403, "not_allowed_for_product"), (404, "not_found")}, f"{answer}"
    gw.assert_error(answer, answer.status, answer.code)
    gw.assert_nothing_passed_on()


@pytest.mark.design("`X-LLM-Route`: `own`, `vertex` (asked for) or `vertex-failover`")
def test_nobody_else_can_say_which_route_it_was(gw):
    """Neither the caller nor a model server: the application puts this header into its own answer."""
    gw.stubs.own.set(extra_headers={"X-LLM-Route": "vertex"})
    answer = gw.complete(headers={"X-LLM-Route": "vertex-failover"})
    assert [v for k, v in answer.headers if k.lower() == "x-llm-route"] == ["own"]
