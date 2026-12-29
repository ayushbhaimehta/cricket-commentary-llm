"""Who gets a token, and which tokens open the front door."""

import time

import pytest

from client import EVENT, basic
from harness import carries, new_id
from keys import KeyPair, decode, signed_with_public_key, unsigned, with_claims

LINES = "/commentary/v1/lines"


def refused(gw, token: str, status: int = 401, code: str = "invalid_token") -> None:
    gw.assert_error(gw.line_with(token), status, code)
    gw.assert_nothing_passed_on()


# the token endpoint ---------------------------------------------------------------------------------------------------------------


@pytest.mark.design("RS256, 30 minutes")
def test_good_client_gets_a_signed_token_for_30_minutes(gw):
    token = gw.new_token("front")
    header, claims = decode(token)
    assert header["alg"] == "RS256"
    assert claims["iss"] == "urn:cricket:oauth:v1"
    assert claims["aud"] == "urn:cricket:commentary:v1"
    assert claims["sub"] == claims["client_id"] == gw.app("front").client_id
    assert gw.data.keys.verifies(claims["grant"])
    assert gw.data.keys.verifies(token), "the signature is not from the key in the map gateway-keys"
    assert 1795 <= claims["exp"] - claims["iat"] <= 1800
    assert abs(claims["iat"] - time.time()) < 120


@pytest.mark.design("`commentary.write` (POST /lines)")
def test_token_carries_the_scope(gw):
    assert "commentary.write" in str(decode(gw.new_token("front"))[1].get("scope")).replace(",", " ").split()


@pytest.mark.beyond_design("RFC 6749 sections 4.4.3, 5.1 and 5.2: what a standard OAuth 2.0 client library expects")
def test_token_answer_follows_the_oauth_standard(gw):
    app = gw.app("front")
    answer = gw.client.token(app.client_id, app.secret)
    body = answer.json()
    assert body["token_type"].lower() == "bearer"
    assert 1700 <= int(body["expires_in"]) <= 1800
    assert "refresh_token" not in body
    assert "no-store" in (answer.header("Cache-Control") or "")
    assert app.secret not in answer.body.decode()


@pytest.mark.design("`Cache-Control: no-store` on every answer and `WWW-Authenticate: Basic` on a 401.")
@pytest.mark.parametrize("case", ["wrong secret", "unknown client", "no secret", "no sign-in at all", "not Basic", "not base64"])
def test_wrong_client_gets_no_token(gw, case):
    app = gw.app("front")
    value = {
        "wrong secret": basic(app.client_id, app.secret + "x"),
        "unknown client": basic("nobody-" + new_id(), app.secret),
        "no secret": basic(app.client_id, ""),
        "no sign-in at all": None,
        "not Basic": "Bearer " + app.secret,
        "not base64": "Basic ???",
    }[case]
    answer = gw.client.patient(
        "POST", "/oauth/v1/token", "grant_type=client_credentials", {"Authorization": value} if value else {}, "application/x-www-form-urlencoded",
    )
    gw.assert_oauth_error(answer, 401, "invalid_client")


@pytest.mark.design("(client_credentials, client id and secret in HTTP Basic)")
@pytest.mark.parametrize("form,code", [
    pytest.param({"grant_type": "password", "username": "u", "password": "p"}, "unsupported_grant_type", id="password"),
    pytest.param({"grant_type": "authorization_code", "code": "c"}, "unsupported_grant_type", id="code"),
    pytest.param({}, "invalid_request", id="none"),
])
def test_no_other_grant_type(gw, form, code):
    app = gw.app("front")
    gw.assert_oauth_error(gw.client.token(app.client_id, app.secret, form), 400, code)


@pytest.mark.design("`commentary.write` (POST /lines)")
def test_asking_for_the_scope_by_name(gw):
    app = gw.app("front")
    answer = gw.client.token(app.client_id, app.secret, {"grant_type": "client_credentials", "scope": "commentary.write"})
    assert answer.status == 200, f"{answer}"
    token = answer.json()["access_token"]
    assert decode(token)[1]["scope"] == "commentary.write"
    assert gw.line_with(token).status == 200


@pytest.mark.design("(also `invalid_request`, `unsupported_grant_type`, `invalid_scope`)")
def test_a_scope_nobody_has(gw):
    app = gw.app("front")
    gw.assert_oauth_error(gw.client.token(app.client_id, app.secret, {"grant_type": "client_credentials", "scope": "commentary.admin"}), 400, "invalid_scope")


@pytest.mark.design("(client_credentials, client id and secret in HTTP Basic)")
def test_the_secret_does_not_belong_in_the_form(gw):
    app = gw.app("front")
    form = f"grant_type=client_credentials&client_id={app.client_id}&client_secret={app.secret}"
    gw.assert_oauth_error(gw.client.patient("POST", "/oauth/v1/token", form, None, "application/x-www-form-urlencoded"), 401, "invalid_client")


# tokens at the front door ---------------------------------------------------------------------------------------------------------


@pytest.mark.design("OAuth 2.0 client credentials -> JWT access token")
def test_a_good_token_opens_the_door(gw):
    assert gw.line().status == 200


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_a_token_we_sign_ourselves_with_the_right_key_is_accepted(gw):
    """The control for the refusals below: it shows that those fail for the reason in their name, not because the token is hand-made."""
    claims = decode(gw.token())[1]
    answer = gw.line_with(gw.data.keys.sign({**claims, "jti": new_id()}))
    assert answer.status == 200, f"{answer}"


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_expired_token(gw):
    now = int(time.time())
    refused(gw, gw.data.keys.sign({**decode(gw.token())[1], "iat": now - 3600, "exp": now - 1800, "jti": new_id()}))


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_changed_claims_with_the_old_signature(gw):
    token = gw.token()
    refused(gw, with_claims(token, exp=decode(token)[1]["exp"] + 86400))


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_changed_signature(gw):
    head, claims, signature = gw.token().split(".")
    refused(gw, f"{head}.{claims}.{'B' if signature[0] == 'A' else 'A'}{signature[1:]}")


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_signed_by_somebody_else(gw):
    refused(gw, KeyPair().sign(decode(gw.token())[1]))


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_alg_none(gw):
    refused(gw, unsigned(decode(gw.token())[1]))


@pytest.mark.design("`VerifyJWTAccessToken`, RS256, 30 minutes")
def test_hs256_with_the_public_key_as_secret(gw):
    refused(gw, signed_with_public_key(decode(gw.token())[1], gw.data.keys))


@pytest.mark.design("`invalid_token`, `invalid_client`, `invalid_api_key`")
@pytest.mark.parametrize("value", [None, "", "Bearer", "Bearer ", "Bearer not-a-token", "Bearer a.b.c", "Basic YTpi"])
def test_no_usable_token(gw, value):
    gw.assert_error(gw.client.patient("POST", LINES, EVENT, {} if value is None else {"Authorization": value}), 401, "invalid_token")
    gw.assert_nothing_passed_on()


@pytest.mark.design("`invalid_token`, `invalid_client`, `invalid_api_key`")
def test_a_token_in_the_address_does_not_count(gw):
    """Addresses end up in logs. No token and an unknown query parameter are both wrong; the design does not say which comes first."""
    answer = gw.client.patient("POST", f"{LINES}?access_token={gw.token()}", EVENT)
    assert (answer.status, answer.code) in {(401, "invalid_token"), (400, "invalid_request")}, f"{answer}"
    gw.assert_error(answer, answer.status, answer.code)
    gw.assert_nothing_passed_on()


@pytest.mark.design("`insufficient_scope`, `not_allowed_for_product`")
def test_token_without_the_scope(gw):
    answer = gw.line("front-no-scope")
    gw.assert_error(answer, 403, "insufficient_scope")
    gw.assert_nothing_passed_on()


@pytest.mark.design("`insufficient_scope`, `not_allowed_for_product`")
def test_scope_taken_out_of_a_good_token(gw):
    refused(gw, gw.data.keys.sign({**decode(gw.token())[1], "scope": "", "jti": new_id()}), 403, "insufficient_scope")


@pytest.mark.design("`insufficient_scope`, `not_allowed_for_product`")
def test_token_of_a_client_for_the_other_gateway(gw):
    """`llm-internal` does not include commentary-v1. Which of the two reasons is given depends on what is looked at first."""
    app = gw.app("llm")
    issued = gw.client.token(app.client_id, app.secret)
    if issued.status != 200:
        gw.assert_oauth_error(issued, issued.status, issued.json()["error"])  # not giving such a client a token at all is as good
        return
    answer = gw.line_with(issued.json()["access_token"])
    assert answer.code in ("insufficient_scope", "not_allowed_for_product"), f"{answer}"
    gw.assert_error(answer, 403, answer.code)
    gw.assert_nothing_passed_on()


@pytest.mark.design("urn:cricket:commentary:v1")
def test_token_that_names_another_audience(gw):
    refused(gw, gw.data.keys.sign({**decode(gw.token())[1], "aud": "https://another-api.example.com", "jti": new_id()}))


@pytest.mark.design("urn:cricket:commentary:v1")
@pytest.mark.parametrize("field", ["iss", "aud", "exp", "grant", "client_id", "sub"])
def test_missing_required_claim(gw, field):
    claims = decode(gw.token())[1]
    del claims[field]
    refused(gw, gw.data.keys.sign(claims))


@pytest.mark.design("urn:cricket:commentary:v1")
@pytest.mark.parametrize("field", ["iss", "sub", "client_id", "grant"])
def test_invalid_claim_on_a_signed_token(gw, field):
    refused(gw, gw.data.keys.sign({**decode(gw.token())[1], field: "other"}))


@pytest.mark.design("urn:cricket:commentary:v1")
def test_native_grant_is_not_a_bearer_for_this_service(gw):
    refused(gw, decode(gw.token())[1]["grant"])


@pytest.mark.design("urn:cricket:commentary:v1")
def test_different_clients_grant_cannot_be_substituted(gw):
    grant = decode(gw.new_token("front-free"))[1]["grant"]
    refused(gw, gw.data.keys.sign({**decode(gw.token())[1], "grant": grant}))


@pytest.mark.design("Google ID token (only Apigee's service account may invoke)")
def test_the_clients_token_stays_at_the_gateway(gw):
    """The backend is called with Google's token, so it has no use for the client's."""
    token = gw.token()
    assert gw.line().status == 200
    assert not carries(gw.stubs.api, token)
    assert not carries(gw.stubs.api, decode(token)[1]["grant"])
