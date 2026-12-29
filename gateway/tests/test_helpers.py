"""The tests' own tools, checked without the emulator: a test that cannot fail proves nothing."""

import ast
import io
import json
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

import emulator
import measure
import testdata
from client import EVENT, Answer, Client, chat
from harness import Gateway, accepted_until, carries
from keys import KeyPair, decode, signed_with_public_key, unsigned, with_claims
from stubs import BACKEND_SECRET, LINE, Stubs

HERE = Path(__file__).resolve().parent
FREE_PORTS = {"commentary-api": 0, "own-llm": 0, "vertex-ai": 0, "backup-llm": 0}


@pytest.fixture(scope="module")
def pair():
    keys = KeyPair()
    yield keys
    keys.close()


@pytest.fixture
def stubs():
    with Stubs(FREE_PORTS, host="127.0.0.1") as all_of_them:
        yield all_of_them


def to(stub, timeout_s=5) -> Client:
    return Client(f"http://127.0.0.1:{stub.port}", timeout_s)


# keys -----------------------------------------------------------------------------------------------------------------------------


def test_key_pair_signs_and_verifies(pair):
    assert pair.private_pem.startswith("-----BEGIN PRIVATE KEY-----") and pair.public_pem.startswith("-----BEGIN PUBLIC KEY-----")
    token = pair.sign({"sub": "a", "exp": 1})
    assert decode(token) == ({"alg": "RS256", "typ": "at+JWT"}, {"sub": "a", "exp": 1})
    assert pair.verifies(token)


def test_forged_tokens_do_not_verify(pair):
    token = pair.sign({"sub": "a", "exp": 1})
    other = KeyPair()
    forged = [with_claims(token, exp=2), other.sign({"sub": "a", "exp": 1}), signed_with_public_key({"sub": "a"}, pair), unsigned({"sub": "a"})]
    other.close()
    assert [pair.verifies(t) for t in forged] == [False] * 4
    assert decode(forged[0])[1]["exp"] == 2 and decode(forged[3])[0]["alg"] == "none" and forged[3].endswith(".")


def test_the_private_key_does_not_outlive_the_pair():
    keys = KeyPair()
    folder = keys._dir
    assert folder.is_dir() and HERE not in folder.parents
    keys.close()
    assert not folder.exists()


def test_a_pair_in_a_given_folder_is_used_again(tmp_path):
    first, second = KeyPair(tmp_path / "keys"), KeyPair(tmp_path / "keys")
    assert first.private_pem == second.private_pem and second.verifies(first.sign({"a": 1}))


# stubs ----------------------------------------------------------------------------------------------------------------------------


def test_stub_answers_and_records(stubs):
    line = to(stubs.api).send("POST", "/v1/commentary", EVENT, {"X-Request-Id": "r1"})
    assert line.json()["text"] == LINE and line.header("X-LLM-Total-Tokens") == "180"
    got = stubs.api.last
    assert got.json() == EVENT and got.header("x-request-id") == "r1" and carries(stubs.api, "r1") == ["X-Request-Id"]
    own = to(stubs.own).send("POST", "/v1/chat/completions", chat()).json()
    vertex = to(stubs.vertex).send("POST", "/v1/projects/p/locations/l/endpoints/openapi/chat/completions", chat("gemini-x")).json()
    assert own["usage"]["total_tokens"] == 180 and own["model"] != vertex["model"]
    assert stubs.total == 3
    stubs.reset()
    assert stubs.total == 0


@pytest.mark.parametrize("status", [400, 500, 503])
def test_stub_errors(stubs, status):
    stubs.own.set(mode="error", status=status)
    answer = to(stubs.own).send("POST", "/v1/chat/completions", chat())
    assert answer.status == status and BACKEND_SECRET.encode() in answer.body


def test_stub_slow_and_nonsense(stubs):
    stubs.own.set(mode="slow", delay_s=0.3, prompt_tokens=1, completion_tokens=2)
    answer = to(stubs.own).send("POST", "/v1/chat/completions", chat())
    assert answer.seconds >= 0.3 and answer.json()["usage"]["total_tokens"] == 3
    stubs.own.set(mode="not_json")
    with pytest.raises(ValueError):
        to(stubs.own).send("POST", "/v1/chat/completions", chat()).json()


def test_stub_hangs_until_told_otherwise(stubs):
    stubs.own.set(mode="hang")
    with pytest.raises(OSError):
        to(stubs.own, 0.3).send("POST", "/v1/chat/completions", chat())
    stubs.own.set()
    assert to(stubs.own).send("POST", "/v1/chat/completions", chat()).status == 200


def test_stub_refuses_even_on_a_connection_that_is_open(stubs):
    import http.client

    kept = http.client.HTTPConnection("127.0.0.1", stubs.own.port, timeout=3)
    kept.request("GET", "/x")
    kept.getresponse().read()
    stubs.own.refuse()
    with pytest.raises((OSError, http.client.HTTPException)):
        kept.request("GET", "/x")
        kept.getresponse()
    with pytest.raises(OSError):
        to(stubs.own, 3).send("GET", "/x")
    stubs.own.set()  # opens the same port again
    assert to(stubs.own).send("POST", "/v1/chat/completions", chat()).status == 200


def test_stub_reads_a_chunked_body(stubs):
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", stubs.own.port, timeout=3)
    conn.request("POST", "/v1/chat/completions", body=iter([b'{"a"', b": 1}"]), headers={"Transfer-Encoding": "chunked"}, encode_chunked=True)
    assert conn.getresponse().status == 200
    conn.close()
    assert stubs.own.last.body == b'{"a": 1}'


def test_two_stubs_cannot_share_a_port(stubs):
    with pytest.raises(OSError):
        Stubs({**FREE_PORTS, "commentary-api": stubs.api.port}, host="127.0.0.1").__enter__()


# the checks in harness.py ---------------------------------------------------------------------------------------------------------


@pytest.fixture
def checks(stubs, tmp_path):
    (tmp_path / "src/main/apigee/apiproxies/p-v1/apiproxy/policies").mkdir(parents=True)
    (tmp_path / "src/main/apigee/apiproxies/p-v1/apiproxy/policies/AM-Example.xml").write_text("<a/>")
    return Gateway(emulator.Emulator(), stubs, None, tmp_path)


def error(status=429, code="token_quota_exceeded", body=None, headers=None, message="Too many tokens."):
    body = body or {"error": {"code": code, "message": message, "request_id": "r1"}}
    given = {"Content-Type": "application/json", "X-Request-Id": "r1", "Retry-After": "30"} if headers is None else headers
    return Answer(status, list(given.items()), json.dumps(body).encode(), 0.01)


def test_a_right_error_passes(checks):
    checks.assert_error(error(), 429, "token_quota_exceeded")


@pytest.mark.parametrize("answer", [
    pytest.param(error(status=503), id="wrong status"),
    pytest.param(error(code="other"), id="wrong code"),
    pytest.param(error(body={"fault": {"faultstring": "x", "detail": {"errorcode": "policies.ratelimit.QuotaViolation"}}}), id="Apigee's own shape"),
    pytest.param(error(body={"error": {"code": "token_quota_exceeded", "message": "x", "request_id": "r1", "policy": "x"}}), id="one field more"),
    pytest.param(error(headers={"Content-Type": "application/json", "X-Request-Id": "r2", "Retry-After": "30"}), id="another request id"),
    pytest.param(error(headers={"Content-Type": "application/json", "X-Request-Id": "r1"}), id="no Retry-After"),
    pytest.param(error(headers={"Content-Type": "application/json", "X-Request-Id": "r1", "Retry-After": "-1"}), id="Retry-After in the past"),
    pytest.param(error(headers={"Content-Type": "text/plain", "X-Request-Id": "r1", "Retry-After": "30"}), id="not JSON"),
    pytest.param(error(message="Policy AM-Example failed"), id="a policy's name"),
    pytest.param(error(message="cannot reach http://host.docker.internal/x"), id="a backend's address"),
    pytest.param(error(message="java.lang.NullPointerException at com.x"), id="a stack trace"),
])
def test_wrong_errors_do_not_pass(checks, answer):
    with pytest.raises(AssertionError):
        checks.assert_error(answer, 429, "token_quota_exceeded")


def test_patience_knows_both_shapes_of_too_many_at_once(monkeypatch):
    slow = [error(code="rate_limited"), error(body={"error": "temporarily_unavailable", "error_description": "x"}), Answer(200, [], b"{}", 0)]
    monkeypatch.setattr(Client, "send", lambda self, *a, **k: slow.pop(0))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    assert Client("http://127.0.0.1:1").patient("GET", "/").status == 200 and not slow


def test_accepted_until():
    answers = [Answer(200, [], b"{}", 0)] * 3 + [error()]
    assert accepted_until(lambda: answers.pop(0), "token_quota_exceeded") == 3
    with pytest.raises(AssertionError):
        accepted_until(lambda: Answer(200, [], b"{}", 0), "token_quota_exceeded", most=5)


# test data ------------------------------------------------------------------------------------------------------------------------


def test_every_app_has_a_product_and_a_limit_it_can_reach():
    known = set(testdata.VARIANTS) | {"commentary-free", "commentary-partner", "llm-internal"}
    assert {p for names in testdata.APPS.values() for p in names} <= known


def test_the_real_products_can_be_varied(pair):
    real = testdata.real_products()
    if not {"commentary-free", "commentary-partner", "llm-internal"} <= real.keys():
        pytest.skip("gateway/products is not complete yet")
    data = testdata.TestData(list(real.values()), {}, pair)
    by_name = {p["name"]: p for p in data.products}
    assert len(by_name) == len(real) + len(testdata.VARIANTS)
    for name, variant in testdata.VARIANTS.items():
        # a copy may differ in its limits, and where a test is about them in its scopes or models, but in nothing else
        base = real[variant.base]
        changed = {k for k in base.keys() | by_name[name].keys() if base.get(k) != by_name[name].get(k)} - {"name", "displayName"}
        may_change = {f for fields in testdata._FIELDS.values() for f in fields}
        may_change |= {"llmOperationGroup"} if "llmOperationGroup" in base else set()  # it repeats the token limit
        assert [{**o, "llmTokenQuota": 0} for o in testdata.llm_operations(by_name[name])] == [{**o, "llmTokenQuota": 0} for o in testdata.llm_operations(base)]
        may_change |= ({"scopes"} if variant.scopes is not None else set()) | (set() if variant.gemini else {"attributes"})
        assert changed <= may_change, f"{name} is no longer the real product: {changed - may_change}"
        if variant.requests is None:
            assert not {f for fields in testdata._FIELDS.values() for f in fields} & by_name[name].keys()
            continue
        assert testdata.limit(by_name[name], "requests") == (variant.requests[0], 1, variant.requests[1])
        assert testdata.limit(by_name[name], "tokens") == (variant.tokens[0], 1, variant.tokens[1])
    assert data.gemini in testdata.models(by_name["test-llm-wide"])
    assert testdata.models(by_name["test-llm-own-only"]) == ["cricket-commentary"]
    assert testdata.real_products() == real, "a variant changed the real product"
    files = data.files()
    assert json.loads(json.dumps(files)) == files
    assert not any("credentials" in a for a in files["developerapps"])
    data.read_credentials([{"name": a["name"], "credentials": [{"consumerKey": f"key-{a['name']}", "consumerSecret": "s3cret"}]} for a in files["developerapps"]])
    assert data.apps["llm"].client_id == "key-llm" and "s3cret" not in repr(data.apps)


def test_wait_for_room_only_near_the_end_of_the_hour():
    slept = []
    testdata.wait_for_room(45, now=lambda: 7200 + 1000, sleep=slept.append)
    testdata.wait_for_room(45, now=lambda: 7200 + 3580, sleep=slept.append)
    assert slept == [21]


# emulator.py ----------------------------------------------------------------------------------------------------------------------


def test_the_deployed_zip_has_src_on_top_and_no_test_keys(tmp_path):
    for name in ("apiproxies/a-v1/apiproxy/a-v1.xml", "sharedflows/s/sharedflowbundle/s.xml", "environments/test/deployments.json", "tests/t/maps.json"):
        path = tmp_path / "src/main/apigee" / name
        path.parent.mkdir(parents=True)
        path.write_text("x")
    (tmp_path / "src/tests/gateway").mkdir(parents=True)
    (tmp_path / "src/tests/gateway/maps.json").write_text("x")
    names = zipfile.ZipFile(io.BytesIO(emulator.workspace_zip(tmp_path))).namelist()
    assert len(names) == 3 and all(n.startswith("src/main/apigee/") for n in names) and not any("tests" in n for n in names)
    assert emulator.workspace_proxies(tmp_path) == ["a-v1"]


def test_a_container_of_somebody_else_is_left_alone(monkeypatch):
    calls = []

    def docker(*args, **_):
        calls.append(args[0])
        return "29" if args[0] == "version" else json.dumps([{"Config": {"Labels": {}}, "State": {"Running": True}}])

    monkeypatch.setattr(emulator, "_docker", docker)
    e = emulator.Emulator()
    for action in (e.start, e.stop, e.reset, lambda: e.load({}), lambda: e.deploy(HERE)):
        with pytest.raises(emulator.EmulatorError, match="left alone"):
            action()
    assert set(calls) == {"version", "container"}


def test_the_container_is_limited_and_only_on_the_loopback_address(monkeypatch):
    calls = []

    def docker(*args, **_):
        calls.append(args)
        return {"version": "29", "container": "", "image": "abc"}.get(args[0], "")

    monkeypatch.setattr(emulator, "_docker", docker)
    emulator.Emulator(18080, 18998).start()
    run = next(c for c in calls if c[0] == "run")
    ports = [run[i + 1] for i, a in enumerate(run) if a == "-p"]
    assert ports == ["127.0.0.1:18080:8080", "127.0.0.1:18998:8998"]
    assert run[run.index("--pull") + 1] == "never" and run[run.index("--name") + 1] == "apigee-emulator-commentary" and "--memory" in run
    assert "--privileged" not in run


def test_management_calls(monkeypatch, stubs):
    """Against a stub on the control port: the right verbs, paths and body formats."""
    monkeypatch.setattr(emulator.Emulator, "_own", lambda self: {"Config": {}})
    e = emulator.Emulator(control_port=stubs.api.port)
    monkeypatch.setattr(stubs.api, "answer", lambda request, b: (200, {}, b'[{"application": "a-v1"}]'))
    monkeypatch.setattr(emulator, "workspace_zip", lambda _: b"zip")
    monkeypatch.setattr(emulator, "workspace_proxies", lambda _: ["a-v1"])
    assert e.answers()
    e.reset()
    e.load({"products": [{"name": "p"}], "maps": []})
    e.deploy(HERE)
    seen = [(r.method, r.path) for r in stubs.api.received]
    assert seen == [
        ("GET", "/v1/emulator/tree"), ("POST", "/v1/emulator/reset"), ("POST", "/v1/emulator/setup/tests"),
        ("POST", "/v1/emulator/deploy?environment=test"), ("GET", "/v1/emulator/tree"),
    ]
    load, deploy = stubs.api.received[2:4]
    assert load.header("Content-Type").startswith("multipart/form-data; boundary=") and b'name="file"; filename="testdata.zip"' in load.body
    packed = load.body.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]
    assert json.loads(zipfile.ZipFile(io.BytesIO(packed)).read("products.json")) == [{"name": "p"}]
    assert (deploy.header("Content-Type"), deploy.body) == ("application/zip", b"zip")


# measure.py -----------------------------------------------------------------------------------------------------------------------


def test_percentiles():
    values = list(range(1, 201))
    assert measure.percentile(values, 0.5) == 100 and measure.percentile(values, 0.95) == 190 and measure.percentile([3.0], 0.95) == 3.0


def test_measure_wants_enough_requests():
    done = subprocess.run([sys.executable, str(HERE / "measure.py"), "--requests", "50"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
    assert done.returncode == 2 and "too few" in done.stderr


# the marks ------------------------------------------------------------------------------------------------------------------------


def _design_quotes():
    for path in sorted(HERE.glob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "design":
                yield path.name, node.lineno, node.args[0]


def test_every_quoted_line_is_still_in_the_design():
    design = re.sub(r"\s+", " ", (HERE.parent / "DESIGN.md").read_text(encoding="utf-8"))
    quotes = list(_design_quotes())
    assert len(quotes) > 40
    gone = [f"{name}:{line}: {ast.unparse(arg)}" for name, line, arg in quotes if not isinstance(arg, ast.Constant) or re.sub(r"\s+", " ", arg.value) not in design]
    assert not gone, "DESIGN.md no longer says this; change the test or the design:\n" + "\n".join(gone)


def test_every_gateway_test_says_what_it_proves(request):
    ours = [i for i in request.session.items if "gw" in getattr(i, "fixturenames", ())]
    assert [i.name for i in ours if not (i.get_closest_marker("design") or i.get_closest_marker("beyond_design"))] == []


def test_nothing_keeps_running(stubs):
    before = threading.active_count()
    with Stubs(FREE_PORTS, host="127.0.0.1"):
        assert threading.active_count() >= before + 3
    end = time.monotonic() + 3
    while threading.active_count() > before and time.monotonic() < end:
        time.sleep(0.05)
    assert threading.active_count() <= before
