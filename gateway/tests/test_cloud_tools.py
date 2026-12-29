"""make_apps.py and cloud_check.py without Google Cloud: the Apigee API is a small stand-in, and nothing leaves this computer."""

import json
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import cloud_check  # noqa: E402
import make_apps  # noqa: E402
import mcp_client  # noqa: E402
from client import EVENT, Answer  # noqa: E402


@pytest.fixture(autouse=True)
def synthetic_events(tmp_path, monkeypatch):
    # A checkout has no data/processed/events_test.jsonl. Never use personal data in CI.
    sample = tmp_path / "test.jsonl"
    sample.write_text("".join(json.dumps({"event": {**EVENT, "number": i}}) + "\n" for i in range(40)), encoding="utf-8")
    monkeypatch.setattr(cloud_check, "TEST_SET", sample)


class Apigee:
    """The few calls the two scripts make. A new key is pending until it is approved, as with approvalType manual."""

    def __init__(self, targets=None):
        self.developers, self.apps, self.approved, self.calls = set(), {}, set(), []
        self.targets, self.refuse_put = targets or {}, 0
        self.trial = {
            "": {"billingType": "EVALUATION"},
            "envgroups/prod": {"hostnames": ["api.example.com"]},
            "environments/prod/targetservers/backup-llm": {"host": "backup-llm.example.run.app"},
            "environments/prod/targetservers/vertex-ai": {"host": "unused.invalid"},
        }

    def __call__(self, method, path, body=None, raw=False):
        self.calls.append((method, path.split("/keys/")[0]))
        parts = path.split("?")[0].split("/")
        if method == "GET" and path in self.trial:
            return 200, self.trial[path]
        if path.startswith("environments/"):
            if method == "GET":
                return (200, dict(self.targets)) if self.targets else (404, "no")
            if self.refuse_put and body["host"] == cloud_check.NOWHERE:
                return 500, "broken"
            self.targets = dict(body)
            return 200, body
        if path == "developers":
            self.developers.add(body["email"])
            return 201, body
        if len(parts) == 2:
            return (200, {}) if parts[1] in self.developers else (404, "no such developer")
        if len(parts) == 3:
            name = body["name"]
            assert body.get("scopes", []) == ([] if name == "commentary-api" else ["commentary.write"])
            links = [{"apiproduct": product, "status": "pending"} for product in body["apiProducts"]]
            self.apps[name] = {"name": name, "credentials": [{"consumerKey": f"id/{name}", "consumerSecret": f"secret-{name}", "apiProducts": links}]}
            return 201, self.apps[name]
        if "keys" in parts:
            assert raw and path.endswith("?action=approve") and "id%2F" in path
            self.approved.add((parts[3], parts[-1]))
            for link in self.apps[parts[3]]["credentials"][0]["apiProducts"]:
                if link["apiproduct"] == parts[-1]:
                    link["status"] = "approved"
            return 204, {}
        return (200, self.apps[parts[3]]) if parts[3] in self.apps else (404, "no such app")


def test_apps_are_made_once_and_every_key_is_approved():
    apigee = Apigee()
    first = make_apps.make(apigee)
    assert set(first) == set(make_apps.APPS) and first["demo-tokens"] == ("id/demo-tokens", "secret-demo-tokens")
    assert apigee.approved == {(name, product) for name, (product, _) in make_apps.APPS.items()}
    apigee.calls.clear()
    assert make_apps.make(apigee) == first
    assert all(method == "GET" for method, _ in apigee.calls)


def test_agent_has_its_own_key_and_exactly_two_products(tmp_path):
    api = Apigee()
    made = make_apps.make(api, mcp=True)
    assert {p for name, p in api.approved if name == "demo-agent"} == {"commentary-free", "commentary-mcp"}
    api.calls.clear()
    assert make_apps.make(api, mcp=True) == made
    assert all(method == "GET" for method, _ in api.calls)
    out = tmp_path / "keys.env"
    make_apps.write(out, "api.example.com", made)
    keys = cloud_check.read_keys(out)
    assert (keys["MCP_ID"], keys["MCP_SECRET"]) == made["demo-agent"] != made["demo-partner"]


@pytest.mark.parametrize("problem", ["missing", "extra", "revoked", "duplicate"])
def test_agent_refuses_unexpected_grants(problem):
    api = Apigee()
    make_apps.make(api, mcp=True)
    links = api.apps["demo-agent"]["credentials"][0]["apiProducts"]
    if problem == "missing":
        links.pop()
    elif problem == "extra":
        links.append({"apiproduct": "commentary-partner"})
    elif problem == "revoked":
        links[1]["status"] = "revoked"
    else:
        links[1] = links[0]
    api.calls.clear()
    with pytest.raises(SystemExit, match="usable key for demo-agent"):
        make_apps.make(api, mcp=True)
    assert all(method == "GET" for method, _ in api.calls)


def test_the_products_of_the_apps_exist():
    folder = Path(make_apps.__file__).resolve().parents[1] / "products"
    products = {json.loads(p.read_text(encoding="utf-8"))["name"] for p in folder.rglob("*.json")}
    assert {product for product, _ in make_apps.APPS.values()} <= products


def test_a_missing_product_is_said_plainly():
    apigee = Apigee()
    call = lambda method, path, body=None, raw=False: (400, "product demo-requests unknown") if path.endswith("/apps") else apigee(method, path, body, raw)
    with pytest.raises(SystemExit, match="demo-partner.*commentary-partner"):
        make_apps.make(call)


def test_the_key_file_is_read_back_and_private(tmp_path):
    out = tmp_path / "gateway-apps.env"
    out.write_text("old", encoding="utf-8")
    make_apps.write(out, "api.example.com", {"demo-partner": ("a", "b"), "commentary-api": ("c", "d")})
    assert cloud_check.read_keys(out) == {"GATEWAY_BASE_URL": "https://api.example.com", "PARTNER_ID": "a", "PARTNER_SECRET": "b", "LLM_ID": "c", "LLM_SECRET": "d"}
    if sys.platform != "win32":
        assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_keys_are_never_printed(tmp_path, monkeypatch, capsys):
    given = []
    monkeypatch.setattr(make_apps, "gcloud", lambda *args, given_to=given, given=None: given_to.append((args, given)) or "token")
    monkeypatch.setattr(make_apps, "caller", lambda org, token: Apigee())
    assert make_apps.main(["--org", "example-project", "--env-group-host", "api.example.com", "--out", str(tmp_path / "k.env"), "--llm-secret", "s"]) == 0
    said = capsys.readouterr().out
    assert "secret-" not in said and "id/" not in said
    assert given[1][1] == "id/commentary-api" and "id/commentary-api" not in given[1][0], "the key goes in through stdin, not as an argument"


@pytest.mark.parametrize("path,wrong", [
    ("", {"billingType": "PAYG"}),
    ("envgroups/prod", {"hostnames": ["another.example.com"]}),
    ("environments/prod/targetservers/vertex-ai", {"host": "aiplatform.googleapis.com"}),
    ("environments/prod/targetservers/backup-llm", {"host": "unused.invalid"}),
])
def test_wrong_cloud_setup_stops_before_writing(path, wrong):
    api = Apigee()
    api.trial[path] = wrong
    with pytest.raises(SystemExit):
        make_apps.check_trial(api, "prod", "api.example.com")
    assert all(method == "GET" for method, _ in api.calls)


def test_revoked_grants_stay_revoked():
    api = Apigee()
    make_apps.make(api)
    api.apps["demo-partner"]["credentials"][0]["apiProducts"][0]["status"] = "revoked"
    api.calls.clear()
    with pytest.raises(SystemExit, match="usable key"):
        make_apps.make(api)
    assert all(method == "GET" for method, _ in api.calls)


def test_an_error_cannot_echo_a_credential():
    with pytest.raises(SystemExit, match="HTTP 400") as exc:
        make_apps.must((400, "bad key secret-value"), "approval failed")
    assert "secret-value" not in str(exc.value)


def test_failover_refuses_a_different_project(tmp_path):
    path = tmp_path / "gateway-apps.env"
    make_apps.write(path, "api.example.com", {}, "example-project")
    with pytest.raises(SystemExit) as exc:
        cloud_check.main(["--keys", str(path), "--org", "different-project", "--failover"])
    assert exc.value.code == 2


@pytest.mark.parametrize("bad", ["http://127.0.0.1", "https://host.invalid/path", "https://user@host.invalid", "https://h.invalid?x"])
def test_mcp_file_rejects_untrusted_origin(tmp_path, bad, monkeypatch):
    path = tmp_path / "keys.env"
    path.write_text(f"GATEWAY_BASE_URL={bad}\nMCP_ID=demo\nMCP_SECRET=test\n", encoding="utf-8")
    monkeypatch.setattr(mcp_client, "post", lambda *_: pytest.fail("sent a request"))
    assert mcp_client.main(["--keys", str(path)]) == 2


@pytest.mark.parametrize("stateless", [False, True])
def test_agent_reads_only_the_agent_credentials(tmp_path, monkeypatch, stateless):
    path = tmp_path / "keys.env"
    make_apps.write(path, "api.example.com", make_apps.make(Apigee(), mcp=True))
    methods = []

    def post(url, raw, headers, timeout):
        if url.endswith("/token"):
            assert headers["Authorization"] == "Basic " + mcp_client.base64.b64encode(b"id/demo-agent:secret-demo-agent").decode()
            return 200, {}, '{"access_token":"temporary"}'
        if "Authorization" not in headers:
            return 401, {}, ""
        assert headers["Authorization"] == "Bearer temporary"
        message = json.loads(raw)
        method = message["method"]
        methods.append(method)
        if method == "notifications/initialized":
            return 202, {}, ""
        if method == "tools/call":
            assert message["params"]["arguments"] == {"body": mcp_client.SAMPLE_EVENT}
        result = {
            "initialize": {"protocolVersion": mcp_client.SESSION_VERSIONS[0]},
            "server/discover": {"supportedVersions": [mcp_client.STATELESS_VERSION]},
            "tools/list": {"tools": [{"name": mcp_client.TOOL, "inputSchema": {"properties": {"body": {"type": "object"}}}}]},
            "tools/call": {"content": [{"type": "text", "text": "Four!"}]},
        }[method]
        return 200, {}, json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result})

    monkeypatch.setattr(mcp_client, "post", post)
    flags = ["--stateless"] if stateless else []
    assert mcp_client.main(["--keys", str(path), *flags]) == 0
    opening = ["server/discover"] if stateless else ["initialize", "notifications/initialized"]
    assert methods == opening + ["tools/list", "tools/call"]


def test_cloud_credentials_require_https(tmp_path):
    path = tmp_path / "gateway-apps.env"
    path.write_text("GATEWAY_BASE_URL=http://api.example.com", encoding="utf-8")
    with pytest.raises(SystemExit, match="HTTPS"):
        cloud_check.read_keys(path)


# cloud_check ----------------------------------------------------------------------------------------------------------------------

TARGET = {"name": "own-llm", "host": "commentary-llm-abc.a.run.app", "port": 443, "isEnabled": True, "sSLInfo": {"enabled": True}}


class Gateway(cloud_check.Check):
    """Real logic, no network: the own model answers as long as its target server points to it."""

    def __init__(self, apigee, slow=0):
        super().__init__({"GATEWAY_BASE_URL": "https://api.example.com"}, say=lambda text: None, sleep=lambda seconds: None)
        self.apigee, self.slow = apigee, slow

    def ask_model(self):
        self.slow -= 1
        route = "backup-failover" if self.apigee.targets["host"] == cloud_check.NOWHERE else "own"
        return Answer(504 if self.slow >= 0 else 200, [("X-LLM-Route", route)], b'{"model": "second"}', 0.1)

    def line(self, app, event):
        return self.ask_model(), {"status": 200, "facts_right": True, "outcome": event["delivery"]["outcome"]}


def test_failover_puts_the_own_model_back():
    apigee = Apigee(TARGET)
    result = Gateway(apigee, slow=3).failover(apigee, "prod")
    assert (result["backup_model"], result["answered"], result["own_model_back"]) == ("second", 3, True)
    assert apigee.targets == TARGET, "every field must be as it was"


def test_the_own_model_comes_back_even_when_the_test_breaks():
    apigee = Apigee(TARGET)
    gateway = Gateway(apigee)
    gateway.line = lambda app, event: 1 / 0
    with pytest.raises(ZeroDivisionError):
        gateway.failover(apigee, "prod")
    assert apigee.targets == TARGET


def test_an_unfinished_earlier_run_is_not_taken_for_the_normal_state():
    apigee = Apigee({**TARGET, "host": cloud_check.NOWHERE})
    with pytest.raises(SystemExit, match="terraform apply"):
        Gateway(apigee).failover(apigee, "prod")
    assert [method for method, _ in apigee.calls] == ["GET"]


class Limited(cloud_check.Check):
    def __init__(self, allowed, leak=(), code="request_quota_exceeded"):
        super().__init__({"GATEWAY_BASE_URL": "https://api.example.com"}, say=lambda text: None)
        self.allowed, self.leak, self.code, self.calls = allowed, leak, code, 0

    def line(self, app, event):
        self.calls += 1
        good = self.calls <= self.allowed or self.calls in self.leak
        body = b"{}" if good else json.dumps({"error": {"code": self.code}}).encode()
        return Answer(200 if good else 429, [] if good else [("Retry-After", "60")], body, 0.1), {}


@pytest.mark.parametrize("leak,blocked", [((), 10), ((8,), 9)])
def test_a_limit_that_leaks_is_not_reported_as_perfect(leak, blocked):
    result = Limited(5, leak).limit("DEMO_REQUESTS", "request_quota_exceeded")
    assert (result["served"], result["over_limit_sent"], result["over_limit_blocked"]) == (5, 10, blocked)


def test_a_limit_that_never_comes_or_is_another_one_stops_the_check():
    with pytest.raises(SystemExit, match="expected request_quota_exceeded"):
        Limited(1000).limit("DEMO_REQUESTS", "request_quota_exceeded")
    with pytest.raises(SystemExit, match="rate_limited"):
        Limited(2, code="rate_limited").limit("DEMO_REQUESTS", "request_quota_exceeded")


def test_a_used_up_allowance_is_said():
    assert "used up before" in Limited(0).limit("DEMO_REQUESTS", "request_quota_exceeded")["note"]


def test_demo_will_not_count_templates_as_backup_or_ignore_a_failed_check():
    good = {"status": 200, "model": "base-qwen", "guardrail": "pass", "facts_right": True}
    result = {
        "refusals": {"wrong_secret": 401, "no_token": [401]},
        "lines": {"asked": 12, "model_lines": 12, "answered": 12, "facts_right": 12},
        "request_limit": Limited(5).limit("DEMO_REQUESTS", "request_quota_exceeded"),
        "token_limit": Limited(7, code="token_quota_exceeded").limit("DEMO_TOKENS", "token_quota_exceeded"),
        "failover": {"backup_model": "base-qwen", "rows": [good] * 3, "answered": 3, "facts_right": 3, "own_model_back": True},
    }
    assert cloud_check.failures(result) == []
    result["failover"]["rows"] = [good, good, {**good, "model": "template-fallback", "guardrail": "fallback"}]
    assert cloud_check.failures(result) == ["expected three model lines from the backup"]
    result["failover"]["rows"] = [{**good, "model": "template-fallback", "guardrail": "backend_error"}] * 3
    result["lines"]["model_lines"] = 11
    result["refusals"]["wrong_secret"] = 200
    result["request_limit"]["over_limit_blocked"] = 9
    result["token_limit"]["every_blocked_call_had_retry_after"] = False
    assert len(cloud_check.failures(result)) == 5


def test_demo_stops_before_network_when_events_are_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud_check, "TEST_SET", tmp_path / "absent")
    with pytest.raises(SystemExit, match="Missing"):
        cloud_check.run(None, 12)


def test_failure_report_is_written_and_command_fails(tmp_path, monkeypatch):
    path, report = tmp_path / "gateway-apps.env", tmp_path / "proof.json"
    make_apps.write(path, "api.example.com", {}, "example-project")
    monkeypatch.setattr(cloud_check, "run", lambda *args: {"failures": ["a test failed"]})
    assert cloud_check.main(["--keys", str(path), "--out", str(report)]) == 1
    assert json.loads(report.read_text())["failures"] == ["a test failed"]
