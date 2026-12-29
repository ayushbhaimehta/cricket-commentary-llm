"""gateway/tools: build.py on small made-up bundles, every kind of mistake it should catch and what its outputs hold.

deploy.sh is run against stand-ins for apigeecli, gcloud and curl that remember what was deployed.

No Docker, no network. Run alone with: python -m pytest gateway/tests/test_tools.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
import yaml

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def test_managed_mcp_uses_the_same_bearer_checks_as_rest():
    """The emulator cannot import the managed proxy. Compare its full auth sequence with the tested REST path."""
    sequences = []
    for name in ("commentary-v1", "commentary-mcp-v1"):
        folder = TOOLS.parent / "proxies" / name / "apiproxy"
        steps = list(ET.parse(folder / "proxies/default.xml").iter("Step"))
        names = [step.findtext("Name") for step in steps]
        start = names.index("KVM-PublicKey")
        end = names.index("SA-Client", start)
        assert names[start:end] == ["KVM-PublicKey", "VJWT-Commentary", "RF-InvalidToken", "OA-VerifyToken",
                                    "RF-InvalidToken", "RF-InsufficientScope"]
        sequence = []
        for step in steps[start:end]:
            policy = ET.parse(folder / "policies" / (step.findtext("Name") + ".xml"))
            sequence.append((step.findtext("Condition"), ET.canonicalize(ET.tostring(policy.getroot()), strip_text=True)))
        sequences.append(sequence)
    assert sequences[0] == sequences[1]


_spec = importlib.util.spec_from_file_location("gateway_build", TOOLS / "build.py")
build = importlib.util.module_from_spec(_spec)
sys.modules["gateway_build"] = build  # dataclasses look their module up here
_spec.loader.exec_module(build)

DESIGN = build.Design(
    proxies={"commentary-v1": ("/front/v1",), "agent-v1": ("/agent/v1",)},
    sharedflows=("sf-log-v1",),
    target_servers=("commentary-api",),
    kvms={"gateway-config": ("gcp-project",)},
    oas={"commentary-v1": "validation"},
    not_local=("agent-v1",),
)

FRONT = "proxies/commentary-v1/apiproxy"
FLOW = "sharedflows/sf-log-v1/sharedflowbundle"
FILES = {
    f"{FRONT}/commentary-v1.xml": '<APIProxy name="commentary-v1"/>',
    f"{FRONT}/policies/FC-Log.xml": '<FlowCallout name="FC-Log"><SharedFlowBundle>sf-log-v1</SharedFlowBundle></FlowCallout>',
    f"{FRONT}/policies/KVM-Config.xml": """<KeyValueMapOperations name="KVM-Config" mapIdentifier="gateway-config">
  <Scope>environment</Scope><Get assignTo="private.project"><Key><Parameter>gcp-project</Parameter></Key></Get>
</KeyValueMapOperations>""",
    f"{FRONT}/policies/OAS-Check.xml": '<OASValidation name="OAS-Check"><OASResource>oas://commentary.yaml</OASResource></OASValidation>',
    f"{FRONT}/policies/JS-Count.xml": '<Javascript name="JS-Count"><ResourceURL>jsc://count.js</ResourceURL></Javascript>',
    f"{FRONT}/resources/jsc/count.js": "var tokens = 1;\n",
    f"{FRONT}/proxies/default.xml": """<ProxyEndpoint name="default">
  <PreFlow><Request><Step><Name>OAS-Check</Name></Step><Step><Name>KVM-Config</Name></Step></Request><Response/></PreFlow>
  <PostClientFlow><Response><Step><Name>FC-Log</Name></Step></Response></PostClientFlow>
  <HTTPProxyConnection><BasePath>/front/v1</BasePath></HTTPProxyConnection>
  <RouteRule name="default"><TargetEndpoint>backend</TargetEndpoint></RouteRule>
</ProxyEndpoint>""",
    f"{FRONT}/targets/backend.xml": """<?xml version="1.0" encoding="UTF-8"?>
<!-- the backend -->
<TargetEndpoint name="backend">
  <PreFlow><Response><Step><Name>JS-Count</Name></Step></Response></PreFlow>
  <HTTPTargetConnection>
    <!-- only the gateway may call it -->
    <Authentication><GoogleIDToken><Audience ref="private.audience"/></GoogleIDToken></Authentication>
    <SSLInfo><Enabled>true</Enabled></SSLInfo>
    <LoadBalancer><Server name="commentary-api"/></LoadBalancer>
  </HTTPTargetConnection>
</TargetEndpoint>""",
    "proxies/agent-v1/apiproxy/agent-v1.xml": '<APIProxy name="agent-v1"/>',
    "proxies/agent-v1/apiproxy/proxies/default.xml": """<ProxyEndpoint name="default">
  <HTTPProxyConnection><BasePath>/agent/v1</BasePath></HTTPProxyConnection>
</ProxyEndpoint>""",
    f"{FLOW}/sf-log-v1.xml": '<SharedFlowBundle name="sf-log-v1"/>',
    f"{FLOW}/policies/AM-Entry.xml": '<AssignMessage name="AM-Entry"/>',
    f"{FLOW}/policies/ML-Write.xml": """<MessageLogging name="ML-Write"><CloudLogging>
  <LogName>projects/{organization.name}/logs/gateway</LogName></CloudLogging></MessageLogging>""",
    f"{FLOW}/sharedflows/default.xml": """<SharedFlow name="default">
  <Step><Name>AM-Entry</Name></Step><Step><Name>ML-Write</Name></Step>
</SharedFlow>""",
    "products/commentary-free.json": json.dumps({
        "name": "commentary-free", "environments": ["test", "prod"],
        "operationGroup": {"operationConfigs": [{"apiSource": "commentary-v1", "operations": [{"resource": "/lines"}]}]},
    }),
    "products/agents.json": json.dumps({
        "name": "agents", "environments": ["test"],
        "payloadOperationGroup": {"operationConfigs": [{"apiSource": "agent-v1", "operations": [{"operation": "tools/list"}]}]},
    }),
    "debugmask.json": json.dumps({"variables": list(build.ALWAYS_HIDDEN)}),
    "openapi/commentary.yaml": """openapi: 3.0.3
info: {title: Commentary, version: '1.0'}
servers:
- url: https://api.example.com/front/v1
  description: the gateway
paths:
  /lines:
    post:
      security: [{oauth2: [commentary.write]}]
      responses:
        '200': {description: one line}
  /health:
    get:
      responses:
        '200': {description: fine}
components:
  securitySchemes:
    oauth2: {type: oauth2, flows: {clientCredentials: {tokenUrl: 'https://api.example.com/oauth/v1/token', scopes: {}}}}
  schemas:
    Health: {type: object}
""",
}


@pytest.fixture
def gateway(tmp_path) -> Path:
    root = tmp_path / "gateway"
    for name, text in FILES.items():
        put(root, name, text)
    return root


def put(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def swap(root: Path, name: str, old: str, new: str) -> None:
    text = (root / name).read_text(encoding="utf-8")
    assert old in text
    put(root, name, text.replace(old, new))


def test_the_good_bundles_have_no_faults(gateway):
    assert build.check(gateway, DESIGN) == []


# (what is wrong, file, text in it, what to put there, what the one fault must say)
MISTAKES = [
    ("broken XML", f"{FRONT}/targets/backend.xml", "</TargetEndpoint>", "</Target>", "targets/backend.xml: not well-formed XML"),
    ("missing policy", f"{FRONT}/proxies/default.xml", "<Name>OAS-Check</Name></Step>", "<Name>OAS-Check</Name></Step><Step><Name>VA-Key</Name></Step>", "'VA-Key', which does not exist"),
    ("unused policy", f"{FLOW}/sharedflows/default.xml", "<Step><Name>AM-Entry</Name></Step>", "", "policies/AM-Entry.xml: no Step uses this policy"),
    ("policy named differently", f"{FRONT}/policies/JS-Count.xml", 'name="JS-Count"', 'name="JS-Counts"', "policies/JS-Count.xml: the name inside is 'JS-Counts'"),
    ("endpoint named differently", f"{FRONT}/proxies/default.xml", 'ProxyEndpoint name="default"', 'ProxyEndpoint name="main"', "proxies/default.xml: the name inside is 'main'"),
    ("bundle named differently", f"{FLOW}/sf-log-v1.xml", 'name="sf-log-v1"', 'name="sf-log"', "sf-log-v1.xml: the name inside is 'sf-log'"),
    ("missing shared flow", f"{FRONT}/policies/FC-Log.xml", ">sf-log-v1<", ">sf-logs-v1<", "'sf-logs-v1', which does not exist"),
    ("unknown target server", f"{FRONT}/targets/backend.xml", 'Server name="commentary-api"', 'Server name="commentary"', "target server 'commentary' is not in the design"),
    ("missing target endpoint", f"{FRONT}/proxies/default.xml", ">backend<", ">backends<", "'backends', which does not exist"),
    ("unknown map", f"{FRONT}/policies/KVM-Config.xml", 'mapIdentifier="gateway-config"', 'mapIdentifier="config"', "map 'config' is not in the design"),
    ("unknown entry in a map", f"{FRONT}/policies/KVM-Config.xml", ">gcp-project<", ">project<", "no entry 'project'"),
    ("map of the wrong scope", f"{FRONT}/policies/KVM-Config.xml", "<Scope>environment<", "<Scope>apiproxy<", "another Scope"),
    ("quota without a source", f"{FRONT}/policies/JS-Count.xml", None, '<Quota name="JS-Count"><UseQuotaConfigInAPIProduct stepName="KVM-Config"/></Quota>', "takes its limit from 'KVM-Config'"),
    ("missing script", f"{FRONT}/policies/JS-Count.xml", "count.js", "counts.js", "resources/jsc/counts.js, which does not exist"),
    ("own copy of the OpenAPI file", f"{FRONT}/resources/oas/commentary.yaml", None, "openapi: 3.0.3", "a copy here would be ignored"),
    ("base path not in the design", f"{FRONT}/proxies/default.xml", ">/front/v1<", ">/front/v2<", "/front/v2 is not in the design"),
    ("base path used twice", f"{FRONT}/proxies/default.xml", ">/front/v1<", ">/agent/v1<", "/agent/v1 is already used by agent-v1"),
    ("product for an unknown proxy", "products/commentary-free.json", '"commentary-v1"', '"commentary-v2"', "proxy 'commentary-v2' is not in the design"),
    ("product named differently", "products/commentary-free.json", '"name": "commentary-free"', '"name": "free"', "the name inside is 'free'"),
    ("mask without the header", "debugmask.json", '"request.header.Authorization", ', "", "would show request.header.Authorization"),
    ("mask that is not JSON", "debugmask.json", "{", "", "debugmask.json: cannot be used"),
    ("product that is not JSON", "products/commentary-free.json", "}", "", "not JSON"),
]


@pytest.mark.parametrize("name, old, new, expected", [m[1:] for m in MISTAKES], ids=[m[0] for m in MISTAKES])
def test_a_mistake_is_found(gateway, name, old, new, expected):
    put(gateway, name, new) if old is None else swap(gateway, name, old, new)
    assert any(expected in fault for fault in build.check(gateway, DESIGN))


# (a policy, the variables that hold its secrets)
SECRET_VARIABLES = [
    ('<VerifyAPIKey name="P"/>', ["verifyapikey.P.client_id", "verifyapikey.P.client_secret"]),
    ('<VerifyJWT name="P"/>', ["jwt.P.payload-json", "jwt.P.claim.subject", "jwt.P.claim.sub", "jwt.P.claim.client_id",
                              "jwt.P.claim.grant", "jwt.P.decoded.claim.sub", "jwt.P.decoded.claim.client_id",
                              "jwt.P.decoded.claim.grant"]),
    ('<OAuthV2 name="P"><Operation>VerifyJWTAccessToken</Operation></OAuthV2>', ["access_token", "client_id"]),
    ('<OAuthV2 name="P"><Operation>GenerateJWTAccessToken</Operation></OAuthV2>', ["oauthv2accesstoken.P.access_token", "oauthv2accesstoken.P.client_id"]),
    ('<Quota name="P"/>', ["ratelimit.P.identifier"]),
    ('<LLMTokenQuota name="P"/>', ["ratelimit.P.identifier"]),
    ('<PromptTokenLimit name="P"/>', ["ratelimit.P.userPromptSource", "ratelimit.P.resolvedUserPrompt"]),
    ('<ServiceCallout name="P"><Request variable="asked"/><Response>answered</Response></ServiceCallout>', ["asked.content", "answered.content"]),
]


@pytest.mark.parametrize("policy, variables", SECRET_VARIABLES, ids=[re.match("<([A-Za-z0-9]+)", p)[1] for p, _ in SECRET_VARIABLES])
def test_a_policy_whose_secrets_the_mask_does_not_name_is_found(gateway, policy, variables):
    put(gateway, f"{FRONT}/policies/P.xml", policy)
    swap(gateway, f"{FRONT}/targets/backend.xml", "<Step>", "<Step><Name>P</Name></Step><Step>")
    assert build.check(gateway, DESIGN) == [f"debugmask.json: a debug session would show {v} (commentary-v1: policies/P.xml)" for v in variables]
    put(gateway, "debugmask.json", json.dumps({"variables": [*build.ALWAYS_HIDDEN, *variables]}))
    assert build.check(gateway, DESIGN) == []


def test_a_missing_and_an_extra_bundle_are_found(gateway):
    (gateway / "sharedflows" / "sf-log-v1").rename(gateway / "sharedflows" / "sf-log-v2")
    faults = build.check(gateway, DESIGN)
    assert any("sf-log-v1: in the design, but" in f for f in faults)
    assert any("sf-log-v2: there is such a sharedflowbundle, but" in f for f in faults)


# Put together at run time, so that a scanner of this repository does not stop at its own test data.
SECRETS = {
    "private key": "-----BEGIN " + "PRIVATE KEY-----",
    "key file": '"private_key' + '_id": "0123"',
    "API key": "AIza" + "Sy" + "A1b2C3d4" * 4 + "x",
    "access token": "ya29." + "a0AbCdEfGhIjKl",
    "JWT": "eyJ" + "hbGciOiJSUzI1NiJ9" + ".eyJ" + "zdWIiOiJ4In0" + ".c2ln",
    "provider token": "sk-" + "abcd1234" * 4,
    "written-out Basic": "Authorization: Basic " + "Y2xpZW50OnNlY3JldA12345" + "==",
    "project in a service account": "apigee-runtime@cricket-live-417" + ".iam.gserviceaccount.com",
    "project in a resource name": "projects/cricket-live-417" + "/locations/us-central1",
    "Cloud Run address": "https://commentary-api-x7k2p9" + "-uc.a.run.app",
    "e-mail address": "someone" + "@" + "mail-provider.com",
}


@pytest.mark.parametrize("secret", SECRETS.values(), ids=SECRETS)
def test_secrets_and_real_names_are_found_and_not_repeated(gateway, secret):
    swap(gateway, f"{FRONT}/policies/FC-Log.xml", "</FlowCallout>", f"<X>{secret}</X></FlowCallout>")
    faults = [f for f in build.check(gateway, DESIGN) if "looks like" in f]
    assert faults and all(f.startswith(f"{FRONT}/policies/FC-Log.xml:1") for f in faults)
    assert not any(secret in f for f in faults)


def test_placeholders_are_no_secrets(gateway):
    for number, text in enumerate((
        "apigee-runtime@example-project.iam.gserviceaccount.com", "developer@example.com", "projects/example-project/locations/us-central1",
        "projects/PROJECT_ID/logs/x", "projects/{organization.name}/logs/x", "https://commentary-api-example.a.run.app", "Authorization: Bearer {private.token}",
        'Send it as "Authorization: Bearer <key>".',
    )):
        put(gateway, f"note{number}.md", text)
    assert build.check(gateway, DESIGN) == []


# bundle ---------------------------------------------------------------------------------------------------------------------------


def test_bundles_have_the_layout_apigee_expects(gateway, tmp_path):
    made = build.bundle_all(tmp_path / "out", None, gateway, DESIGN)
    assert [p.relative_to(tmp_path / "out").as_posix() for p in made] == [
        "sharedflows/sf-log-v1.zip", "proxies/agent-v1.zip", "proxies/commentary-v1.zip", "products/agents.json", "products/commentary-free.json",
    ]
    front = zipfile.ZipFile(made[2])
    assert {"apiproxy/commentary-v1.xml", "apiproxy/proxies/default.xml", "apiproxy/resources/oas/commentary.yaml"} <= set(front.namelist())
    assert all(name.startswith("apiproxy/") for name in front.namelist())
    assert "apiproxy/resources/oas/commentary.yaml" not in zipfile.ZipFile(made[1]).namelist()
    assert "sharedflowbundle/sharedflows/default.xml" in zipfile.ZipFile(made[0]).namelist()


def test_a_proxy_can_be_left_out_with_its_products(gateway, tmp_path):
    made = build.bundle_all(tmp_path, None, gateway, DESIGN, without=("agent-v1",))
    assert [p.name for p in made] == ["sf-log-v1.zip", "commentary-v1.zip", "commentary-free.json"]


def test_the_same_input_gives_the_same_bytes(gateway, tmp_path):
    first = [p.read_bytes() for p in build.bundle_all(tmp_path / "a", "https://api.example.com", gateway, DESIGN)]
    script = gateway / FRONT / "resources/jsc/count.js"
    script.write_bytes(script.read_bytes().replace(b"\n", b"\r\n"))  # as git may write it on Windows; also a new file date
    put(gateway, f"{FRONT}/.DS_Store", "left by a file manager")
    assert [p.read_bytes() for p in build.bundle_all(tmp_path / "b", "https://api.example.com", gateway, DESIGN)] == first


@pytest.mark.parametrize("server", ["https://gateway.example.net", "https://gateway.example.net/", "https://gateway.example.net/front/v1"])
def test_the_server_address_goes_into_the_openapi_file(gateway, tmp_path, server):
    made = build.bundle_all(tmp_path, server, gateway, DESIGN)
    spec = yaml.safe_load(zipfile.ZipFile(made[2]).read("apiproxy/resources/oas/commentary.yaml"))
    assert spec["servers"] == [{"url": "https://gateway.example.net/front/v1", "description": "the gateway"}]
    assert list(spec["paths"]["/lines"]["post"]["responses"]) == ["200"]  # still text, not a number


@pytest.mark.parametrize("use", ["validation", "mcp"])
def test_the_openapi_cuts_are_those_of_the_exporter(use):
    """On the real file. Skipped where the application's packages are not installed."""
    pytest.importorskip("fastapi")
    root = TOOLS.parents[1]
    spec = importlib.util.spec_from_file_location("export_openapi", root / "scripts" / "export_openapi.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    server = "https://gateway.example.net/commentary/v1"
    made = build.openapi_for(use, exporter.render(exporter.build()).encode(), server, "/commentary/v1")
    assert yaml.safe_load(made) == yaml.safe_load(exporter.render(exporter.build(server, use)))


@pytest.mark.parametrize("server", ["gateway.example.net", "ftp://gateway.example.net", "https://gateway.example.net?x=1", "https://gateway.example.net/v2"])
def test_a_bad_server_address_is_refused(gateway, tmp_path, server):
    with pytest.raises(SystemExit, match="--server"):
        build.bundle_all(tmp_path, server, gateway, DESIGN)


# local ----------------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def workspace(gateway, tmp_path):
    out = tmp_path / "local"
    changes = build.local(out, "stub.test", {"commentary-api": 1234}, "http://localhost:8998", "test", gateway, DESIGN)
    return out, changes


def test_the_local_copy_needs_no_google_identity(workspace):
    out, _ = workspace
    text = "".join(p.read_text(encoding="utf-8") for p in (out / "src").rglob("*.xml"))
    assert not re.search("Google|CloudLogging|SSLInfo|ML-Write", text)
    assert "only the gateway may call it" in text  # comments stay, so the copy can be compared with the original
    assert not list(out.rglob("ML-Write.xml"))


def test_the_local_copy_changes_nothing_else(workspace, gateway):
    out, _ = workspace
    apigee = out / "src/main/apigee"
    same = [n for n in FILES if n.startswith((FRONT, FLOW)) and not n.endswith(("backend.xml", "ML-Write.xml", "sharedflows/default.xml"))]
    for name in same:
        assert (apigee / name.replace("proxies/", "apiproxies/", 1)).read_bytes() == (gateway / name).read_bytes()
    assert '<Server name="commentary-api"' in (apigee / "apiproxies/commentary-v1/apiproxy/targets/backend.xml").read_text(encoding="utf-8")


def test_the_local_workspace_has_the_files_of_the_emulator(workspace):
    out, _ = workspace

    def load(name):
        return json.loads((out / "src" / name).read_text(encoding="utf-8"))

    assert load("main/apigee/environments/test/deployments.json") == {"proxies": ["commentary-v1"], "sharedflows": ["sf-log-v1"]}
    assert load("main/apigee/environments/test/targetservers.json") == [{"name": "commentary-api", "host": "stub.test", "port": 1234, "enabled": True}]
    assert load("main/apigee/environments/test/flowhooks.json") == {}
    assert not (out / "src/main/apigee/apiproxies/agent-v1").exists()
    assert [(p["name"], p["environments"]) for p in load("tests/gateway/products.json")] == [("commentary-free", ["test"])]
    assert load("tests/gateway/developerapps.json")[0]["apiProducts"] == ["commentary-free"]
    assert load("tests/gateway/maps.json") == [
        {"name": "gateway-config", "scope": "environment", "environment": "test", "entries": {"gcp-project": "example-project"}},
    ]


def test_every_change_is_reported(workspace):
    _, changes = workspace
    assert changes == [
        "sf-log-v1: policies/ML-Write.xml: policy removed (CloudLogging)",
        "sf-log-v1: sharedflows/default.xml: Step ML-Write removed",
        "agent-v1: left out, the emulator cannot run it",
        "commentary-v1: targets/backend.xml: Authentication removed (GoogleIDToken)",
        "commentary-v1: targets/backend.xml: SSLInfo removed (the stub servers speak plain http)",
        "target server commentary-api: http://stub.test:1234",
        "product agents: left out with its proxy",
        "key value map gateway-config: placeholder values",
        "key value map gateway-keys: empty, the tests put in a key pair made at run time",
    ]


def test_a_google_identity_in_an_unknown_place_stops_the_build(gateway, tmp_path):
    put(gateway, f"{FRONT}/policies/JS-Count.xml", '<Javascript name="JS-Count"><GoogleAccessToken/></Javascript>')
    with pytest.raises(SystemExit, match="JS-Count.xml"):
        build.local(tmp_path / "local", "h", {"commentary-api": 1}, "http://localhost:8998", "test", gateway, DESIGN)


def test_local_can_run_again_but_never_deletes_other_files(gateway, workspace, tmp_path):
    out, _ = workspace
    (out / "src/main/apigee/apiproxies/old").mkdir()
    build.local(out, "h", {"commentary-api": 1}, "http://localhost:8998", "test", gateway, DESIGN)
    assert not (out / "src/main/apigee/apiproxies/old").exists()
    put(tmp_path, "mine/src/thesis.txt", "years of work")
    with pytest.raises(SystemExit, match="did not make"):
        build.local(tmp_path / "mine", "h", {"commentary-api": 1}, "http://localhost:8998", "test", gateway, DESIGN)
    assert (tmp_path / "mine/src/thesis.txt").is_file()


# the real thing -------------------------------------------------------------------------------------------------------------------


def test_the_names_in_build_py_are_those_of_the_design():
    text = (TOOLS.parent / "DESIGN.md").read_text(encoding="utf-8")
    real = build.DESIGN
    names = [*real.proxies, *(paths[0] for paths in real.proxies.values()), *real.sharedflows, *real.target_servers, *real.kvms, *(e for v in real.kvms.values() for e in v)]
    assert [name for name in names if f"`{name}`" not in text] == []


def test_the_command_line_says_faults_with_its_exit_code(gateway):
    done = subprocess.run([sys.executable, str(TOOLS / "build.py"), "--gateway", str(gateway), "check"], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    assert done.returncode == 1 and "oauth-v1: in the design, but there is no such apiproxy" in done.stdout
    assert re.search(r"^\d+ fault\(s\) in 3 bundle\(s\)$", done.stdout, re.M)


# deploy.sh ------------------------------------------------------------------------------------------------------------------------

BASH = next((b for b in (r"C:\Program Files\Git\bin\bash.exe", None if os.name == "nt" else shutil.which("bash")) if b and Path(b).is_file()), None)
needs_bash = pytest.mark.skipif(BASH is None, reason="needs bash (on Windows: Git Bash)")

# $STATE/apis/NAME and $STATE/sharedflows/NAME hold the deployed revision, $STATE/products/NAME.json the product.
FAKE_APIGEECLI = r"""#!/usr/bin/env bash
echo "$*" >>"$STATE/calls"
kind=$1 action=$2 name='' rev=''
while [ $# -gt 0 ]; do case "$1" in --name) name=$2 ;; --rev) rev=$2 ;; esac; shift; done
case "$action" in
  listdeploy)
    list=''
    for f in "$STATE/$kind"/*; do [ -e "$f" ] && list="$list,{\"environment\":\"test\",\"apiProxy\":\"$(basename "$f")\",\"revision\":\"$(cat "$f")\"}"; done
    echo "{\"deployments\":[${list#,}]}" ;;
  create) [ "$name" != "${FAIL_ON:-}" ] || exit 1; echo $(($(cat "$STATE/$kind/$name" 2>/dev/null || echo 0) + 1)) >"$STATE/$kind/$name.new"; mv "$STATE/$kind/$name.new" "$STATE/$kind/$name" ;;
  deploy) echo "$rev" >"$STATE/$kind/$name" ;;
  undeploy) rm "$STATE/$kind/$name" ;;
esac
"""
FAKE_CURL = r"""#!/usr/bin/env bash
out=/dev/null headers=/dev/null method=GET body='' url=''
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift ;; -D) headers=$2; shift ;; -X) method=$2; shift ;; --data-binary) body=${2#@}; shift ;;
    --config) if [ "$2" = - ]; then config=$(cat); else config=$(cat "$2"); fi; shift ;;
    -w | -H | -d | --max-time) shift ;;
    https://*) url=$1 ;;
  esac
  shift
done
status=500 text=''
: >"$headers"
case "$url" in
  https://apigee.googleapis.com/*/environments/test/debugmask\?updateMask=variables\&replaceRepeatedFields=true)
    [ "$method $config" = 'PATCH header = "Authorization: Bearer fake-token"' ] || exit 1
    echo "MASK debugmask" >>"$STATE/calls"
    status=${MASK_STATUS:-200} text=$(cat "$body")
    [ -z "${MASK_LOSES:-}" ] || text='{"variables":["request.content"]}' ;;
  https://apigee.googleapis.com/*)
    [ "$config" = 'header = "Authorization: Bearer fake-token"' ] || exit 1
    file="$STATE/products/$(basename "$url").json"
    case "$method" in
      GET) if [ -e "$file" ]; then status=200 text=$(cat "$file"); else status=404; fi ;;
      PUT) status=200; cp "$body" "$file" ;;
      POST) status=201; cp "$body" "$STATE/products/$(basename "$body")" ;;
    esac
    echo "$method ${url#*organizations/}" >>"$STATE/calls" ;;
  *"${BROKEN_PATH:-none}") status=503 ;;
  */commentary/v1/health) status=200 text='{"status":"ok"}' ;;
  */oauth/v1/token) if [ "${config:-}" = 'user = "id:secret"' ]; then status=200 text='{"access_token":"t0ken"}'; else status=401 text=invalid_client; fi ;;
  */commentary/v1/lines) if [ "${config:-}" = 'header = "Authorization: Bearer t0ken"' ]; then status=200; echo "X-Guardrail: ${GUARDRAIL:-pass}" >"$headers"; else status=401 text=invalid_token; fi ;;
  */mcp/commentary/v1) status=401 text=invalid_token ;;
  */llm/v1/chat/completions) status=401 text=invalid_api_key ;;
  */no-such-path) status=404 text=not_found ;;
esac
printf '%s' "$text" >"$out"
printf '%s' "$status"
"""


@pytest.fixture
def organisation(tmp_path):
    """A gateway with the real names and nothing in it, and an Apigee where commentary-v1, one shared flow and one product exist."""
    root, design = tmp_path / "gateway", build.DESIGN
    for name, paths in design.proxies.items():
        put(root, f"proxies/{name}/apiproxy/{name}.xml", f'<APIProxy name="{name}"/>')
        for number, path in enumerate(paths):
            put(root, f"proxies/{name}/apiproxy/proxies/p{number}.xml", f'<ProxyEndpoint name="p{number}"><BasePath>{path}</BasePath></ProxyEndpoint>')
    for name in design.sharedflows:
        put(root, f"sharedflows/{name}/sharedflowbundle/{name}.xml", f'<SharedFlowBundle name="{name}"/>')
    for name in ("openapi/commentary.yaml", "debugmask.json"):
        put(root, name, FILES[name])
    for name, proxy in (("commentary-free", "commentary-v1"), ("commentary-mcp", "commentary-mcp-v1")):
        put(root, f"products/{name}.json", json.dumps({"name": name, "quota": "10", "proxies": [proxy]}))
    shutil.copytree(TOOLS, root / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    put(root, "tests/mcp_client.py", """import os, sys
assert [os.environ["GATEWAY_" + n] for n in ("BASE_URL", "CLIENT_ID", "CLIENT_SECRET")] == ["https://api.example.com", "id", "secret"]
open(os.environ["STATE"] + "/mcp", "w").write(" ".join(sys.argv[1:]))
sys.exit(int(os.environ.get("MCP_EXIT", "0")))
""")

    state, fakes = tmp_path / "state", tmp_path / "bin"
    put(state, "apis/commentary-v1", "7")
    put(state, "sharedflows/sf-log-v1", "3")
    put(state, "products/commentary-free.json", '{"name": "commentary-free", "quota": "5"}')
    for name, text in {"apigeecli": FAKE_APIGEECLI, "curl": FAKE_CURL, "gcloud": "#!/usr/bin/env bash\necho fake-token\n"}.items():
        put(fakes, name, text)
        (fakes / name).chmod(0o755)

    # Git's bash.exe puts its own folders, with a real curl, in front of PATH, so the stand-ins go in front from inside. The check
    # and the proxy that does not exist make sure that no test ever sends anything.
    first = 'PATH="$(cd "$1" && pwd):$PATH"; [ "$(command -v curl)" = "$(cd "$1" && pwd)/curl" ] || exit 99; shift; exec bash "$@"'

    def deploy(*args: str, **env: str):
        return subprocess.run(
            [BASH, "-c", first, "deploy", str(fakes), str(root / "tools/deploy.sh"), "--org", "example-org", "--env", "test",
             "--host", "api.example.com", "--runtime-sa", "apigee-runtime@example-project.iam.gserviceaccount.com", *args],
            env={**os.environ, "PYTHON": sys.executable, "STATE": state.as_posix(), "SMOKE_RETRIES": "2", "SMOKE_PAUSE": "0",
                 "https_proxy": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", **env},
            capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=120,
        )

    return deploy, state


def deployed(state: Path, kind: str) -> dict[str, int]:
    return {p.name: int(p.read_text()) for p in (state / kind).iterdir()}


BEFORE = {"apis": {"commentary-v1": 7}, "sharedflows": {"sf-log-v1": 3}}


@needs_bash
def test_deploy_sends_the_mask_shared_flows_proxies_and_products_in_this_order(organisation):
    deploy, state = organisation
    done = deploy("--products", SMOKE_CLIENT_ID="id", SMOKE_CLIENT_SECRET="secret")
    assert done.returncode == 0, done.stdout + done.stderr
    assert deployed(state, "apis") == {"oauth-v1": 1, "commentary-v1": 8, "llm-v1": 1, "commentary-mcp-v1": 1}
    assert deployed(state, "sharedflows") == {"sf-request-id-v1": 1, "sf-errors-v1": 1, "sf-log-v1": 4}
    assert json.loads((state / "products/commentary-free.json").read_text())["quota"] == "10"
    calls = [line.split()[:2] for line in (state / "calls").read_text().splitlines()]
    assert [c[0] for c in calls] == ["apis", "sharedflows", "MASK"] + ["sharedflows"] * 3 + ["apis"] * 4 + ["GET", "PUT", "GET", "POST"]
    assert (state / "mcp").read_text() == "--wait 300"
    assert "secret" not in done.stdout + done.stderr and "token" not in (state / "calls").read_text().replace("--default-token", "")


@needs_bash
def test_deploy_leaves_products_alone_unless_asked(organisation):
    deploy, state = organisation
    done = deploy()
    assert done.returncode == 0, done.stdout + done.stderr
    assert {p.name: json.loads(p.read_text())["quota"] for p in (state / "products").iterdir()} == {"commentary-free.json": "5"}
    assert "apiproducts" not in (state / "calls").read_text() and "API products: left as they are" in done.stdout


@needs_bash
@pytest.mark.parametrize("why", [{"MASK_STATUS": "403"}, {"MASK_LOSES": "1"}], ids=["refused", "not-all-taken"])
def test_nothing_is_deployed_without_the_debug_mask(organisation, why):
    deploy, state = organisation
    done = deploy("--products", **why)
    assert done.returncode == 2 and "nothing was deployed" in done.stderr
    assert [line.split()[1] for line in (state / "calls").read_text().splitlines()] == ["listdeploy", "listdeploy", "debugmask"]


@needs_bash
@pytest.mark.parametrize("why", [
    {"BROKEN_PATH": "/commentary/v1/health"}, {"BROKEN_PATH": "/llm/v1/chat/completions"}, {"FAIL_ON": "llm-v1"}, {"FAIL_ON": "sf-request-id-v1"},
    {"GUARDRAIL": "backend_error", "SMOKE_CLIENT_ID": "id", "SMOKE_CLIENT_SECRET": "secret"},
    {"MCP_EXIT": "1", "SMOKE_CLIENT_ID": "id", "SMOKE_CLIENT_SECRET": "secret"},
], ids=lambda why: "-".join(why.values()))
def test_deploy_goes_back_when_something_fails(organisation, why):
    deploy, state = organisation
    done = deploy("--products", **why)
    assert done.returncode == 1 and "The earlier revisions are back" in done.stderr
    assert {kind: deployed(state, kind) for kind in BEFORE} == BEFORE
    assert json.loads((state / "products/commentary-free.json").read_text())["quota"] == "5"


@needs_bash
def test_deploy_dry_run_sends_nothing(organisation):
    deploy, state = organisation
    done = deploy("--dry-run", "--without", "commentary-mcp-v1", SMOKE_CLIENT_ID="id", SMOKE_CLIENT_SECRET="secret")
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (state / "calls").exists() and {kind: deployed(state, kind) for kind in BEFORE} == BEFORE
    assert "apis create bundle --name commentary-v1" in done.stdout and "mcp" not in done.stdout


@needs_bash
def test_deploy_stops_at_a_fault_before_anything_is_sent(organisation):
    deploy, state = organisation
    put(state.parent / "gateway", "proxies/llm-v1/apiproxy/policies/VA-Key.xml", '<VerifyAPIKey name="VA-Key"/>')
    done = deploy()
    assert done.returncode == 2 and "no Step uses this policy" in done.stdout and not (state / "calls").exists()


# lint.sh --------------------------------------------------------------------------------------------------------------------------

QUOTA_CRASH = r"x.zip/apiproxy/policies/{}.xml:0:3: Could not inspect policies for bundle.TypeError: x is not a function [Error/PO035]"


@needs_bash
@pytest.mark.parametrize("lines, exit_code, passes", [
    (["0 problems"], 0, True),
    (["a.xml:1:1: Looks odd. [Warning/TD002]", "1 problem"], 0, True),
    ([QUOTA_CRASH.format("Q-Requests"), "1 problem"], 1, True),  # the known mistake of apigeelint
    ([QUOTA_CRASH.format("Q-Other"), "1 problem"], 1, False),  # the same rule for another policy
    (["x.zip/apiproxy/policies/Q-Requests.xml:0:3: Missing <Allow> element. [Error/PO035]", "1 problem"], 1, False),  # another message
    ([QUOTA_CRASH.format("Q-Requests"), "a.xml:1:1: Wrong. [Error/BN010]", "2 problems"], 1, False),
    (["plugin error: PO028-policyAvailabilityInProfile.js TypeError: (reading 'profiles')", "0 problems"], 0, False),  # excused for MCP only
    (["Cannot find module 'yargs'"], 1, False),
    ([], 0, False),
], ids=["clean", "warning", "known", "other-policy", "other-message", "known-and-other", "rule-stopped", "no-linter", "silent"])
def test_lint_excuses_only_the_known_mistakes_of_the_linter(tmp_path, lines, exit_code, passes):
    for folder, name in (("sharedflows", "sf-log-v1"), ("proxies", "commentary-v1")):
        put(tmp_path, f"b/{folder}/{name}.zip", "")
    put(tmp_path, "answer", "\n".join(lines) + "\n")
    put(tmp_path, "lint", f"""case "$*" in *commentary-v1.zip) cat '{(tmp_path / "answer").as_posix()}'; exit {exit_code} ;; esac; echo '0 problems'""")
    done = subprocess.run(
        [BASH, str(TOOLS / "lint.sh"), (tmp_path / "b").as_posix()], env={**os.environ, "APIGEELINT": f"bash {(tmp_path / 'lint').as_posix()}"},
        capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=60,
    )
    assert (done.returncode == 0) == passes, done.stdout + done.stderr
    assert ("FAILED" in done.stdout) != passes


# the workflows --------------------------------------------------------------------------------------------------------------------

WORKFLOWS = TOOLS.parents[1] / ".github" / "workflows"


def workflow(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True)  # YAML 1.1 reads the word "on" as true
    return data


def test_the_deployment_can_only_be_started_by_hand_and_not_from_a_fork():
    deploy = workflow("gateway-deploy.yml")
    assert list(deploy["on"]) == ["workflow_dispatch"]
    assert deploy["on"]["workflow_dispatch"]["inputs"]["environment"]["options"] == ["test", "prod"]
    for job in deploy["jobs"].values():
        assert "github.event_name == 'workflow_dispatch'" in job["if"] and "!github.event.repository.fork" in job["if"]
        assert "github.ref_name == github.event.repository.default_branch" in job["if"]
    assert deploy["jobs"]["deploy"]["needs"] == "checks" and deploy["jobs"]["deploy"]["environment"] == "${{ inputs.environment }}"


def test_the_workflows_have_only_the_rights_they_need():
    ci, deploy = workflow("gateway-ci.yml"), workflow("gateway-deploy.yml")
    assert ci["permissions"] == {"contents": "read"} and not any("permissions" in job for job in ci["jobs"].values())
    assert "secrets" not in (WORKFLOWS / "gateway-ci.yml").read_text(encoding="utf-8").split("jobs:")[1]
    assert deploy["permissions"] == {}
    assert deploy["jobs"]["checks"]["permissions"] == {"contents": "read"}
    assert deploy["jobs"]["deploy"]["permissions"] == {"contents": "read", "id-token": "write"}


def test_the_job_that_can_sign_in_installs_one_package_with_its_hash():
    text = "\n".join(step.get("run", "") for step in workflow("gateway-deploy.yml")["jobs"]["deploy"]["steps"])
    assert re.findall(r".*(?:pip|npm|npx|pytest).*", text) == [
        "pip install --require-hashes --only-binary=:all: --no-deps -r gateway/tools/requirements-deploy.txt",
    ]
    lines = [line for line in (TOOLS / "requirements-deploy.txt").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    assert re.fullmatch(r"(pyyaml==[\d.]+) \\\n    --hash=sha256:[0-9a-f]{64}", "\n".join(lines))
    assert lines[0].split()[0] in (TOOLS / "requirements.txt").read_text(encoding="utf-8").split()  # tested with the same version


def test_products_change_only_with_prod_or_when_asked():
    deploy = workflow("gateway-deploy.yml")
    assert deploy["on"]["workflow_dispatch"]["inputs"]["products"]["default"] is False
    step = deploy["jobs"]["deploy"]["steps"][-1]
    assert step["env"]["WITH_PRODUCTS"] == "${{ inputs.environment == 'prod' || inputs.products }}"
    assert step["run"].count("--products") == 1 and 'if [ "$WITH_PRODUCTS" = true ]; then extra+=(--products); fi' in step["run"]


def test_trial_products_in_the_emulator_match_deployment(tmp_path):
    output = tmp_path / "bundles"
    build.bundle_all(output, "https://api.example.com", free_trial=True, without=("commentary-mcp-v1",))
    products = {p.stem: json.loads(p.read_text()) for p in (output / "products").glob("*.json")}
    assert products["demo-requests"]["quota"] == "5" and products["demo-tokens"]["llmQuota"] == "1000"
    assert "gemini-" not in json.dumps(products)
    local = tmp_path / "local"
    build.local(local, "localhost", dict.fromkeys(build.DESIGN.target_servers, 1234), "http://localhost:8998", own_backup=True)
    values = json.loads((local / "src/tests/gateway/products.json").read_text())
    assert {p["name"]: p for p in values} == {k: {**v, "environments": ["test"]} for k, v in products.items()}
    step = workflow("gateway-deploy.yml")["jobs"]["deploy"]["steps"][-1]
    assert step["env"]["FREE_TRIAL"] == "${{ inputs.free_trial }}" and "extra+=(--free-trial)" in step["run"]


@pytest.mark.parametrize("name", ["gateway-ci.yml", "gateway-deploy.yml"])
def test_actions_are_pinned_to_a_commit(name):
    uses = re.findall(r"uses: *(.*)", (WORKFLOWS / name).read_text(encoding="utf-8"))
    assert uses
    for action in uses:
        assert action.startswith("./") or re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", action), action
