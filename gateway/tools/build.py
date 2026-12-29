"""Checks the Apigee bundles, packs them, and makes the copy the local emulator can run.

    python gateway/tools/build.py check
    python gateway/tools/build.py bundle --out build/bundles --server https://api.example.com
    python gateway/tools/build.py local  --out build/local

check   finds the mistakes Apigee only reports at deployment or, worse, at the first request.
bundle  one zip per proxy and shared flow and the API products, the same bytes for the same input, for gateway/tools/deploy.sh.
local   a workspace for Google's emulator. The emulator has no Google identity here, so what needs one is taken out. Every
        change is printed: that list is exactly what the emulator tests do not cover.

The names come from gateway/DESIGN.md. Needs Python 3.10 and PyYAML.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlsplit

import yaml

GATEWAY = Path(__file__).resolve().parents[1]
MARKER = ".made-by-gateway-build"


@dataclass(frozen=True)
class Design:
    """What gateway/DESIGN.md fixes. Change it there first."""

    proxies: dict[str, tuple[str, ...]]  # name -> base paths, the main one first
    sharedflows: tuple[str, ...]
    target_servers: tuple[str, ...]
    kvms: dict[str, tuple[str, ...]]  # map -> entries
    oas: dict[str, str] = field(default_factory=dict)  # proxy -> which cut of gateway/openapi/commentary.yaml its bundle gets
    not_local: tuple[str, ...] = ()  # proxies the emulator cannot run


DESIGN = Design(
    proxies={
        "oauth-v1": ("/oauth/v1",),
        "commentary-v1": ("/commentary/v1",),
        "llm-v1": ("/llm/v1",),
        # The second path is where RFC 9728 puts the document that tells an MCP client who issues the tokens for the first.
        "commentary-mcp-v1": ("/mcp/commentary/v1", "/.well-known/oauth-protected-resource/mcp/commentary/v1"),
    },
    sharedflows=("sf-request-id-v1", "sf-errors-v1", "sf-log-v1"),
    target_servers=("commentary-api", "own-llm", "vertex-ai", "backup-llm"),
    kvms={
        "gateway-keys": ("jwt-private-key", "jwt-public-key"),
        "gateway-config": ("gcp-project", "vertex-location", "vertex-model", "commentary-api-audience", "own-llm-audience",
                           "backup-llm-audience", "backup-llm-model"),
    },
    oas={"commentary-v1": "validation", "commentary-mcp-v1": "mcp"},
    # It forwards to mcp.apigee.internal, a server Google runs next to a real organisation. The emulator has none.
    not_local=("commentary-mcp-v1",),
)

# ---------------------------------------------------------------------------------------------------------------------- reading


@dataclass
class Bundle:
    name: str
    kind: str  # "apiproxy" or "sharedflowbundle", which is also the folder at the root of the zip
    root: Path


def bundles(gateway: Path) -> list[Bundle]:
    found = []
    for folder, kind in (("sharedflows", "sharedflowbundle"), ("proxies", "apiproxy")):
        base = gateway / folder
        if base.is_dir():
            found += [Bundle(d.name, kind, d / kind) for d in sorted(base.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    return found


def files_of(root: Path) -> list[Path]:
    """Every file that belongs in the zip, in a fixed order. Hidden files are an editor's or the system's."""
    if not root.is_dir():
        return []
    found = [p for p in root.rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)]
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def read(path: Path) -> bytes:
    """Text with Unix line ends whatever git did on this computer, so the zips do not differ between Windows and Linux."""
    data = path.read_bytes()
    return data if b"\0" in data else data.replace(b"\r\n", b"\n")


def text_of(element: Optional[ET.Element]) -> str:
    return (element.text or "").strip() if element is not None else ""


# --------------------------------------------------------------------------------------------------------------------- checking

SECRETS = {
    "a private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "a service account key file": r"\"private_key(_id)?\"\s*:",
    "a Google API key": r"\bAIza[0-9A-Za-z_\-]{35}",
    "a Google access token": r"\bya29\.[0-9A-Za-z_\-]{10,}",
    "a Google OAuth client secret": r"\bGOCSPX-[0-9A-Za-z_\-]{10,}",
    "a signed token (JWT)": r"\beyJ[0-9A-Za-z_\-]{8,}\.eyJ[0-9A-Za-z_\-]{8,}",
    "a provider or git token": r"\b(sk-[0-9A-Za-z_\-]{20,}|gh[pousr]_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{30,}|hf_[0-9A-Za-z]{30,}|AKIA[0-9A-Z]{16})",
    "a written-out credential": r"\b(Basic|Bearer) +(?=[0-9A-Za-z+/=._~\-]*[0-9])[0-9A-Za-z+/=._~\-]{20,}",
}
# (pattern with the name in group 1, what it is). Only placeholders may stand there.
IDENTITIES = (
    (r"@([a-z][a-z0-9\-]*)\.iam\.gserviceaccount\.com", "a real project id"),
    (r"\bprojects/([A-Za-z0-9][A-Za-z0-9:.\-]*)", "a real project id"),
    (r"\b([a-z0-9][a-z0-9\-]*(?:\.[a-z0-9\-]+)?)\.run\.app\b", "a real Cloud Run address"),
    (r"\b[A-Za-z0-9._%+\-]+@([A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,})\b(?<!gserviceaccount\.com)", "a real e-mail address"),
)
PLACEHOLDER = re.compile(r"(?i)example|placeholder|^your-|^my-|^project|_")  # a real project id cannot hold an underscore


def check(gateway: Path = GATEWAY, design: Design = DESIGN) -> list[str]:
    """Every fault found, one line each. Empty means all is well."""
    faults: list[str] = []
    all_bundles = bundles(gateway)
    flows = {b.name for b in all_bundles if b.kind == "sharedflowbundle"}
    paths_seen: dict[str, str] = {}

    for kind, wanted in (("apiproxy", design.proxies), ("sharedflowbundle", design.sharedflows)):
        have = {b.name for b in all_bundles if b.kind == kind}
        faults += [f"{name}: in the design, but there is no such {kind}" for name in wanted if name not in have]
        faults += [f"{name}: there is such a {kind}, but it is not in the design" for name in sorted(have) if name not in wanted]

    for bundle in all_bundles:
        faults += [f"{bundle.name}: {fault}" for fault in _check_bundle(bundle, design, flows, paths_seen)]
    faults += _check_products(gateway, design)
    faults += _check_debugmask(gateway, all_bundles)
    faults += _check_private(gateway)
    return faults


def _check_bundle(bundle: Bundle, design: Design, flows: set[str], paths_seen: dict[str, str]) -> Iterator[str]:
    if not bundle.root.is_dir():
        yield f"no folder {bundle.kind}/"
        return
    trees: dict[str, ET.Element] = {}
    for path in files_of(bundle.root):
        if path.suffix == ".xml":
            rel = path.relative_to(bundle.root).as_posix()
            try:
                trees[rel] = ET.fromstring(path.read_bytes())
            except ET.ParseError as e:
                yield f"{rel}: not well-formed XML: {e}"

    base = trees.get(f"{bundle.name}.xml")
    if base is None:
        yield f"no {bundle.name}.xml at the top of {bundle.kind}/"
    elif base.get("name") != bundle.name:
        yield f"{bundle.name}.xml: the name inside is {base.get('name')!r}"

    # the file name is what a person searches for, the name inside is what Apigee uses; they must be the same
    in_folder = {folder: {rel: t for rel, t in trees.items() if rel.startswith(folder + "/")} for folder in ("policies", "proxies", "targets", "sharedflows")}
    for tree_set in in_folder.values():
        for rel, tree in tree_set.items():
            if tree.get("name") != Path(rel).stem:
                yield f"{rel}: the name inside is {tree.get('name')!r}"
    policies = {tree.get("name"): rel for rel, tree in in_folder["policies"].items()}
    if bundle.name in design.oas and (bundle.root / OAS_PLACE).exists():
        yield f"{OAS_PLACE}: packing writes this file from gateway/openapi/, a copy here would be ignored"

    used: set[str] = set()
    for rel, tree in {**in_folder["proxies"], **in_folder["targets"], **in_folder["sharedflows"]}.items():
        for step in tree.iter("Step"):
            name = text_of(step.find("Name"))
            used.add(name)
            if name not in policies:
                yield f"{rel}: a Step uses the policy {name!r}, which does not exist"
    for name, rel in policies.items():
        if name not in used:
            yield f"{rel}: no Step uses this policy"

    kinds = {tree.get("name"): tree.tag for tree in in_folder["policies"].values()}
    for rel, tree in in_folder["policies"].items():
        source = tree.find("UseQuotaConfigInAPIProduct")
        if source is not None and kinds.get(source.get("stepName")) not in ("OAuthV2", "VerifyAPIKey"):
            yield f"{rel}: takes its limit from {source.get('stepName')!r}, which is no policy that finds the API product"

    targets = {tree.get("name") for tree in in_folder["targets"].values()}
    for rel, tree in in_folder["proxies"].items():
        for route in tree.iter("RouteRule"):
            target = text_of(route.find("TargetEndpoint"))
            if target and target not in targets:
                yield f"{rel}: the route {route.get('name')!r} leads to the target {target!r}, which does not exist"

    for rel, tree in trees.items():
        yield from (f"{rel}: {fault}" for fault in _check_references(rel, tree, bundle, design, flows))

    if bundle.kind == "apiproxy":
        found = [(rel, text_of(e)) for rel, tree in in_folder["proxies"].items() for e in tree.iter("BasePath")]
        wanted = design.proxies.get(bundle.name, ())
        for rel, path in found:
            if path in paths_seen:
                yield f"{rel}: the base path {path} is already used by {paths_seen[path]}"
            paths_seen.setdefault(path, bundle.name)
            if wanted and path not in wanted:
                yield f"{rel}: the base path {path} is not in the design ({', '.join(wanted)})"
        if wanted and wanted[0] not in [path for _, path in found]:
            yield f"no proxy endpoint has the base path {wanted[0]}"


def _check_references(rel: str, tree: ET.Element, bundle: Bundle, design: Design, flows: set[str]) -> Iterator[str]:
    """Names of things that live outside the file: shared flows, target servers, maps, resource files."""
    if tree.tag == "FlowCallout":
        flow = text_of(tree.find("SharedFlowBundle"))
        if flow not in flows:
            yield f"calls the shared flow {flow!r}, which does not exist"
    for balancer in tree.iter("LoadBalancer"):
        for server in balancer.iter("Server"):
            if server.get("name") not in design.target_servers:
                yield f"the target server {server.get('name')!r} is not in the design"
    if tree.tag == "KeyValueMapOperations":
        name = tree.get("mapIdentifier") or text_of(tree.find("MapName"))
        if name not in design.kvms:
            yield f"the key value map {name!r} is not in the design"
        else:
            if text_of(tree.find("Scope")) not in ("", "environment"):  # environment is the default
                yield f"the map {name} belongs to the environment, but the policy has another Scope"
            for key in tree.iter("Parameter"):
                if text_of(key) and text_of(key) not in design.kvms[name]:
                    yield f"the map {name} has no entry {text_of(key)!r} in the design"
    added = OAS_PLACE if bundle.name in design.oas else ""
    for element in tree.iter():
        match = re.fullmatch(r"(jsc|py|java|xsl|xsd|wsdl|properties|oas|graphql)://(\S+)", text_of(element))
        if match:
            resource = f"resources/{match[1]}/{match[2]}"
            if resource != added and not (bundle.root / resource).is_file():
                yield f"needs {resource}, which does not exist"


def _check_products(gateway: Path, design: Design) -> Iterator[str]:
    for path in sorted((gateway / "products").rglob("*.json")):
        try:
            product = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            yield f"products/{path.name}: not JSON: {e}"
            continue
        if product.get("name") != path.stem:
            yield f"products/{path.name}: the name inside is {product.get('name')!r}"
        for proxy in sorted(product_proxies(product)):
            if proxy not in design.proxies:
                yield f"products/{path.name}: the proxy {proxy!r} is not in the design"


def product_proxies(product: dict) -> set[str]:
    groups = [v for k, v in product.items() if k.lower().endswith("operationgroup") and isinstance(v, dict)]
    return set(product.get("proxies", [])) | {c.get("apiSource", "") for g in groups for c in g.get("operationConfigs", [])}


ALWAYS_HIDDEN = (
    *(f"{message}.header.{name}" for message in ("request", "message") for name in ("Authorization", "authorization")),
    "request.content", "response.content", "message.content", "error.content", "request.formstring", "message.formstring",
    "request.formparam.client_id", "request.formparam.client_secret",
)


def hidden_variables(bundle: Bundle) -> Iterator[tuple[str, str]]:
    """(flow variable, policy) for every variable of this bundle that holds a key, a token or a message.

    The names are those in Google's page of each policy. A mask has no wildcards, so a new policy means new names. Variables that
    begin with `private.` need no mask: Apigee never shows them.
    """
    for path in files_of(bundle.root / "policies"):
        if path.suffix != ".xml":
            continue
        policy = ET.fromstring(path.read_bytes())
        name, names = policy.get("name"), []
        if policy.tag == "VerifyAPIKey":  # its client_id is the API key itself
            names = [f"verifyapikey.{name}.client_id", f"verifyapikey.{name}.client_secret"]
        elif policy.tag == "VerifyJWT":
            names = [f"jwt.{name}.{key}" for key in (
                "payload-json", "claim.subject", "claim.sub", "claim.client_id", "claim.grant",
                "decoded.claim.sub", "decoded.claim.client_id", "decoded.claim.grant",
            )]
        elif policy.tag == "OAuthV2" and text_of(policy.find("Operation")).startswith("Verify"):
            names = ["access_token", "client_id"]
        elif policy.tag == "OAuthV2":
            names = [f"oauthv2accesstoken.{name}.access_token", f"oauthv2accesstoken.{name}.client_id"]
        elif policy.tag in ("Quota", "LLMTokenQuota"):  # who is counted, which is again the key
            names = [f"ratelimit.{name}.identifier"]
        elif policy.tag == "PromptTokenLimit":
            names = [f"ratelimit.{name}.userPromptSource", f"ratelimit.{name}.resolvedUserPrompt"]
        elif policy.tag == "ServiceCallout":
            request = policy.find("Request")
            messages = [request.get("variable") if request is not None else None, text_of(policy.find("Response"))]
            names = [f"{message}.content" for message in messages if message]
        elif policy.tag == "ParsePayload":  # the arguments of the tool, one variable for each field of the event
            names = [f"parsepayload.{name}.json-rpc.request.params.arguments.{part}" for part in ("match_context", "delivery")]
        yield from ((variable, f"{bundle.name}: policies/{path.name}") for variable in names)


def _check_debugmask(gateway: Path, all_bundles: list[Bundle]) -> Iterator[str]:
    path = gateway / "debugmask.json"
    try:
        hidden = set(json.loads(path.read_text(encoding="utf-8"))["variables"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        yield f"debugmask.json: cannot be used: {type(e).__name__}"
        return
    for variable in ALWAYS_HIDDEN:
        if variable not in hidden:
            yield f"debugmask.json: a debug session would show {variable}"
    for bundle in all_bundles:
        try:
            for variable, where in hidden_variables(bundle):
                if variable not in hidden:
                    yield f"debugmask.json: a debug session would show {variable} ({where})"
        except ET.ParseError:
            pass  # already reported


def _check_private(gateway: Path) -> Iterator[str]:
    """Nothing that is deployed or read by a visitor may hold a key or say whose project this is."""
    looked_at = [p for folder in ("proxies", "sharedflows", "products", "openapi") for p in files_of(gateway / folder)]
    looked_at += sorted([*gateway.glob("*.md"), *gateway.glob("*.json")])
    for path in looked_at:
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(gateway).as_posix()
        for number, line in enumerate(text.splitlines(), 1):
            for what, pattern in SECRETS.items():
                if re.search(pattern, line):
                    yield f"{rel}:{number}: looks like {what}"  # never print the line: this output ends up in a public CI log
            for pattern, what in IDENTITIES:
                for match in re.finditer(pattern, line):
                    if not PLACEHOLDER.search(match[1]):
                        yield f"{rel}:{number}: looks like {what}"


# ---------------------------------------------------------------------------------------------------------------------- packing


OAS_PLACE = "resources/oas/commentary.yaml"


def openapi_for(use: str, spec: bytes, server: Optional[str], base_path: str) -> bytes:
    """The OpenAPI file for one bundle, with the gateway's public address in it.

    The two cuts are those of scripts/export_openapi.py --for; made here from the finished file, so that packing does not need the
    application and its packages. gateway/tests/test_tools.py checks that both give the same.
      validation  no sign-in, because the OASValidation policy does not support OAuth `flows`; another policy checks the token
      mcp         only the commentary line, because Apigee makes a tool of every operation
    """
    doc = yaml.safe_load(spec)
    if server:
        new, old = urlsplit(server), urlsplit(doc["servers"][0]["url"])
        if new.scheme not in ("http", "https") or not new.netloc or new.query or new.fragment or new.path.rstrip("/") not in ("", base_path):
            raise SystemExit(f"--server must look like https://api.example.com, not {server!r}")
        # everywhere: the address of the token endpoint is in the file too
        doc = yaml.safe_load(spec.decode().replace(f"{old.scheme}://{old.netloc}", f"{new.scheme}://{new.netloc}"))
    if use == "validation":
        doc["components"].pop("securitySchemes", None)
        for operations in doc["paths"].values():
            for operation in operations.values():
                operation.pop("security", None)
    elif use == "mcp":
        doc["paths"].pop("/health", None)
        doc["components"]["schemas"].pop("Health", None)
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120).encode()


def contents(bundle: Bundle, gateway: Path, design: Design, server: Optional[str]) -> dict[str, bytes]:
    """What goes into the bundle, by path below its root folder."""
    out = {path.relative_to(bundle.root).as_posix(): read(path) for path in files_of(bundle.root)}
    if bundle.name in design.oas:
        source = gateway / "openapi" / "commentary.yaml"
        if not source.is_file():
            raise SystemExit(f"{bundle.name} needs {source}; make it with scripts/export_openapi.py")
        # The operations are those of commentary-v1, in the MCP bundle too: Google's MCP server calls them there.
        out[OAS_PLACE] = openapi_for(design.oas[bundle.name], read(source), server, design.proxies["commentary-v1"][0])
    return out


def write_zip(path: Path, files: dict[str, bytes]) -> None:
    """Fixed order, date and rights, and no compression: zlib does not promise the same bytes on every machine."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            z.writestr(info, files[name])


def without_gemini(product: dict) -> dict:
    """The product without the Gemini models in its attribute llm-models: for a set-up that must not cost any Gemini."""
    rows = []
    for row in product.get("attributes", []):
        if row["name"] == "llm-models":
            row = {**row, "value": ",".join(m for m in row["value"].split(",") if not m.strip().startswith("gemini-"))}
        rows.append(row)
    return {**product, "attributes": rows}


def bundle_all(
    out: Path, server: Optional[str], gateway: Path = GATEWAY, design: Design = DESIGN, without: tuple[str, ...] = (), free_trial: bool = False,
) -> list[Path]:
    """Everything deploy.sh sends to Apigee, in one folder. A product goes with its proxies: Apigee refuses one that names a missing proxy."""
    made = []
    for bundle in bundles(gateway):
        if bundle.name in without:
            continue
        path = out / ("proxies" if bundle.kind == "apiproxy" else "sharedflows") / f"{bundle.name}.zip"
        files = contents(bundle, gateway, design, server)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_zip(path, {f"{bundle.kind}/{name}": data for name, data in files.items()})
        made.append(path)
    extra = sorted((gateway / "products" / "free-trial").glob("*.json")) if free_trial else []
    for source in [*sorted((gateway / "products").glob("*.json")), *extra]:
        product = json.loads(source.read_text(encoding="utf-8"))
        if not product_proxies(product) & set(without):
            path = out / "products" / source.name
            path.parent.mkdir(parents=True, exist_ok=True)
            if free_trial:
                write_json(path.parent, {source.stem: without_gemini(product)})
            else:
                path.write_bytes(read(source))
            made.append(path)
    return made


# ------------------------------------------------------------------------------------------------------------- the local copy

GOOGLE_SIGN_IN = ("GoogleIDToken", "GoogleAccessToken")
LOCAL_CONFIG = {
    "gcp-project": "example-project",
    "vertex-location": "us-central1",
    "vertex-model": "gemini-3.5-flash-lite",
    "commentary-api-audience": "https://commentary-api.example.com",
    "own-llm-audience": "https://own-llm.example.com",
    "backup-llm-audience": "none",
    "backup-llm-model": "none",
}
# What Terraform sets with backup_model = "own": a second model of our own takes over instead of Gemini.
OWN_BACKUP = {"backup-llm-audience": "https://backup-llm.example.com", "backup-llm-model": "backup-model"}


def without_google(files: dict[str, bytes]) -> tuple[dict[str, bytes], list[str]]:
    """The bundle without what needs a Google identity or TLS, and one line for each thing taken out."""
    changes: list[str] = []
    trees: dict[str, ET.Element] = {}
    for name, data in files.items():
        if name.endswith(".xml"):
            trees[name] = ET.fromstring(data, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    changed: set[str] = set()
    gone = {}  # policy name -> file

    for name, tree in trees.items():
        if tree.tag == "MessageLogging" and tree.find("CloudLogging") is not None:
            gone[tree.get("name")] = name
            changes.append(f"{name}: policy removed (CloudLogging)")
            continue
        for connection in list(tree.iter("HTTPTargetConnection")):
            for child in list(connection):
                kinds = [k for k in GOOGLE_SIGN_IN if child.tag == "Authentication" and child.find(k) is not None]
                if kinds:
                    changes.append(f"{name}: Authentication removed ({', '.join(kinds)})")
                elif child.tag == "SSLInfo":
                    changes.append(f"{name}: SSLInfo removed (the stub servers speak plain http)")
                else:
                    continue
                connection.remove(child)
                changed.add(name)

    for name, tree in trees.items():
        for parent in list(tree.iter()):
            for step in [c for c in parent if c.tag == "Step" and text_of(c.find("Name")) in gone]:
                parent.remove(step)
                changed.add(name)
                changes.append(f"{name}: Step {text_of(step.find('Name'))} removed")

    out = {}
    for name, data in files.items():
        if name in gone.values():
            continue
        out[name] = ET.tostring(trees[name], encoding="utf-8", xml_declaration=True) if name in changed else data
        if name in trees and any(e.tag in (*GOOGLE_SIGN_IN, "CloudLogging") for e in trees[name].iter()):
            raise SystemExit(f"{name}: needs a Google identity in a place this script does not know")
    return out, changes


def local(
    out: Path, host: str, ports: dict[str, int], server: str, environment: str = "test", gateway: Path = GATEWAY, design: Design = DESIGN,
    own_backup: bool = False,
) -> list[str]:
    """Write the workspace and return every difference from what is deployed.

    The layout is that of Cloud Code: docs.cloud.google.com/apigee/docs/api-platform/local-development/vscode/manage-apigee-workspace.
    How maps.json holds its entries is not in those docs; the form is that of Google's sample, emulator/maps.json in
    github.com/gcp-samples/apigee-template-repository.
    """
    if out.exists() and any(out.iterdir()) and not (out / MARKER).is_file():
        raise SystemExit(f"{out} holds files this script did not make; give it an empty folder")
    shutil.rmtree(out / "src", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("build.py local may delete src/ in this folder.\n", encoding="utf-8")

    changes: list[str] = []
    deployed: dict[str, list[str]] = {"proxies": [], "sharedflows": []}
    apigee = out / "src" / "main" / "apigee"
    for bundle in bundles(gateway):
        if bundle.name in design.not_local:
            changes.append(f"{bundle.name}: left out, the emulator cannot run it")
            continue
        folder, listed = ("apiproxies", "proxies") if bundle.kind == "apiproxy" else ("sharedflows", "sharedflows")
        files, removed = without_google(contents(bundle, gateway, design, server))
        changes += [f"{bundle.name}: {line}" for line in removed]
        for name, data in files.items():
            path = apigee / folder / bundle.name / bundle.kind / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        deployed[listed].append(bundle.name)

    servers = [{"name": name, "host": host, "port": ports[name], "enabled": True} for name in design.target_servers]
    changes += [f"target server {s['name']}: http://{s['host']}:{s['port']}" for s in servers]
    write_json(apigee / "environments" / environment, {"deployments": deployed, "targetservers": servers, "flowhooks": {}})

    products = []
    extra = sorted((gateway / "products" / "free-trial").glob("*.json")) if own_backup else []
    for path in [*sorted((gateway / "products").glob("*.json")), *extra]:
        product = json.loads(path.read_text(encoding="utf-8"))
        if product_proxies(product) & set(design.not_local):
            changes.append(f"product {product['name']}: left out with its proxy")
            continue
        products.append({**(without_gemini(product) if own_backup else product), "environments": [environment]})
    developer = "developer@example.com"
    apps = [{"name": f"{p['name']}-app", "developerEmail": developer, "callbackUrl": "", "apiProducts": [p["name"]]} for p in products]
    config = {**LOCAL_CONFIG, **(OWN_BACKUP if own_backup else {})}
    maps = [
        {"name": name, "scope": "environment", "environment": environment, "entries": {k: config[k] for k in entries if k in config}}
        for name, entries in design.kvms.items()
    ]
    changes.append("key value map gateway-config: placeholder values")
    changes.append("key value map gateway-keys: empty, the tests put in a key pair made at run time")
    write_json(out / "src" / "tests" / "gateway", {
        "products": products,
        "developers": [{"email": developer, "userName": "developer", "firstName": "Test", "lastName": "Developer"}],
        "developerapps": apps,
        "maps": maps,
    })
    return changes


def write_json(folder: Path, files: dict[str, object]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------------------------------------------- command line


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check, pack and localise the Apigee bundles.")
    parser.add_argument("--gateway", type=Path, default=GATEWAY, help="the folder that holds proxies/ and sharedflows/")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="find mistakes; exit code 1 if there are any")
    pack = commands.add_parser("bundle", help="one zip per proxy and shared flow, and the API products")
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--server", help="public address of the gateway, written into the OpenAPI file")
    pack.add_argument("--without", action="append", default=[], metavar="PROXY", help="leave this proxy and its products out")
    pack.add_argument("--free-trial", action="store_true", help="no product may ask for Gemini, and two demo products with small limits are added")
    emulator = commands.add_parser("local", help="workspace for the Apigee emulator")
    emulator.add_argument("--out", type=Path, required=True)
    emulator.add_argument("--environment", default="test")
    emulator.add_argument("--server", default="http://localhost:8998", help="where the emulator answers")
    emulator.add_argument("--host", default="host.docker.internal", help="where the stub servers run, seen from the container")
    emulator.add_argument("--commentary-api-port", type=int, default=18081)
    emulator.add_argument("--own-llm-port", type=int, default=18082)
    emulator.add_argument("--vertex-ai-port", type=int, default=18083)
    emulator.add_argument("--backup-llm-port", type=int, default=18084)
    emulator.add_argument("--own-backup", action="store_true", help="a second model of our own is the backup, not Gemini")
    args = parser.parse_args(argv)

    if args.command == "check":
        faults = check(args.gateway)
        for fault in faults:
            print(fault)
        print(f"{len(faults)} fault(s) in {len(bundles(args.gateway))} bundle(s)")
        return 1 if faults else 0
    if args.command == "bundle":
        if unknown := set(args.without) - set(DESIGN.proxies):
            parser.error(f"--without: no such proxy: {', '.join(sorted(unknown))}")
        for path in bundle_all(args.out, args.server, args.gateway, without=tuple(args.without), free_trial=args.free_trial):
            print(path.as_posix())
        return 0
    ports = {"commentary-api": args.commentary_api_port, "own-llm": args.own_llm_port, "vertex-ai": args.vertex_ai_port, "backup-llm": args.backup_llm_port}
    changes = local(args.out, args.host, ports, args.server, args.environment, args.gateway, own_backup=args.own_backup)
    print("Different from what is deployed, so not covered by the emulator tests:")
    for line in changes:
        print(f"  {line}")
    print(f"Workspace: {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
