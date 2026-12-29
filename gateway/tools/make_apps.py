"""Makes the clients that try the gateway out on a real Apigee organisation, approves their keys and writes them to one file.

    python gateway/tools/make_apps.py --org example-project --env-group-host api.example.com --out gateway-apps.env

Needs the Terraform evaluation profile, gcloud signed in with permission to manage apps and the trial products from deploy.sh.
The file holds secrets. Use the private toolbox volume in FREE_TRIAL.md. The default file is ignored by Git. An app that exists is
used as it is, so the script can run again. With --llm-secret the key for llm-v1 also goes into Secret Manager, where the
commentary API reads it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

API = "https://apigee.googleapis.com/v1"
DEVELOPER = {"email": "demo@example.com", "firstName": "Demo", "lastName": "Developer", "userName": "demo"}
# app -> (API product, first part of the names in the file)
APPS = {
    "demo-partner": ("commentary-partner", "PARTNER"),
    "demo-requests": ("demo-requests", "DEMO_REQUESTS"),
    "demo-tokens": ("demo-tokens", "DEMO_TOKENS"),
    "commentary-api": ("llm-internal", "LLM"),
}

Call = Callable[..., tuple[int, Any]]


def gcloud(*args: str, given: Optional[str] = None) -> str:
    done = subprocess.run(["gcloud.cmd" if os.name == "nt" else "gcloud", *args], input=given, capture_output=True, text=True, timeout=120)
    if done.returncode:
        raise SystemExit(f"gcloud {args[0]} failed: {done.stderr.strip()[-400:]}")
    return done.stdout.strip()


def caller(org: str, token: str, api: str = API) -> Call:
    base = f"{api}/organizations/{org}"

    def call(method: str, path: str, body: Any = None, raw: bool = False) -> tuple[int, Any]:
        data = b"" if raw else None if body is None else json.dumps(body).encode()
        kind = "application/octet-stream" if raw else "application/json"
        request = urllib.request.Request(f"{base}/{path}" if path else base, data, {"Content-Type": kind}, method=method)
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                text = reply.read()
                return reply.status, json.loads(text) if text else {}
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")
    return call


def must(answer: tuple[int, Any], what: str) -> Any:
    status, body = answer
    if not 200 <= status < 300:
        # Control-plane errors can echo the key path or the entire request.
        raise SystemExit(f"{what}: HTTP {status}")
    return body


def check_trial(call: Call, environment: str, host: str) -> None:
    """Confirm the disposable project, the gateway host and the non-Vertex target before making changes."""
    org = must(call("GET", ""), "cannot read the Apigee organisation")
    if org.get("billingType") != "EVALUATION":
        raise SystemExit("This demo only changes an Apigee evaluation organisation.")
    group = must(call("GET", f"envgroups/{environment}"), "cannot read the environment group")
    if host not in group.get("hostnames", []):
        raise SystemExit("Gateway host does not belong to the selected environment group.")
    targets = f"environments/{environment}/targetservers"
    backup = must(call("GET", f"{targets}/backup-llm"), "cannot read the backup target")
    vertex = must(call("GET", f"{targets}/vertex-ai"), "cannot read the Vertex target")
    if not backup.get("host", "").endswith(".run.app") or vertex.get("host") != "unused.invalid":
        raise SystemExit("Expected the two-Qwen Terraform configuration with Vertex disabled.")


def make(call: Call, *, mcp: bool = False) -> dict[str, tuple[str, str]]:
    """app -> (client id, secret), every key approved for its product."""
    developer = call("GET", f"developers/{DEVELOPER['email']}")
    if developer[0] == 404:
        must(call("POST", "developers", DEVELOPER), "the developer could not be made")
    else:
        must(developer, "the developer could not be read")
    apps = f"developers/{DEVELOPER['email']}/apps"
    made = {}
    requested = {name: [product] for name, (product, _) in APPS.items()}
    if mcp:
        requested["demo-agent"] = ["commentary-mcp", "commentary-free"]
    for name, required in requested.items():
        status, app = call("GET", f"{apps}/{name}")
        if status == 404:
            body = {"name": name, "apiProducts": required}
            if "llm-internal" not in required:
                body["scopes"] = ["commentary.write"]
            app = must(call("POST", apps, body), f"could not create {name} for {', '.join(required)}")
        elif status != 200:
            must((status, app), f"the app {name} could not be read")
        # Require the exact product set. Never add a grant to an existing key or re-enable a revoked one.
        candidates = []
        for key in app.get("credentials", []):
            products = key.get("apiProducts", [])
            if key.get("status") == "revoked" or len(products) != len(required):
                continue
            approvals = {p if isinstance(p, str) else p.get("apiproduct"):
                         None if isinstance(p, str) else p.get("status") for p in products}
            if set(approvals) == set(required) and "revoked" not in approvals.values():
                candidates.append((key, approvals))
        if app.get("status") == "revoked" or len(candidates) != 1:
            raise SystemExit(f"Expected one usable key for {name} with only {', '.join(required)}. Check the app in Apigee.")
        key, approvals = candidates[0]
        for product in required:
            if approvals[product] == "approved":
                continue
            path = f"{apps}/{name}/keys/{urllib.parse.quote(key['consumerKey'], safe='')}/apiproducts/{product}?action=approve"
            must(call("POST", path, raw=True), f"the key of {name} could not be approved for {product}")
        made[name] = (key["consumerKey"], key["consumerSecret"])
    return made


def write(out: Path, host: str, made: dict[str, tuple[str, str]], org: str = "") -> None:
    lines = [f"GATEWAY_BASE_URL=https://{host}"]
    if org:
        lines.append(f"GATEWAY_ORG={org}")
    for name, (client_id, secret) in made.items():
        first = "MCP" if name == "demo-agent" else APPS[name][1]
        lines += [f"{first}_ID={client_id}", f"{first}_SECRET={secret}"]
    # Keep the previous file intact if writing a new one fails.
    fd, name = tempfile.mkstemp(dir=out.parent, prefix="gateway-apps-", suffix=".env")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")
        os.replace(name, out)
    finally:
        Path(name).unlink(missing_ok=True)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--org", required=True, help="the Apigee organisation (the project id)")
    parser.add_argument("--env", choices=("test", "prod"), default="prod", help="Terraform environment group")
    parser.add_argument("--env-group-host", required=True, metavar="HOST", help="host name of the environment to try, without https://")
    parser.add_argument("--out", type=Path, default=Path("gateway-apps.env"))
    parser.add_argument("--mcp", action="store_true", help="also create a dedicated agent after deploying the managed MCP proxy")
    parser.add_argument("--llm-secret", metavar="NAME", help="also add the key for llm-v1 to this secret, for example commentary-llm-api-key")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", args.org):
        parser.error("--org must be the project ID")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", args.env_group_host):
        parser.error("--env-group-host must be just the host name")
    if args.llm_secret and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.llm_secret):
        parser.error("--llm-secret must be the secret name")
    call = caller(args.org, gcloud("auth", "print-access-token"))
    check_trial(call, args.env, args.env_group_host)
    made = make(call, mcp=args.mcp)
    write(args.out, args.env_group_host, made, args.org)
    print(f"{len(made)} apps are ready and approved. Their keys are in {args.out}: keep that file to yourself.")
    if args.llm_secret:
        gcloud("secrets", "versions", "add", args.llm_secret, "--project", args.org, "--data-file=-", given=made["commentary-api"][0])
        print(f"The key for llm-v1 is in the secret {args.llm_secret}. New instances of commentary-api read it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
