"""Google's Apigee emulator in Docker: start it, wait for it, give it a workspace and test data, reset it, stop it.

    python gateway/tests/emulator.py start | status | wait | deploy WORKSPACE_DIR | reset | logs | stop

The image is never downloaded here (`--pull never`); get it once with `docker pull`. Only a container that carries this file's label
is ever reset, stopped or removed, whatever it is called.

Where the management API comes from. Google documents the emulator through its VS Code extension and does not promise that this API
stays the same, so every path is listed with its source:

  ports 8080 (control) and 8998 (traffic)     docs.cloud.google.com/apigee/docs/api-platform/local-development/vscode/manage-apigee-emulator
  workspace layout src/main/apigee/...        docs.cloud.google.com/apigee/docs/api-platform/local-development/vscode/manage-apigee-workspace
  products.json, developers.json,
  developerapps.json, maps.json               docs.cloud.google.com/apigee/docs/api-platform/local-development/vscode/build-test-resources
  POST /v1/emulator/reset                     github.com/gcp-samples/apigee-template-repository, emulator/deploy.sh; a Google engineer
                                              names DELETE for the same path (discuss.google.dev, thread 423951), so that is tried second
  POST /v1/emulator/setup/tests               emulator/deploy.sh: multipart field "file", a zip of the four JSON files
  POST /v1/emulator/deploy?environment=NAME   emulator/deploy.sh: the zip itself as application/zip, with src/ at its top
  GET  /v1/emulator/tree                      emulator/README.md and deploy.sh: what is deployed
  GET  /v1/emulator/version                   discuss.google.dev, thread 423951
  GET  /v1/emulator/ENV/{products,developers,developerapps,maps}   same thread; maps also in emulator/README.md
  POST /v1/emulator/trace?proxyName=NAME,
  GET  /v1/emulator/trace/transactions?sessionid=ID                emulator/README.md
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional

IMAGE = os.environ.get("APIGEE_EMULATOR_IMAGE", "gcr.io/apigee-release/hybrid/apigee-emulator:2.0.4")
NAME = "apigee-emulator-commentary"
LABEL = "cricket-commentary.gateway-tests"
ENVIRONMENT = "test"
CONTROL_PORT = int(os.environ.get("APIGEE_EMULATOR_CONTROL_PORT", "8080"))
TRAFFIC_PORT = int(os.environ.get("APIGEE_EMULATOR_TRAFFIC_PORT", "8998"))
# A hard cap: it runs a Java message processor and a database in one container, and the computer is shared. Google gives no figure.
MEMORY = os.environ.get("APIGEE_EMULATOR_MEMORY", "2g")
REPO = Path(__file__).resolve().parents[2]


class EmulatorError(RuntimeError):
    pass


def _docker(*args: str, timeout: float = 60, check: bool = True) -> str:
    try:
        done = subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise EmulatorError("the docker command was not found") from None
    except subprocess.TimeoutExpired:
        raise EmulatorError(f"docker {args[0]} gave no answer in {timeout:.0f} s; is Docker running?") from None
    if check and done.returncode != 0:
        raise EmulatorError(f"docker {args[0]} failed: {(done.stderr or done.stdout).strip()}")
    return done.stdout if done.returncode == 0 else ""


def zip_files(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


def workspace_root(workspace: Path) -> Path:
    """The folder that holds src/main/apigee, whether the build made it at the top or one level down."""
    for root in (workspace, *sorted(p for p in workspace.iterdir() if p.is_dir())):
        if (root / "src" / "main" / "apigee").is_dir():
            return root
    raise EmulatorError(f"no src/main/apigee under {workspace}")


def workspace_zip(workspace: Path) -> bytes:
    """Only what gets deployed. A workspace's tests/ folder would hold test keys and is not part of a deployment."""
    root = workspace_root(workspace)
    apigee = root / "src" / "main" / "apigee"
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(apigee.rglob("*")) if p.is_file()}
    return zip_files({name: data for name, data in files.items() if not name.startswith("src/main/apigee/tests/")})


def workspace_proxies(workspace: Path) -> list[str]:
    folder = workspace_root(workspace) / "src" / "main" / "apigee" / "apiproxies"
    return sorted(p.name for p in folder.iterdir() if (p / "apiproxy").is_dir())


def build_workspace(out: Path, own_backup: bool = False) -> Path:
    """gateway/tools/build.py makes the local copy of the bundles: local target servers, no Google sign-in, no Cloud Logging."""
    tool = REPO / "gateway" / "tools" / "build.py"
    if not tool.is_file():
        raise EmulatorError(f"{tool} does not exist yet")
    done = subprocess.run([sys.executable, str(tool), "local", "--out", str(out), *(["--own-backup"] if own_backup else [])], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120)
    if done.returncode != 0:
        raise EmulatorError(f"build.py local failed:\n{done.stdout}\n{done.stderr}")
    return out


def _key_folder(info: dict[str, Any]) -> Path:
    return Path(tempfile.gettempdir()) / f"gateway-test-keys-{info['Id'][:12]}"


class Emulator:
    def __init__(self, control_port: int = CONTROL_PORT, traffic_port: int = TRAFFIC_PORT):
        self.control_port, self.traffic_port = control_port, traffic_port
        self.base_url = f"http://127.0.0.1:{traffic_port}"

    # the container ----------------------------------------------------------------------------------------------------------------

    def inspect(self) -> Optional[dict[str, Any]]:
        """The container of our name, or None. Raises if Docker itself cannot be asked."""
        if not _docker("version", "--format", "{{.Server.Version}}", timeout=20, check=False).strip():
            raise EmulatorError("Docker is not running")
        found = _docker("container", "inspect", NAME, timeout=20, check=False).strip()
        return json.loads(found)[0] if found else None

    def _own(self) -> Optional[dict[str, Any]]:
        info = self.inspect()
        if info is not None and LABEL not in (info["Config"].get("Labels") or {}):
            raise EmulatorError(f"a container called {NAME} exists that these tests did not create; it is left alone")
        return info

    def start(self) -> None:
        info = self._own()
        if info is None:
            if not _docker("image", "ls", "-q", IMAGE).strip():
                raise EmulatorError(f"the image is not on this computer; get it with: docker pull {IMAGE}")
            linux = ["--add-host", "host.docker.internal:host-gateway"] if sys.platform.startswith("linux") else []
            # 127.0.0.1 in -p keeps both ports off the network: the control port has no sign-in at all
            _docker(
                "run", "--detach", "--pull", "never", "--name", NAME, "--label", f"{LABEL}=1", "--memory", MEMORY, *linux,
                "-p", f"127.0.0.1:{self.control_port}:8080", "-p", f"127.0.0.1:{self.traffic_port}:8998", IMAGE, timeout=120,
            )
        elif not info["State"]["Running"]:
            _docker("start", NAME)

    def stop(self) -> None:
        """Stop and remove it, if it is ours."""
        if (info := self._own()) is not None:
            _docker("rm", "--force", "--volumes", NAME, timeout=120)
            shutil.rmtree(_key_folder(info), ignore_errors=True)

    def key_folder(self) -> Path:
        """Where the test key pair of this container is kept, outside the repo.

        The proxies cache the keys for 5 minutes, and a reset does not empty that cache. With a new pair in each run, the gateway
        would sign with one pair and check with another until both caches had run out.
        """
        info = self._own()
        if info is None:
            raise EmulatorError(f"there is no container {NAME}")
        return _key_folder(info)

    def logs(self, lines: int = 60) -> str:
        done = subprocess.run(["docker", "logs", "--tail", str(lines), NAME], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        return done.stdout + done.stderr

    # the management API -----------------------------------------------------------------------------------------------------------

    def _call(self, method: str, path: str, body: Optional[bytes] = None, content_type: Optional[str] = None, timeout: float = 90) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.control_port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers={"Content-Type": content_type} if content_type else {})
            reply = conn.getresponse()
            return reply.status, reply.read()
        finally:
            conn.close()

    def _ok(self, method: str, path: str, *args: Any, **kwargs: Any) -> bytes:
        status, body = self._call(method, path, *args, **kwargs)
        if status not in (200, 201, 204):
            raise EmulatorError(f"{method} {path}: HTTP {status}\n{body.decode(errors='replace')[:4000]}")
        return body

    def answers(self) -> bool:
        try:
            return self._call("GET", "/v1/emulator/tree", timeout=5)[0] == 200
        except (OSError, http.client.HTTPException):
            return False

    def version(self) -> str:
        try:
            return self._ok("GET", "/v1/emulator/version", timeout=10).decode(errors="replace").strip()
        except (OSError, http.client.HTTPException, EmulatorError) as e:
            return f"unknown ({e})"

    def wait(self, seconds: float = 240) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.answers():
                return
            state = (self.inspect() or {}).get("State", {})
            if state and not state.get("Running"):
                reason = "it ran out of its memory limit" if state.get("OOMKilled") else f"exit code {state.get('ExitCode')}"
                raise EmulatorError(f"the emulator's container stopped: {reason} (limit {MEMORY})\n{self.logs()}")
            time.sleep(2)
        raise EmulatorError(f"no answer on the control port after {seconds:.0f} s\n{self.logs()}")

    def reset(self) -> None:
        """Remove every deployment and all test data."""
        if self._own() is None:
            raise EmulatorError(f"the emulator that answers is not the container {NAME}; it is left alone")
        if self._call("POST", "/v1/emulator/reset")[0] not in (200, 201, 204):
            self._ok("DELETE", "/v1/emulator/reset")

    def load(self, data: dict[str, list[Any]]) -> None:
        """data: products, developers, developerapps, maps. It goes over the wire from memory: it holds test keys, so never to a file."""
        if self._own() is None:
            raise EmulatorError(f"the emulator that answers is not the container {NAME}; it is left alone")
        payload = zip_files({f"{name}.json": json.dumps(rows, indent=1).encode() for name, rows in data.items()})
        boundary = uuid.uuid4().hex
        head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="testdata.zip"\r\nContent-Type: application/zip\r\n\r\n'
        self._ok("POST", "/v1/emulator/setup/tests", head.encode() + payload + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}")

    def resources(self, kind: str) -> Any:
        """What the emulator holds: products, developers, developerapps or maps."""
        return json.loads(self._ok("GET", f"/v1/emulator/{ENVIRONMENT}/{kind}"))

    def tree(self) -> Any:
        return json.loads(self._ok("GET", "/v1/emulator/tree"))

    def deploy(self, workspace: Path, seconds: float = 90) -> None:
        if self._own() is None:
            raise EmulatorError(f"the emulator that answers is not the container {NAME}; it is left alone")
        query = urllib.parse.urlencode({"environment": ENVIRONMENT})
        answer = self._ok("POST", f"/v1/emulator/deploy?{query}", workspace_zip(workspace), "application/zip", timeout=180)
        wanted = workspace_proxies(workspace)
        end = time.monotonic() + seconds
        while missing := [name for name in wanted if name not in json.dumps(self.tree())]:
            if time.monotonic() > end:
                raise EmulatorError(f"deployed, but not listed after {seconds:.0f} s: {', '.join(missing)}\nanswer: {answer[:2000]!r}\n{self.logs()}")
            time.sleep(1)

    def trace_start(self, proxy: str) -> str:
        return json.loads(self._ok("POST", f"/v1/emulator/trace?{urllib.parse.urlencode({'proxyName': proxy})}"))["name"]

    def trace_read(self, session: str) -> Any:
        return json.loads(self._ok("GET", f"/v1/emulator/trace/transactions?{urllib.parse.urlencode({'sessionid': session})}"))


def main() -> int:
    parser = argparse.ArgumentParser(description="The Apigee emulator for the gateway tests.")
    parser.add_argument("command", choices=["start", "status", "wait", "deploy", "reset", "logs", "stop"])
    parser.add_argument("workspace", nargs="?", type=Path, help="for deploy: the folder made by gateway/tools/build.py local --out")
    args = parser.parse_args()
    emulator = Emulator()
    try:
        if args.command == "start":
            emulator.start()
            emulator.wait()
        elif args.command == "wait":
            emulator.wait()
        elif args.command == "deploy":
            if args.workspace is None:
                parser.error("deploy needs the workspace folder")
            emulator.deploy(args.workspace)
        elif args.command == "reset":
            emulator.reset()
        elif args.command == "logs":
            print(emulator.logs(200))
        elif args.command == "stop":
            emulator.stop()
            return 0
        info = emulator.inspect()
        print("container:", "none" if info is None else info["State"]["Status"], "| control port answers:", emulator.answers())
        if emulator.answers():
            print("version:", emulator.version())
            print("deployed:", json.dumps(emulator.tree()))
    except EmulatorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
