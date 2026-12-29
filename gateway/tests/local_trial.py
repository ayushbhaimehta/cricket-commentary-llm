"""Exercise the trial products against real local Qwen models, without Google credentials or cloud calls.

    python gateway/tests/local_trial.py

Uses a fresh, disposable Apigee test emulator. Load one model at a time to fit a laptop.
The report records model names, routes and counts. It contains no credentials or commentary.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from cloud_check import Check, check, is_model_line, pick_events, run
from emulator import Emulator, EmulatorError, build_workspace
from end_to_end import MODEL, REPO, Api, CannotRun, ModelServer, ask, wait_for_health
from harness import SKIP_S, Gateway
from keys import KeyPair
from stubs import Stub
from testdata import TestData, wait_for_room

BACKUP = "qwen3-4b-instruct-2507-base-Q4_K_M.gguf"
NOTE = ("Local Apigee emulator, FastAPI and two real Qwen GGUF models on CPU. "
        "The primary is stopped before loading the backup. This measures routing, not cold-start availability.")
APPS = {"PARTNER": "real-partner", "DEMO_REQUESTS": "demo-requests", "DEMO_TOKENS": "demo-tokens", "LLM": "real-llm"}


def exercise(gateway: Gateway, primary: ModelServer, backup: ModelServer, vertex: Stub, *, mcp: bool = False) -> dict[str, Any]:
    keys = {"GATEWAY_BASE_URL": gateway.emulator.base_url}
    for prefix, name in APPS.items():
        app = gateway.app(name)
        keys.update({prefix + "_ID": app.client_id, prefix + "_SECRET": app.secret})
    checker = Check(keys)

    def failover() -> dict[str, Any]:
        primary.stop()
        with backup:
            # Only the gateway knows the primary is down. No request specifies a backup route.
            rows = [ask(gateway, "real-partner", event)[1] for event in pick_events(3)]
        primary.start()
        time.sleep(SKIP_S + 1)
        recovered = ask(gateway, "real-partner", pick_events(1)[0])[1]
        return {
            "backup_model": backup.alias, "answered": sum(r["status"] == 200 for r in rows),
            "facts_right": sum(r.get("facts_right", False) for r in rows),
            "model_lines": sum(is_model_line(r) and r["model"] == backup.alias for r in rows),
            "rows": rows, "recovery": recovered,
            "own_model_back": (is_model_line(recovered) and recovered["model"] == primary.alias
                               and recovered.get("route") == "own" and recovered["facts_right"]),
        }

    wait_for_room(180)
    result = run(checker, 12, failover, note=NOTE)
    if mcp:
        from stdio_check import TOOL, call_tool

        event = pick_events(1)[0]
        agent = gateway.app("real-free")
        version, line = asyncio.run(call_tool(agent.client_id, agent.secret, event))
        result["local_mcp"] = {
            "transport": "stdio", "protocol": version, "tool": TOOL, "model": line["model"],
            "guardrail": line["guardrail"], "facts_right": check(event, line["text"]).fact_ok,
        }
        if (line["model"] != primary.alias or line["guardrail"] not in ("pass", "retry")
                or not result["local_mcp"]["facts_right"]):
            result["failures"].append("local MCP tool did not return a fact-checked primary model line")
    result.update(primary_file=primary.file, backup_file=backup.file, vertex_calls=vertex.count)
    if vertex.count:
        result["failures"].append("unexpected request to the Vertex stand-in")
    if any(r.get("model") != primary.alias for r in result["lines"]["rows"]):
        result["failures"].append("unexpected model during normal operation")
    for row in result["failover"]["rows"]:
        if row.get("route") != "backup-failover" or not row.get("tokens") or row["x_llm_headers_at_the_client"]:
            result["failures"].append("missing backup route, missing usage or leaked internal headers")
            break
    return result


def demo(*, mcp: bool = False) -> dict[str, Any]:
    primary, backup = ModelServer(MODEL), ModelServer(BACKUP, backup=True)
    for model in (primary, backup):
        if not (REPO / "models" / model.file).is_file():
            raise CannotRun(f"Missing models/{model.file}")
    pick_events(30)
    emulator = Emulator()
    if mcp:
        try:
            from local_mcp import BASE
        except ImportError as exc:
            raise CannotRun("Install the project's optional mcp dependencies first.") from exc
        if emulator.base_url != BASE:
            raise CannotRun(f"Local MCP requires the emulator at {BASE}")
    if emulator.inspect() is not None:
        raise CannotRun("The test emulator already exists. Finish the other run and use emulator.py stop first.")
    emulator.start()
    try:
        with tempfile.TemporaryDirectory(prefix="local-trial-", ignore_cleanup_errors=True) as folder, Stub("vertex-ai").start() as vertex:
            workspace = build_workspace(Path(folder) / "workspace", own_backup=True)
            data = TestData.from_workspace(workspace, KeyPair(emulator.key_folder()))
            data.config["backup-llm-model"] = backup.alias
            gateway = Gateway(emulator, None, data, workspace)
            gateway.load_and_deploy()
            log = Path(folder) / "api.log"
            with primary, Api(emulator.base_url, gateway.app("real-llm").client_id, log):
                wait_for_health(gateway, log)
                return exercise(gateway, primary, backup, vertex, mcp=mcp)
    finally:
        emulator.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mcp", action="store_true", help="also start a local stdio MCP server and call its tool")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("local_trial.json"))
    args = parser.parse_args()
    try:
        result = demo(mcp=args.mcp)
    except (CannotRun, EmulatorError) as exc:
        print(f"Cannot run: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Written to {args.out}")
    for issue in result["failures"]:
        print(issue, file=sys.stderr)
    return int(bool(result["failures"]))


if __name__ == "__main__":
    sys.exit(main())
