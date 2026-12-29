"""The whole path with the real parts: sign-in, both gateways, our API and the fine-tuned model. Run by hand, not in CI.

    python gateway/tests/emulator.py start
    python gateway/tests/end_to_end.py

    client -> oauth-v1, commentary-v1 (emulator) -> commentary API (this repo, 127.0.0.1:18081) -> llm-v1 (emulator)
           -> llama.cpp with the fine-tuned Qwen3-4B (container, 127.0.0.1:18082)

Only Gemini is a stand-in, on 18083: it must not be called as long as the model works, and answers when the model is stopped.
Tokens are read from the gateway's own trace, because the client never sees them.

Needs Docker, the two images, the model file, data/processed/events_test.jsonl and 3 GB of free memory; downloads nothing.
Writes gateway/tests/end_to_end.json: numbers only, no lines and no players' names.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "src")]

from client import Answer, Client, chat  # noqa: E402
from commentary.eval.factcheck import check  # noqa: E402
from emulator import Emulator, EmulatorError, _docker, build_workspace  # noqa: E402
from harness import SKIP_S, Gateway  # noqa: E402
from keys import KeyPair  # noqa: E402
from stubs import PORTS, Stub  # noqa: E402
from testdata import VARIANTS, TestData, wait_for_room  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "end_to_end.json"
TEST_SET = REPO / "data" / "processed" / "events_test.jsonl"
MODEL = "cricket-commentary-qwen3-4b-v2-Q4_K_M.gguf"
IMAGE = "ghcr.io/ggml-org/llama.cpp:server-b12808"
CONTAINER, LABEL = "e2e-llm-commentary", "cricket-commentary.end-to-end"
NEEDED_GB = 3.0
NOTE = (
    "Real sign-in, gateways (Google's Apigee emulator), commentary API and fine-tuned model on a laptop's CPU. "
    "Only Gemini is a stand-in. The seconds are those of this laptop, not of Google Cloud."
)


class CannotRun(RuntimeError):
    pass


def free_memory_gb() -> float:
    if os.name == "nt":
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]

        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.free / 1024**3
    available = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
    return int(available[1]) / 1024**2 if available else 0.0


# the parts ------------------------------------------------------------------------------------------------------------------------


class ModelServer:
    """The fine-tuned model in llama.cpp, with the flags of docker-compose.yml."""

    def __init__(self, file: str, *, backup: bool = False):
        self.file = file
        self.name = CONTAINER + ("-backup" if backup else "")
        self.port = PORTS["backup-llm" if backup else "own-llm"]
        self.alias = Path(file).stem.lower() if backup else "cricket-commentary"

    def _own(self) -> bool:
        found = _docker("container", "inspect", self.name, timeout=20, check=False).strip()
        if found and LABEL not in (json.loads(found)[0]["Config"].get("Labels") or {}):
            raise CannotRun(f"a container called {self.name} exists that this script did not create; it is left alone")
        return bool(found)

    def __enter__(self) -> "ModelServer":
        if not (REPO / "models" / self.file).is_file():
            raise CannotRun(f"models/{self.file} is missing")
        if self._own():
            raise CannotRun(f"{self.name} already exists. Check whether another demo is running.")
        _docker(
            "run", "--detach", "--pull", "never", "--name", self.name, "--label", f"{LABEL}=1", "--memory", "3500m",
            "-v", f"{(REPO / 'models').as_posix()}:/models:ro", "-p", f"127.0.0.1:{self.port}:8081", IMAGE,
            "-m", f"/models/{self.file}", "--host", "0.0.0.0", "--port", "8081", "--ctx-size", "2048", "--parallel", "2",
            "--threads", str(min(8, os.cpu_count() or 8)), "--alias", self.alias, timeout=120,
        )
        try:
            self.wait()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_: Any) -> None:
        if self._own():
            _docker("rm", "--force", self.name, timeout=120)

    def wait(self, seconds: float = 180) -> None:
        """Until it answers, and has written one line: the first one also reads the model from the disk."""
        direct, end = Client(f"http://127.0.0.1:{self.port}", 90), time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                if direct.send("GET", "/health").status == 200:
                    if direct.send("POST", "/v1/chat/completions", chat(self.alias)).status == 200:
                        return
            except OSError:
                pass
            except Exception as e:  # a connection that Docker accepts before the server listens ends in many ways
                if time.monotonic() > end:
                    raise CannotRun(f"the model server does not answer: {e!r}")
            time.sleep(2)
        raise CannotRun(f"the model server was not ready after {seconds:.0f} s\n{_docker('logs', '--tail', '15', self.name, check=False)}")

    def stop(self) -> None:
        _docker("stop", "--time", "5", self.name)

    def start(self) -> None:
        _docker("start", self.name)
        self.wait()


class Api:
    """The commentary API of this repo, which reaches its model only through the gateway."""

    def __init__(self, gateway_url: str, api_key: str, log: Path):
        self.env = {
            **os.environ, "PYTHONPATH": str(REPO / "src"), "COMMENTARY_BACKEND": "openai", "GUARDRAIL": "on", "GEN_TEMPERATURE": "0.0",
            "LLM_BASE_URL": f"{gateway_url}/llm/v1", "LLM_API_KEY": api_key, "LLM_MODEL": "cricket-commentary", "MODEL_LABEL": "cricket-commentary",
        }
        self.log = log

    def __enter__(self) -> "Api":
        self._out = self.log.open("w")
        command = [sys.executable, "-m", "uvicorn", "commentary.serve.app:app", "--host", "127.0.0.1", "--port", str(PORTS["commentary-api"])]
        self._process = subprocess.Popen(command, env=self.env, cwd=REPO, stdin=subprocess.DEVNULL, stdout=self._out, stderr=subprocess.STDOUT)
        return self

    def __exit__(self, *_: Any) -> None:
        self._process.terminate()
        self._process.wait(20)
        self._out.close()


# what is sent and what is read ----------------------------------------------------------------------------------------------------


def pick_events(count: int) -> list[dict[str, Any]]:
    """At least one ball of every outcome, the rest at random; always the same ones."""
    if not TEST_SET.is_file():
        raise CannotRun(f"{TEST_SET} is missing")
    events = [json.loads(line)["event"] for line in TEST_SET.read_text(encoding="utf-8").splitlines()]
    random.Random(12).shuffle(events)
    first = {e["delivery"]["outcome"]: e for e in reversed(events)}
    chosen = list(first.values())
    return (chosen + [e for e in events if e not in chosen])[:count]


def _accesses(trace: Any) -> Iterator[tuple[str, str]]:
    for message in trace.get("Messages", []):
        for point in message.get("point", []):
            for result in point.get("results", []):
                for header in result.get("headers") or []:
                    yield header.get("name", "").lower(), str(header.get("value"))
                for access in result.get("accessList") or []:
                    for value in access.values():
                        yield value.get("name", "").lower(), str(value.get("value"))


def ask(gw: Gateway, app: str, event: dict[str, Any], traced: bool = True) -> tuple[Answer, dict[str, Any]]:
    """One line for one ball, and what may be written down about it."""
    session = gw.emulator.trace_start("commentary-v1") if traced else None
    answer = gw.line(app, event)
    row: dict[str, Any] = {"outcome": event["delivery"]["outcome"], "status": answer.status, "seconds": round(answer.seconds, 2)}
    if answer.status == 200:
        body = answer.json()
        row |= {
            "guardrail": answer.header("X-Guardrail"), "model": body["model"], "facts_right": check(event, body["text"]).fact_ok,
            "right_form": set(body) == {"text", "latency_ms", "model"} and bool(body["text"].strip()),
        }
    else:
        row["code"] = answer.code
    row["x_llm_headers_at_the_client"] = sum(k.lower().startswith("x-llm-") for k, _ in answer.headers)
    if session:
        time.sleep(1)
        seen: dict[str, str] = {}
        for name, value in _accesses(gw.emulator.trace_read(session)):
            if value not in ("", "None"):  # the gateway takes these headers off again, which the trace shows as an empty value
                seen.setdefault(name.removeprefix("response.header."), value)
        row |= {"tokens": int(seen["x-llm-total-tokens"]) if "x-llm-total-tokens" in seen else None, "route": seen.get("x-llm-route")}
    return answer, row


# the run --------------------------------------------------------------------------------------------------------------------------


def run(gw: Gateway, model: ModelServer, gemini: Stub, count: int) -> dict[str, Any]:
    events = pick_events(count)
    rows = [ask(gw, "real-partner", event)[1] for event in events]
    called_by_mistake = gemini.count

    # the same balls for a client with 1,000 tokens an hour
    limit = VARIANTS["test-front-1000-tokens"].tokens[0]
    wait_for_room(300)
    spent, served, refused = [], 0, None
    for event in (events * 4)[:40]:
        answer, row = ask(gw, "front-tokens-once", event)
        if answer.status != 200:
            refused = {"status": answer.status, "code": answer.code, "retry_after_s": int(answer.header("Retry-After") or 0)}
            break
        served += 1
        spent.append(row["tokens"] or 0)
    quota = {
        "limit": limit, "calls_served": served, "tokens_before_the_last_served_call": sum(spent[:-1]), "tokens_after_it": sum(spent), "then": refused,
        "right": refused is not None and refused["code"] == "token_quota_exceeded" and sum(spent[:-1]) < limit <= sum(spent),
    }

    # without the model: a ball the stand-in's fixed line fits ("... for four."), and one it does not
    model.stop()
    gemini.reset()
    four = next(e for e in events if e["delivery"]["outcome"] == "4")
    dot = next(e for e in events if e["delivery"]["outcome"] == "dot")
    without = [ask(gw, "real-partner", event)[1] for event in (four, dot)]
    calls = gemini.count

    model.start()
    time.sleep(SKIP_S + 1)
    again = ask(gw, "real-partner", four)[1]

    seconds = sorted(r["seconds"] for r in rows)
    return {
        "events": rows,
        "summary": {
            "sent": len(rows), "answered": sum(r["status"] == 200 for r in rows), "facts_right": sum(bool(r.get("facts_right")) for r in rows),
            "guardrail": {name: sum(r.get("guardrail") == name for r in rows) for name in sorted({str(r.get("guardrail")) for r in rows})},
            "written_by_our_model": sum(r.get("route") == "own" and r.get("model") == "cricket-commentary" for r in rows),
            "gemini_calls": called_by_mistake, "seconds_median": seconds[len(seconds) // 2], "seconds_most": seconds[-1],
            "tokens_median": sorted(r["tokens"] or 0 for r in rows)[len(rows) // 2],
            "x_llm_headers_at_the_client": sum(r["x_llm_headers_at_the_client"] for r in rows),
        },
        "token_limit": quota,
        "model_stopped": {"events": without, "gemini_calls": calls},
        "model_started_again": again,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="End to end with the real API and the real model.")
    parser.add_argument("--events", type=int, default=12)
    parser.add_argument("--model", default=MODEL, help="file in models/")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    try:
        emulator = Emulator()
        if emulator.inspect() is None or not emulator.answers():
            raise CannotRun("the emulator is not running; start it with: python gateway/tests/emulator.py start")
        if (free := free_memory_gb()) < NEEDED_GB:
            raise CannotRun(f"only {free:.1f} GB of memory are free, the model needs {NEEDED_GB:.0f}")
        with tempfile.TemporaryDirectory(prefix="gateway-e2e-", ignore_cleanup_errors=True) as folder, Stub("vertex-ai").start() as gemini:
            workspace = build_workspace(Path(folder) / "workspace")
            gw = Gateway(emulator, None, TestData.from_workspace(workspace, KeyPair(emulator.key_folder())), workspace)
            gw.load_and_deploy()
            log = Path(folder) / "api.log"
            with ModelServer(args.model) as model, Api(emulator.base_url, gw.app("real-llm").client_id, log):
                wait_for_health(gw, log)
                results = {"note": NOTE, "date": time.strftime("%Y-%m-%d"), "model_file": args.model, **run(gw, model, gemini, args.events)}
    except (CannotRun, EmulatorError) as e:
        print(f"cannot run: {e}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))
    return 0


def wait_for_health(gw: Gateway, log: Path, seconds: float = 60) -> None:
    """`ok` means that the API answers behind commentary-v1 and that its key opens llm-v1."""
    end, last = time.monotonic() + seconds, None
    while time.monotonic() < end:
        last = gw.client.patient("GET", "/commentary/v1/health")
        if last.status == 200 and last.json() == {"status": "ok"}:
            return
        time.sleep(1)
    raise CannotRun(f"not healthy after {seconds:.0f} s: {last}\n{log.read_text(errors='replace')[-1500:]}")


if __name__ == "__main__":
    sys.exit(main())
