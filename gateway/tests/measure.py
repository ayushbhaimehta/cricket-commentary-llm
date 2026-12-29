"""Two measurements against the Apigee emulator, written to gateway/tests/results.json.

    python gateway/tests/measure.py [--requests 300]     the emulator has to be running: gateway/tests/emulator.py start

1. Added delay: the same requests to the stub directly and through the gateway, in turns, so that both see the same moments of a busy
   computer. The stub answers at once, so what is left is the way through the gateway.
2. Over the limit: one client sends three times its quota. How many calls over the limit were blocked, and how many calls within it
   were blocked by mistake; one call after the other and from 8 threads at once, and the same for a token limit.

These are numbers from an emulator on a laptop. They show that the rules work; they say nothing about the speed of Apigee in
Google Cloud, where the network, the machines and the number of gateway instances are different.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from client import EVENT, Answer, Client, bearer  # noqa: E402
from emulator import IMAGE, MEMORY, Emulator, EmulatorError, build_workspace  # noqa: E402
from harness import Gateway  # noqa: E402
from keys import KeyPair  # noqa: E402
from stubs import Stubs  # noqa: E402
from testdata import VARIANTS, TestData, wait_for_room  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results.json"
PACE_S = 0.1  # between two calls: a client may send 10 a second, and this part measures the delay, not the spike arrest
NOTE = (
    "Numbers from Google's Apigee emulator in Docker on a laptop, with stub backends that answer at once. "
    "Not a measurement of Apigee in Google Cloud and not of the language model."
)


def percentile(values: list[float], share: float) -> float:
    """The smallest value that at least this share of all values do not exceed (nearest rank)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * share) - 1)]


def summary(seconds: list[float]) -> dict[str, float]:
    ms = [s * 1000 for s in seconds]
    return {"p50_ms": round(percentile(ms, 0.50), 1), "p95_ms": round(percentile(ms, 0.95), 1), "mean_ms": round(statistics.fmean(ms), 1)}


def added_delay(gw: Gateway, requests: int, warm_up: int = 30) -> dict[str, Any]:
    gw.ready()
    token = gw.token("front-measure")
    direct = Client(f"http://{gw.stubs.api.host}:{gw.stubs.api.port}")
    times: dict[str, list[float]] = {"direct": [], "gateway": []}
    slowed_down = 0
    for n in range(-warm_up, requests):
        plain = direct.send("POST", "/v1/commentary", EVENT)
        while True:
            through = gw.client.send("POST", "/commentary/v1/lines", EVENT, bearer(token))
            if through.code != "rate_limited":
                break
            slowed_down += 1
            time.sleep(0.25)
        if (plain.status, through.status) != (200, 200):
            raise RuntimeError(f"a call failed, so the times mean nothing.\ndirect: {plain}\ngateway: {through}")
        time.sleep(PACE_S)
        if n >= 0:
            times["direct"].append(plain.seconds)
            times["gateway"].append(through.seconds)
    a, b = summary(times["direct"]), summary(times["gateway"])
    return {
        "requests_each_way": requests, "warm_up_requests_left_out": warm_up, "one_at_a_time": True, "pause_between_calls_s": PACE_S, "new_connection_per_request": True,
        "direct_to_stub": a, "through_gateway": b,
        "added": summary([g - d for d, g in zip(times["direct"], times["gateway"])]),
        "added_means": "gateway time minus direct time, pair by pair, then the percentiles of these differences",
        "asked_again_after_rate_limited": slowed_down,
        "includes": "the gateway's own work and Docker Desktop's network, twice: into the container and back out to the stub",
    }


def over_limit(gw: Gateway, app: str, code: str, allowed_calls: int, sent: int, threads: int) -> dict[str, Any]:
    """`allowed_calls` is how many calls fit the limit when they come one after the other."""
    gw.ready()
    gw.token(app)
    wait_for_room(120)

    def call(_: int) -> Answer:
        return gw.line(app)  # waits and asks again when the spike arrest says so, which is not the limit measured here

    if threads == 1:
        answers = [call(n) for n in range(sent)]
    else:
        with ThreadPoolExecutor(threads) as pool:
            answers = list(pool.map(call, range(sent)))
    served = sum(a.status == 200 for a in answers)
    blocked = sum(a.status == 429 and a.code == code for a in answers)
    if served + blocked != sent:
        raise RuntimeError(f"neither served nor blocked: {next(str(a) for a in answers if a.status != 200 and a.code != code)}")
    over = sent - allowed_calls
    return {
        "threads": threads, "calls_sent": sent, "calls_within_limit": allowed_calls, "calls_over_limit": over,
        "served": served, "blocked": blocked, "reached_the_backend": gw.stubs.api.count,
        "over_limit_blocked": min(blocked, over), "over_limit_let_through": max(0, served - allowed_calls),
        "within_limit_wrongly_blocked": max(0, blocked - over),
        "every_blocked_call_had_retry_after": all(a.header("Retry-After") for a in answers if a.status == 429),
    }


def run(gw: Gateway, requests: int) -> dict[str, Any]:
    limit = VARIANTS["test-front-50-requests"].requests[0]
    token_limit = VARIANTS["test-front-5000-tokens"].tokens[0]
    per_call = 180  # the stub's normal answer
    fits = -(-token_limit // per_call)  # a call is let in while the count is below the limit, so the last one goes a little over it
    return {
        "note": NOTE,
        "date": time.strftime("%Y-%m-%d"),
        "setup": {"emulator_image": IMAGE, "emulator_version": json.loads(gw.emulator.version()).get("releaseId"), "container_memory_limit": MEMORY, "computer": f"{platform.system()} {platform.release()}, {platform.machine()}"},
        "added_delay": added_delay(gw, requests),
        "request_limit": {
            "limit": f"{limit} requests an hour (a test copy of commentary-partner)",
            "runs": [over_limit(gw, "front-over-requests", "request_quota_exceeded", limit, 3 * limit, 1),
                     over_limit(gw, "front-over-requests-parallel", "request_quota_exceeded", limit, 3 * limit, 8)],
        },
        "token_limit": {
            "limit": f"{token_limit} tokens an hour, {per_call} tokens a call (a test copy of commentary-partner)",
            "why_a_little_over": "what a call costs is known only after the answer, so the call that crosses the limit is still served",
            "runs": [over_limit(gw, "front-over-tokens", "token_quota_exceeded", fits, 3 * fits, 1),
                     over_limit(gw, "front-over-tokens-parallel", "token_quota_exceeded", fits, 3 * fits, 8)],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the gateway in the Apigee emulator.")
    parser.add_argument("--requests", type=int, default=300, help="for the added delay, each way; at least 200")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.requests < 200:
        parser.error("fewer than 200 requests are too few for a p95")
    try:
        emulator = Emulator()
        if emulator.inspect() is None:
            raise EmulatorError("the emulator is not running; start it with: python gateway/tests/emulator.py start")
        with tempfile.TemporaryDirectory(prefix="gateway-measure-") as folder, Stubs() as stubs:
            workspace = build_workspace(Path(folder))
            gw = Gateway(emulator, stubs, TestData.from_workspace(workspace, KeyPair(emulator.key_folder())), workspace)
            gw.install()
            results = run(gw, args.requests)
    except EmulatorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
