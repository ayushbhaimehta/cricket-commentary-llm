"""The proof on a real Apigee organisation: real lines, both limits and a failover, with the numbers in cloud_results.json.

    python gateway/tests/cloud_check.py --keys gateway-apps.env                                  lines and limits, about 5 minutes
    python gateway/tests/cloud_check.py --keys gateway-apps.env --failover --org ORG --env prod  also breaks the own model and mends it

gateway/tools/make_apps.py writes the file with the keys. The limits count per hour, so the limit part works once an hour.
--failover points the target server own-llm at an address that does not exist, watches the backup take over, and puts the old address
back, whatever happens in between. It needs gcloud, signed in. The first call after a pause wakes the models, which can take minutes.

The result file holds no keys, host names, player names or lines.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from urllib.parse import urlsplit
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "tools"), str(REPO / "src")]

from client import Answer, Client, chat  # noqa: E402
from commentary.eval.factcheck import check  # noqa: E402
from make_apps import caller, check_trial, gcloud, must  # noqa: E402

TEST_SET = REPO / "data" / "processed" / "events_test.jsonl"
NOWHERE = "own-llm-switched-off.invalid"
CLOUD_NOTE = "Apigee X evaluation organisation and Cloud Run on Google Cloud, called over the internet."


def read_keys(path: Path) -> dict[str, str]:
    rows = (line.partition("=") for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))
    keys = {name.strip(): value.strip() for name, _, value in rows}
    url = urlsplit(keys.get("GATEWAY_BASE_URL", ""))
    if url.scheme != "https" or not url.hostname or url.netloc != url.hostname or url.path or url.query or url.fragment:
        raise SystemExit("Expected a bare HTTPS gateway URL in the keys file")
    return keys


def pick_events(count: int) -> list[dict[str, Any]]:
    """At least one ball of every outcome, the rest at random; always the same ones."""
    if not TEST_SET.is_file():
        raise SystemExit(f"Missing {TEST_SET}. Run the demo on the machine with the prepared test data.")
    events = [json.loads(line)["event"] for line in TEST_SET.read_text(encoding="utf-8").splitlines()]
    random.Random(12).shuffle(events)
    chosen = list({e["delivery"]["outcome"]: e for e in reversed(events)}.values())
    sample = (chosen + [e for e in events if e not in chosen])[:count]
    if count < 1 or len(sample) != count:
        raise SystemExit(f"Expected {count} test events. Choose a positive count within the dataset.")
    return sample


class Check:
    def __init__(self, keys: dict[str, str], say: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep):
        self.keys, self.say, self.sleep = keys, say, sleep
        self.client = Client(keys["GATEWAY_BASE_URL"], 130)
        self._tokens: dict[str, str] = {}

    def token(self, app: str) -> str:
        if app not in self._tokens:
            answer = self.client.token(self.keys[f"{app}_ID"], self.keys[f"{app}_SECRET"])
            if answer.status != 200:
                raise SystemExit(f"no access token for {app}: HTTP {answer.status} {answer.oauth_error}")
            self._tokens[app] = answer.json()["access_token"]
        return self._tokens[app]

    def line(self, app: str, event: dict[str, Any]) -> tuple[Answer, dict[str, Any]]:
        answer = self.client.line(self.token(app), event)
        row: dict[str, Any] = {"outcome": event["delivery"]["outcome"], "status": answer.status, "seconds": round(answer.seconds, 2)}
        if answer.status == 200:
            body = answer.json()
            row |= {"guardrail": answer.header("X-Guardrail"), "model": body["model"], "facts_right": check(event, body["text"]).fact_ok}
        else:
            row["code"] = answer.code
        return answer, row

    def ask_model(self) -> Answer:
        return self.client.complete(self.keys["LLM_ID"], chat())

    def until_route(self, route: str, minutes: float) -> Answer:
        """Ask llm-v1 until this route answers: a model may have to start, and a changed target server takes a moment to be used."""
        end = time.monotonic() + minutes * 60
        while True:
            answer = self.ask_model()
            if answer.status == 200 and answer.route == route:
                return answer
            if time.monotonic() > end:
                raise SystemExit(f"after {minutes:.0f} minutes llm-v1 still answers HTTP {answer.status}, route {answer.route}, {answer.code}")
            self.say(f"  waiting for {route}: HTTP {answer.status}, route {answer.route or 'none'}")
            self.sleep(10)

    # the parts --------------------------------------------------------------------------------------------------------------------

    def refusals(self) -> dict[str, Any]:
        """Answers the gateway gives by itself, so their time is the gateway's own and the way there and back."""
        event = pick_events(1)[0]
        wrong = self.client.token(self.keys["PARTNER_ID"], "wrong")
        times = [self.client.line(None, event) for _ in range(20)]
        return {
            "wrong_secret": wrong.status, "no_token": sorted({a.status for a in times}),
            "median_ms_of_an_answer_by_the_gateway_itself": round(statistics.median(a.seconds for a in times) * 1000),
        }

    def lines(self, count: int) -> dict[str, Any]:
        rows = [self.line("PARTNER", event)[1] for event in pick_events(count)]
        good = [r for r in rows if r["status"] == 200]
        return {
            "asked": len(rows), "answered": len(good), "facts_right": sum(r["facts_right"] for r in good),
            "model_lines": sum(is_model_line(r) for r in good),
            "median_seconds": round(statistics.median(r["seconds"] for r in good), 2) if good else None, "rows": rows,
        }

    def limit(self, app: str, code: str, over: int = 10, most: int = 30) -> dict[str, Any]:
        """Call until the limit answers, then `over` more times: every one of those must be refused."""
        events, served, answer = pick_events(most), 0, None
        for event in events:
            answer, _ = self.line(app, event)
            if answer.status != 200:
                break
            served += 1
        if answer.status == 200 or answer.code != code:
            raise SystemExit(f"{app}: expected {code} within {most} calls, got HTTP {answer.status} {answer.code}")
        after = [answer, *(self.line(app, events[0])[0] for _ in range(over - 1))]
        return {
            "served": served, "over_limit_sent": len(after), "over_limit_blocked": sum(a.status == 429 and a.code == code for a in after),
            "every_blocked_call_had_retry_after": all(a.header("Retry-After") for a in after),
            **({"note": "nothing was served: this hour's allowance was used up before"} if not served else {}),
        }

    def failover(self, call: Callable[..., tuple[int, Any]], environment: str) -> dict[str, Any]:
        path = f"environments/{environment}/targetservers/own-llm"
        before = must(call("GET", path), "the target server own-llm could not be read")
        if before["host"] == NOWHERE:
            raise SystemExit("own-llm already points nowhere, left over from an earlier run: run terraform apply, which puts its address back")
        self.say("  own model switched off")
        try:
            must(call("PUT", path, {**before, "host": NOWHERE}), "own-llm could not be switched off")
            answer = self.until_route("backup-failover", 15)
            rows = [self.line("PARTNER", event)[1] for event in pick_events(3)]
        finally:
            must(call("PUT", path, before), "own-llm COULD NOT BE PUT BACK: run terraform apply")
            self.say("  own model switched on again")
        self.until_route("own", 15)
        return {
            "backup_model": answer.json().get("model"), "answered": sum(r["status"] == 200 for r in rows),
            "facts_right": sum(r.get("facts_right", False) for r in rows), "rows": rows, "own_model_back": True,
        }


def is_model_line(row: dict[str, Any]) -> bool:
    return (row["status"] == 200 and row.get("guardrail") in ("pass", "retry")
            and bool(row.get("model")) and row["model"] != "template-fallback")


def failures(result: dict[str, Any]) -> list[str]:
    """Report missing evidence, an exhausted starting quota or a template in place of a model answer."""
    issues = []
    auth = result["refusals"]
    if auth["wrong_secret"] != 401 or auth["no_token"] != [401]:
        issues.append("invalid credentials should return HTTP 401")
    lines = result["lines"]
    if not (lines["asked"] == lines["answered"] == lines["facts_right"] == lines["model_lines"] > 0):
        issues.append("some primary calls failed, failed the fact check or used a template")
    for name in ("request_limit", "token_limit"):
        limit = result[name]
        if limit["served"] < 1 or (name == "request_limit" and limit["served"] != 5):
            issues.append(f"{name}: unexpected allowance, check for prior calls in this hour")
        if not limit["every_blocked_call_had_retry_after"] or not (limit["over_limit_blocked"] == limit["over_limit_sent"] > 0):
            issues.append(f"{name}: expected HTTP 429 and Retry-After every time")
    if "failover" in result:
        backup = result["failover"]
        if not backup["own_model_back"] or not backup["backup_model"] or not (backup["answered"] == backup["facts_right"] == 3):
            issues.append("backup answers or primary recovery missing")
        if sum(is_model_line(row) and row["model"] == backup["backup_model"] for row in backup["rows"]) != 3:
            issues.append("expected three model lines from the backup")
    return issues


def run(checker: Check, count: int, failover: Optional[Callable[[], dict[str, Any]]] = None, *, note: str = CLOUD_NOTE) -> dict[str, Any]:
    pick_events(max(count, 30))  # establish that the lines and quota tests can run before sending anything
    if count < 1:
        raise SystemExit("--lines must be positive")
    result: dict[str, Any] = {"note": note, "date": date.today().isoformat()}
    parts: list[tuple[str, str, Callable[[], dict[str, Any]]]] = [
        ("refusals", "callers without a valid sign-in", checker.refusals),
        ("lines", f"{count} real balls through both gateways", lambda: checker.lines(count)),
        ("request_limit", "the request limit (5 an hour)", lambda: checker.limit("DEMO_REQUESTS", "request_quota_exceeded")),
        ("token_limit", "the token limit (1,000 an hour)", lambda: checker.limit("DEMO_TOKENS", "token_quota_exceeded")),
    ]
    if failover:
        parts.append(("failover", "the backup takes over", failover))
    checker.say("Waking the model: the first start can take some minutes")
    checker.until_route("own", 15)
    for name, title, part in parts:
        checker.say(title)
        result[name] = part()
        checker.say("  " + json.dumps({k: v for k, v in result[name].items() if k != "rows"}))
    result["failures"] = failures(result)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keys", type=Path, default=Path("gateway-apps.env"))
    parser.add_argument("--lines", type=int, default=12)
    parser.add_argument("--out", type=Path, default=HERE / "cloud_results.json")
    parser.add_argument("--failover", action="store_true")
    parser.add_argument("--org")
    parser.add_argument("--env", choices=("test", "prod"), default="prod")
    args = parser.parse_args(argv)
    if args.failover and not args.org:
        parser.error("--failover needs --org")
    keys = read_keys(args.keys)
    if args.failover and args.org != keys.get("GATEWAY_ORG"):
        parser.error("The project must match GATEWAY_ORG in the file from make_apps.py")
    checker = Check(keys)
    failover = None
    if args.failover:
        call = caller(args.org, gcloud("auth", "print-access-token"))
        check_trial(call, args.env, urlsplit(keys["GATEWAY_BASE_URL"]).hostname)
        failover = lambda: checker.failover(call, args.env)
    result = run(checker, args.lines, failover)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Written to {args.out}")
    for issue in result["failures"]:
        print(issue, file=sys.stderr)
    return int(bool(result["failures"]))


if __name__ == "__main__":
    sys.exit(main())
