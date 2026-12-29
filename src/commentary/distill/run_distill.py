"""Generate fact-checked training targets with a self-hosted Gemma 4 teacher.

    python -m commentary.distill.run_distill                                   # v1 data (data/processed)
    python -m commentary.distill.run_distill --data-dir data/processed_v11 --splits train

Resumable: events that already have an accepted line, or two rejected attempts, are skipped.
Recipe 2 is the contract-v1.1 style guide (who is out, overthrows). Lines from recipe 1 stay valid for
events whose prompt did not change (augment_v11 drops the ones that did), so only new or changed rows
are sent to the teacher.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Lock

import httpx
from tqdm import tqdm

from ..eval.factcheck import check, missing_explicit_outcome
from ..llm import OpenAICompatChat
from ..prompt import postprocess
from .teacher_prompt import TEACHER_SYSTEM, teacher_user

TEACHER_MODEL = "gemma-4-E4B-it"
TEACHER = {
    "provider": "local-llama.cpp",
    "model": TEACHER_MODEL,
    "artifact": "ggml-org/gemma-4-E4B-it-GGUF@9b05bd851cf2d590b88acaf74c7f49abbca58096",
    "recipe_version": 2,
}
COMPATIBLE_RECIPES = (1, 2)  # same teacher model and artifact; 2 = the v1.1 style guide
SPLITS = ("train", "val", "test", "hard")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(event: dict, raw_text: str) -> tuple[str, list[str]]:
    text = postprocess(raw_text)
    result = check(event, text)
    errors = list(result.errors)
    outcome_error = missing_explicit_outcome(event["delivery"]["outcome"], text, event["delivery"].get("boundary"))
    if outcome_error and outcome_error not in errors:
        errors.append(outcome_error)
    if not 8 <= len(text.split()) <= 30:
        errors.append("format:length")
    if len(raw_text.strip().splitlines()) > 1:
        errors.append("format:multiple_lines")
    return text, errors


def generate(item: dict, attempts: list[dict], *, teacher: OpenAICompatChat, raw_path: Path, lock) -> None:
    feedback = ", ".join(attempts[-1]["errors"]) if attempts else None
    for attempt in range(len(attempts), 2):
        response = teacher.complete(TEACHER_SYSTEM, teacher_user(item["event"], item["id"], attempt, feedback))
        if response.model != TEACHER_MODEL:
            raise ValueError(f"Teacher returned model {response.model!r}, expected {TEACHER_MODEL!r}")
        line, errors = evaluate(item["event"], response.text)
        if response.stop_reason == "length":
            errors.append("format:truncated")
        row = {
            "id": item["id"],
            "attempt": attempt,
            "mode": "sync",
            "teacher": TEACHER,
            "raw": response.text,
            "text": line,
            "errors": errors,
            "accepted": not errors,
            "stop_reason": response.stop_reason,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "latency_ms": round(response.latency_ms, 1),
        }
        with lock, raw_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if row["accepted"]:
            return
        feedback = ", ".join(errors)


def summarize(event_count: int, rows: list[dict]) -> dict:
    first_attempts = [r for r in rows if r["attempt"] == 0]
    return {
        "events": event_count,
        "attempted": len({r["id"] for r in rows}),
        "accepted": len({r["id"] for r in rows if r["accepted"]}),
        "calls": len(rows),
        "first_try_accept_rate": (
            round(sum(r["accepted"] for r in first_attempts) / len(first_attempts), 4)
            if first_attempts else None
        ),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "sync_latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows), 1) if rows else None,
    }


def same_teacher(meta: dict | None) -> bool:
    if not meta:
        return False
    fixed = {k: v for k, v in TEACHER.items() if k != "recipe_version"}
    return all(meta.get(k) == v for k, v in fixed.items()) and meta.get("recipe_version") in COMPATIBLE_RECIPES


def teacher_rows(path: Path) -> list[dict]:
    return [row for row in load_jsonl(path) if same_teacher(row.get("teacher")) and "error" not in row]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--port", type=int, default=8082, help="Loopback port of the Gemma llama.cpp server")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Maximum pending events per split for this run")
    parser.add_argument("--dry-run", action="store_true", help="Show pending counts without contacting the teacher")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    splits = list(dict.fromkeys(s.strip() for s in args.splits.split(",")))
    if any(split not in SPLITS for split in splits):
        parser.error("--splits must contain train, val, test, or hard")
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--concurrency and --limit must be positive")

    base_url = f"http://127.0.0.1:{args.port}/v1"
    teacher = None
    summary = {"teacher_model": TEACHER_MODEL, "teacher": TEACHER, "splits": {}}
    try:
        for split in splits:
            event_path = args.data_dir / f"events_{split}.jsonl"
            if not event_path.is_file():
                parser.error(f"Missing {event_path}. Run commentary.data.build_dataset first.")
            events = load_jsonl(event_path)
            raw_path = args.data_dir / f"teacher_raw_{split}.jsonl"
            attempts = defaultdict(list)
            for row in teacher_rows(raw_path):
                attempts[row["id"]].append(row)
            pending = [
                event for event in events
                if len(attempts[event["id"]]) < 2
                and not any(row["accepted"] for row in attempts[event["id"]])
            ][:args.limit]
            if not args.summary_only:
                print(f"[{split}] {len(pending)} of {len(events)} events queued", flush=True)
            if pending and not (args.dry_run or args.summary_only):
                if teacher is None:
                    teacher = OpenAICompatChat(
                        base_url, TEACHER_MODEL, max_tokens=90, temperature=0.55, trust_env=False
                    )
                    response = teacher.http.get("/models")
                    response.raise_for_status()
                    if TEACHER_MODEL not in {model["id"] for model in response.json()["data"]}:
                        raise ValueError(f"Expected {TEACHER_MODEL!r} at {base_url}")
                generate_target = partial(generate, teacher=teacher, raw_path=raw_path, lock=Lock())
                with ThreadPoolExecutor(args.concurrency) as pool, tqdm(
                    total=len(pending), desc=f"teacher ({split})"
                ) as progress:
                    for offset in range(0, len(pending), args.concurrency):
                        group = pending[offset:offset + args.concurrency]
                        for _ in pool.map(generate_target, group, (attempts[event["id"]] for event in group)):
                            progress.update()
            summary["splits"][split] = summarize(len(events), teacher_rows(raw_path))
    except (httpx.HTTPError, ValueError) as exc:
        raise SystemExit(f"Local teacher run stopped: {exc}") from exc
    finally:
        if teacher is not None:
            teacher.http.close()

    if not (args.dry_run or args.summary_only):
        default_dir = args.data_dir == Path("data/processed")
        report = Path("reports") / ("distill_summary.json" if default_dir else f"distill_summary_{args.data_dir.name}.json")
        report.parent.mkdir(exist_ok=True)
        previous = json.loads(report.read_text()) if report.exists() else {}
        if same_teacher(previous.get("teacher")):
            summary["splits"] = {**previous["splits"], **summary["splits"]}
        report.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
