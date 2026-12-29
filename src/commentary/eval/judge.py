"""LLM-as-judge: blind 1-5 scores for factual accuracy and broadcast style.

    python -m commentary.eval.judge --systems base-q4-cpu,ft-q4-cpu,teacher --mode batch

* Pointwise and blind: the judge sees the event and ONE line, never the system name, so there is no
  position bias and no brand bias. Items are shuffled.
* "teacher" = the teacher's FIRST attempt on each test event (unfiltered), so it gets no advantage
  from the fact-check retry used when building training data.
* Caveat recorded in the report: if the judge is the same model family as the teacher, it may
  prefer the teacher's style (self-preference bias), which makes "fine-tuned ~ teacher" conservative.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from ..distill.run_distill import teacher_rows
from ..prompt import postprocess, render_event

DATA = Path("data/processed")
OUT = Path("reports/judge")

JUDGE_SYSTEM = """You are a senior cricket broadcast editor. You grade ONE line of live ball-by-ball commentary against the structured event it was written from. The event is ground truth. You do not know which system wrote the line; grade it on its own merits.

accuracy (1-5): factual faithfulness to the event.
5 = the outcome (runs / boundary / wicket and dismissal type / wide / no-ball) is unmistakable and correct, and every other stated detail (speed, line, length, shot, names) matches the event; nothing material is invented.
4 = outcome correct and clear; a minor unsupported embellishment (e.g. a generic fielding area, crowd reaction) that contradicts nothing.
3 = outcome correct but vague, OR a noticeable invented specific (a speed, shot, fielder name or statistic not in the event), OR a given dismissal type is missing.
2 = outcome unclear or partly wrong (e.g. wrong number of runs, wrong dismissal type), or several invented specifics.
1 = contradicts the outcome (e.g. calls a four a six, invents or misses a wicket), or is empty, garbled or not commentary.

style (1-5): broadcast quality, judged independently of accuracy.
5 = sounds like a top TV commentator: vivid, natural, varied, well-paced, one clean line.
4 = fluent and engaging with small flaws.
3 = serviceable but bland, formulaic or slightly awkward.
2 = clunky, repetitive, overlong, or reads like a template.
1 = garbled, rambling over several sentences, meta-text, or not commentary.

First list concrete issues (or "none"), then give the two scores."""

SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "string"},
        "accuracy": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "style": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": ["issues", "accuracy", "style"],
    "additionalProperties": False,
}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()] if p.exists() else []


def system_outputs(label: str) -> dict[str, str]:
    if label == "teacher":
        rows = [r for r in teacher_rows(DATA / "teacher_raw_test.jsonl") if r["attempt"] == 0]
        return {r["id"]: postprocess(r.get("raw") or "") for r in rows}
    return {r["id"]: r["text"] for r in load_jsonl(Path("reports/preds") / f"{label}.jsonl")}


def user_msg(event: dict, text: str) -> str:
    return f"Event:\n{render_event(event)}\n\nCommentary line:\n{text if text.strip() else '(empty output)'}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", default="base-q4-cpu,ft-q4-cpu,teacher-q4-cpu")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--mode", default="sync", choices=["sync", "batch"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N test events per system")
    args = ap.parse_args()

    from ..llm import AnthropicChat, cost_usd

    judge = AnthropicChat(model=args.model, effort=args.effort, max_tokens=2048)
    events = {r["id"]: r["event"] for r in load_jsonl(DATA / "events_test.jsonl")}
    ids = list(events)[: args.limit] if args.limit else list(events)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{args.model}.jsonl"
    done = {(r["system"], r["id"]) for r in load_jsonl(out_path) if "accuracy" in r}

    todo = []
    for system in [s.strip() for s in args.systems.split(",") if s.strip()]:
        outs = system_outputs(system)
        if not outs:
            raise SystemExit(f"no predictions for {system}")
        todo += [(system, i, outs.get(i, "")) for i in ids if (system, i) not in done]
    random.Random(0).shuffle(todo)
    print(f"{len(todo)} judgements to run with {args.model}")

    lock = threading.Lock()

    def write(row: dict) -> None:
        with lock, open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def record(system: str, item_id: str, comp, mode: str) -> None:
        try:
            parsed = json.loads(comp.text)
            write({"system": system, "id": item_id, **parsed, "judge_model": args.model, "mode": mode, "input_tokens": comp.input_tokens, "output_tokens": comp.output_tokens})
        except (json.JSONDecodeError, TypeError):
            write({"system": system, "id": item_id, "error": "unparseable", "raw": comp.text[:500], "judge_model": args.model, "mode": mode})

    if args.mode == "sync":
        def work(t):
            system, item_id, text = t
            comp = judge.complete(JUDGE_SYSTEM, user_msg(events[item_id], text), json_schema=SCHEMA)
            record(system, item_id, comp, "sync")

        with ThreadPoolExecutor(args.concurrency) as pool:
            list(tqdm(pool.map(work, todo), total=len(todo), desc="judge"))
    else:
        from anthropic.types.messages.batch_create_params import Request

        key = {f"j{n}": t for n, t in enumerate(todo)}
        reqs = [Request(custom_id=k, params=judge.request_params(JUDGE_SYSTEM, user_msg(events[t[1]], t[2]), json_schema=SCHEMA)) for k, t in key.items()]
        batches = [judge.client.messages.batches.create(requests=reqs[i : i + 10000]) for i in range(0, len(reqs), 10000)]
        for b in batches:
            print("submitted judge batch", b.id)
            while judge.client.messages.batches.retrieve(b.id).processing_status != "ended":
                time.sleep(60)
            for res in judge.client.messages.batches.results(b.id):
                system, item_id, _ = key[res.custom_id]
                if res.result.type == "succeeded":
                    record(system, item_id, judge.parse_message(res.result.message), "batch")

    rows = [r for r in load_jsonl(out_path) if "accuracy" in r]
    spent = sum(cost_usd(args.model, r["input_tokens"], r["output_tokens"], batch=r["mode"] == "batch") or 0 for r in rows)
    print(f"judged rows: {len(rows)}; approx judge spend so far: ${spent:.2f}")


if __name__ == "__main__":
    main()
