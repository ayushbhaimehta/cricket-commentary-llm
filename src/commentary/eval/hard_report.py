"""Score the contract-v1.1 hard slice: run-outs of the non-striker, run-outs after completed runs, and
runs that were not boundaries (all run or overthrows).

    python -m commentary.eval.generate --label ft-v2-q4-cpu --events data/processed_v11/events_hard.jsonl --out-dir reports/hard
    python -m commentary.eval.hard_report

Reads data/processed_v11/events_hard.jsonl and reports/hard/preds/*.jsonl; writes reports/hard/hard_report.md
and reports/hard/results.json. The 194 events come from test matches only, so no system saw them in training.
v1 models never saw the v1.1 fields in training either, so their rows measure how far the prompt alone gets.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from .factcheck import check
from .report import fmt, load_jsonl, wilson

EVENTS = Path("data/processed_v11/events_hard.jsonl")
OUT = Path("reports/hard")
NAMES = {
    "base-q4-cpu": "Base Qwen3-4B (Q4_K_M, CPU)",
    "ft-q4-cpu": "Fine-tuned v1 (Q4_K_M, CPU)",
    "ft-v2-q4-cpu": "**Fine-tuned v2 (Q4_K_M, CPU)**",
    "teacher-q4-cpu": "Teacher Gemma 4 E4B (Q4_0, CPU, v1.1 style guide)",
}
ORDER = list(NAMES)


def kind(event: dict) -> str:
    d = event["delivery"]
    if d["outcome"] != "wicket":
        return "not a boundary"
    return "non-striker out" if d.get("dismissed") else "striker out after runs"


def score(events: dict[str, dict], preds: dict[str, str]) -> dict:
    ids = [i for i in events if i in preds]
    errors = {i: check(events[i], preds[i]).errors for i in ids}
    by_kind: dict[str, list[str]] = {}
    for i in ids:
        by_kind.setdefault(kind(events[i]), []).append(i)

    def rate(sub: list[str]) -> dict:
        k = sum(bool(errors[i]) for i in sub)
        lo, hi = wilson(k, len(sub))
        return {"n": len(sub), "errors": k, "rate": k / len(sub) if sub else float("nan"), "ci95": [lo, hi]}

    return {
        "overall": rate(ids),
        "by_kind": {k: rate(v) for k, v in sorted(by_kind.items())},
        "error_types": dict(Counter(e for i in ids for e in errors[i]).most_common()),
        "examples": [{"id": i, "kind": kind(events[i]), "text": preds[i], "errors": errors[i]} for i in ids if errors[i]][:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, default=EVENTS)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    events = {r["id"]: r["event"] for r in load_jsonl(args.events)}
    labels = sorted((args.out_dir / "preds").glob("*.jsonl"), key=lambda p: (ORDER.index(p.stem) if p.stem in ORDER else 99, p.stem))
    results = {p.stem: score(events, {r["id"]: r["text"] for r in load_jsonl(p)}) for p in labels}
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    kinds = Counter(kind(e) for e in events.values())
    cols = sorted(kinds)
    md = [
        f"# Hard slice (contract v1.1)\n\n_Generated {date.today().isoformat()} by `python -m commentary.eval.hard_report` from `{args.events.as_posix()}` and `{(args.out_dir / 'preds').as_posix()}/`._\n",
        f"{len(events)} deliveries from **test matches only**: " + ", ".join(f"{kinds[k]} {k}" for k in cols) + ". "
        "A line counts as a fact error if the rule-based checker finds any error in it (`commentary.eval.factcheck`), "
        "including saying the wrong player is out or calling overthrows a boundary.\n",
        "| System | Fact errors (95% CI) | " + " | ".join(f"{k} (n={kinds[k]})" for k in cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for label, r in results.items():
        o = r["overall"]
        cells = [f"{fmt(o['rate'] * 100, '.1f')}% ({fmt(o['ci95'][0] * 100, '.1f')}-{fmt(o['ci95'][1] * 100, '.1f')})"]
        cells += [f"{fmt(r['by_kind'][k]['rate'] * 100, '.1f')}%" if k in r["by_kind"] else "n/a" for k in cols]
        md.append(f"| {NAMES.get(label, label)} | " + " | ".join(cells) + " |")
    md.append("\n## Most common errors\n")
    for label, r in results.items():
        top = ", ".join(f"`{e}` {n}" for e, n in list(r["error_types"].items())[:4]) or "none"
        md.append(f"- {NAMES.get(label, label)}: {top}")
    (args.out_dir / "hard_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
