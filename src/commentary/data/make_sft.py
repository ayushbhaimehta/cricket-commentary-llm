"""Join events with accepted teacher lines -> SFT files in TRL's conversational prompt/completion format.

    python -m commentary.data.make_sft                                # data/processed
    python -m commentary.data.make_sft --data-dir data/processed_v11  # contract v1.1 (adds sft_hard)

Writes <data-dir>/sft_{train,val,test}.jsonl (and sft_hard.jsonl when events_hard.jsonl exists). Each row:
    {"id", "outcome", "prompt": [system, user], "completion": [assistant], "event", "reference"}
The prompt is built by commentary.prompt (the same code the server uses), so training and serving
prompts are byte-identical. Training uses only `prompt`/`completion`; loss is computed on the
completion tokens only (TRL completion_only_loss), so the model learns to write commentary, not to
reproduce the prompt.

Dedup: events are unique by construction; target lines are normalised (case/whitespace/punctuation)
and any exact line repeated more than MAX_DUP times in train is capped, to avoid teaching the model
a handful of stock phrases.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from ..distill.run_distill import evaluate, teacher_rows
from ..prompt import PROMPT_VERSION, STUDENT_SYSTEM, render_event

DATA = Path("data/processed")
MAX_DUP = 2


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gate(event: dict, row: dict) -> str | None:
    """Re-check a stored teacher line with the *current* fact checker; return the target or None.

    The verdict stored at generation time is not trusted: when the checker is fixed, lines it wrongly
    rejected are recovered and lines it wrongly accepted are dropped.
    """
    text, errors = evaluate(event, row.get("raw", row["text"]))
    if row.get("stop_reason") == "length":
        errors.append("format:truncated")
    return None if errors else text


def build(split: str, data: Path | None = None) -> dict:
    data = data or DATA
    events = load(data / f"events_{split}.jsonl")
    by_id = {e["id"]: e["event"] for e in events}
    raw_path = data / f"teacher_raw_{split}.jsonl"
    accepted: dict[str, dict] = {}
    stored_accepted = set()
    for row in teacher_rows(raw_path):
        if row["accepted"]:
            stored_accepted.add(row["id"])
        if row["id"] in accepted or row["id"] not in by_id:
            continue
        text = gate(by_id[row["id"]], row)
        if text is not None:
            accepted[row["id"]] = {"text": text}
    recovered = len(set(accepted) - stored_accepted)
    dropped = len(stored_accepted - set(accepted))

    seen = Counter()
    rows, capped, missing = [], 0, 0
    for e in events:
        a = accepted.get(e["id"])
        if a is None:
            missing += 1
            if split in ("test", "hard"):  # keep every test event so all systems are scored on the same 600 items
                rows.append(
                    {
                        "id": e["id"],
                        "outcome": e["event"]["delivery"]["outcome"],
                        "prompt": [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": render_event(e["event"])}],
                        "completion": None,
                        "event": e["event"],
                        "reference": None,
                        "prompt_version": PROMPT_VERSION,
                    }
                )
            continue
        key = _norm(a["text"])
        seen[key] += 1
        if split == "train" and seen[key] > MAX_DUP:
            capped += 1
            continue
        rows.append(
            {
                "id": e["id"],
                "outcome": e["event"]["delivery"]["outcome"],
                "prompt": [{"role": "system", "content": STUDENT_SYSTEM}, {"role": "user", "content": render_event(e["event"])}],
                "completion": [{"role": "assistant", "content": a["text"]}],
                "event": e["event"],
                "reference": a["text"],
                "prompt_version": PROMPT_VERSION,
            }
        )
    with open(data / f"sft_{split}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "rows": len(rows),
        "events_without_accepted_line": missing,
        "duplicate_lines_capped": capped,
        "unique_lines": len(seen),
        "recovered_by_current_checker": recovered,
        "dropped_by_current_checker": dropped,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA)
    data = ap.parse_args().data_dir
    splits = ["train", "val", "test"] + (["hard"] if (data / "events_hard.jsonl").exists() else [])
    stats = {split: build(split, data) for split in splits}
    (data / "sft_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
