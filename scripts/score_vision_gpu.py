"""Score a GPU vision run (results.jsonl from notebook 03, on Kaggle or Colab) against the hand labels.

Same rules as `commentary.studio.vision_eval`: contact and in_air are scored where the label has a value,
dismissal only on wicket balls, and a missing or unreadable answer counts as wrong. Latency is over the
answers that could be read.

    python scripts/score_vision_gpu.py results.jsonl examples/vision_labels.json [--out reports/vision/gpu_t4.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


FIELDS = ("contact", "in_air", "dismissal")


def parse(text: str) -> dict[str, Any] | None:
    """Answers in the first vision schema (contact hit / missed / left alone, a shot name, in_air true or false,
    dismissal), which notebook 03 asked for; the Studio has since moved to the questions in commentary.eval.shot_bench."""
    try:
        d = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return None
    if d.get("contact") not in ("hit", "missed", "left alone") or not isinstance(d.get("shot"), str) or not isinstance(d.get("in_air"), bool):
        return None
    return d



def score(rows: list[dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    by: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    failed: dict[str, str] = {}
    for r in rows:
        if r.get("failed"):
            failed[r["model"]] = r["failed"]
        else:
            by[(r["model"], r["clip"])].append(r)

    def summarise(rs: list[dict[str, Any]]) -> dict[str, Any]:
        tally = {f: [0, 0] for f in FIELDS}
        lat, balls = [], []
        for r in rs:
            lab = labels["clips"][r["clip"]].get(r["over"], {})
            ans = parse(r.get("content") or "") or {}
            for f in FIELDS:
                scored = lab.get(f) not in (None, "none") if f == "dismissal" else lab.get(f) is not None
                if scored:
                    tally[f][1] += 1
                    tally[f][0] += ans.get(f) == lab[f]
            if ans:
                lat.append(r["latency_ms"])
            balls.append({"clip": r["clip"], "over": r["over"], "outcome": r["outcome"], "answer": ans or None,
                          "error": r.get("error"), "latency_ms": r.get("latency_ms"),
                          "label": {f: lab.get(f) for f in FIELDS}})
        lat.sort()
        return {
            "balls": len(rs), "answered": len(lat),
            **{f"{f}_ok": f"{ok}/{n}" if n else "n/a" for f, (ok, n) in tally.items()},
            "latency_ms_median": lat[len(lat) // 2] if lat else None, "latency_ms_max": lat[-1] if lat else None,
            "gpu_mem": next((r.get("gpu_mem") for r in rs if r.get("gpu_mem")), None),
            "placement": next((r.get("placement") for r in rs if r.get("placement")), None),
            "rows": balls,
        }

    models: dict[str, Any] = {}
    for model in dict.fromkeys(m for m, _ in by):
        clips = {c: summarise(rs) for (m, c), rs in by.items() if m == model}
        models[model] = {"all": summarise([r for (m, _), rs in by.items() if m == model for r in rs]), "clips": clips}
    return {"models": models, "failed": failed}


def table(rep: dict[str, Any]) -> str:
    lines = ["| Model | Clip | Answered | Contact | In air | Dismissal | Median s | Max s | GPU memory | Placement |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for model, m in rep["models"].items():
        for clip, s in [*m["clips"].items(), ("both", m["all"])]:
            sec = (lambda v: "-" if v is None else f"{v / 1000:.1f}")
            lines.append(f"| {model} | {clip} | {s['answered']}/{s['balls']} | {s['contact_ok']} | {s['in_air_ok']} | "
                         f"{s['dismissal_ok']} | {sec(s['latency_ms_median'])} | {sec(s['latency_ms_max'])} | "
                         f"{(s['gpu_mem'] or '-').replace(' | ', ' + ')} | {s['placement'] or '-'} |")
    for model, why in rep["failed"].items():
        lines.append(f"| {model} | failed: {why} |||||||||")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("labels")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.results).read_text(encoding="utf-8").splitlines() if line.strip()]
    rep = score(rows, json.loads(Path(a.labels).read_text(encoding="utf-8")))
    print(table(rep))
    for model, m in rep["models"].items():
        for b in m["all"]["rows"]:
            if b["outcome"] == "wicket":
                print(f"{model} {b['clip']} {b['over']}: dismissal {(b['answer'] or {}).get('dismissal')!s} "
                      f"(label {b['label']['dismissal']})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
