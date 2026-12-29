"""Measure the vision model on clips whose balls are labelled.

    python -m commentary.studio.vision_eval VIDEO TRUTH --preset channel9-2017 \
        --labels examples/vision_labels.json --vision-url http://vision:8083 --out reports/vision/x.json

Runs the Studio's own pipeline: scoreboard OCR turns into ball events, and the delivery finder watches the same
frames. Each ball is paired with its delivery the way live mode does it, its frames go to the vision model, and
contact, in-air and dismissal are scored against the labels. Also reported: whether the frames were ready before
the scoreboard changed (the head start live mode gets), and the model's latency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from commentary.studio.evaluate import run_clip
from commentary.studio.presets import PRESETS
from commentary.studio.views import DeliveryFinder, FramePlan, grab_from_video
from commentary.studio.vision import ShotReader, counts, request_body


def pair_balls(events, finder: DeliveryFinder) -> list[tuple[Any, Any]]:
    """(final event, delivery or None) per ball, in order; each delivery used at most once."""
    final: dict[int, Any] = {}
    first_change: dict[int, float] = {}
    for e in events:
        if e.kind == "resync":
            continue
        final[e.id] = e
        first_change.setdefault(e.id, e.t_change)
    out, last_end = [], float("-inf")
    for i in sorted(final):
        d = finder.for_ball(first_change[i], after=last_end)
        if d is not None:
            last_end = d.t_end
        out.append((final[i], d))
    return out


def floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(",") if x.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("truth")
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--labels", required=True)
    ap.add_argument("--clip", help="key in the labels file (default: the truth file's name)")
    ap.add_argument("--vision-url", help="llama.cpp server with --mmproj; leave out to test the pairing only")
    ap.add_argument("--model-label", default="")
    ap.add_argument("--shot-offsets", default="-0.25,0,0.25", help="seconds around the deepest zoom")
    ap.add_argument("--after-offsets", default="1.0,2.5", help="seconds after the bowler's-end camera ends")
    ap.add_argument("--wicket-offsets", default="-2.0,-0.75", help="seconds before the board changed, on a wicket")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--frames-dir", help="save each ball's frames here (local only: broadcast footage)")
    ap.add_argument("--export", help="write each ball's exact request body here (to replay on a GPU elsewhere)")
    ap.add_argument("--out")
    a = ap.parse_args()

    p = PRESETS[a.preset]
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    labels = json.loads(Path(a.labels).read_text(encoding="utf-8"))["clips"][a.clip or Path(a.truth).stem]
    truth_by_over = {b["event"]["match_context"]["over"]: b["event"]["delivery"] for b in truth["balls"]}
    finder = DeliveryFinder(buffer=False)  # frames are read back from the file, as upload mode does
    plan = FramePlan(shot=floats(a.shot_offsets), after=floats(a.after_offsets), wicket=floats(a.wicket_offsets))
    res = run_clip(a.video, p["regions"], p["fmt"], a.fps, finder=finder)
    reader = ShotReader(a.vision_url, timeout=300.0) if a.vision_url else None
    after_max = max(plan.after, default=0.0)

    rows = []
    for e, d in pair_balls(res["events"], finder):
        lab = labels.get(e.over, {})
        row: dict[str, Any] = {"over": e.over, "outcome": e.outcome, "truth_outcome": (truth_by_over.get(e.over) or {}).get("outcome"),
                               "t_change": round(e.t_change, 2), "delivery": d.as_dict() if d else None}
        frames: list = []
        if d is not None:
            # >0: the shot and follow-on frames were in before the board changed
            row["head_start_s"] = round(e.t_change - (d.t_end + after_max), 2)
            frames = grab_from_video(a.video, plan.times(d, e.outcome, e.t_change))
            row["frames_t"] = [round(t, 2) for t, _ in frames]
            if a.frames_dir:
                folder = Path(a.frames_dir) / e.over
                folder.mkdir(parents=True, exist_ok=True)
                for k, (t, jpg) in enumerate(frames):
                    (folder / f"{k}_{t:.2f}.jpg").write_bytes(jpg)
        if a.export and frames:
            ex = Path(a.export)
            ex.mkdir(parents=True, exist_ok=True)
            clip = a.clip or Path(a.truth).stem
            (ex / f"{clip}__{e.over}.json").write_text(json.dumps({
                "clip": clip, "over": e.over, "outcome": e.outcome, "runs": e.runs, "label": lab,
                "frames_t": row["frames_t"], "body": request_body([j for _, j in frames], *counts(len(frames), plan.n_shot(), len(plan.after)),
                                                            outcome=e.outcome),
            }), encoding="utf-8")
        if reader and frames:
            v = reader.read_sync([jpg for _, jpg in frames], plan.n_shot(), len(plan.after), e.outcome)
            row["vision"] = {k: v.get(k) for k in ("ok", "error", "answer", "fields", "latency_ms", "prompt_tokens", "prompt_ms", "predicted_ms")}
            ans = v.get("answer") or {}
            # the hand labels say hit / missed / left alone; an edge is the bat touching the ball
            said = {"contact": {"edged": "hit", "left": "left alone"}.get(ans.get("contact"), ans.get("contact")), "in_air": ans.get("in_air")}
            for key in ("contact", "in_air"):
                if lab.get(key) is not None:
                    row[f"{key}_ok"] = said[key] == lab[key]
            if lab.get("dismissal") not in (None, "none"):
                row["dismissal_ok"] = ans.get("dismissal") == lab["dismissal"]
        row["label"] = lab
        rows.append(row)

    def frac(key):
        vals = [r[key] for r in rows if key in r]
        return f"{sum(vals)}/{len(vals)}" if vals else "n/a"

    lat = sorted(r["vision"]["latency_ms"] for r in rows if r.get("vision") and r["vision"]["ok"])
    heads = sorted(r["head_start_s"] for r in rows if "head_start_s" in r)
    summary = {
        "model": a.model_label, "balls": len(rows), "with_delivery": sum(r["delivery"] is not None for r in rows),
        "deliveries_found": len(finder.deliveries), "answered": len(lat),
        "contact_ok": frac("contact_ok"), "in_air_ok": frac("in_air_ok"), "dismissal_ok": frac("dismissal_ok"),
        "latency_ms_median": lat[len(lat) // 2] if lat else None, "latency_ms_max": lat[-1] if lat else None,
        "head_start_s_median": heads[len(heads) // 2] if heads else None, "head_start_s_min": heads[0] if heads else None,
        "plan": {"shot": plan.shot, "after": plan.after, "wicket": plan.wicket},
    }
    for r in rows:
        v = r.get("vision") or {}
        ans = v.get("answer") or {}
        d = r["delivery"]
        print(f"{r['over']:>5} {r['outcome'] or '-':>7} deliv {'-' if not d else f'{d['t_shot']:6.1f}s'} head {r.get('head_start_s', '-'):>5} "
              f"| {ans.get('contact', '-'):>10} {ans.get('shot', '-'):>22} air={ans.get('in_air', '-')!s:5} {ans.get('dismissal', '-'):>8} "
              f"| {v.get('latency_ms', '-'):>6} ms | label {r['label'].get('contact')}/{r['label'].get('in_air')}/{r['label'].get('dismissal')}"
              + (f"  ERR {v['error']}" if v.get("error") else ""))
    print(json.dumps(summary))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
