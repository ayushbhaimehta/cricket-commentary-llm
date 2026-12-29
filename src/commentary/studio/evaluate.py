"""Measure ball detection from the scoreboard against a clip whose balls are known.

    python -m commentary.studio.evaluate VIDEO examples/aus_sl_2017_t20i_last_two_overs.json --preset channel9-2017

The truth file is one of examples/*.json: balls[].event (contract v1.1) and balls[].frame_settled (the frame where
the ball's outcome is clear). Reported per ball: found or not, outcome, score before, over, striker, bowler and
speed against the truth, and the delay from frame_settled to the moment the event would go to the model.
"""

from __future__ import annotations

import argparse
import difflib
import json
import time
from pathlib import Path
from typing import Any

from commentary.studio.presets import PRESETS
from commentary.studio.scoreboard import OcrCache, read_frame
from commentary.studio.tracker import BallTracker, TrackedBall


def surname_match(ocr: str | None, truth: str | None) -> bool | None:
    """Broadcast spellings differ from Cricsheet ("GUNARATHNE" vs "DAS Gunaratne"): compare surnames loosely."""
    if not truth:
        return None
    if not ocr:
        return False
    a, b = ocr.split()[-1].lower(), truth.split()[-1].lower()
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def run_clip(video: str, regions: dict, fmt: str, fps: float, use_cache: bool = True, tracker: BallTracker | None = None,
             finder=None, progress=None, every_s: float = 300.0, total_balls: int | None = None):
    """OCR the scoreboard at `fps`. A views.DeliveryFinder passed as `finder` sees the same frames.
    `progress(t, frame index, frame count)` is called every `every_s` seconds of video. `total_balls`: see read_frame."""
    from commentary.studio.pipeline import iter_frames, video_fps

    src_fps = video_fps(video)
    next_report = every_s
    tracker = tracker or BallTracker()
    cache = OcrCache() if use_cache else None
    events: list[TrackedBall] = []
    readings: list[dict[str, Any]] = []
    first_base = None
    ocr_ms: list[float] = []
    i = -1
    for t, frame, i, total in iter_frames(video, fps):
        t0 = time.perf_counter()
        r = read_frame(frame, regions, t, fmt=fmt, cache=cache, total_balls=total_balls)
        ocr_ms.append((time.perf_counter() - t0) * 1000)
        readings.append(r.as_dict())
        events += tracker.update(r)
        if finder is not None:
            finder.update(t, frame)
        if first_base is None and tracker.base is not None:
            first_base = tracker.base
        if progress is not None and t >= next_report:
            progress(t, i, total)
            next_report += every_s
    i += 1  # frames up to the last one read
    if finder is not None:
        finder.flush()
    return {
        "events": events, "readings": readings, "first_base": first_base, "src_fps": src_fps, "frames": i,
        "ocr_ms": ocr_ms, "cache": (cache.hits, cache.misses) if cache else None,
    }


def score_against(truth: dict, res: dict, regions: dict | None = None) -> dict[str, Any]:
    src_fps = res["src_fps"]
    final: dict[int, TrackedBall] = {}
    first: dict[int, TrackedBall] = {}
    for e in res["events"]:
        if e.kind == "resync":
            continue
        final[e.id] = e
        first.setdefault(e.id, e)
    first_t = {i: e.t for i, e in first.items()}
    used: set[int] = set()
    rows = []
    fb = res["first_base"]
    for b in truth["balls"]:
        ev, mc, dl = b["event"], b["event"]["match_context"], b["event"]["delivery"]
        t_settled = b["frame_settled"] / src_fps
        cand = [e for e in final.values() if e.over == mc["over"] and e.id not in used]
        row: dict[str, Any] = {"over": mc["over"], "truth": dl["outcome"], "t_settled": round(t_settled, 1)}
        if not cand:
            before_base = fb is not None and _balls(mc["over"]) <= fb.balls
            row.update(found=False, note="before the first scoreboard reading" if before_base else "missed")
            rows.append(row)
            continue
        e = min(cand, key=lambda x: abs(first_t[x.id] - t_settled))
        used.add(e.id)
        truth_runs = dl.get("runs")
        row.update(
            found=True, outcome=e.outcome, outcome_ok=e.outcome == dl["outcome"] and (truth_runs is None or e.runs == truth_runs),
            first_outcome=first[e.id].outcome, first_outcome_ok=first[e.id].outcome == dl["outcome"],
            score_ok=e.before.score == mc["score"], striker=e.striker, bowler=e.bowler, speed=e.speed,
            # no box marked for names: nothing to score (the layout doesn't show them)
            striker_ok=surname_match(e.striker, mc.get("batter")) if regions is None or regions.get("batters") else None,
            bowler_ok=surname_match(e.bowler, mc.get("bowler")) if regions is None or regions.get("bowler") else None,
            speed_ok=None if dl.get("speed_kmh") is None else (e.speed is not None and abs(e.speed - dl["speed_kmh"]) < 0.05),
            corrected=any(x.id == e.id and x.kind == "correction" for x in res["events"]), boundary=e.boundary,
            final_t=round(e.t, 1),
            delay_s=round(first_t[e.id] - t_settled, 2),
        )
        rows.append(row)
    extra = [e for e in final.values() if e.id not in used]
    return {"rows": rows, "false_positives": [e.as_dict() for e in extra], "resyncs": [e.as_dict() for e in res["events"] if e.kind == "resync"]}


def _balls(over: str) -> int:
    o, b = over.split(".")
    return int(o) * 6 + int(b)


def summarize(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    found = [r for r in rows if r["found"]]
    reachable = [r for r in rows if r["found"] or r.get("note") != "before the first scoreboard reading"]

    def frac(key):
        vals = [r[key] for r in found if r.get(key) is not None]
        return f"{sum(vals)}/{len(vals)}" if vals else "n/a"

    delays = sorted(r["delay_s"] for r in found)
    return {
        "balls": n, "reachable": len(reachable), "found": len(found), "outcome_ok": frac("outcome_ok"),
        "first_line_outcome_ok": frac("first_outcome_ok"), "score_ok": frac("score_ok"),
        "striker_ok": frac("striker_ok"), "bowler_ok": frac("bowler_ok"), "speed_ok": frac("speed_ok"),
        "delay_median_s": delays[len(delays) // 2] if delays else None, "delay_max_s": delays[-1] if delays else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("truth")
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS))
    ap.add_argument("--fps", type=float, default=4.0, help="frames read per second of video (default 4)")
    ap.add_argument("--no-cache", action="store_true", help="OCR every box on every frame")
    ap.add_argument("--out", help="write the full result (rows, events, readings) as JSON here")
    a = ap.parse_args()
    p = PRESETS[a.preset]
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8"))
    res = run_clip(a.video, p["regions"], p["fmt"], a.fps, use_cache=not a.no_cache)
    sc = score_against(truth, res, p["regions"])
    summ = summarize(sc["rows"])
    ms = sorted(res["ocr_ms"])
    summ.update(frames_read=len(ms), ocr_ms_median=round(ms[len(ms) // 2], 1), ocr_ms_p95=round(ms[int(len(ms) * 0.95)], 1), cache_hits_misses=res["cache"])
    print(f"{'over':>5} {'truth':>7} {'got':>7} {'score':>5} {'striker':>14} {'bowler':>10} {'speed':>6} {'delay':>6}  note")
    for r in sc["rows"]:
        if not r["found"]:
            print(f"{r['over']:>5} {r['truth']:>7} {'-':>7}   {r['note']}")
            continue
        ok = lambda v: "-" if v is None else ("ok" if v else "X")  # noqa: E731
        print(f"{r['over']:>5} {r['truth']:>7} {r['outcome']:>7}{'' if r['outcome_ok'] else '!'} {ok(r['score_ok']):>5} "
              f"{(r['striker'] or '-')[:12]:>12} {ok(r['striker_ok']):>2} {(r['bowler'] or '-')[:8]:>8} {ok(r['bowler_ok']):>2} "
              f"{ok(r['speed_ok']):>6} {r['delay_s']:>5.1f}s{f"  first said {r['first_outcome']}, corrected at {r['final_t']}s" if r['corrected'] else ''}{'  boundary=false' if r['boundary'] is False else ''}")
    for e in sc["false_positives"]:
        print(f"  extra event: over {e['over']} {e['outcome']} {e['before']} -> {e['after']} at {e['t']:.1f}s")
    for e in sc["resyncs"]:
        print(f"  resync at {e['t']:.1f}s: {e['before']} -> {e['after']}")
    print(json.dumps(summ))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, **sc, "events": [e.as_dict() for e in res["events"]], "readings": res["readings"]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
