"""Compare settings of the delivery finder's run rules over a whole broadcast or a clip, in one decoding pass, with
every ball the scoreboard called paired to its delivery. This is how finder v3's numbers in the README were measured.

    # a match built by commentary.data.broadcast: its cached scoreboard scan gives the balls
    python scripts/finder_variants.py VIDEO --scan data/broadcast/MATCH/scan.pkl --fmt runs/wkts --total-balls 120 --out v.json
    # a clip with a Studio layout preset
    python scripts/finder_variants.py CLIP --preset channel9-2017 --out v.json
    # either, scored against shot times read off the frames: [{"over": "2.4", "board": 701.17, "shot": 696.4}, ...]
    python scripts/finder_variants.py ... --truth shots_by_eye.json

It needs OpenCV, so run it in the `dataset` compose service (RUNBOOK §9). Per variant it prints how many balls got a
delivery, the gap from shot to scoreboard, and how long runs went on after their last wide frame. The JSON also has
each ball's delivery, for comparing shot times variant against variant and checking the ones that moved by eye.
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics

from commentary.studio.views import DeliveryFinder, measure

VARIANTS = {  # DeliveryFinder settings: v3 (the default, {}) with its rules taken away one by one
    "v2": {"soft_cut": None, "cap_s": None, "handover": None, "shot_within": None, "pullback_s": None},
    "v3 without the hand-over, shot window or pull-back": {"handover": None, "shot_within": None, "pullback_s": None},
    "v3 without the shot window or pull-back": {"shot_within": None, "pullback_s": None},
    "v3 without the pull-back": {"pullback_s": None},
    "v3": {},
}


class Timed(DeliveryFinder):
    """A finder that notes how long each delivery went on after its last wide frame."""

    def __init__(self, **settings):
        super().__init__(buffer=False, **settings)
        self.after_wide: list[float] = []

    def _close_run(self):
        r = self._run
        d = super()._close_run()
        if d is not None:
            self.after_wide.append(r["end"] - r["last_wide"])
        return d


class Multi:
    """Looks like one finder to the decoding loops; one measurement of each frame feeds every variant."""

    def __init__(self):
        self.finders = {k: Timed(**v) for k, v in VARIANTS.items()}
        self.hist = None

    def update(self, t, frame):
        view, self.hist = measure(frame, t, self.hist)
        for f in self.finders.values():
            f.feed(view)

    def flush(self):
        for f in self.finders.values():
            f.flush()


def summary(pairs, f: Timed) -> dict:
    g = [ev.t_change - d.t_shot for ev, d in pairs if d is not None]
    aw = sorted(f.after_wide)
    return {"deliveries": len(f.deliveries), "with_delivery": len(g), "of": len(pairs),
            "gap_median": round(statistics.median(g), 2) if g else None, "gap_over_12s": sum(x > 12 for x in g),
            "gap_under_2s": sum(x < 2 for x in g),
            "run_after_wide_median": round(statistics.median(aw), 2) if aw else None,
            "run_after_wide_p90": round(aw[int(0.9 * (len(aw) - 1))], 2) if aw else None,
            "runs_over_4s_after_wide": sum(x > 4 for x in aw)}


def score(pairs, truth: list[dict], tol: float = 1.0) -> dict:
    """Shot times against the ones read off the frames: right within `tol` seconds, and the misses."""
    ok, misses = 0, []
    for want in truth:
        hit = [d for e, d in pairs if e.over == want["over"] and abs(e.t_change - want["board"]) < 1.0]
        got = hit[0].t_shot if hit and hit[0] is not None else None
        if got is not None and abs(got - want["shot"]) <= tol:
            ok += 1
        else:
            misses.append(f"{want['over']}: {None if got is None else round(got, 2)} (by eye {want['shot']})")
    return {"by_eye_right": ok, "by_eye": len(truth), "by_eye_misses": misses}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--scan", help="a match's scan.pkl from commentary.data.broadcast")
    ap.add_argument("--fmt", help="score format with --scan: runs/wkts or wkts/runs")
    ap.add_argument("--total-balls", type=int, help="with --scan: 120 for a T20, 300 for an ODI")
    ap.add_argument("--preset", help="a Studio layout preset, for a clip")
    ap.add_argument("--fps", type=float, default=None, help="frames a second (default: the scan's, or 4 for a clip)")
    ap.add_argument("--truth", help="JSON list of {over, board, shot}: shot times read off the frames")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    truth = []
    if a.truth:
        with open(a.truth, encoding="utf-8") as fh:
            truth = json.load(fh)
    multi = Multi()
    report = {}
    if a.scan:
        from commentary.data.broadcast import find_deliveries, pair_balls, track

        with open(a.scan, "rb") as fh:
            saved = pickle.load(fh)  # written by commentary.data.broadcast on this machine, never a downloaded file
        find_deliveries(a.video, a.fps or saved["key"]["fps"], finder=multi)
        events = track(saved["scan"]["raw"], a.fmt, a.total_balls)
        for k, f in multi.finders.items():
            pairs = [(b["ev"], b["delivery"]) for b in pair_balls(events, f.deliveries)[0]]
            report[k] = {**summary(pairs, f), **(score(pairs, truth) if truth else {}), "paired": [[e.over, round(e.t_change, 2), d.as_dict() if d else None]
                                                         for e, d in pairs]}
    else:
        from commentary.studio.evaluate import run_clip
        from commentary.studio.presets import PRESETS
        from commentary.studio.vision_eval import pair_balls

        p = PRESETS[a.preset]
        res = run_clip(a.video, p["regions"], p["fmt"], a.fps or 4.0, finder=multi)
        for k, f in multi.finders.items():
            pairs = pair_balls(res["events"], f)
            report[k] = {**summary(pairs, f), **(score(pairs, truth) if truth else {}), "paired": [[e.over, round(e.t_change, 2), d.as_dict() if d else None]
                                                         for e, d in pairs]}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    for k, v in report.items():
        print(k, {x: y for x, y in v.items() if x != "paired"}, flush=True)


if __name__ == "__main__":
    main()
