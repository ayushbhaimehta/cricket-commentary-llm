"""A commentary dataset from a broadcast whose rights you hold, with its video and audio as separate files.

    docker compose --profile dataset run --rm dataset /broadcast/match.mp4 /broadcast/match.m4a \
        --preset icc-2019 --batting India --bowling Australia --out /broadcast/match_ds

1. **Balls** (video): the Studio's scoreboard OCR and tracker find every ball and its event (contract v1.1); the
   delivery finder times each delivery on the bowler's-end camera (shot = deepest zoom), as in upload mode.
   With `--cricsheet`, each ball is matched to the match record's delivery that moved the board the same way, and
   the event (outcome, batter, bowler, wicket type, who was out) comes from the record instead of the OCR.
2. **Words** (audio): faster-whisper transcribes the commentary locally with a time for every word (cached). It is
   told the names to expect (name_hints): the teams, ground and surnames from the record, and `--hotwords`.
3. **Sync**: two files need not start at the same moment. The files' own start times line them up, checked two
   ways: the shift that puts the most "four", "six" and "out" words just after the balls the scoreboard says were
   fours, sixes and wickets, and the shift at which the audio is loudest a few seconds after those balls. A check
   that is sure and disagrees with the start times wins (choose_offset); `--offset` overrides all of them.
4. **Per ball**: the words from just before the shot to CALL_S after it are the call; the words after that, up
   to the next ball, are kept as context. The fact checker marks calls that leave out or contradict the event.

Writes to OUT: balls.jsonl (every ball), sft.jsonl (the kept calls, in the SFT format of make_sft), sft_style.jsonl
(calls that contradict nothing but leave the outcome unsaid),
transcript.json and scan.pkl (cached), review.md (each call next to its event, to read through) and summary.json.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

PRE_S = 1.0  # the call starts this long before the shot (the bowler's run-up is often described too)
CALL_S = 8.0  # ...and runs this long after it, or to the next ball if that comes first
CONTEXT_S = 45.0  # words after the call, up to the next ball, kept as context
MIN_WORDS = 3  # shorter calls ("couple so") are fragments
# words a training line must not contain; Whisper also mishears ("shoot" as a swear word)
BLOCKED = re.compile(r"\b(?:shit\w*|fuck\w*|bollocks|bastard\w*|wanker\w*|cunt\w*|bullshit)\b", re.I)
SEARCH_S = 60.0  # the offset search covers +-this many seconds
LAG_S = 3.0  # shot -> scoreboard change, when no ball in the video could be timed from the camera

# words a commentator says when a ball is a four, a six or a wicket (lower case, no punctuation)
KEYWORDS = {
    "4": {"four", "boundary", "fours"},
    "6": {"six", "maximum", "sixes"},
    "wicket": {"out", "gone", "wicket", "caught", "bowled", "lbw", "stumped", "taken", "edged", "plumb"},
}


def norm(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower()).strip("'")


def key_class(outcome: str) -> str | None:
    return outcome if outcome in ("4", "6") else "wicket" if outcome == "wicket" else None


# --- sync


SAY_AFTER = (-1.0, 2.5, 10.0)  # a "four!" comes from 1 s before the shot to 10 s after it, most often ~2.5 s after


def _weight(d: float, k: tuple[float, float, float] = SAY_AFTER) -> float:
    """How well a word d seconds after the shot fits: 1 at the usual delay, falling to 0 at the window's edges."""
    lo, peak, hi = k
    if d <= lo or d >= hi:
        return 0.0
    return (d - lo) / (peak - lo) if d <= peak else (hi - d) / (hi - peak)


def _best(times: list[float], t0: float, off: float, k: tuple[float, float, float]) -> float:
    """The best-placed word in `times` (audio seconds) for a shot at video time t0."""
    i, j = bisect.bisect_left(times, t0 + k[0] - off), bisect.bisect_right(times, t0 + k[2] - off)
    return max((_weight(times[n] + off - t0, k) for n in range(i, j)), default=0.0)


def offset_score(kw_times: dict[str, list[float]], balls: list[dict[str, Any]], off: float,
                 k: tuple[float, float, float] = SAY_AFTER) -> tuple[float, int, int]:
    """(score, matched, false hits) for audio time + off = video time. A four, six or wicket ball scores up to 1 for its
    own kind of word near the usual delay after the shot; a ball of another kind with "four" or "six" there costs
    up to 0.5."""
    score, matched, false = 0.0, 0, 0
    for b in balls:
        c = key_class(b["outcome"])
        if c is not None:
            w = _best(kw_times[c], b["t_ref"], off, k)
            score, matched = score + w, matched + (w > 0)
        else:
            w = max(_best(kw_times["4"], b["t_ref"], off, k), _best(kw_times["6"], b["t_ref"], off, k))
            score, false = score - 0.5 * w, false + (w > 0)
    return score, matched, false


def estimate_offset(words: list[list[Any]], balls: list[dict[str, Any]], search: float = SEARCH_S, step: float = 0.1,
                    k: tuple[float, float, float] = SAY_AFTER) -> dict[str, Any]:
    """Shift (seconds) to add to audio times to get video times, from where boundary and wicket words fall.
    `balls`: [{"t_ref": video seconds of the shot, "outcome": ...}]. Confident when at least half the boundary and
    wicket balls (3 or more) have their word, and no shift more than 3 s away scores within 1 ball of the best."""
    kw_times: dict[str, list[float]] = {k: [] for k in KEYWORDS}
    for w in words:
        n = norm(w[2])
        for c, vocab in KEYWORDS.items():
            if n in vocab:
                kw_times[c].append(float(w[0]))
    for v in kw_times.values():
        v.sort()
    n_key = sum(key_class(b["outcome"]) is not None for b in balls)
    steps = int(round(search / step))
    scored = []
    for i in range(-steps, steps + 1):
        off = round(i * step, 3)
        s, m, f = offset_score(kw_times, balls, off, k)
        scored.append((round(s, 6), -abs(off), off, m, f))  # ties: the smaller shift
    best = max(scored)
    s, _, off, m, f = best
    rival = max((x for x in scored if abs(x[2] - off) > 3.0), default=None)
    margin = round(s - rival[0], 2) if rival else None
    confident = n_key > 0 and m >= max(3, 0.5 * n_key) and (margin is None or margin >= 1.0)
    return {"offset_s": off, "score": round(s, 2), "matched": m, "of": n_key, "false_hits": f,
            "runner_up": {"offset_s": rival[2], "score": round(rival[0], 2)} if rival else None, "margin": margin,
            "confident": confident, "keyword_counts": {c: len(v) for c, v in kw_times.items()}}


LOUD_AFTER = (3.0, 8.0)  # the crowd and the commentators are loudest ~3-8 s after a boundary or wicket's shot
HOP_S = 0.1


def loudness_db(samples, rate: int = 16000, hop_s: float = HOP_S):
    """The audio's loudness (dB) every hop_s seconds."""
    import numpy as np

    hop = int(rate * hop_s)
    n = len(samples) // hop
    return 20 * np.log10(np.sqrt((samples[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10))


def loudness_offset(db, balls: list[dict[str, Any]], hop_s: float = HOP_S, search: float = SEARCH_S, step: float = 0.1,
                    window: tuple[float, float] = LOUD_AFTER) -> dict[str, Any]:
    """Shift (audio + shift = video) that makes the audio loudest just after the fours, sixes and wickets compared
    with the other balls: crowds roar, commentators shout, whatever words they use. The window was set on one 12-ball
    clip (Channel 9, 2017), where it then lands within 0.2 s; on other broadcasts it may be a second or more off, so it
    is a check on the file start times, and the pick only when those disagree with it by more than 1.5 s.
    Confident: 3+ balls of each kind and the best shift beats any shift more than 3 s away by 1.5 dB."""
    import numpy as np

    db = np.asarray(db, dtype=np.float64)
    cs = np.concatenate([[0.0], np.cumsum(db)])
    n = len(db)
    t = np.array([b["t_ref"] for b in balls], dtype=np.float64)
    key = np.array([key_class(b["outcome"]) is not None for b in balls])
    if key.sum() < 3 or (~key).sum() < 3:
        return {"offset_s": None, "confident": False, "why": "needs 3+ boundary/wicket balls and 3+ others"}
    steps = int(round(search / step))
    offs = np.round(np.arange(-steps, steps + 1) * step, 3)
    contrast = np.full(len(offs), np.nan)
    for i, off in enumerate(offs):
        a = np.clip(((t + window[0] - off) / hop_s).astype(int), 0, n)
        z = np.clip(((t + window[1] - off) / hop_s).astype(int), 0, n)
        ok = z - a >= 5
        if (ok & key).sum() < 3 or (ok & ~key).sum() < 3:
            continue
        m = (cs[z[ok]] - cs[a[ok]]) / (z[ok] - a[ok])
        contrast[i] = m[key[ok]].mean() - m[~key[ok]].mean()
    if np.isnan(contrast).all():
        return {"offset_s": None, "confident": False, "why": "the audio doesn't cover the balls at any shift"}
    b = int(np.nanargmax(contrast))
    far = np.abs(offs - offs[b]) > 3.0
    rival = int(np.nanargmax(np.where(far, contrast, -np.inf))) if np.any(far & ~np.isnan(contrast)) else None
    margin = float(contrast[b] - contrast[rival]) if rival is not None else None
    return {"offset_s": float(offs[b]), "contrast_db": round(float(contrast[b]), 2),
            "runner_up": {"offset_s": float(offs[rival]), "contrast_db": round(float(contrast[rival]), 2)} if rival is not None else None,
            "margin_db": round(margin, 2) if margin is not None else None,
            "confident": margin is None or margin >= 1.5}


def choose_offset(given: float | None, speech: dict[str, Any], loud: dict[str, Any], container: float) -> tuple[float, str]:
    """Separate files cut from one download share a clock, and their start times give the exact offset; an estimate
    that agrees with them confirms it. One that disagrees by more than it can be off means the files were cut
    apart (or come from two sources): then the estimate wins."""
    if given is not None:
        return given, "given"
    for name, est, tol in (("speech", speech, 1.0), ("loudness", loud, 1.5)):
        if est.get("confident") and est.get("offset_s") is not None:
            if abs(est["offset_s"] - container) <= tol:
                return container, f"file start times ({name} agrees: {est['offset_s']:+.1f} s)"
            return est["offset_s"], f"{name} (file start times say {container:+.2f} s)"
    return container, "file start times (unchecked: neither speech nor loudness was sure)"


# --- per ball


def windows(t_refs: list[float], pre: float = PRE_S, call_s: float = CALL_S, context_s: float = CONTEXT_S) -> list[tuple[float, float, float]]:
    """(call start, call end, context end) for balls at these shot times (sorted): a call never runs into the next."""
    out = []
    for i, t in enumerate(t_refs):
        nxt = t_refs[i + 1] - pre if i + 1 < len(t_refs) else float("inf")
        a = t - pre
        b = max(a, min(t + call_s, nxt))
        out.append((a, b, max(b, min(b + context_s, nxt))))
    return out


def text_between(starts: list[float], words: list[list[Any]], a: float, b: float) -> str:
    """Words (already in video time, sorted by start) that start in [a, b)."""
    i, j = bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)
    return re.sub(r"\s+", " ", " ".join(str(w[2]) for w in words[i:j])).strip()


def says_outcome(outcome: str, text: str) -> bool | None:
    k = key_class(outcome)
    if k is None:
        return None
    return any(norm(w) in KEYWORDS[k] for w in text.split())


# --- Cricsheet: what each ball was, from the match's ball-by-ball record


def cricsheet_deliveries(path: str | Path) -> dict[str, Any]:
    """Every delivery in a Cricsheet match (JSON, format 1.x) with the scoreboard before and after it as
    (runs, wickets, legal balls), and the facts a commentary event needs."""
    from commentary.data.cricsheet import NON_DISMISSALS, classify_v11

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    info = data.get("info", {})
    teams = info.get("teams", [])
    per_over = int(info.get("balls_per_over", 6))
    out = []
    for inn, innings in enumerate(data.get("innings", [])):
        if innings.get("super_over"):
            continue
        batting = innings["team"]
        bowling = next((x for x in teams if x != batting), "Bowling side")
        runs = wkts = legal = 0
        for over in innings.get("overs", []):
            in_over = 0
            for i, d in enumerate(over.get("deliveries", [])):
                extras = d.get("extras") or {}
                is_legal = not (extras.get("wides") or extras.get("noballs"))
                outcome, wtype, drop, v11 = classify_v11(d)
                before = (runs, wkts, legal)
                runs += int(d["runs"]["total"])
                wkts += sum(1 for w in d.get("wickets", []) if w.get("kind") not in NON_DISMISSALS)
                legal += is_legal
                out.append({
                    "uid": f"{Path(path).stem}-{inn}-{over['over']}-{i}", "innings": inn, "batting": batting,
                    "bowling": bowling, "over": f"{over['over']}.{min(in_over + 1, per_over)}", "before": before,
                    "after": (runs, wkts, legal), "batter": d["batter"], "bowler": d["bowler"], "outcome": outcome,
                    "wicket_type": wtype, "drop": drop, **v11,
                })
                in_over += is_legal
    overs = info.get("overs")
    return {"match_id": Path(path).stem, "teams": teams, "deliveries": out,
            "total_balls": int(overs) * per_over if overs else None, "venue": info.get("venue"),
            "players": [p for t in teams for p in info.get("players", {}).get(t, [])]}


INITIALS = re.compile(r"^[A-Z]{1,4}$")


def name_hints(cs: dict[str, Any] | None, extra: str | None = None) -> str | None:
    """Names Whisper should expect, comma-separated: the teams, the ground and the players as commentators say them.
    The record gives most players as initials and surname ("SA Yadav"), so only the surname is used; the full names
    it lacks ("Suryakumar Yadav") can be added with `extra`."""
    names: list[str] = []
    if cs is not None:
        names += list(cs.get("teams", [])) + ([cs["venue"]] if cs.get("venue") else [])
        for p in cs.get("players", []):
            parts = p.split()
            while len(parts) > 1 and INITIALS.match(parts[0]):
                parts = parts[1:]
            names.append(" ".join(parts))
    for n in (x.strip() for x in (extra or "").split(",")):
        low = [m.lower() for m in names]
        if n and n.split()[-1].lower() in low:  # "Suryakumar Yadav" takes the place of the record's "Yadav"
            names[low.index(n.split()[-1].lower())] = n
        elif n:
            names.append(n)
    seen: set[str] = set()
    out = [n for n in names if not (n.lower() in seen or seen.add(n.lower()))]
    return ", ".join(out) or None


MERGE_S = 120.0  # two board changes this close together may be one ball that reached the board in pieces


def board_change(ev: Any) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(runs, wickets, legal balls) before and after a tracked ball. A ball the tracker called legal while the over
    count was unreadable still has the old count in `after`; it is counted here."""
    b, a = ev.before, ev.after
    balls = a.balls if a.balls != b.balls else b.balls + (1 if getattr(ev, "legal", True) else 0)
    return (b.runs, b.wickets, b.balls), (a.runs, a.wickets, balls)


def join_cricsheet(rows: list[dict[str, Any]], deliveries: list[dict[str, Any]]) -> None:
    """Pair each ball the scoreboard found (rows in time order) with the next Cricsheet delivery that moved the board
    the same way: the same score, wickets and legal balls before and after. Two changes less than MERGE_S apart that
    together make one delivery (a 2 that reached the board as 1, then 1 more, read as a single and a wide) are one
    ball: the first gets the delivery, the second `merged = True`. A ball that matches nothing gets `cricsheet = None`."""
    def find(key, p):
        return next((j for j in range(p, len(deliveries)) if (deliveries[j]["before"], deliveries[j]["after"]) == key), None)

    p, i = 0, 0
    for r in rows:
        r["cricsheet"], r["merged"] = None, False
    while i < len(rows):
        before, after = board_change(rows[i]["ev"])
        j = find((before, after), p)
        if j is None and i + 1 < len(rows) and rows[i + 1]["ev"].t_change - rows[i]["ev"].t_change <= MERGE_S:
            j = find((before, board_change(rows[i + 1]["ev"])[1]), p)
            if j is not None:
                rows[i + 1]["merged"] = True
        if j is not None:
            rows[i]["cricsheet"] = deliveries[j]
            p = j + 1
        i += 2 if rows[i + 1:i + 2] and rows[i + 1]["merged"] else 1


def cricsheet_event(c: dict[str, Any], speed: float | None) -> dict[str, Any]:
    """The contract event for a Cricsheet delivery, as the Cricsheet training events have it (v1.1 fields only when
    they say something), with the speed the broadcast showed for that ball."""
    d: dict[str, Any] = {"speed_kmh": speed, "line": None, "length": None, "shot": None, "outcome": c["outcome"]}
    if c["outcome"] == "wicket":
        if c.get("wicket_type"):
            d["wicket_type"] = c["wicket_type"]
        if c.get("dismissed") and c["dismissed"] != c["batter"]:
            d["dismissed"] = c["dismissed"]
        if c.get("runs"):
            d["runs"] = c["runs"]
    elif c.get("boundary") is False:
        d["boundary"] = False
    return {
        "match_context": {"batting_team": c["batting"], "bowling_team": c["bowling"], "over": c["over"],
                          "score": f"{c['before'][0]}/{c['before'][1]}", "batter": c["batter"], "bowler": c["bowler"]},
        "delivery": d,
    }


# --- video and files


def container_start(path: str | Path) -> float:
    """Start time of the first stream in the file (ffprobe), 0 if it can't be read."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=start_time", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60).stdout.split()
        return float(next(x for x in out if x not in ("", "N/A")))
    except Exception:  # noqa: BLE001
        return 0.0


def pair_balls(events: list[Any], deliveries: list[Any]) -> tuple[list[dict[str, Any]], int]:
    """The tracker's balls (a correction replaces the ball it corrects), each with the delivery the camera timed for
    it (upload mode's pairing: the latest delivery that ended before the board changed, none used twice)."""
    from commentary.studio.views import DeliveryFinder

    finder = DeliveryFinder(buffer=False)
    finder.deliveries = list(deliveries)
    last: dict[int, Any] = {}
    order: list[int] = []
    resyncs = 0
    for ev in events:
        if ev.kind == "resync":
            resyncs += 1
            continue
        if ev.id not in last:
            order.append(ev.id)
        last[ev.id] = ev
    balls, last_end = [], float("-inf")
    for i in order:
        ev = last[i]
        d = finder.for_ball(ev.t_change, after=last_end)
        if d is not None:
            last_end = d.t_end
        balls.append({"ev": ev, "delivery": d})
    return balls, resyncs


# "12 /20" with no point: 1.2, or 12 overs? parse_overs gives no reading; the over count before it decides here
AMBIGUOUS_OVERS = re.compile(r"(?<![\d.,])(\d)([1-5])\s*[^\w\s.,]{1,2}\s*(?:20|50)(?!\d)")


def track(raw: list[tuple[float, dict[str, str]]], fmt: str, total_balls: int | None) -> list[Any]:
    """Run the ball tracker over saved OCR text, read with the current parsing rules. An over count that lost its
    point and could be read two ways ("12 /20") is taken as whichever is 0 to 6 balls on from the last count read."""
    from commentary.studio.scoreboard import Reading, parse_reading
    from commentary.studio.tracker import BallTracker

    tracker, events, last = BallTracker(), [], None
    for t, text in raw:
        r = parse_reading(Reading(t=t, raw=dict(text)), fmt=fmt, total_balls=total_balls)
        if r.balls is None and last is not None and (m := AMBIGUOUS_OVERS.search(text.get("overs") or "")):
            a, b = int(m.group(1)), int(m.group(2))
            fits = [x for x in (a * 6 + b, (a * 10 + b) * 6) if 0 <= x - last <= 6]
            r.balls = fits[0] if len(fits) == 1 else None
        if r.balls is not None:
            last = r.balls
        events += tracker.update(r)
    return events


def scan_video(video: str, regions: dict[str, list[float]], fmt: str, fps: float, log=print,
               total_balls: int | None = None) -> dict[str, Any]:
    """OCR the scoreboard through the whole video and time every delivery on the camera. Keeps the OCR text and the
    deliveries, so the balls can be found again with better parsing rules (see cached_scan) without the OCR."""
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # Tesseract: one core per box, the boxes run in parallel
    from commentary.studio.evaluate import run_clip
    from commentary.studio.views import FINDER_VERSION, DeliveryFinder

    finder = DeliveryFinder(buffer=False)
    t0 = time.perf_counter()
    res = run_clip(video, regions, fmt, fps, finder=finder, total_balls=total_balls,
                   progress=lambda t, i, n: log(f"scoreboard: {i / n:.0%} ({t / 60:.1f} min of video, "
                                                f"{time.perf_counter() - t0:.0f} s so far)") if n else None)
    return {"raw": [(r["t"], r["raw"]) for r in res["readings"]], "finder_deliveries": list(finder.deliveries),
            "finder_version": FINDER_VERSION, "frames": res["frames"], "readings": len(res["readings"]),
            "deliveries": len(finder.deliveries), "scan_s": round(time.perf_counter() - t0, 1)}


def find_deliveries(video: str, fps: float, log=print, finder=None) -> list[Any]:
    """The delivery finder alone over the whole video, on the frames the scan read (no OCR): for a scan cached
    before the finder's rules last changed. `finder`: anything with update(t, frame) and flush(), such as several
    finders compared in one pass (scripts/finder_variants.py)."""
    from commentary.studio.pipeline import iter_frames
    from commentary.studio.views import DeliveryFinder

    finder = finder if finder is not None else DeliveryFinder(buffer=False)
    t0, next_log = time.perf_counter(), 1800.0
    for t, frame, _, _ in iter_frames(video, fps):  # raises if the video can't be read to its end
        finder.update(t, frame)
        if t >= next_log:
            log(f"delivery finder: {t / 60:.0f} min of video ({time.perf_counter() - t0:.0f} s so far)")
            next_log += 1800.0
    finder.flush()
    return list(getattr(finder, "deliveries", []))


def cached_scan(outd: Path, video: str, regions: dict[str, list[float]], fmt: str, fps: float, total_balls: int | None,
                log=print) -> dict[str, Any]:
    """scan_video's OCR text, saved in OUT/scan.pkl and reused while the video, the boxes and the reading rate are
    the same; the balls are then tracked again from that text, with the current parsing rules (a few seconds)."""
    import pickle

    st = Path(video).stat()
    key = {"video": Path(video).name, "bytes": st.st_size, "mtime": int(st.st_mtime), "regions": regions, "fps": fps}
    path = outd / "scan.pkl"
    saved = None
    if path.exists():
        with open(path, "rb") as f:
            saved = pickle.load(f)  # written by this function, never a downloaded file
        saved = saved if saved.get("key") == key and "raw" in saved.get("scan", {}) else None
    if saved is not None:
        log(f"scoreboard: OCR text cached in {path}")
        scan = saved["scan"]
        from commentary.studio.views import FINDER_VERSION

        if scan.get("finder_version") != FINDER_VERSION:
            log(f"delivery finder: rules changed since the scan (v{scan.get('finder_version', 1)} -> v{FINDER_VERSION}); "
                "timing the deliveries again")
            scan["finder_deliveries"] = find_deliveries(video, fps, log)
            scan["finder_version"], scan["deliveries"] = FINDER_VERSION, len(scan["finder_deliveries"])
            with open(path, "wb") as f:
                pickle.dump({"key": key, "scan": scan}, f)
    else:
        scan = scan_video(video, regions, fmt, fps, log=log, total_balls=total_balls)
        with open(path, "wb") as f:
            pickle.dump({"key": key, "scan": scan}, f)
    balls, resyncs = pair_balls(track(scan["raw"], fmt, total_balls), scan["finder_deliveries"])
    return {**{k: v for k, v in scan.items() if k not in ("raw", "finder_deliveries")}, "balls": balls, "resyncs": resyncs}


def build(video: str, audio: str, out: str, regions: dict[str, list[float]], fmt: str, batting: str, bowling: str,
          model: str, language: str | None, offset: float | None = None, fps: float = 4.0, threads: int | None = None,
          log=print, cricsheet: str | None = None, total_balls: int | None = None, scan_only: bool = False,
          hotwords: str | None = None) -> dict[str, Any]:
    from commentary.data.transcribe import transcribe
    from commentary.eval.factcheck import check, missing_explicit_outcome
    from commentary.prompt import PROMPT_VERSION, build_messages

    outd = Path(out)
    outd.mkdir(parents=True, exist_ok=True)
    cs = cricsheet_deliveries(cricsheet) if cricsheet else None
    if cs is not None and total_balls is None:
        total_balls = cs["total_balls"]
    if scan_only:  # in its own process, so it can run while the audio is transcribed
        return {"scan": {k: v for k, v in cached_scan(outd, video, regions, fmt, fps, total_balls, log).items() if k != "balls"}}
    # speech first: Tesseract's one-thread limit (set for the scoreboard) must not reach Whisper
    hints = name_hints(cs, hotwords)
    if hints:
        log(f"transcript: names to expect: {hints}")
    tr = transcribe(audio, outd / "transcript.json", model=model, language=language, threads=threads, log=log,
                    hotwords=hints)
    scan = cached_scan(outd, video, regions, fmt, fps, total_balls, log)

    lag = [b["ev"].t_change - b["delivery"].t_shot for b in scan["balls"] if b["delivery"] is not None]
    lag_s = median(lag) if lag else LAG_S
    rows, merged = [], 0
    for b in scan["balls"]:
        ev, d = b["ev"], b["delivery"]
        rows.append({"ev": ev, "delivery": d, "t_ref": d.t_shot if d is not None else ev.t_change - lag_s,
                     "timing": "camera" if d is not None else "scoreboard", "outcome": ev.outcome})
    rows.sort(key=lambda r: r["t_ref"])
    if cs is not None:
        join_cricsheet(rows, cs["deliveries"])
        merged = sum(r["merged"] for r in rows)
        rows = [r for r in rows if not r["merged"]]  # the second half of a ball, not a ball
        for r in rows:  # the record's outcome, also for the sync (a leg-bye the board shows as "1" stays "1")
            if r["cricsheet"] is not None and r["cricsheet"]["outcome"] is not None:
                r["outcome"] = r["cricsheet"]["outcome"]

    from commentary.data.transcribe import load_audio

    est = estimate_offset(tr["words"], rows)
    loud = loudness_offset(loudness_db(load_audio(audio)), rows)
    container = round(container_start(audio) - container_start(video), 3)
    off, how = choose_offset(offset, est, loud, container)
    log(f"sync: audio + {off:+.2f} s = video, from {how}. Speech: {est['offset_s']:+.2f} s ({est['matched']}/{est['of']} "
        f"matched{', sure' if est['confident'] else ', not sure'}); loudness: {loud.get('offset_s')} s "
        f"({'sure' if loud.get('confident') else 'not sure'}); file start times: {container:+.2f} s")
    if how.startswith("file start times (unchecked"):
        log("sync: check review.md, or pass --offset")

    words = sorted(([w[0] + off, w[1] + off, w[2], w[3]] for w in tr["words"]), key=lambda w: w[0])
    starts = [w[0] for w in words]
    wins = windows([r["t_ref"] for r in rows])
    src = {"video": Path(video).name, "audio": Path(audio).name, "offset_s": off, "offset_from": how}
    out_rows, sft, style = [], [], []
    for r, (a, z, c) in zip(rows, wins):
        ev, d = r["ev"], r["delivery"]
        rec = r.get("cricsheet")
        event = cricsheet_event(rec, ev.speed) if rec is not None and rec["outcome"] is not None else ev.to_event(batting, bowling)
        outcome = event["delivery"]["outcome"]
        call = text_between(starts, words, a, z)
        fr = check(event, call)
        problems = list(fr.errors) if call else ["nothing said"]
        if call and len(call.split()) < MIN_WORDS:
            problems.append("too short")
        if BLOCKED.search(call):
            problems.append("blocked word")
        if cs is not None and rec is None:  # with a record, only balls it confirms
            problems.append("not in the record")
        elif rec is not None and rec["outcome"] is None:  # byes, leg-byes: the contract can't say them
            problems.append(f"record: {rec['drop']}")
        # the bar the teacher's training lines meet: a dot reads as a dot, a four as a four (run_distill). A call that
        # contradicts nothing and only leaves the outcome unsaid ("Can he get it past the sweeper? He does" for a four)
        # goes to sft_style.jsonl: the picture told the viewer, and a model trained on it would learn to leave it out
        said = missing_explicit_outcome(outcome, call, event["delivery"].get("boundary")) is None
        keep = not problems and said
        unsaid = not keep and bool(call) and all(p.endswith(("_not_mentioned", "_not_named")) for p in problems)
        row = {
            "id": rec["uid"] if rec is not None else f"{Path(video).stem}:{ev.id}",
            "over": rec["over"] if rec is not None else event["match_context"]["over"],
            "outcome": outcome, "outcome_scoreboard": ev.outcome, "event": event,
            "call": call, "context": text_between(starts, words, z, c),
            "t_video": {"shot": round(r["t_ref"], 2), "scoreboard": round(ev.t_change, 2), "call": [round(a, 2), round(z, 2)]},
            "timing": r["timing"], "delivery": d.as_dict() if d is not None else None,
            "says_outcome": says_outcome(outcome, call), "fact_errors": fr.errors, "problems": problems,
            "outcome_unsaid": unsaid, "keep": keep, "corrected": ev.kind == "correction", "source": src,
            "cricsheet": None if rec is None else {"uid": rec["uid"], "innings": rec["innings"], "drop": rec["drop"]},
        }
        out_rows.append(row)
        if keep or unsaid:
            (sft if keep else style).append({
                "id": row["id"], "outcome": outcome, "prompt": build_messages(event),
                "completion": [{"role": "assistant", "content": call}], "event": event,
                "prompt_version": PROMPT_VERSION, "source": src})

    def jsonl(name: str, items: list[dict[str, Any]]) -> None:
        with open(outd / name, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    jsonl("balls.jsonl", out_rows)
    jsonl("sft.jsonl", sft)
    jsonl("sft_style.jsonl", style)
    key = [r for r in out_rows if r["says_outcome"] is not None]
    summary = {
        "video": Path(video).name, "audio": Path(audio).name, "balls": len(out_rows), "kept": len(sft),
        "timed_from_camera": sum(r["timing"] == "camera" for r in out_rows), "resyncs": scan["resyncs"],
        "corrected": sum(r["corrected"] for r in out_rows), "empty_calls": sum(not r["call"] for r in out_rows),
        "boundary_and_wicket_calls_that_say_it": f"{sum(bool(r['says_outcome']) for r in key)}/{len(key)}",
        "fact_ok": sum(not any(e.split(':')[0] in ('runs', 'boundary', 'wicket') for e in r["fact_errors"]) for r in out_rows),
        "outcome_unsaid": len(style),  # in sft_style.jsonl, not sft.jsonl
        "why_not_kept": dict(sorted(_count(p for r in out_rows for p in r["problems"]).items(), key=lambda kv: -kv[1])),
        "sync": {"offset_s": off, "from": how, "speech": est, "loudness": loud, "file_start_times_s": container},
        "shot_to_scoreboard_s": round(lag_s, 2),
        "transcript": {k: tr[k] for k in ("model", "language", "language_probability", "duration_s", "speech_s",
                                          "transcribe_s", "realtime_factor")}
                      | {"words": len(tr["words"]), "hotwords": tr.get("hotwords")},
        "scan": {k: scan[k] for k in ("frames", "readings", "deliveries", "scan_s")},
        "windows_s": {"pre": PRE_S, "call": CALL_S, "context": CONTEXT_S},
        "cricsheet": cricsheet_summary(cs, out_rows, merged) if cs is not None else None,
    }
    (outd / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (outd / "review.md").write_text(review_md(out_rows, summary), encoding="utf-8")
    log(f"done: {len(out_rows)} balls, {len(sft)} kept -> {outd}")
    return summary


def cricsheet_summary(cs: dict[str, Any], rows: list[dict[str, Any]], merged: int = 0) -> dict[str, Any]:
    matched = [r for r in rows if r["cricsheet"] is not None]
    try:  # the Cricsheet training data is split by match: say which split this match falls in
        from commentary.data.build_dataset import split_of
        split = split_of(cs["match_id"])
    except ImportError:
        split = None
    return {
        "match_id": cs["match_id"], "split_in_cricsheet_dataset": split, "record_deliveries": len(cs["deliveries"]),
        "balls_matched": len(matched), "balls_not_in_record": len(rows) - len(matched), "board_changes_merged": merged,
        "record_deliveries_not_found_in_video": len(cs["deliveries"]) - len(matched),
        "outcome_fixed_by_record": sum(r["outcome"] != r["outcome_scoreboard"] for r in matched),
        "not_usable": dict(sorted(_count(r["cricsheet"]["drop"] for r in matched if r["cricsheet"]["drop"]).items())),
    }


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def review_md(rows: list[dict[str, Any]], s: dict[str, Any]) -> str:
    sy, cs = s["sync"], s.get("cricsheet")
    lines = [
        f"# {s['video']} + {s['audio']}", "",
        f"{s['balls']} balls, {s['kept']} kept (sft.jsonl), {s['outcome_unsaid']} that leave the outcome unsaid "
        f"(sft_style.jsonl). Audio + {sy['offset_s']:+.2f} s = video ({sy['from']}). "
        f"Boundary and wicket calls that say so: {s['boundary_and_wicket_calls_that_say_it']}.", "",
    ]
    if cs:
        lines += [f"Cricsheet {cs['match_id']}: {cs['balls_matched']} of {s['balls']} balls matched a delivery in the "
                  f"record ({cs['record_deliveries']} deliveries); the record fixed {cs['outcome_fixed_by_record']} "
                  "outcomes the scoreboard got wrong. Batter, bowler and wicket type come from the record.", ""]
    lines += ["| ball | outcome | at (s) | timed from | call | fact check |", "|---|---|---|---|---|---|"]
    for r in rows:
        call = (r["call"] or "*(nothing said)*").replace("|", "/")
        if r["keep"]:
            verdict = "kept"
        elif r["outcome_unsaid"]:
            verdict = "style only: " + (", ".join(r["problems"]) or "outcome not said")
        else:
            verdict = ", ".join(r["problems"])
        fixed = f" (board: {r['outcome_scoreboard']})" if r["outcome"] != r["outcome_scoreboard"] else ""
        who = ""
        if cs and r["cricsheet"] is not None:
            mc = r["event"]["match_context"]
            who = f" {mc.get('bowler') or '?'} to {mc.get('batter') or '?'}"
        lines.append(f"| {r['over']}{who} | {r['outcome']}{fixed}{' (corrected)' if r['corrected'] else ''} | "
                     f"{r['t_video']['shot']:.1f} | {r['timing']} | {call} | {verdict} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from commentary.studio.presets import PRESETS
    from commentary.data.transcribe import DEFAULT_MODEL

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="the broadcast's video (its own sound, if any, is not used)")
    ap.add_argument("audio", help="the broadcast's commentary audio")
    ap.add_argument("--out", required=True)
    lay = ap.add_mutually_exclusive_group(required=True)
    lay.add_argument("--preset", choices=sorted(PRESETS), help="a scoreboard layout the Studio knows")
    lay.add_argument("--regions", help="JSON file with the scoreboard boxes drawn in the Studio ({score, overs, ...})")
    ap.add_argument("--fmt", default=None, help="score format, wkts/runs or runs/wkts (default: the preset's, else auto)")
    ap.add_argument("--batting", default="Batting side")
    ap.add_argument("--bowling", default="Bowling side")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"faster-whisper model (default {DEFAULT_MODEL})")
    ap.add_argument("--language", default=None, help="the commentary's language, e.g. en (default: detected)")
    ap.add_argument("--offset", type=float, default=None, help="seconds to add to audio times to get video times")
    ap.add_argument("--fps", type=float, default=4.0, help="scoreboard readings per second of video (default 4)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for Whisper (default: up to 8)")
    ap.add_argument("--cricsheet", default=None,
                    help="the match's Cricsheet JSON: outcomes, batter, bowler and wicket type then come from the record, "
                         "and only balls it confirms are kept")
    ap.add_argument("--overs", type=int, default=None,
                    help='overs per innings, to read "Need 74 from 33 balls" (default: from --cricsheet)')
    ap.add_argument("--scan-only", action="store_true",
                    help="only read the scoreboard and save it in OUT/scan.pkl (run it while the audio is transcribed)")
    ap.add_argument("--hotwords", default=None,
                    help='names Whisper should expect, comma-separated, e.g. "Suryakumar Yadav, Harshal Patel" (added '
                         "to the teams, ground and surnames from --cricsheet)")
    a = ap.parse_args()
    if a.preset:
        regions, fmt = PRESETS[a.preset]["regions"], a.fmt or PRESETS[a.preset]["fmt"]
    else:
        regions, fmt = json.loads(Path(a.regions).read_text(encoding="utf-8")), a.fmt or "auto"
    s = build(a.video, a.audio, a.out, regions, fmt, a.batting, a.bowling, a.model, a.language, a.offset, a.fps, a.threads,
              log=lambda m: print(m, file=sys.stderr, flush=True), cricsheet=a.cricsheet,
              total_balls=a.overs * 6 if a.overs else None, scan_only=a.scan_only, hotwords=a.hotwords)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
