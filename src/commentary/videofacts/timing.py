"""When did the ball reach the batter? Found from the picture, near the moment the scoreboard changed.

The video models need that moment within about half a second. Every delivery on the bowler's-end camera looks alike for the
two seconds around the stroke, so ten small pictures a second are compared with a book of known deliveries, and the best
match before each scoreboard change is taken. This is the detector and the rule that timed the balls the models were trained
on (Pilot 16: sequence16 and align16), with the same thresholds; only the ball list comes from the Studio instead of a
scorecard. A ball without one clear match gets no time, and then no video detail.

Needs OpenCV and, for `scan`, PyAV. No text, names or results are used to look at the picture.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Change:
    """One ball as the scoreboard showed it: the total changed at `t`, and by `runs`."""

    id: Any
    t: float
    runs: int = 0
    wicket: bool = False


BRACKET = 5.0  # the scoreboard was read about every 5 s when the rule was made; `start` below is this long before the change


def encode(ims: np.ndarray) -> np.ndarray:
    """Luminance and local contrast of 160x90 BGR pictures, so the camera layout matters more than the turf colour."""
    import cv2

    out = []
    for a in ims:
        y = cv2.cvtColor(a[7:70, 35:125], cv2.COLOR_BGR2GRAY).astype("float32")
        im = cv2.resize(y, (24, 18), interpolation=cv2.INTER_AREA)
        edge = cv2.resize(abs(y - cv2.GaussianBlur(y, (7, 7), 1.5)), (24, 18), interpolation=cv2.INTER_AREA)
        z, v = im - im.mean(), edge - edge.mean()
        out.append(np.r_[z / max(np.linalg.norm(z), 15), v / max(np.linalg.norm(v), 10)].ravel())
    return np.array(out, dtype="float32")


def similarity(ims: np.ndarray, book: np.ndarray) -> np.ndarray:
    z = encode(ims)
    ix = np.arange(13, len(z) - 2)
    s = np.hstack([z[ix + off] for off in (-13, -8, -5, -3, -1, 0, 2)]) @ book.T / 14
    return np.partition(s, -5, axis=1)[:, -5:].mean(1)


def graphic_strength(ims: np.ndarray) -> np.ndarray:
    """Contrast along the bottom band: a score bar is up. No digits are read."""
    a = ims[:, 73:89, 10:-10].astype("float32")
    return np.abs(a[:, 1:] - a[:, :-1]).mean((2, 3)).max(1)


def wings(ims: np.ndarray, j: int) -> float:
    """Grass on both sides of the pitch around the release and the stroke."""
    def one(frame):
        b, g, r = frame[25:64].astype("int16").transpose(2, 0, 1)
        turf = (g > b + 9) & (g >= r - 7) & (g > 45) & (g < 225)
        return min(turf[:, 8:45].mean(), turf[:, 115:152].mean())
    return round(float(np.median([one(ims[j + k]) for k in (-10, -7, -4, -2, 0)])), 4)


def peaks(pt: Sequence[float], ims: Sequence[np.ndarray], book: np.ndarray) -> list[dict[str, float]]:
    """Candidate strokes in one stretch of pictures."""
    if len(pt) < 16:
        return []
    pt = np.asarray(pt)
    ts = np.arange(pt[0], pt[-1], 0.1)
    if len(ts) < 16:
        return []
    ix = np.searchsorted(pt, ts).clip(1, len(pt) - 1)
    ix -= abs(pt[ix - 1] - ts) < abs(pt[ix] - ts)
    a = np.array(ims)[ix]
    s, g, out = similarity(a, book), graphic_strength(a), []
    for k in np.flatnonzero(s >= 0.235):
        if s[k] < s[max(0, k - 6):k + 7].max():
            continue
        j = k + 13
        change = abs(a[j, 10:68, 54:106].astype("float32").mean(2) - a[j - 7, 10:68, 54:106].astype("float32").mean(2)).mean()
        if change >= 8:
            out.append(dict(at=round(float(pt[ix[j]]), 3), score=round(float(s[k]), 6), graphic=round(float(np.median(g[j - 5:j + 5])), 3),
                            change=round(float(change), 3), wings=wings(a, j)))
    return out


def windows(balls: Sequence[Change]) -> list[tuple[float, float]]:
    """The stretches of video worth looking at, merged."""
    out: list[tuple[float, float]] = []
    for b in sorted(balls, key=lambda b: b.t):
        lead = 15 if b.wicket else 6 if not b.runs else 9
        a, z = max(0.0, b.t - BRACKET - lead - 1.8), b.t + 0.7
        if out and a < out[-1][1] + 2:
            out[-1] = (out[-1][0], max(z, out[-1][1]))
        else:
            out.append((a, z))
    return out


def scan(video: str | Path, balls: Sequence[Change], book: np.ndarray, progress: Callable[[int, int], None] | None = None,
         threads: int = 3, parts: Sequence[tuple[float, float]] | None = None) -> list[dict[str, float]]:
    """Read only the stretches before scoreboard changes (or the given ones), small and without the in-between frames."""
    import av
    import cv2

    def small(fr) -> np.ndarray:
        h, w = fr.height, fr.width

        def plane(j, h0, w0):
            p = fr.planes[j]
            return np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[:h0, :w0]
        if fr.format.name not in ("yuv420p", "yuvj420p"):
            return cv2.resize(fr.to_ndarray(format="bgr24"), (160, 90), interpolation=cv2.INTER_LINEAR)
        y = cv2.resize(plane(0, h, w), (160, 90), interpolation=cv2.INTER_LINEAR)
        u, v = (cv2.resize(plane(k, h // 2, w // 2), (80, 45)) for k in (1, 2))
        return cv2.cvtColor(np.vstack((y, np.vstack((u, v)).reshape(45, 160))), cv2.COLOR_YUV2BGR_I420)

    out, parts = [], windows(balls) if parts is None else parts
    with av.open(str(video)) as f:
        st = f.streams.video[0]
        st.codec_context.skip_frame = "BIDIR"
        st.codec_context.thread_count = threads
        st.codec_context.thread_type = "FRAME"
        st.codec_context.options = {"skip_loop_filter": "all"}
        for n, (a, z) in enumerate(parts, 1):
            f.seek(int(a / st.time_base), stream=st)
            pt, ims, prev = [], [], -1.0
            for fr in f.decode(st):
                if fr.time is None or fr.time - prev < 0.049 or fr.time < a - 0.2:
                    continue
                if fr.time > z:
                    break
                prev = fr.time
                pt.append(fr.time)
                ims.append(small(fr))
            out.extend(peaks(pt, ims, book))
            if progress:
                progress(n, len(parts))
    return out


def _near(b: Change, found: Sequence[dict[str, float]], graphic: float = 25) -> list[dict[str, float]]:
    return [e for e in found if b.t - BRACKET - 10 < e["at"] < b.t and e["change"] >= 10 and e["graphic"] >= graphic]


def graphic_limit(balls: Sequence[Change], found: Sequence[dict[str, float]]) -> float:
    """How strong the bottom band must be. 28 fits a score bar along the bottom, which is up during play and gone in replays.
    Older broadcasts keep the score in a top corner: their own strokes measure about 17 there, so nothing can be asked of it."""
    best = [max(c, key=lambda e: e["score"])["graphic"] for b in balls if (c := _near(b, found, 0))]
    return 0.0 if len(best) >= 12 and float(np.median(best)) < 28 else 28.0


def with_grass(balls: Sequence[Change], found: Sequence[dict[str, float]]) -> list[dict[str, float]]:
    """Drop candidates without grass on both sides of the pitch. How much shows depends on the ground and its colour: 0.15 was
    right for most recordings, but on the 2022 CG United pictures true strokes have 0.08 to 0.15 and false ones 0.0, so the
    limit follows the recording's own strokes."""
    best = [max(c, key=lambda e: e["score"])["wings"] for b in balls if (c := _near(b, found))]
    limit = min(0.15, 0.4 * float(np.median(best))) if best else 0.15
    return [e for e in found if e["wings"] >= limit]


def delays(balls: Sequence[Change], found: Sequence[dict[str, float]]) -> list[float]:
    """Usual seconds from stroke to scoreboard change for 0, 1 and 2+ runs, from this recording itself."""
    out = []
    for lo, hi, usual in ((0, 0, 5.5), (1, 1, 7.0), (2, 9, 10.0)):
        v = []
        for b in balls:
            if b.wicket or not lo <= b.runs <= hi:
                continue
            if near := _near(b, found):
                v.append(b.t - max(near, key=lambda e: e["score"])["at"])
        out.append(min(10.0, round(2 * float(np.median(v))) / 2) if len(v) >= 5 else usual)
    return out


def assign(balls: Sequence[Change], found: Sequence[dict[str, float]]) -> dict[Any, float]:
    """{ball id: seconds} for the balls with one clear stroke before their scoreboard change."""
    graphic = graphic_limit(balls, found)
    if not graphic:
        found = [{**e, "graphic": 99.0} for e in found]
    found = with_grass(balls, found)
    usual, rows = delays(balls, found), []
    for b in sorted(balls, key=lambda b: b.t):
        n, z = min(2, b.runs), b.t
        a, delay, cands = z - BRACKET, usual[n], []
        for e in found:
            t = e["at"]
            if not (a - (14 if b.wicket else 7 + 2 * n) <= t <= z + 0.3 and e["graphic"] >= 28 and e["change"] >= 12 and e["score"] >= 0.285):
                continue
            err = min(abs(z - t - delay), abs(a - t - (delay - 5)) + 2)
            cands.append((e["score"] - 0.013 * err + 0.0008 * min(e["change"], 35), e))
        if not cands:
            continue
        rank, e = max(cands, key=lambda x: x[0])
        t = e["at"]
        other = max((v for v, q in cands if abs(q["at"] - t) > 2.0), default=-1)
        clear = rank - other >= 0.045 and e["score"] >= 0.335 and e["change"] >= 14 and z - t <= delay + 10 and t < z
        rows.append([b.id, t, clear])
    for left, right in zip(rows, rows[1:]):
        if right[1] - left[1] < 12:  # two balls cannot be this close: neither time is safe
            left[2] = right[2] = False
    return {i: t for i, t, clear in rows if clear}


# ---- a second look at the balls the rule above leaves out: a decision that took the third umpire a minute, a camera that cut in
# ---- just before the ball. Between two scoreboard changes one ball is bowled, so every moment there that could be a stroke is
# ---- tried with the video step itself, and the one where it follows a bowled ball to the batter is it.

LOOK_BACK = 90.0  # seconds before the scoreboard change
SOON = 20.0  # most balls are bowled this shortly before their scoreboard change
TRIES = (5, 3)  # moments tried for one ball: within SOON of the change, and earlier


def gaps(balls: Sequence[Change], times: dict[Any, float]) -> dict[Any, tuple[float, float]]:
    """For each ball without a time: the stretch between the scoreboard change before it and its own."""
    out, last = {}, 0.0
    for b in sorted(balls, key=lambda b: b.t):
        if b.id not in times:
            out[b.id] = (max(last, b.t - LOOK_BACK), b.t)
        last = b.t
    return {i: (a, z) for i, (a, z) in out.items() if z - a > 3}


def tries(balls: Sequence[Change], times: dict[Any, float], found: Sequence[dict[str, float]]) -> dict[Any, list[float]]:
    """{ball id: moments that could be its stroke}: those shortly before the change first, each part best match first."""
    graphic = graphic_limit(balls, found)
    out = {}
    for i, (a, z) in gaps(balls, times).items():
        c = [e for e in found if a + 1 < e["at"] < z and e["graphic"] >= graphic and e["change"] >= 12 and e["wings"] >= 0.05
             and all(abs(e["at"] - t) > 8 for t in times.values())]
        picked: list[float] = []
        for most, part in zip(TRIES, ([e for e in c if e["at"] > z - SOON], [e for e in c if e["at"] <= z - SOON])):
            some: list[float] = []
            for e in sorted(part, key=lambda e: -e["score"]):
                if len(some) < most and all(abs(e["at"] - t) > 0.4 for t in some):
                    some.append(e["at"])
            picked += some
        if picked:
            out[i] = picked
    return out


def settle(moments: Sequence[float], seen: Sequence[dict[str, Any] | None]) -> float | None:
    """Which of the moments is the ball. `seen` is the video step's record for each. At a true stroke the ball is followed for at
    least 10 pictures and half a second, with a batter in view; elsewhere for 0 to 6 (measured on two matches of 2026). None
    unless exactly one place shows that."""
    good = []
    for t, r in zip(moments, seen):
        path, man = (r or {}).get("ball_path") or {}, (r or {}).get("batter") or {}
        if ((path.get("pictures_with_ball") or 0) >= 10 and (path.get("seen_for_s") or 0) >= 0.5
                and (man.get("pictures_with_batter") or 0) >= 0.3 * (man.get("pictures_checked") or 1)):
            good.append((path["pictures_with_ball"], t))
    if not good or max(t for _, t in good) - min(t for _, t in good) > 1.5:
        return None
    return max(good)[1]
