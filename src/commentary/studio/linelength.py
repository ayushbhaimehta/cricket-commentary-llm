"""Line and length of each delivery, from the sibling cricket-vision project. Optional, and shown only.

cricket-vision (`cricvision.broadcast`) works on the bowler's-end TV camera while it pans and zooms:
1. it registers every frame of the delivery back to a calibrated wide frame of that camera end;
2. it finds the ball;
3. it fits the ball's flight.

It needs every frame (about 25 a second) from the run-up to just after the shot, and one calibration per
camera end, clicked once per match. Where it is unsure it answers null with a reason rather than guess.

On the one clip measured (Australia v Sri Lanka 2017, 12 balls) it read line and length on 4 balls and speed
on 2 (both within 2.3 km/h of the broadcast speed gun). So its answers are shown next to the lines and never
given to the commentary model.

Its speed is not shown at all. Re-encoding the same frames changes it a lot: as JPEG at quality 95, two of those
balls came out 10 and 45 km/h off the speed gun. The page sends JPEG frames live, and the scoreboard's speed
graphic is read anyway. Line and length, which rest on where the ball pitched, held up better.

Turned on by LINE_CALIBS (comma-separated calibration JSON paths) with cricvision importable. Upload mode reads
the window straight from the file. Live mode keeps every frame the page sends for the last few seconds and
analyses a delivery as soon as the camera leaves it, usually before the scoreboard calls the ball.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

from commentary.studio.views import Delivery

log = logging.getLogger("studio.linelength")

AFTER_SHOT_S = 0.6  # the analysis looks up to ~9 frames past the shot; a little more for slack
MIN_FPS = 15.0  # below this the ball moves too far between frames to be tracked
KEEP_S = 15.0  # live: seconds of full-rate frames kept (a delivery runs ~2-5 s from the run-up to the shot)


def uniform(times: list[float], t0: float, t1: float) -> tuple[float, list[int]] | None:
    """Live frames come at an uneven rate; the flight fit counts time in frames. Picks the frame nearest each tick
    of an even clock from t0 to t1, at the feed's average rate over the window (the average, not the typical gap:
    with a few ms of jitter on every frame, the typical gap is off by a few percent, and so would the speed be).
    Returns (fps, frame index per tick), or None if the feed is slower than MIN_FPS. `times` must be sorted."""
    ts = sorted({t for t in times if t0 - 0.05 <= t <= t1 + 0.05})
    if len(ts) < 3 or ts[-1] <= ts[0]:
        return None
    fps = (len(ts) - 1) / (ts[-1] - ts[0])
    if fps < MIN_FPS:
        return None
    fps = min(fps, 60.0)
    idx, j = [], 0
    for k in range(int((t1 - t0) * fps) + 1):
        tk = t0 + k / fps
        while j + 1 < len(times) and abs(times[j + 1] - tk) <= abs(times[j] - tk):
            j += 1
        idx.append(j)
    return fps, idx


def public(r: Any, ms: float, end_names: list[str], fps: float | None = None, error: str | None = None) -> dict[str, Any]:
    """What the page shows for one delivery."""
    if r is None:
        return {"ok": False, "error": error, "line": None, "length": None, "confidence": None,
                "reason": None, "end": None, "ms": round(ms), "fps": fps}
    end = r.registration.get("end", 0 if r.registration.get("anchor") is not None else None)
    return {"ok": True, "error": None, "line": r.line, "length": r.length,  # speed: not shown (see the top)
            "confidence": r.confidence, "reason": r.reason,
            "end": end_names[end] if end is not None and end < len(end_names) else None,
            "ms": round(ms), "fps": None if fps is None else round(fps, 1)}


class FrameRing:
    """Live: every frame the page sends, for the last KEEP_S seconds (raw JPEG bytes, not decoded)."""

    def __init__(self, keep_s: float = KEEP_S):
        self.keep_s = keep_s
        self.frames: deque[tuple[float, bytes]] = deque()

    def add(self, t: float, jpg: bytes) -> None:
        """Called from the socket receiver, so it stays cheap."""
        if self.frames and t < self.frames[-1][0]:  # the clock went back (a seek or a new source): start over
            self.frames.clear()
        self.frames.append((t, jpg))
        while self.frames and self.frames[0][0] < t - self.keep_s:
            self.frames.popleft()

    def latest_t(self) -> float | None:
        return self.frames[-1][0] if self.frames else None

    def between(self, t0: float, t1: float) -> list[tuple[float, bytes]]:
        return [f for f in list(self.frames) if t0 <= f[0] <= t1]


class LineLength:
    def __init__(self, calibs: str | list[str] = "", batter_hand: str = "R"):
        paths = [p.strip() for p in (calibs.split(",") if isinstance(calibs, str) else calibs) if p.strip()]
        self.names = [Path(p).stem for p in paths]
        self.hand = batter_hand if batter_hand in ("R", "L") else "R"
        self.calibs: list | None = None
        self.error: str | None = None
        self._lock = asyncio.Lock()  # live: one analysis at a time
        self._next: int | None = None  # live: the newest delivery waiting for its turn
        if paths:
            try:
                from cricvision.broadcast import BroadcastCalib

                self.calibs = [BroadcastCalib.load(p) for p in paths]
            except Exception as e:  # noqa: BLE001 - shown in /api/health
                self.error = f"{type(e).__name__}: {e}"
                log.warning("line and length off: %s", self.error)

    @property
    def on(self) -> bool:
        return self.calibs is not None

    def health(self) -> dict[str, Any]:
        if self.error:
            return {"status": "error", "error": self.error}
        return {"status": "on", "ends": self.names, "batter_hand": self.hand} if self.on else {"status": "off"}

    # --- upload mode

    def from_file(self, video: str, d: Delivery) -> dict[str, Any]:
        from cricvision.broadcast import analyze_window

        t = time.perf_counter()
        try:
            r = analyze_window(video, self.calibs, d.t_start, d.t_shot, self.hand)
        except Exception as e:  # noqa: BLE001 - one bad window must not stop the job
            log.exception("line and length failed for delivery %s", d.id)
            return public(None, (time.perf_counter() - t) * 1000, self.names, error=f"{type(e).__name__}: {e}")
        return public(r, (time.perf_counter() - t) * 1000, self.names)

    # --- live mode

    def from_frames(self, frames: list[tuple[float, bytes]], d: Delivery) -> dict[str, Any]:
        import cv2
        import numpy as np
        from cricvision.broadcast import analyze_frames_broadcast

        t = time.perf_counter()
        t0, t1 = d.t_start, d.t_shot + AFTER_SHOT_S
        frames = sorted(frames)
        plan = uniform([ft for ft, _ in frames], t0, t1)
        if plan is None:
            got = [ft for ft, _ in frames if t0 <= ft <= t1]
            rate = (len(got) - 1) / (got[-1] - got[0]) if len(got) > 1 and got[-1] > got[0] else 0.0
            return public(None, (time.perf_counter() - t) * 1000, self.names,
                          error=f"the feed is too slow for line and length ({rate:.0f} frames a second; needs {MIN_FPS:.0f}+)")
        fps, idx = plan
        decoded: dict[int, Any] = {}
        for j in sorted(set(idx)):
            decoded[j] = cv2.imdecode(np.frombuffer(frames[j][1], np.uint8), cv2.IMREAD_COLOR)
        imgs = [decoded[j] for j in idx]
        if any(im is None for im in imgs):
            return public(None, (time.perf_counter() - t) * 1000, self.names, fps, error="a frame could not be decoded")
        shot = min(len(imgs) - 1, round((d.t_shot - t0) * fps))
        try:
            r = analyze_frames_broadcast(imgs, fps, self.calibs, shot, self.hand)
        except Exception as e:  # noqa: BLE001
            log.exception("line and length failed for delivery %s", d.id)
            return public(None, (time.perf_counter() - t) * 1000, self.names, fps, error=f"{type(e).__name__}: {e}")
        return public(r, (time.perf_counter() - t) * 1000, self.names, fps)

    async def live(self, d: Delivery, ring: FrameRing, wait_s: float = 2.0) -> dict[str, Any] | None:
        """Analyse a delivery the finder has just closed, one at a time. A delivery that comes while another is
        being analysed takes its frames now (the ring keeps only 15 s) and goes next. Only the newest one waits:
        an older waiting one is dropped (None), so a run of quick balls can't build a queue that falls behind.
        Waits briefly for the frames just after the shot."""
        if not self.on:
            return None
        t_wait = time.monotonic()
        while (lt := ring.latest_t()) is not None and lt < d.t_shot + AFTER_SHOT_S and time.monotonic() - t_wait < wait_s:
            await asyncio.sleep(0.1)
        frames = ring.between(d.t_start - 0.05, d.t_shot + AFTER_SHOT_S + 0.1)
        self._next = d.id
        async with self._lock:
            if self._next != d.id:  # a newer delivery came while this one waited: that one goes instead
                return None
            self._next = None
            return await asyncio.to_thread(self.from_frames, frames, d)
