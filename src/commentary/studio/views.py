"""Find each delivery in a broadcast feed, whatever the zoom or the camera cuts.

Every ball is bowled on the same camera: from behind the bowler, with the pitch a pale strip up the
middle of the grass. As the ball arrives that camera zooms onto the batter, and then the director cuts
to a fielding camera that follows the ball. So a delivery is a run of "pitch camera" frames that starts
wide. The shot is the frame of deepest zoom, and what happened next is in the few seconds after the run.

The pitch is found relative to the frame's own grass (warmer, paler and brighter than it), so one rule
covers a pale pitch under lights and a straw-coloured one in daylight. Zooms are gradual, so a run
carries through them; a hard cut or a view with no pitch in it ends the run. So does the first camera
change once the wide view has gone, or a camera that keeps following the ball: on a sunlit ground the
fielding cameras' grass passes for pitch, and one of them (Lord's high camera) even looks like the wide view.
Two exceptions: a cut to a much plainer strip is a side camera handing over to the bowler's end, so the
delivery is still to come; and the shot is only looked for soon after the wide view, because a pan over
sunlit outfield reads as a deeper zoom than the batter. When the zoom takes the pitch out of the picture,
the same camera pulling back to follow the ball is not the next delivery; a hard cut to the next ball is.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

# OpenCV is imported where it's used, so the server and its tests load without it (no vision then).

FINDER_VERSION = 3  # bump when the rules below change: cached dataset scans then re-run the finder (not the OCR)
# Ending a delivery, measured on the 2022 Trent Bridge T20I and Lord's ODI broadcasts (scripts/finder_variants.py):
SOFT_CUT = 0.15  # a camera change this big, after the wide view has gone, to a view still showing pitch: the fielders
CAP_S = 2.5  # a camera following the ball over sunlit grass: the delivery ends this long after its last wide frame
QUIET_S = 8.0  # after either, no delivery starts until the picture leaves the pitch, or for this long
HANDOVER = 0.10  # a soft cut to a strip this much stronger than the run's: a side camera handing over to the bowler's end
SHOT_WITHIN = 1.5  # the shot is the deepest zoom this soon after the last wide frame, not a pan over sunlit outfield
PULLBACK_S = 3.0  # after zooming in until the pitch left the picture, the same camera pulling back is no new delivery
FEAT_W, FEAT_H = 96, 54
_YS, _XS = np.mgrid[0:FEAT_H, 0:FEAT_W]
_CENTRE = (_XS >= FEAT_W // 3) & (_XS < 2 * FEAT_W // 3)


@dataclass
class View:
    t: float
    grass: float  # share of the picture that is grass
    centre: float  # pitch share of the middle third
    sides: float  # pitch share of the outer thirds
    low: float  # pitch share of the lower half (high when zoomed onto the batter)
    cut: float  # colour change from the previous frame: ~0 same shot, >0.3 a new shot

    @property
    def wide(self) -> bool:
        """The bowler's-end camera before the zoom: a pitch strip up the middle, grass either side."""
        return self.grass >= 0.45 and self.centre >= 0.12 and self.centre >= 3 * self.sides + 0.02

    @property
    def pitchy(self) -> bool:
        """Still the same camera, zoomed in or easing out: some pitch in view and no hard cut."""
        return self.grass >= 0.35 and (self.centre >= 0.10 or self.low >= 0.15) and self.cut < 0.3


def measure(frame: np.ndarray, t: float, prev_hist: np.ndarray | None = None) -> tuple[View, np.ndarray]:
    """Colour layout of one BGR frame. Logos at the top and the score bar at the bottom are cropped off."""
    import cv2

    h = frame.shape[0]
    crop = frame[int(0.08 * h):int(0.82 * h)]
    small = cv2.resize(crop, (FEAT_W, FEAT_H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = (hsv[..., k].astype(np.int16) for k in range(3))
    greenish = (hue >= 30) & (hue <= 90) & (sat >= 40) & (val >= 40)
    if greenish.sum() > 50:
        gh, gs, gv = (float(np.median(c[greenish])) for c in (hue, sat, val))
        # paler than the grass, or (a sunlit pitch, nearly as saturated as dry grass) much brighter than it. Measured
        # on the 2022 Trent Bridge T20I: pitch saturation 84 against grass 91, brightness +50; the paler-only rule
        # timed 115 of its 252 balls on the camera, this one 207 (the 2022 Lord's ODI 448 -> 493 of 534; the 2017
        # and 2019 clips unchanged at 12/12 and 6/6, with the same shot times)
        paler = (sat <= gs - 15) | ((sat <= gs + 5) & (val >= gv + 35))
        pitch = (hue >= 5) & (hue <= gh - 6) & (val >= gv + 10) & paler
    else:
        pitch = np.zeros_like(greenish)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    cut = 0.0 if prev_hist is None else float(1 - cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
    view = View(
        t=t,
        grass=float(greenish.mean()),
        centre=float(pitch[_CENTRE].mean()),
        sides=float(pitch[~_CENTRE].mean()),
        low=float(pitch[FEAT_H // 2:].mean()),
        cut=cut,
    )
    return view, hist


Box = tuple[float, float, float, float]  # (x0, y0, x1, y1) as fractions of the picture
SHOT_CROP: Box = (0.2, 0.06, 0.8, 0.82)  # the middle, where the batter is on the bowler's-end camera
BATTER_CROP: Box = (0.28, 0.0, 0.72, 0.75)  # tighter: the batter at the deepest zoom, at more pixels per token
AFTER_CROP: Box = (0.0, 0.06, 1.0, 0.82)  # the whole view, less the channel logo and the score bar


@dataclass
class Delivery:
    id: int
    t_start: float
    t_end: float  # last frame on the bowler's-end camera
    t_shot: float  # deepest zoom: the batter playing the ball
    zoom: float
    wide_frames: int

    def as_dict(self) -> dict:
        return {"id": self.id, "t_start": round(self.t_start, 2), "t_end": round(self.t_end, 2),
                "t_shot": round(self.t_shot, 2), "zoom": round(self.zoom, 3)}


@dataclass
class FramePlan:
    """Which moments of a delivery to show the vision model, decided once the outcome is known."""

    shot: tuple[float, ...] = (-0.25, 0.0, 0.25)  # seconds around the deepest zoom
    after: tuple[float, ...] = (1.0, 2.5)  # seconds after the bowler's-end camera ends: where the ball went
    wicket: tuple[float, ...] = (-2.0, -0.75)  # seconds before the board changed, on a wicket: the catch, the stumps
    shot_box: Box = SHOT_CROP

    def times(self, d: Delivery, outcome: str | None, t_change: float | None) -> list[tuple[float, Box]]:
        out = [(d.t_shot + o, self.shot_box) for o in self.shot] + [(d.t_end + o, AFTER_CROP) for o in self.after]
        if outcome == "wicket" and t_change is not None:
            last = d.t_end + max(self.after, default=0.0)
            out += [(t_change + o, AFTER_CROP) for o in self.wicket if t_change + o > last + 0.5]
        return out

    def n_shot(self) -> int:
        return len(self.shot)


def crop_jpeg(img: np.ndarray, box: Box, width: int = 512, quality: int = 85) -> bytes:
    import cv2

    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    img = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    ch, cw = img.shape[:2]
    if cw > width:
        img = cv2.resize(img, (width, round(ch * width / cw)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def grab_from_video(video: str, wanted: list[tuple[float, Box]], width: int = 512) -> list[tuple[float, bytes]]:
    """Upload mode: read the wanted moments straight from the file."""
    import cv2

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for t, box in wanted:
        f = max(0, min(round(t * fps), n - 1 if n else round(t * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            out.append((f / fps, crop_jpeg(img, box, width)))
    cap.release()
    return out


class DeliveryFinder:
    """Feed it every sampled frame in time order. It finds deliveries, and keeps the last `keep` seconds as
    small JPEGs so live mode can pick a delivery's frames when the scoreboard calls the ball."""

    def __init__(self, min_len: float = 1.0, min_wide: int = 2, keep: float = 45.0, store_width: int = 768,
                 width: int = 512, quality: int = 85, buffer: bool = True, soft_cut: float | None = SOFT_CUT,
                 cap_s: float | None = CAP_S, quiet_s: float = QUIET_S, handover: float | None = HANDOVER,
                 shot_within: float | None = SHOT_WITHIN, pullback_s: float | None = PULLBACK_S):
        self.min_len, self.min_wide, self.keep = min_len, min_wide, keep
        # None turns a rule off; all five off is finder v2
        self.soft_cut, self.cap_s, self.quiet_s = soft_cut, cap_s, quiet_s
        self.handover, self.shot_within, self.pullback_s = handover, shot_within, pullback_s
        self.store_width, self.width, self.quality, self.buffer = store_width, width, quality, buffer
        self.ring: deque[tuple[float, bytes]] = deque()
        self._lock = threading.Lock()  # live mode grabs from the ring while the reader thread appends
        self.deliveries: list[Delivery] = []
        self._run: dict | None = None
        self._gap = 0
        self._hist: np.ndarray | None = None
        self._next_id = 1
        self._quiet_until: float | None = None
        self._pullback_until: float | None = None
        self.last_view: View | None = None

    def _store(self, t: float, frame: np.ndarray) -> None:
        import cv2

        h, w = frame.shape[:2]
        if w > self.store_width:
            frame = cv2.resize(frame, (self.store_width, round(h * self.store_width / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._lock:
            self.ring.append((t, buf.tobytes()))
            while self.ring and self.ring[0][0] < t - self.keep:
                self.ring.popleft()

    def latest_t(self) -> float | None:
        with self._lock:
            return self.ring[-1][0] if self.ring else None

    def _close_run(self) -> Delivery | None:
        r, self._run, self._gap = self._run, None, 0
        if r is None or r["wide"] < self.min_wide or r["end"] - r["start"] < self.min_len:
            return None
        d = Delivery(self._next_id, r["start"], r["end"], r["shot"], r["zoom"], r["wide"])
        self._next_id += 1
        self.deliveries.append(d)
        return d

    def update(self, t: float, frame: np.ndarray) -> Delivery | None:
        """Returns a delivery when the bowler's-end camera has just left it."""
        view, self._hist = measure(frame, t, self._hist)
        self.last_view = view
        if self.buffer:
            self._store(t, frame)
        return self.feed(view)

    def feed(self, view: View) -> Delivery | None:
        """The run logic on one measured frame (update measures it first)."""
        t = view.t
        r = self._run
        if r is None:
            if self._pullback_until is not None:
                if t >= self._pullback_until or view.cut >= 0.3:
                    self._pullback_until = None
                elif view.wide:
                    return None  # the camera that zoomed onto the batter pulling back to follow the ball
            if self._quiet_until is not None:
                if (view.wide or view.pitchy) and t < self._quiet_until:
                    return None  # still the cameras that follow the last delivery's ball
                self._quiet_until = None
            if view.wide:
                self._run = {"start": t, "end": t, "wide": 1, "shot": t, "zoom": view.low, "last_wide": t,
                             "left": False, "top": view.centre}
            return None
        # a cut to another camera that shows the pitch, once the wide view has gone: the fielding cameras
        soft = (view.wide or view.pitchy) and r["left"] and self.soft_cut is not None and view.cut >= self.soft_cut
        if soft and self.handover is not None and view.centre >= r["top"] + self.handover:
            soft = False  # a side camera handing over to the bowler's end: the delivery is still to come
        if soft or (self.cap_s is not None and t - r["last_wide"] > self.cap_s):
            return self._end(t)
        if view.wide or view.pitchy:
            r["end"], self._gap = t, 0
            r["wide"] += view.wide
            r["top"] = max(r["top"], view.centre)
            if view.wide:
                r["last_wide"] = t
            else:
                r["left"] = True  # zoomed in, or cut to the batter: the next camera change is to the fielders
            if view.low >= r["zoom"] and (self.shot_within is None or t - r["last_wide"] <= self.shot_within):
                r["shot"], r["zoom"] = t, view.low
            return None
        # a hard cut ends the run at once; otherwise allow one stray frame (~0.4 s), timed in seconds so a
        # slow feed (a background tab at 1 frame a second) still splits deliveries
        self._gap += 1
        if view.cut >= 0.3:
            return self._close_run()
        if self._gap > 1 or t - r["end"] >= 0.45:
            zoomed = r["left"]
            d = self._close_run()
            if d is not None and zoomed and self.pullback_s is not None:
                # zoomed in until the pitch left the picture: the same camera may pull back to follow the ball
                # (not after a run that never zoomed: on a slow feed one frame of the field also ends a run)
                self._pullback_until = t + self.pullback_s
            return d
        return None

    def _end(self, t: float) -> Delivery | None:
        """Close the run; if it was a delivery, the cameras that follow its ball start no delivery of their own."""
        d = self._close_run()
        if d is not None:
            self._quiet_until = t + self.quiet_s
        return d

    def flush(self) -> Delivery | None:
        """End of the video: close a run that is still open."""
        return self._close_run()

    def for_ball(self, t_change: float, after: float = float("-inf")) -> Delivery | None:
        """The delivery a scoreboard change at t_change belongs to: the latest one that ended before
        the change and after `after` (the previous ball's delivery), so no delivery is used twice."""
        best = None
        for d in self.deliveries:
            if after < d.t_end <= t_change + 0.5:
                best = d
        return best

    def grab(self, wanted: list[tuple[float, Box]], tol: float = 0.6) -> list[tuple[float, bytes]]:
        """Live mode: the buffered frame nearest each wanted moment, cropped; each frame used once."""
        import cv2

        with self._lock:
            ring = list(self.ring)
        out, seen = [], set()
        for t, box in wanted:
            if not ring:
                break
            ft, jpg = min(ring, key=lambda fr: abs(fr[0] - t))
            if ft in seen or abs(ft - t) > tol:
                continue
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                seen.add(ft)
                out.append((ft, crop_jpeg(img, box, self.width, self.quality)))
        return out
