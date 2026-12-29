"""Line and length from cricket-vision: the even-clock resampling of a live feed, the live frame buffer, and how
the Studio calls it (one delivery at a time, answers shown only)."""

import asyncio
import json
import random
import threading
from types import SimpleNamespace

import pytest

from commentary.studio import app as studio
from commentary.studio.linelength import FrameRing, LineLength, public, uniform
from commentary.studio.scoreboard import Reading
from commentary.studio.tracker import BallTracker
from commentary.studio.views import Delivery


def test_an_even_feed_maps_frame_for_frame():
    ts = [10 + k / 25 for k in range(60)]
    fps, idx = uniform(ts, ts[5], ts[40])
    assert fps == pytest.approx(25)
    assert idx == list(range(5, 41))


def test_a_jittery_feed_takes_the_nearest_frame_on_each_tick():
    rng = random.Random(0)
    ts = sorted(10 + k / 25 + rng.uniform(-0.008, 0.008) for k in range(60))
    fps, idx = uniform(ts, 10.2, 11.4)
    assert fps == pytest.approx(25, rel=0.02)  # the average rate, not one jittery gap
    for k, j in enumerate(idx):
        tk = 10.2 + k / fps
        assert all(abs(ts[j] - tk) <= abs(t - tk) for t in ts)


def test_a_slow_feed_is_refused():
    assert uniform([k / 4 for k in range(40)], 1.0, 6.0) is None


def test_the_ring_keeps_recent_frames_and_starts_over_after_a_seek():
    r = FrameRing(keep_s=2.0)
    for k in range(100):
        r.add(k / 25, b"x")
    assert r.frames[0][0] >= 99 / 25 - 2.0 and r.latest_t() == 99 / 25
    r.add(1.0, b"y")  # the clock went back
    assert list(r.frames) == [(1.0, b"y")] and r.between(0.5, 1.5) == [(1.0, b"y")]


def test_off_without_calibrations_and_an_error_for_a_bad_one(tmp_path):
    assert LineLength("").health() == {"status": "off"} and not LineLength("").on
    bad = LineLength(str(tmp_path / "missing.json"))
    assert not bad.on and bad.health()["status"] == "error"


def test_public_names_the_camera_end_and_never_shows_the_speed():
    r = SimpleNamespace(line="outside off", length="full", speed_kmh=131.0, confidence=0.8, reason="speed withheld",
                        registration={"anchor": 3, "end": 1})
    p = public(r, 4321.6, ["aus_over18", "aus_over19"], fps=25.0)
    assert p == {"ok": True, "error": None, "line": "outside off", "length": "full", "confidence": 0.8,
                 "reason": "speed withheld", "end": "aus_over19", "ms": 4322, "fps": 25.0}
    assert public(None, 5, [], error="boom")["error"] == "boom"


def _on(release: threading.Event, calls: list) -> LineLength:
    m = LineLength("")
    m.calibs, m.names = ["fake"], ["end"]

    def from_frames(frames, d):
        calls.append((d.id, [t for t, _ in frames]))
        release.wait(5)
        return {"ok": True, "line": "outside off", "length": "good", "error": None}

    m.from_frames = from_frames
    return m


def test_live_measures_one_at_a_time_and_the_newest_waiting_delivery_goes_next():
    async def check():
        release, calls = threading.Event(), []
        m = _on(release, calls)
        ring = FrameRing()
        for k in range(200):
            ring.add(k / 25, b"j")
        d1, d2, d3 = (Delivery(i, 2.0 * i, 2.0 * i + 1.6, 2.0 * i + 1.0, 0.4, 3) for i in (1, 2, 3))
        first = asyncio.create_task(m.live(d1, ring, wait_s=0.1))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(m.live(d2, ring, wait_s=0.1))  # delivery 1 is still being measured
        await asyncio.sleep(0.05)
        third = asyncio.create_task(m.live(d3, ring, wait_s=0.1))
        await asyncio.sleep(0.05)
        ring.add(100.0, b"later")  # the ring moves on while they wait
        release.set()
        assert (await first)["line"] == "outside off"
        assert await second is None  # a newer delivery came while it waited
        assert (await third)["length"] == "good"
        assert [did for did, _ in calls] == [1, 3]
        for (did, ts), d in zip(calls, (d1, d3)):  # each from its own frames, run-up to just after the shot
            assert ts and min(ts) >= d.t_start - 0.05 and max(ts) <= d.t_shot + 0.7

    asyncio.run(check())


def test_the_live_session_keeps_a_steady_clock_of_frames_whatever_the_feed():
    s = studio.LiveSession(None, commentator=None, linelength=_on(threading.Event(), []))
    s.regions = {"score": [0, 0, 1, 1]}
    rng = random.Random(1)
    t = 0.0
    while t < 10:
        s._sample_clock(t, b"j")
        t += 1 / 25 + rng.uniform(-0.01, 0.01)
    ts = [ft for ft, _ in s.clock_frames]
    assert abs(len(ts) - 10 / studio.CLOCK_S) <= 1  # ~4 a second, as upload mode samples
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    assert all(0.18 <= g <= 0.31 for g in gaps) and abs(sum(gaps) / len(gaps) - studio.CLOCK_S) < 0.005
    assert [ft for ft, _ in s._due(5.0)] == [ft for ft in ts if ft <= 5.0] and s.clock_frames[0][0] > 5.0
    s._sample_clock(2.0, b"seek")  # the clock went back: start again from there
    assert s.clock_frames[-1] == (2.0, b"seek")


# the end of the AUS innings as the board showed it: 174/8 after 19.5, the last ball takes it to 176/8 and 20.0
# overs for under half a second (107.99-108.43 s in the clip), then the bar goes
def _innings_end(t: float):
    return (174, 8, 119) if t < 107.95 else (176, 8, 120) if t < 108.45 else (None, None, None)


def _board_jpegs():
    cv2 = pytest.importorskip("cv2")  # the Studio image has OpenCV; a bare dev venv may not
    np = pytest.importorskip("numpy")

    levels = {(174, 8, 119): 30, (176, 8, 120): 130, (None, None, None): 230}
    jpg = {k: cv2.imencode(".jpg", np.full((16, 16, 3), v, np.uint8))[1].tobytes() for k, v in levels.items()}

    def read(frame, regions, t, **kw):  # stands in for Tesseract: the frame's grey level says what the board shows
        runs, wickets, balls = min(levels, key=lambda k: abs(levels[k] - float(frame.mean())))
        return Reading(t=t, runs=runs, wickets=wickets, balls=balls)

    return jpg, read


# the frames (25 a second) the OCR gets to when line and length and the commentary model slow it: one every
# 0.52 s, with a 1.64 s gap right over the last ball (gaps up to 1.67 s were measured in a live run)
SLOW_READS = {*range(2500, 2690, 13), *range(2723, 2800, 13)}


def test_a_board_state_that_falls_between_two_slow_readings_is_read_from_the_clock_frames(monkeypatch):
    jpg, read = _board_jpegs()
    monkeypatch.setattr(studio, "read_frame", read)
    s = studio.LiveSession(None, commentator=None)
    s.regions = {"score": [0, 0, 1, 1], "overs": [0, 0, 1, 1]}
    called, between = [], []
    for k in range(99 * 25, 112 * 25):
        t = k / 25
        s._sample_clock(t, jpg[_innings_end(t)])
        if k in SLOW_READS:
            _, events, n = s._read(t, jpg[_innings_end(t)], s._due(t))
            called += [ev for ev, _ in events if ev.kind == "ball"]
            between.append(n)
    assert [(ev.over, ev.outcome, ev.legal) for ev in called] == [("19.6", "2", True)]
    assert sum(between) >= 3 and between.count(0) == len(between) - 1  # only the one gap where the board changed


def test_without_the_clock_frames_the_same_readings_never_call_the_last_ball():
    tracker = BallTracker()
    ts = [k / 25 for k in sorted(SLOW_READS)]
    assert [ev for t in ts for ev in tracker.update(Reading(t, *_innings_end(t))) if ev.kind == "ball"] == []
    assert tracker.context()["overs"] == "19.5"  # what the live page showed before: 19.5 overs, and no 19.6


def test_a_live_session_sends_the_measurement_and_tags_the_ball_with_its_delivery():
    class WS:
        def __init__(self):
            self.sent = []

        async def send_text(self, text):
            self.sent.append(json.loads(text))

    async def check():
        release, calls = threading.Event(), []
        release.set()
        ws = WS()
        s = studio.LiveSession(ws, commentator=None, linelength=_on(release, calls))
        assert s.finder is not None and s.ring is not None  # line and length alone turn the finder on
        for k in range(100):
            s.ring.add(k / 25, b"j")
        await s.measure(Delivery(7, 1.0, 2.5, 2.0, 0.4, 3))
        (msg,) = ws.sent
        assert msg["type"] == "measured" and msg["delivery"]["id"] == 7 and msg["length"] == "good"

    asyncio.run(check())
