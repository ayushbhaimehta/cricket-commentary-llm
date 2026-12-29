"""pipeline.iter_frames on a fake OpenCV capture: a read that fails partway is resumed from that frame, and a video
that can't be read to its end raises instead of passing for a short one (no OpenCV needed)."""

import sys
import types

import pytest

from commentary.studio import pipeline


def fake_cv2(n: int, fail_at: int | None = None, bad_opens: int = 0, count: int | None = None):
    """A 10 fps video of `n` frames whose read fails at frame `fail_at` on the first `bad_opens` opens of the file."""
    state = {"opens": 0}

    class Cap:
        def __init__(self, path):
            state["opens"] += 1
            self.open_no, self.pos = state["opens"], 0

        def get(self, prop):
            return {"fps": 10.0, "count": float(n if count is None else count)}[prop]

        def set(self, prop, value):
            assert prop == "pos"
            self.pos = int(value)

        def grab(self):
            if self.pos >= n or (self.pos == fail_at and self.open_no <= bad_opens):
                return False
            self.pos += 1
            return True

        def retrieve(self):
            return True, self.pos - 1

        def release(self):
            pass

    return types.SimpleNamespace(VideoCapture=Cap, CAP_PROP_FPS="fps", CAP_PROP_FRAME_COUNT="count",
                                 CAP_PROP_POS_FRAMES="pos"), state


def read(monkeypatch, **kw):
    cv2, state = fake_cv2(**kw)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    got = []
    try:
        for t, frame, i, _ in pipeline.iter_frames("match.mp4", fps=5.0, wait_s=0.0):
            assert frame == i and t == pytest.approx(i / 10.0)
            got.append(i)
    finally:
        state["got"] = got
    return got, state


def test_every_second_frame_of_a_10_fps_video_at_5_a_second(monkeypatch):
    got, state = read(monkeypatch, n=200)
    assert got == list(range(0, 200, 2)) and state["opens"] == 1


def test_a_read_that_drops_partway_resumes_at_the_same_frame(monkeypatch):
    got, state = read(monkeypatch, n=200, fail_at=101, bad_opens=2)
    assert got == list(range(0, 200, 2)) and state["opens"] == 3


def test_a_video_that_cannot_be_read_to_its_end_raises(monkeypatch):
    cv2, state = fake_cv2(n=200, fail_at=101, bad_opens=99)
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    got = []
    with pytest.raises(pipeline.VideoReadError, match="stopped reading at 0.2 of 0.3 min"):
        for _, _, i, _ in pipeline.iter_frames("match.mp4", fps=5.0, wait_s=0.0):
            got.append(i)
    assert got[-1] == 100 and state["opens"] == 4  # the first open and 3 more


def test_a_frame_count_a_little_over_is_still_the_end(monkeypatch):
    got, state = read(monkeypatch, n=200, count=240)  # 4 s short: within the 5 s allowed
    assert got[-1] == 198 and state["opens"] == 1


def test_with_no_frame_count_it_reads_to_the_end(monkeypatch):
    got, state = read(monkeypatch, n=200, count=0)
    assert got[-1] == 198 and state["opens"] == 1
