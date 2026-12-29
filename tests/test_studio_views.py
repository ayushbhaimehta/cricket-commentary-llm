"""Delivery finder on synthetic broadcast frames, in the colours measured on the two real clips.

Night (Channel 9 2017, under lights): pale pitch, H 14 S 24 V 200 on grass H 53 S 65 V 129.
Day (Lord's 2019): straw pitch, H 27 S 97 V 187 on grass H 38 S 130 V 166 (close in hue: the hard case).
Sun (Trent Bridge 2022): pitch H 12 S 84 V 184 on grass H 36 S 91 V 130, nearly as saturated as the dry grass but
much brighter (the paler-only rule missed it, and timed 115 of that match's 252 balls).
"""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from commentary.studio.views import AFTER_CROP, SHOT_CROP, DeliveryFinder, FramePlan, measure  # noqa: E402

PALETTES = {
    "night": {"grass": (53, 65, 129), "pitch": (14, 24, 200)},
    "day": {"grass": (38, 130, 166), "pitch": (27, 97, 187)},
    "sun": {"grass": (36, 91, 130), "pitch": (12, 84, 184)},
}
W, H = 1280, 720
DT = 0.25


def bgr(hsv):
    return cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()


def frame(kind, palette="night", seed=0):
    p = PALETTES[palette]
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = bgr(p["grass"])
    if kind == "wide":  # behind the bowler: pitch strip up the middle
        img[int(0.25 * H):int(0.82 * H), int(0.43 * W):int(0.57 * W)] = bgr(p["pitch"])
        img[int(0.35 * H):int(0.45 * H), int(0.48 * W):int(0.52 * W)] = (40, 40, 160)  # the batter
    elif kind == "zoom":  # on the batter: pitch fills the lower half
        img[int(0.45 * H):int(0.82 * H), int(0.05 * W):int(0.95 * W)] = bgr(p["pitch"])
        img[int(0.2 * H):int(0.7 * H), int(0.42 * W):int(0.58 * W)] = (40, 40, 160)
    elif kind == "field":  # fielding camera: grass and a boundary rope
        cv2.line(img, (0, int(0.6 * H)), (W, int(0.4 * H)), (240, 240, 240), 6)
    elif kind == "crowd":
        img[:] = rng.integers(20, 120, (H, W, 3), dtype=np.uint8)
    img[int(0.86 * H):] = (90, 40, 10)  # score bar
    return img


def play(finder, segments, t0=0.0, dt=DT):
    t, seen = t0, []
    for dur, kind, palette in segments:
        end = t + dur
        while t < end - 1e-9:
            d = finder.update(t, frame(kind, palette, seed=int(t * 4)))
            if d:
                seen.append(d)
            t += dt
    return t, seen


@pytest.mark.parametrize("palette", ["night", "day", "sun"])
def test_views_are_told_apart(palette):
    v = {k: measure(frame(k, palette), 0.0)[0] for k in ("wide", "zoom", "field", "crowd")}
    assert v["wide"].wide and v["wide"].pitchy
    assert not v["zoom"].wide and v["zoom"].pitchy and v["zoom"].low > 0.35
    assert not v["field"].wide and not v["field"].pitchy
    assert not v["crowd"].wide and not v["crowd"].pitchy


@pytest.mark.parametrize("palette", ["night", "day", "sun"])
def test_two_deliveries_through_zoom_and_cuts(palette):
    f = DeliveryFinder()
    t, seen = play(f, [(2, "crowd", palette), (2.5, "wide", palette), (0.5, "zoom", palette), (4, "field", palette),
                       (3, "crowd", palette), (2, "wide", palette), (0.5, "zoom", palette), (3, "field", palette)])
    assert len(seen) == 2 == len(f.deliveries)
    a, b = seen
    assert a.t_start == pytest.approx(2.0) and 4.5 <= a.t_shot < 5.0 and a.t_end == pytest.approx(4.75)
    assert 14.0 <= b.t_shot < 14.5
    # the board changes a few seconds after each ball; each delivery is used once
    assert f.for_ball(8.0) is a
    assert f.for_ball(15.0, after=a.t_end) is b
    assert f.for_ball(15.0, after=b.t_end) is None


def test_a_slow_feed_still_splits_deliveries():
    # a background browser tab sends about a frame a second: one frame of the field between two balls is a cut
    f = DeliveryFinder()
    _, seen = play(f, [(3, "wide", "night"), (1, "field", "night"), (3, "wide", "night"), (3, "field", "night")], dt=1.0)
    assert [(d.t_start, d.t_end) for d in seen] == [(0.0, 2.0), (4.0, 6.0)]


def test_a_glimpse_of_the_pitch_is_not_a_delivery():
    f = DeliveryFinder()
    _, seen = play(f, [(2, "field", "night"), (0.5, "wide", "night"), (2, "field", "night")])
    assert seen == [] and f.flush() is None


def test_open_run_is_closed_at_the_end_of_a_clip():
    f = DeliveryFinder()
    play(f, [(1, "crowd", "day"), (2, "wide", "day")])
    d = f.flush()
    assert d is not None and d.t_start == pytest.approx(1.0)


def test_frame_plan_and_grab():
    f = DeliveryFinder()
    _, seen = play(f, [(2, "crowd", "night"), (2.5, "wide", "night"), (0.5, "zoom", "night"), (8, "field", "night")])
    d = seen[0]
    plan = FramePlan()
    assert len(plan.times(d, "6", 9.0)) == 5
    wicket = plan.times(d, "wicket", 12.0)
    assert len(wicket) == 7 and wicket[-1] == (12.0 - 0.75, AFTER_CROP)
    assert plan.times(d, "wicket", d.t_end + 2.0) == plan.times(d, "6", 0.0)  # board too quick: nothing extra
    frames = f.grab(plan.times(d, "4", 9.0))
    assert [round(t, 2) for t, _ in frames] == [4.5, 4.75, 5.0, 5.75, 7.25]  # deepest zoom at 4.75
    shot = cv2.imdecode(np.frombuffer(frames[1][1], np.uint8), cv2.IMREAD_COLOR)
    after = cv2.imdecode(np.frombuffer(frames[3][1], np.uint8), cv2.IMREAD_COLOR)
    # shot frames keep the middle 60% (768 px stored -> 460 px), the rest drop only logo and score bar
    assert shot.shape[1] == round((SHOT_CROP[2] - SHOT_CROP[0]) * 768) and after.shape[1] == 512


def test_the_buffer_forgets_old_frames():
    f = DeliveryFinder(keep=5.0)
    play(f, [(12, "field", "night")])
    assert f.ring[0][0] >= 12 - 5.0 - DT and f.latest_t() == pytest.approx(11.75)
