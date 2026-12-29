"""The delivery finder's run rules on measured views (no video, no OpenCV): what starts, carries and ends a delivery.

The views are shaped like the 2022 broadcasts', measured frame by frame: the bowler's-end camera with the pitch up
the middle, the zoom onto the batter, and then the fielding cameras. At sunlit Trent Bridge their grass passes for
pitch, after a cut that changes the colours less than a hard cut does (balls 0.2 and 2.4), or with no cut at all
while the camera follows the ball (10.4); Lord's high camera even looks like the wide view.
"""

from commentary.studio.views import CAP_S, QUIET_S, DeliveryFinder, View

DT = 0.24


def view(t: float, kind: str, cut: float = 0.0) -> View:
    return {
        "wide": View(t, grass=0.50, centre=0.48, sides=0.10, low=0.28, cut=cut),
        "zoom": View(t, grass=0.40, centre=0.20, sides=0.08, low=0.30, cut=cut),
        "field": View(t, grass=0.60, centre=0.25, sides=0.15, low=0.35, cut=cut),  # sunlit fielding camera
        "pan": View(t, grass=0.65, centre=0.12, sides=0.05, low=0.16, cut=cut),  # following the ball
        "high": View(t, grass=0.70, centre=0.20, sides=0.03, low=0.10, cut=cut),  # Lord's high camera
        "side": View(t, grass=0.52, centre=0.16, sides=0.04, low=0.16, cut=cut),  # side camera: a weak strip
        "zoomout": View(t, grass=0.67, centre=0.29, sides=0.03, low=0.21, cut=cut),  # following the ball, zoomed out
        "batter": View(t, grass=0.34, centre=0.18, sides=0.17, low=0.29, cut=cut),  # the batter fills the frame
        "crowd": View(t, grass=0.00, centre=0.00, sides=0.00, low=0.00, cut=cut),
    }[kind]


def play(finder: DeliveryFinder, segments: list[tuple[int, str, float]], t: float = 0.0):
    """segments: (frames, kind, cut on the first frame)."""
    for n, kind, cut in segments:
        for k in range(n):
            finder.feed(view(t, kind, cut if k == 0 else 0.0))
            t += DT
    finder.flush()
    return finder.deliveries


def test_a_delivery_runs_from_the_wide_view_through_the_zoom_and_ends_at_a_hard_cut():
    (d,) = play(DeliveryFinder(buffer=False), [(4, "crowd", 0.0), (6, "wide", 0.6), (3, "zoom", 0.11), (5, "crowd", 0.9)])
    assert (round(d.t_start, 2), round(d.t_end, 2)) == (round(4 * DT, 2), round(12 * DT, 2))
    assert 10 * DT - 1e-6 <= d.t_shot <= 12 * DT + 1e-6  # in the zoom


def test_too_short_or_never_wide_is_not_a_delivery():
    assert play(DeliveryFinder(buffer=False), [(3, "wide", 0.6), (2, "crowd", 0.9)]) == []  # 0.48 s
    assert play(DeliveryFinder(buffer=False), [(10, "zoom", 0.6), (2, "crowd", 0.9)]) == []


def _times(segments, start=0.0):
    """Start time of each segment, added up frame by frame as play() does."""
    out, t = [], start
    for n, _, _ in segments:
        out.append(t)
        for _ in range(n):
            t += DT
    return out


def test_on_a_sunlit_ground_the_cut_to_the_fielders_ends_the_delivery():
    segs = [(4, "crowd", 0.0), (6, "wide", 0.6), (3, "zoom", 0.11), (8, "field", 0.19), (4, "field", 0.26),
            (5, "crowd", 0.9)]
    t = _times(segs)
    assert view(0, "field").pitchy and not view(0, "field").wide and view(0, "field").low > view(0, "zoom").low
    (d,) = play(DeliveryFinder(buffer=False), segs)
    assert d.t_start == t[1] and abs(d.t_end - (t[3] - DT)) < 1e-6  # the last zoom frame
    assert t[2] <= d.t_shot < t[3]  # not the fielding camera, though it shows more "pitch"


def test_a_fielding_camera_that_looks_like_the_wide_view_is_not_a_delivery():
    segs = [(6, "wide", 0.6), (2, "zoom", 0.11), (8, "high", 0.2), (4, "crowd", 0.9),
            (6, "wide", 0.6), (2, "zoom", 0.11), (4, "crowd", 0.9)]
    t = _times(segs)
    assert view(0, "high").wide
    first, second = play(DeliveryFinder(buffer=False), segs)
    assert abs(first.t_end - (t[2] - DT)) < 1e-6 and t[1] <= first.t_shot < t[2]
    assert second.t_start == t[4]


def test_a_camera_following_the_ball_without_a_cut_ends_the_delivery_soon_after_the_wide_view():
    segs = [(4, "crowd", 0.0), (6, "wide", 0.6), (2, "zoom", 0.11), (16, "pan", 0.03), (4, "crowd", 0.9)]
    t = _times(segs)
    (d,) = play(DeliveryFinder(buffer=False), segs)
    last_wide = t[2] - DT
    assert last_wide + CAP_S - DT < d.t_end <= last_wide + CAP_S
    assert t[2] <= d.t_shot < t[3]


def test_with_both_rules_off_it_is_the_finder_that_ran_into_the_fielders():
    segs = [(4, "crowd", 0.0), (6, "wide", 0.6), (3, "zoom", 0.11), (8, "field", 0.19), (4, "field", 0.26),
            (5, "crowd", 0.9)]
    t = _times(segs)
    (d,) = play(DeliveryFinder(buffer=False, soft_cut=None, cap_s=None), segs)
    assert abs(d.t_end - (t[5] - DT)) < 1e-6 and t[3] <= d.t_shot < t[5]


def test_after_the_quiet_spell_a_new_delivery_can_start_without_the_picture_leaving_the_pitch():
    n_field = int((QUIET_S + 1) / DT)
    segs = [(6, "wide", 0.6), (2, "zoom", 0.11), (n_field, "field", 0.2), (6, "wide", 0.2), (2, "zoom", 0.11),
            (4, "crowd", 0.9)]
    t = _times(segs)
    first, second = play(DeliveryFinder(buffer=False), segs)
    assert second.t_start == t[3]


def test_a_side_camera_before_the_bowlers_end_is_part_of_the_delivery_not_one_of_its_own():
    # T20 9.6: the side camera shows a weak strip (wide by the colours), dips once, then cuts (0.16) to the bowler's end
    segs = [(3, "crowd", 0.0), (4, "side", 0.9), (1, "zoom", 0.0), (3, "side", 0.0), (4, "wide", 0.16),
            (3, "zoom", 0.02), (3, "batter", 0.01), (4, "crowd", 0.9)]
    t = _times(segs)
    (d,) = play(DeliveryFinder(buffer=False), segs)
    assert d.t_start == t[1] and t[5] <= d.t_shot < t[6]
    # without the hand-over, the cut to the bowler's end ended the side camera's run, which then blocked the delivery
    (bogus,) = play(DeliveryFinder(buffer=False, handover=None), segs)
    assert bogus.t_end < t[4]


def test_the_camera_pulling_back_after_zooming_onto_the_batter_is_not_a_delivery():
    # T20 8.2: the zoom takes the pitch out of the picture (the run ends), then the same camera pulls back, no cut
    segs = [(3, "crowd", 0.0), (7, "wide", 0.9), (2, "zoom", 0.04), (3, "batter", 0.02), (12, "zoomout", 0.07),
            (4, "crowd", 0.9)]
    t = _times(segs)
    (d,) = play(DeliveryFinder(buffer=False), segs)
    assert d.t_start == t[1] and d.t_end < t[3]
    late, pulled_back = play(DeliveryFinder(buffer=False, pullback_s=None), segs)
    assert pulled_back.t_start == t[4]  # paired with the ball instead of the delivery: the shot 1 s late


def test_after_zooming_onto_the_batter_a_hard_cut_to_the_next_ball_still_starts_a_delivery():
    segs = [(7, "wide", 0.9), (2, "zoom", 0.04), (2, "batter", 0.02), (7, "wide", 0.9), (2, "zoom", 0.04),
            (3, "crowd", 0.9)]
    t = _times(segs)
    first, second = play(DeliveryFinder(buffer=False), segs)
    assert second.t_start == t[3]


def test_after_a_delivery_that_ends_on_a_hard_cut_the_next_one_can_start_at_once():
    # highlights: a hard cut from the batter to a close-up, then straight to the next ball's run-up
    segs = [(7, "wide", 0.9), (2, "zoom", 0.04), (3, "crowd", 0.9), (7, "wide", 0.9), (2, "zoom", 0.04),
            (3, "crowd", 0.9)]
    t = _times(segs)
    first, second = play(DeliveryFinder(buffer=False), segs)
    assert second.t_start == t[3]


def test_the_shot_is_the_deepest_zoom_soon_after_the_wide_view_not_a_pan_over_sunlit_outfield():
    # T20 6.6: no cut, and 1.7 s after the wide view the camera pans over outfield that reads as a deeper zoom
    segs = [(3, "crowd", 0.0), (6, "wide", 0.9), (6, "zoom", 0.02), (3, "field", 0.07), (4, "crowd", 0.9)]
    t = _times(segs)
    (d,) = play(DeliveryFinder(buffer=False), segs)
    assert t[2] <= d.t_shot < t[3]
    (late,) = play(DeliveryFinder(buffer=False, shot_within=None), segs)
    assert late.t_shot >= t[3]
