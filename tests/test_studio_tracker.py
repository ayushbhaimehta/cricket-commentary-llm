"""Ball detection from scoreboard readings. Each scenario is a board behaviour seen on the two real clips."""

import pytest

from commentary.schema import Event
from commentary.studio.scoreboard import Reading
from commentary.studio.tracker import BallTracker, State, classify, late_piece

DT = 0.25  # 4 readings a second, as the Studio samples


def board(runs=None, wkts=None, balls=None, **kw):
    return dict(runs=runs, wickets=wkts, balls=balls, **kw)


def run(segments, tracker=None):
    """segments: (seconds, reading fields) held for that long. Returns (tracker, events)."""
    tr = tracker or BallTracker()
    t, out = getattr(tr, "_test_t", 0.0), []
    for dur, fields in segments:
        end = t + dur
        while t < end - 1e-9:
            out += tr.update(Reading(t=t, **fields))
            t += DT
    tr._test_t = t
    return tr, out


@pytest.mark.parametrize(
    "before,after,want",
    [
        (State(138, 7, 108), State(138, 7, 109), ("dot", True, None, False)),
        (State(138, 7, 108), State(144, 7, 109), ("6", True, None, False)),
        (State(239, 8, 298), State(240, 9, 299), ("wicket", True, 1, False)),
        (State(100, 2, 60), State(101, 2, 60), ("wide", False, None, True)),
        (State(100, 2, 60), State(103, 2, 60), ("no-ball", False, None, True)),
        (State(100, 2, 60), State(100, 2, 62), None),  # two balls: not one event
        (State(100, 2, 60), State(99, 2, 61), None),
        (State(100, 2, 60), State(100, 2, 60), None),
    ],
)
def test_classify(before, after, want):
    assert classify(before, after) == want


def test_late_piece():
    assert late_piece(State(240, 8, 299), State(240, 9, 299))  # a run-out decision
    assert late_piece(State(235, 8, 298), State(239, 8, 298))  # overthrows signalled later
    assert not late_piece(State(235, 8, 298), State(236, 8, 298))  # +1 without a ball is a wide
    assert not late_piece(State(235, 8, 298), State(239, 8, 299))


def test_dot_ball_with_context():
    _, ev = run([(3, board(138, 7, 108, striker="Gunarathne", bowler="Henriques")), (3, board(138, 7, 109))])
    assert len(ev) == 1
    e = ev[0]
    assert (e.kind, e.outcome, e.over, e.before.score, e.striker, e.bowler) == ("ball", "dot", "18.1", "138/7", "Gunarathne", "Henriques")


def test_six_counted_up_while_the_speed_covers_the_over_count():
    # Channel 9: SPEED replaces OVERS for a few seconds; the score counts up 139, 141, 144
    _, ev = run([
        (3, board(138, 7, 108)),
        (2, board(138, 7, None, speed=125.5)),
        (0.5, board(139, 7, None, speed=125.5)),
        (0.5, board(141, 7, None, speed=125.5)),
        (1.0, board(144, 7, None, speed=125.5)),
        (3, board(144, 7, 109)),
    ])
    assert [(e.kind, e.outcome, e.speed) for e in ev] == [("ball", "6", 125.5)]


def test_wide_is_called_after_the_over_count_stays_put():
    tr, ev = run([(3, board(100, 2, 60)), (8, board(101, 2, 60))])
    assert [(e.outcome, e.legal, e.inferred, e.over) for e in ev] == [("wide", False, True, "10.1")]
    # the next delivery, long after: a legal ball, still ball 10.1
    _, ev = run([(10, board(101, 2, 60)), (3, board(101, 2, 61))], tr)
    assert [(e.kind, e.outcome, e.over) for e in ev] == [("ball", "dot", "10.1")]


def test_over_count_arriving_just_after_a_called_wide_corrects_it():
    tr, ev = run([(3, board(100, 2, 60)), (7, board(101, 2, 60)), (2, board(101, 2, 61))])
    assert [(e.kind, e.outcome) for e in ev] == [("ball", "wide"), ("correction", "1")]
    assert ev[0].id == ev[1].id


def test_overthrows_signalled_later_make_a_six_that_is_not_a_boundary():
    # World Cup final 2019, 49.4: 2 run, the 4 overthrows reach the board ~30 s later
    _, ev = run([(3, board(233, 8, 297)), (3, board(235, 8, 298)), (25, board(235, 8, 298)), (3, board(239, 8, 298))])
    assert [(e.kind, e.outcome) for e in ev] == [("ball", "2"), ("correction", "6")]
    assert ev[1].boundary is False and ev[1].before.score == "233/8"
    assert ev[1].to_event("England", "New Zealand")["delivery"]["boundary"] is False


def test_run_out_given_later_corrects_the_single():
    _, ev = run([(3, board(239, 8, 298)), (3, board(240, 8, 299)), (25, board(240, 8, 299)), (3, board(240, 9, 299))])
    assert [(e.kind, e.outcome, e.runs) for e in ev] == [("ball", "1", None), ("correction", "wicket", 1)]


def test_a_wicket_seconds_before_the_over_count_is_the_next_ball():
    # India v Bangladesh 2016, 19.3 and 19.4: the four, 50 s later the wicket, and only 5 s after that the over count
    _, ev = run([(3, board(141, 6, 116)), (50, board(145, 6, 117)), (5, board(145, 7, 117)), (4, board(145, 7, 118)), (30, board(145, 7, 118)), (3, board(145, 8, 119))])
    assert [(e.kind, e.over, e.outcome) for e in ev] == [
        ("ball", "19.3", "4"), ("correction", "19.3", "wicket"), ("correction", "19.3", "4"), ("ball", "19.4", "wicket"), ("ball", "19.5", "wicket")]
    assert ev[3].t_change == 53.0 and ev[3].before == State(145, 6, 117) and ev[2].id == ev[0].id
    assert ev[2].t == ev[0].t < ev[3].t  # the four keeps its place on the clock


def test_a_dot_well_after_a_late_run_out_leaves_the_run_out_alone():
    _, ev = run([(3, board(239, 8, 298)), (28, board(240, 8, 299)), (30, board(240, 9, 299)), (3, board(240, 9, 300))])
    assert [(e.kind, e.outcome) for e in ev] == [("ball", "1"), ("correction", "wicket"), ("ball", "dot")]


def test_wicket_shown_under_the_speed_graphic_is_the_next_ball_not_a_correction():
    # AUS v SL 19.1: the 8th wicket shows while SPEED covers the over count, seconds after 18.6 was sent
    _, ev = run([
        (3, board(156, 7, 113, striker="Gunarathne", bowler="Henriques")),
        (3, board(160, 7, 114)),
        (1.5, board(160, 7, None, speed=112.8)),
        (2, board(160, 8, None, speed=112.8)),
        (3, board(160, 8, 115)),
    ])
    assert [(e.kind, e.outcome, e.over) for e in ev] == [("ball", "4", "18.6"), ("ball", "wicket", "19.1")]
    assert ev[1].speed == 112.8


def test_a_graphic_read_as_a_lower_over_count_is_ignored():
    # World Cup 2019: an overlay read as "4" in the overs box for 14 s
    _, ev = run([(3, board(233, 8, 297)), (10, board(233, 8, 24)), (3, board(233, 8, 297)), (3, board(239, 8, 298))])
    assert [(e.kind, e.outcome) for e in ev] == [("ball", "6")]


def test_a_highlights_cut_resyncs_without_inventing_a_ball():
    _, ev = run([(3, board(100, 2, 60)), (5, board(120, 3, 70)), (3, board(124, 3, 71))])
    assert [(e.kind, e.outcome) for e in ev] == [("resync", None), ("ball", "4")]


def test_four_with_a_late_over_count_is_one_legal_ball():
    _, ev = run([(3, board(172, 8, 119)), (10, board(176, 8, 119)), (3, board(176, 8, 120)), (3, board(176, 8, 120))])
    assert [(e.kind, e.outcome, e.legal, e.inferred) for e in ev] == [("ball", "4", True, True)]


def test_no_extra_is_called_while_the_board_is_off_screen():
    _, ev = run([(3, board(172, 8, 119)), (1, board(174, 8, 119)), (12, board())])
    assert ev == []


def test_manual_call_uses_the_board_as_it_stands():
    tr, _ = run([(3, board(138, 7, 108, striker="Gunarathne", bowler="Henriques"))])
    e = tr.manual("4", t=10.0)
    assert (e.over, e.before.score, e.striker, e.bowler, e.outcome) == ("18.1", "138/7", "Gunarathne", "Henriques", "4")


def test_events_validate_against_the_contract():
    _, ev = run([(3, board(239, 8, 298, striker="Stokes")), (3, board(240, 8, 299)), (25, board(240, 8, 299)), (3, board(240, 9, 299))])
    for e in ev:
        Event.model_validate(e.to_event("England", "New Zealand"))
    assert ev[-1].to_event("", "")["match_context"]["batting_team"] == "Batting side"
