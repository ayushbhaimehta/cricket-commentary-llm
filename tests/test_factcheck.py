import pytest

from commentary.eval.factcheck import check


def ev(outcome, wicket_type=None, speed=None):
    return {
        "match_context": {"batting_team": "India", "bowling_team": "Australia", "over": "12.3", "score": "98/3", "batter": "V Kohli", "bowler": "MA Starc"},
        "delivery": {"speed_kmh": speed, "line": None, "length": None, "shot": None, "outcome": outcome, "wicket_type": wicket_type},
    }


CONSISTENT = [
    ("dot", None, "Starc angles it across, Kohli leaves well alone. Dot ball."),
    ("dot", None, "Kohli looks for a single but is sent back. No run."),
    ("dot", None, "Big appeal for lbw, turned down, and no run off the ball."),
    ("dot", None, "Beaten outside off! Starc is all over him."),
    ("dot", None, "Driven hard but the fielder stops it inside the ring, no run."),
    ("1", None, "Worked off the pads for a single, keeps the strike rotating."),
    ("1", None, "Kohli nudges it to midwicket and takes one."),
    ("2", None, "Punched into the gap and they come back for two."),
    ("2", None, "Wanted three but settles for a couple."),
    ("3", None, "Driven through cover, the fielder cuts it off just short of the rope and they run three."),
    ("4", None, "FOUR! Cracking cover drive, races away to the boundary."),
    ("4", None, "Inside edge races away to fine leg for four."),
    ("4", None, "Short and pulled, that hits the fence in a hurry."),
    ("6", None, "SIX! Kohli launches it over long-on and into the stands."),
    ("6", None, "That is massive, clears the boundary with ease. Maximum!"),
    ("wicket", "bowled", "Bowled him! Starc rattles the off stump, Kohli has to go."),
    ("wicket", "caught", "Edged and taken at slip! Kohli departs."),
    ("wicket", "caught", "Holes out to long-on, he picks out the fielder perfectly."),
    ("wicket", "lbw", "Trapped in front! Plumb lbw, the finger goes up."),
    ("wicket", "run out", "Direct hit and he's run out by a yard!"),
    ("wicket", "stumped", "Down the track, misses, and the keeper whips off the bails. Stumped!"),
    ("wide", None, "Sprayed down the leg side, the umpire signals a wide."),
    ("no-ball", None, "Starc oversteps, no-ball, and that means a free hit."),
    # regressions found by reading real model outputs (2026-12-04)
    ("6", None, "Kohli hits a six over the boundary! India now 104/3."),
    ("2", None, "Kohli punches it into the gap, taking two runs from Starc."),
    ("3", None, "Kohli sprints hard for three runs off the full delivery."),
    ("1", None, "Kohli drives for 1, India now 99/3."),
    ("dot", None, "Kohli defends, resulting in a single dot ball."),
    ("4", None, "No ball tracking here, but Kohli finds the rope for four."),
    ("wicket", "caught", "Starc gets the wicket, catching Kohli at mid-on."),
    ("wicket", "stumped", "The keeper is quick, a sharp stumping and Kohli is gone."),
    ("wicket", "bowled", "Starc fires it through the gate, bowling Kohli!"),
]

INCONSISTENT = [
    ("dot", None, "Kohli drives through cover for four.", "boundary:invented_four"),
    ("dot", None, "Pushed to point and they scamper a quick single.", "runs:claimed_runs_on_dot"),
    ("1", None, "Kohli flicks it away for two.", "runs:single_not_mentioned"),
    ("2", None, "Clipped away, and that's FOUR!", "boundary:invented_four"),
    ("4", None, "Huge hit, SIX!", "boundary:four_not_mentioned"),
    ("6", None, "Driven down the ground for four.", "boundary:six_not_mentioned"),
    ("wicket", "bowled", "Kohli defends solidly.", "wicket:dismissal_not_mentioned"),
    ("wicket", "caught", "Plumb lbw, Kohli has to go!", "wicket:wrong_type_lbw"),
    ("1", None, "Edged and caught at slip! Kohli departs.", "wicket:invented_dismissal"),
    ("wide", None, "Kohli leaves it, dot ball.", "runs:wide_not_mentioned"),
    ("no-ball", None, "Full and straight, Kohli digs it out.", "runs:noball_not_mentioned"),
    ("3", None, "India stay on 98 for 3 as Kohli blocks it.", "runs:three_not_mentioned"),
    ("2", None, "Kohli needs 12 runs off 6 balls and blocks this one.", "runs:two_not_mentioned"),
    ("4", None, "Kohli lofts it over the boundary, what a hit!", "boundary:called_six_on_four"),
    ("1", None, "Kohli punches a soft boundary to mid-wicket for one run.", "boundary:invented_four"),
]


@pytest.mark.parametrize("outcome,wtype,text", CONSISTENT)
def test_consistent_lines_pass(outcome, wtype, text):
    r = check(ev(outcome, wtype), text)
    assert r.fact_ok, r.errors


@pytest.mark.parametrize("outcome,wtype,text,code", INCONSISTENT)
def test_inconsistent_lines_flagged(outcome, wtype, text, code):
    r = check(ev(outcome, wtype), text)
    assert not r.fact_ok
    assert code in r.errors, r.errors


def test_speed_details():
    assert "detail:speed_invented" in check(ev("dot"), "A 145 km/h thunderbolt, beaten! Dot ball.").errors
    assert check(ev("dot", speed=144.6), "A 145 km/h thunderbolt, beaten! Dot ball.").detail_ok
    assert "detail:speed_mismatch" in check(ev("dot", speed=120.0), "145kph, beaten! Dot ball.").errors


def test_line_description_wide_outside_off_is_not_a_wide_call():
    assert check(ev("dot"), "Wide outside off, Kohli shoulders arms. No run.").fact_ok


def test_empty_output_is_an_error():
    assert not check(ev("4"), "").fact_ok


@pytest.mark.parametrize(
    "outcome,text,error",
    [
        ("dot", "Starc angles it across and Kohli lets it go.", "runs:dot_not_mentioned"),
        ("4", "Kohli drives it through the covers to the boundary.", "boundary:four_not_mentioned"),
        ("6", "Kohli launches it cleanly over the ropes into the stands.", "boundary:six_not_mentioned"),
        ("4", "Kohli leans into the drive and it races away for four.", None),
    ],
)
def test_distillation_targets_name_the_outcome(outcome, text, error):
    from commentary.distill.run_distill import evaluate

    _, errors = evaluate(ev(outcome), text)
    assert errors == ([error] if error else [])


# --- added 2026-12-05 after iteration 2: "a wide outside off" used as a noun, and ordinal run counts for 3s


@pytest.mark.parametrize(
    "outcome,line",
    [
        ("dot", "A wide outside off, and the batter manages to see that one through for a dot ball."),  # cricket-vision report
        ("4", "Starc bowls a wide outside off, but Kohli manages to find the boundary for four."),  # v1, v2 and teacher outputs
        ("dot", "A wide outside off from Starc and Kohli lets it go, a dot ball."),
        ("1", "Another wide outside off stump, and Kohli steers it for a single."),
    ],
)
def test_wide_line_used_as_a_noun_reads_as_the_extra(outcome, line):
    assert "runs:reads_as_wide" in check(ev(outcome), line).errors


@pytest.mark.parametrize(
    "outcome,line",
    [
        ("dot", "A wide outside off delivery from Starc, left alone. Dot ball."),
        ("dot", "Starc goes wide outside off and Kohli leaves it. Dot ball."),
        ("dot", "A wide outside off stump delivery, and Kohli shoulders arms. Dot ball."),
        ("4", "Starc bowls a wide outside off ball and Kohli cuts it to the boundary for four."),
        ("dot", "Starc bowls a wide delivery outside off, resulting in no run scored."),
        ("wide", "A wide outside off, the umpire stretches his arms."),
    ],
)
def test_wide_line_as_a_description_passes(outcome, line):
    assert "runs:reads_as_wide" not in check(ev(outcome), line).errors
    assert check(ev(outcome), line).fact_ok, check(ev(outcome), line).errors


@pytest.mark.parametrize(
    "line",
    [
        "Taylor takes a single, then another, and finally a third, running hard off the good length delivery.",  # v2 T4 output
        "Kohli takes a quick single, then another, and then a third off the short ball.",
    ],
)
def test_ordinal_third_counts_as_three_runs(line):
    assert check(ev("3"), line).errors == []


@pytest.mark.parametrize(
    "line",
    [
        "Kohli takes a single, then another, then a third, and finally a fourth run.",  # counts past three
        "Kohli glides it down to third man and they run hard.",  # a fielding position, not a count
    ],
)
def test_ordinal_third_does_not_hide_a_wrong_count(line):
    assert "runs:three_not_mentioned" in check(ev("3"), line).errors
