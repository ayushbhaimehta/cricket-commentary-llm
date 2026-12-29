"""Contract v1.1: who was dismissed, runs completed on a wicket ball, and runs that were not boundaries.

The three regression cases are the real failures from the 2019 World Cup final clip (docs/ITERATION2.md).
"""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from commentary.eval.factcheck import check
from commentary.prompt import NON_STRIKER, render_event
from commentary.schema import Event
from commentary.serve.app import CommentaryService, create_app
from commentary.serve.backends import TemplateBackend
from commentary.template import template_line


def ev(outcome, wicket_type=None, batter="BA Stokes", **delivery):
    return {
        "match_context": {"batting_team": "England", "bowling_team": "New Zealand", "over": "49.5", "score": "239/8", "batter": batter, "bowler": "TA Boult"},
        "delivery": {"speed_kmh": None, "line": None, "length": "full", "shot": None, "outcome": outcome, "wicket_type": wicket_type, **delivery},
    }


# --- rendering: v1 events must render byte-identically (v1 training rows and the v1 test set keep their prompts)


@pytest.mark.parametrize(
    "extra",
    [{}, {"dismissed": None, "runs": None, "boundary": None}, {"dismissed": "BA Stokes", "runs": 0}, {"boundary": True}],
)
@pytest.mark.parametrize("outcome,wtype", [("4", None), ("6", None), ("wicket", "run out"), ("dot", None)])
def test_uninformative_v11_fields_render_like_v1(outcome, wtype, extra):
    assert render_event(ev(outcome, wtype, **extra)) == render_event(ev(outcome, wtype))


def test_render_non_striker_runs_and_overthrows():
    r = render_event(ev("wicket", "run out", dismissed="AU Rashid", runs=1))
    assert "Outcome: WICKET (run out), after 1 completed run" in r
    assert "Out: AU Rashid (the non-striker), not BA Stokes." in r
    r = render_event(ev("wicket", "run out", batter=None, dismissed=NON_STRIKER))
    assert "Out: the non-striker, not the batter on strike." in r
    assert "Outcome: 6 runs (NOT a boundary: run or overthrows)" in render_event(ev("6", boundary=False))
    assert "Outcome: 5 runs (NOT a boundary" in render_event(ev("5"))


# --- fact checker v3: the real-clip failures are caught, faithful lines pass

CLIP_FAILURES = [
    (ev("6", boundary=False), "Stokes swings hard at Boult's full delivery and manages to loft it over the boundary for a massive six.", "boundary:called_boundary_on_overthrows"),
    (ev("6", boundary=False), "Stokes swings hard at Boult's full delivery and manages to loft it over the boundary for a massive six.", "boundary:non_boundary_not_explained"),
    (ev("wicket", "run out", dismissed="AU Rashid", runs=1), "Boult delivers full, and Stokes is run out going for two.", "wicket:wrong_player_out"),
    (ev("wicket", "run out", dismissed="MA Wood", runs=1), "Boult delivers full, and Stokes is run out trying to push to long-on for two.", "wicket:dismissed_not_named"),
]


@pytest.mark.parametrize("event,text,code", CLIP_FAILURES)
def test_real_clip_failures_are_flagged(event, text, code):
    r = check(event, text)
    assert code in r.errors and not r.fact_ok


FAITHFUL = [
    (ev("6", boundary=False), "Stokes and Rashid scramble back for two, the throw deflects off Stokes' bat and runs away for four overthrows, six runs in all!"),
    (ev("4", boundary=False), "Pushed into the deep and they run hard, all run four as the fielder chases it down."),
    (ev("5"), "Clipped to midwicket for one, the shy at the stumps misses and goes for four overthrows, five runs."),
    (ev("wicket", "run out", dismissed="AU Rashid", runs=1), "Stokes drives to long-off, they take one but Rashid is run out going for the second!"),
    (ev("wicket", "run out", dismissed="AU Rashid"), "Stokes pushes it out to long-on and Rashid is run out at the other end."),
    (ev("wicket", "run out", batter=None, dismissed=NON_STRIKER), "Driven back past the bowler, a deflection onto the stumps and the non-striker is run out backing up!"),
]


@pytest.mark.parametrize("event,text", FAITHFUL)
def test_faithful_v11_lines_pass(event, text):
    r = check(event, text)
    assert r.fact_ok, r.errors


def test_v1_run_out_of_the_striker_is_unchanged():
    # no `dismissed`: the batter on strike is out, exactly as in contract v1
    assert check(ev("wicket", "run out"), "Stokes is run out by a direct hit!").fact_ok


# --- template fallback stays factual for every new case


@pytest.mark.parametrize(
    "event",
    [ev("5"), ev("7"), ev("4", boundary=False), ev("6", boundary=False), ev("wicket", "run out", dismissed="AU Rashid", runs=1),
     ev("wicket", "run out", batter=None, dismissed=NON_STRIKER), ev("wicket", "caught", dismissed="AU Rashid")],
)
def test_template_lines_pass_checker(event):
    line = template_line(event)
    assert check(event, line).fact_ok, (line, check(event, line).errors)


# --- schema


def test_schema_accepts_v11_fields_and_validates_runs():
    e = Event.model_validate(ev("wicket", "run out", dismissed="AU Rashid", runs=1, boundary=None))
    assert e.delivery.dismissed == "AU Rashid" and e.delivery.runs == 1
    with pytest.raises(ValidationError):
        Event.model_validate(ev("1", runs=9))


def test_api_accepts_v11_event_and_v1_event():
    with TestClient(create_app(CommentaryService(TemplateBackend()))) as c:
        r = c.post("/v1/commentary", json=ev("wicket", "run out", dismissed="AU Rashid", runs=1))
        assert r.status_code == 200 and "Rashid" in r.json()["text"]
        v1 = ev("1")
        r = c.post("/v1/commentary", json=v1)
        assert r.status_code == 200


# --- found in the iteration-2 teacher pilot (docs/ITERATION2.md): the teacher copied the non-striker
# example onto striker run-outs, and rejected correct "scramble for five" lines


@pytest.mark.parametrize(
    "line",
    [
        "Stokes pushes for a single, but the non-striker is run out after that one completed run!",
        "Stokes pushes for one, but the non-striker is then run out.",
        "Stokes drives and they run out the non-striker going for two.",
        # accepted by the first full teacher run, caught by the audit
        "The batter runs one, but the non-striker is unfortunately caught out by a run out!",
        "Stokes is attempting a run after the initial single, but the non-striker is caught in the run out.",
    ],
)
def test_striker_out_but_line_dismisses_the_non_striker(line):
    assert "wicket:wrong_player_out" in check(ev("wicket", "run out", runs=1), line).errors
    assert "wicket:wrong_player_out" in check(ev("wicket", "run out"), line).errors  # v1 event: striker out


@pytest.mark.parametrize(
    "line",
    [
        "Stokes is run out at the non-striker's end, a terrible mix-up!",
        "The non-striker sends him back and Stokes is run out!",
    ],
)
def test_striker_run_out_lines_that_mention_the_non_striker(line):
    assert check(ev("wicket", "run out"), line).errors == []


@pytest.mark.parametrize(
    "outcome,line",
    [
        ("5", "Stokes pushes to cover and they scramble for five runs!"),
        ("4", "Stokes nudges it and gets four runs from the running between the wickets."),
        ("6", "Stokes and Rashid sprint hard and complete six runs!"),
    ],
)
def test_running_explains_non_boundary_runs(outcome, line):
    assert check(ev(outcome, boundary=False), line).errors == []


# --- calibrated on the base / v1 hard-slice outputs: facts vs. what teacher targets must also say


@pytest.mark.parametrize(
    "outcome,line",
    [
        ("4", "Paudel edges a sharp cut to mid-wicket for four, no boundary, runs safely scored."),
        ("4", "Paudel takes a single, then another, then a third, and finally a fourth run."),
        ("5", "Sohail Ahmed hooks that delivery and manages to squeeze out five runs."),  # a 5 cannot be a boundary
    ],
)
def test_non_boundary_lines_that_state_the_fact(outcome, line):
    assert check(ev(outcome, boundary=False), line).errors == []


def test_four_that_sounds_like_a_boundary_is_still_an_error():
    assert "boundary:non_boundary_not_explained" in check(ev("4", boundary=False), "Taylor pulls and finds the gap for four runs.").errors


def test_teacher_targets_must_say_how_the_runs_came():
    from commentary.eval.factcheck import missing_explicit_outcome

    assert missing_explicit_outcome("5", "Sohail Ahmed squeezes out five runs.") == "boundary:non_boundary_not_explained"
    assert missing_explicit_outcome("4", "For four, not a boundary.", boundary=False) == "boundary:non_boundary_not_explained"
    assert missing_explicit_outcome("4", "They scramble for four from the overthrows.", boundary=False) is None
    assert missing_explicit_outcome("4", "Driven through the covers for four.") is None  # an ordinary boundary four
