"""Contract v1.1 data path: Cricsheet parsing of who was out / overthrows, and teacher-recipe compatibility."""

import json

from commentary.data.augment_v11 import is_hard, v11_fields
from commentary.data.cricsheet import RawDelivery, classify, classify_v11, iter_match
from commentary.distill.run_distill import TEACHER, same_teacher
from commentary.prompt import NON_STRIKER


def ball(batter=0, extras=None, wickets=None, non_boundary=False, batter_name="A Striker"):
    runs = {"batter": batter, "extras": sum((extras or {}).values()), "total": batter + sum((extras or {}).values())}
    if non_boundary:
        runs["non_boundary"] = True
    d = {"batter": batter_name, "bowler": "B Bowler", "non_striker": "C Partner", "runs": runs}
    if extras:
        d["extras"] = extras
    if wickets:
        d["wickets"] = wickets
    return d


def test_classify_v11_non_striker_run_out_after_a_run():
    d = ball(1, wickets=[{"kind": "run out", "player_out": "C Partner"}])
    assert classify_v11(d) == ("wicket", "run out", None, {"dismissed": "C Partner", "runs": 1})


def test_classify_v11_overthrows_and_all_run_balls_are_kept():
    assert classify_v11(ball(5)) == ("5", None, None, {"boundary": False})
    assert classify_v11(ball(4, non_boundary=True)) == ("4", None, None, {"boundary": False})
    assert classify_v11(ball(6, non_boundary=True)) == ("6", None, None, {"boundary": False})
    # v1 still drops them
    assert classify(ball(5))[2] == "unusual_runs" and classify(ball(4, non_boundary=True))[2] == "non_boundary"


def test_classify_v11_leaves_ordinary_balls_and_extras_alone():
    assert classify_v11(ball(4)) == ("4", None, None, {})
    assert classify_v11(ball(0, extras={"wides": 1})) == ("wide", None, None, {})
    # a stumping off a wide: who is out is recorded, runs off the bat are not (not a clean ball)
    d = ball(0, extras={"wides": 1}, wickets=[{"kind": "stumped", "player_out": "A Striker"}])
    assert classify_v11(d) == ("wicket", "stumped", None, {"dismissed": "A Striker", "runs": None})


def test_iter_match_default_is_v1_and_v11_adds_fields(tmp_path):
    match = {
        "info": {"teams": ["X", "Y"], "match_type": "T20", "gender": "male", "season": "2020", "dates": ["2020-01-01"]},
        "innings": [{"team": "X", "overs": [{"over": 0, "deliveries": [
            ball(5),
            ball(1, wickets=[{"kind": "run out", "player_out": "C Partner"}]),
        ]}]}],
    }
    path = tmp_path / "123.json"
    path.write_text(json.dumps(match), encoding="utf-8")
    v1 = list(iter_match(path, "t20"))
    assert v1[0] == (None, "unusual_runs")
    assert v1[1][0].dismissed is None and v1[1][0].runs is None
    v11 = [raw for raw, _ in iter_match(path, "t20", v11=True)]
    assert (v11[0].outcome, v11[0].boundary) == ("5", False)
    assert (v11[1].dismissed, v11[1].runs) == ("C Partner", 1)
    assert v11[1].score == "5/0"


def raw(**kw):
    base = dict(uid="u", match_id="m", batting_team="X", bowling_team="Y", over="1.1", score="0/0",
                batter="A Striker", bowler="B Bowler", outcome="wicket", wicket_type="run out")
    return RawDelivery(**{**base, **kw})


def event(batter="A Striker", outcome="wicket"):
    return {"match_context": {"batter": batter}, "delivery": {"outcome": outcome}}


def test_v11_fields_names_only_the_non_striker():
    assert v11_fields(event(), raw(dismissed="C Partner", runs=1)) == {"dismissed": "C Partner", "runs": 1}
    assert v11_fields(event(), raw(dismissed="A Striker", runs=0)) == {}
    # names nulled in the event -> the dismissed name is hidden too
    assert v11_fields(event(batter=None), raw(dismissed="C Partner")) == {"dismissed": NON_STRIKER}
    assert v11_fields(event(outcome="5"), raw(outcome="5", wicket_type=None, boundary=False)) == {"boundary": False}


def test_is_hard():
    assert is_hard(raw(dismissed="C Partner"))
    assert is_hard(raw(dismissed="A Striker", runs=2))
    assert not is_hard(raw(dismissed="A Striker", runs=0))
    assert not is_hard(raw(wicket_type="caught", dismissed="A Striker"))
    assert is_hard(raw(outcome="4", wicket_type=None, boundary=False))


def test_teacher_recipes_1_and_2_are_compatible_other_teachers_are_not():
    assert same_teacher(TEACHER)
    assert same_teacher({**TEACHER, "recipe_version": 1})
    assert not same_teacher({**TEACHER, "recipe_version": 3})
    assert not same_teacher({**TEACHER, "artifact": "someone/else@abc"})
    assert not same_teacher(None)
