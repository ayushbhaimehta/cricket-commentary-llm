import json
from pathlib import Path

from commentary.data.cricsheet import RawDelivery, classify, iter_match
from commentary.data import make_sft
from commentary.data.synth import synthesize
from commentary.distill.run_distill import TEACHER
from commentary.eval.factcheck import check
from commentary.prompt import postprocess, render_event
from commentary.schema import Event
from commentary.template import template_line


def test_sft_uses_only_accepted_local_teacher_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(make_sft, "DATA", tmp_path)
    event = {
        "match_context": {"batting_team": "India", "bowling_team": "Australia", "over": "12.3", "score": "98/3"},
        "delivery": {"outcome": "4"},
    }
    (tmp_path / "events_train.jsonl").write_text(
        json.dumps({"id": "delivery-1", "event": event}) + "\n", encoding="utf-8"
    )
    rows = [
        {"teacher": {"provider": "anthropic", "model": "claude"}, "accepted": True, "text": "Hosted target"},
        {"teacher": TEACHER, "accepted": False, "text": "Rejected local target"},
        {"teacher": TEACHER, "accepted": True, "text": "That's driven firmly through the covers for four."},
    ]
    (tmp_path / "teacher_raw_train.jsonl").write_text(
        "".join(json.dumps(dict(row, id="delivery-1")) + "\n" for row in rows), encoding="utf-8"
    )
    assert make_sft.build("train")["rows"] == 1
    output = json.loads((tmp_path / "sft_train.jsonl").read_text(encoding="utf-8"))
    assert output["completion"] == [{"role": "assistant", "content": rows[-1]["text"]}]


def d(batter=0, extras=None, wickets=None, total=None, **kw):
    ex = extras or {}
    return {
        "batter": "A Batter", "bowler": "B Bowler", "non_striker": "C",
        "runs": {"batter": batter, "extras": sum(ex.values()), "total": total if total is not None else batter + sum(ex.values()), **kw},
        **({"extras": ex} if ex else {}),
        **({"wickets": wickets} if wickets else {}),
    }


def test_classify_precedence_and_drops():
    assert classify(d(4)) == ("4", None, None)
    assert classify(d(0)) == ("dot", None, None)
    assert classify(d(0, extras={"wides": 1})) == ("wide", None, None)
    assert classify(d(6, extras={"noballs": 1})) == ("no-ball", None, None)
    assert classify(d(0, wickets=[{"kind": "caught", "player_out": "A Batter"}])) == ("wicket", "caught", None)
    assert classify(d(0, extras={"wides": 1}, wickets=[{"kind": "stumped", "player_out": "A"}]))[0] == "wicket"
    assert classify(d(0, extras={"legbyes": 1}))[2] == "byes_legbyes"
    assert classify(d(5))[2] == "unusual_runs"
    assert classify(d(4, non_boundary=True))[2] == "non_boundary"
    assert classify(d(0, wickets=[{"kind": "retired hurt", "player_out": "A"}]))[2] == "non_dismissal"


def test_iter_match_score_and_over_before_ball(tmp_path: Path):
    match = {
        "info": {"teams": ["X", "Y"], "balls_per_over": 6, "match_type": "T20", "dates": ["2024-01-01"]},
        "innings": [
            {"team": "X", "overs": [{"over": 0, "deliveries": [
                d(1), d(0, extras={"wides": 1}), d(4), d(0, wickets=[{"kind": "bowled", "player_out": "A Batter"}]), d(0, extras={"legbyes": 2}), d(6),
            ]}]},
            {"team": "Y", "super_over": True, "overs": [{"over": 0, "deliveries": [d(6)]}]},
        ],
    }
    p = tmp_path / "123.json"
    p.write_text(json.dumps(match))
    rows = [r for r, _ in iter_match(p, "T20I") if r]
    assert [(r.over, r.score, r.outcome) for r in rows] == [
        ("0.1", "0/0", "1"),
        ("0.2", "1/0", "wide"),  # a wide does not advance the ball count
        ("0.2", "2/0", "4"),
        ("0.3", "6/0", "wicket"),
        ("0.5", "8/1", "6"),  # leg-bye ball (0.4) dropped but still counted in score and ball count
    ]
    assert all(r.batting_team == "X" and r.bowling_team == "Y" for r in rows)


def raw(outcome, wtype=None, uid="m-0-0-0"):
    return RawDelivery(uid=uid, match_id="m", batting_team="X", bowling_team="Y", over="3.2", score="20/1", batter="V Kohli", bowler="MA Starc", outcome=outcome, wicket_type=wtype)


def test_synthesis_is_deterministic_and_valid():
    for i, (o, w) in enumerate([("dot", None), ("4", None), ("6", None), ("wicket", "bowled"), ("wicket", "stumped"), ("wide", None), ("no-ball", None)] * 30):
        r = raw(o, w, uid=f"m-0-{i}-0")
        a, b = synthesize(r, {"MA Starc": "pace"}), synthesize(r, {"MA Starc": "pace"})
        assert a == b
        Event.model_validate(a)
        dl = a["delivery"]
        if o == "wide" and dl["line"]:
            assert dl["line"] in ("wide outside off", "down leg")
        if o == "wicket" and w == "bowled" and dl["line"]:
            assert dl["line"] in ("off stump", "middle", "leg stump")
        if dl["speed_kmh"] is not None:
            assert 118 <= dl["speed_kmh"] <= 156  # pace bowler range


def test_spinners_never_bowl_bouncers():
    for i in range(300):
        e = synthesize(raw("dot", uid=f"s-{i}"), {"MA Starc": "spin"})
        assert e["delivery"]["length"] != "bouncer"
        if e["delivery"]["speed_kmh"] is not None:
            assert e["delivery"]["speed_kmh"] <= 102


def test_render_event_handles_nulls():
    e = synthesize(raw("4"), {})
    e["match_context"]["batter"] = None
    for k in ("speed_kmh", "line", "length", "shot"):
        e["delivery"][k] = None
    text = render_event(e)
    assert "Batter: not given" in text and "no ball-tracking data" in text and "Outcome: FOUR" in text


def test_template_lines_are_factual():
    for o, w in [("dot", None), ("1", None), ("2", None), ("3", None), ("4", None), ("6", None), ("wide", None), ("no-ball", None), ("wicket", "caught"), ("wicket", "lbw"), ("wicket", "run out")]:
        e = synthesize(raw(o, w), {})
        assert check(e, template_line(e)).fact_ok, (o, template_line(e))


def test_postprocess():
    assert postprocess('"FOUR! Lovely shot."\nExtra line') == "FOUR! Lovely shot."
    assert postprocess("Commentary: Dot ball.") == "Dot ball."
    assert postprocess("  ") == ""
