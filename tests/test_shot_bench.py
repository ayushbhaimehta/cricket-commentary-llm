"""Shot benchmark: what the model may answer, how answers map to labels, and how they are scored."""

import json

from commentary.eval.shot_bench import FIELDS, parse, request_body, score


def _answer(**kw):
    a = {"batter_hand": "right-handed", "length": "short", "shot": "pull or hook", "contact": "hit it", "in_air": "no",
         "ball_went": "to the right of the picture", "side": "leg side"}
    a.update(kw)
    return json.dumps(a)


def test_answers_map_to_labels_and_the_picture_direction_depends_on_the_hand():
    a = parse(_answer())
    assert (a["shot"], a["contact"], a["side"], a["side_from_picture"], a["in_air"]) == ("pull", "hit", "leg", "leg", False)
    assert parse(_answer(batter_hand="left-handed"))["side_from_picture"] == "off"
    assert parse(_answer(batter_hand="unclear"))["side_from_picture"] is None
    assert parse(_answer(shot="unclear"))["shot"] is None
    assert parse(_answer(shot="hoick")) is None and parse("no json here") is None


def test_the_request_holds_every_frame_the_schema_and_the_outcome_only_when_given():
    body = request_body(["file:a.jpg"] * 6, 4, 2, 0)
    content = body["messages"][0]["content"]
    assert len(content) == 7 and "scoreboard" not in content[-1]["text"]
    assert set(body["response_format"]["schema"]["properties"]) == set(FIELDS)
    given = request_body(["file:a.jpg"] * 8, 4, 2, 2, outcome="wicket", wicket_type="caught")
    assert "a wicket (caught)" in given["messages"][0]["content"][-1]["text"]


def test_unclear_is_not_an_answer_and_the_constant_baseline_is_reported():
    labels = {"length": "short", "shot": "pull", "contact": "hit", "in_air": None, "side": "leg", "where": "midwicket"}
    manifest = [{"id": "a", "labels": labels}, {"id": "b", "labels": {**labels, "shot": "drive"}}]
    results = [{"model": "m", "plan": "B", "variant": "vision", "id": "a", "content": _answer(), "latency_ms": 900},
               {"model": "m", "plan": "B", "variant": "vision", "id": "b", "content": _answer(shot="unclear"), "latency_ms": 1100}]
    r = score(manifest, results)["m | plan B | vision"]
    assert r["shot"]["labelled"] == 2 and r["shot"]["answered"] == 1 and r["shot"]["right"] == 1
    assert r["shot"]["accuracy"] == 0.5 and r["shot"]["precision"] == 1.0 and r["shot"]["constant_baseline"] == 0.5
    assert r["in_air"]["labelled"] == 0 and r["latency_ms"]["median"] == 1000


def test_what_a_line_would_say_is_judged_by_stroke_and_contact():
    from commentary.eval.shot_bench import same_kind

    assert same_kind("cover drive", "on drive") and same_kind("played and missed", "missed flick")
    assert not same_kind("missed drive", "cover drive") and not same_kind("pull", "cut")
    labels = {"length": "short", "shot": "pull", "contact": "hit", "in_air": None, "side": "leg", "where": None}
    manifest = [{"id": "a", "outcome": "1", "labels": labels},
                {"id": "b", "outcome": "dot", "labels": {**labels, "shot": "cut", "side": "off"}},
                {"id": "c", "outcome": "4", "labels": {**labels, "shot": None, "contact": None, "side": None}},
                {"id": "d", "outcome": "4", "labels": labels}]
    results = [{"model": "m", "plan": "B", "variant": "vision", "id": i, "content": c, "latency_ms": 900} for i, c in
               (("a", _answer()), ("b", _answer()), ("c", _answer()), ("d", _answer(contact="swung and missed")))]
    r = score(manifest, results)["m | plan B | vision"]["line_shot"]
    # a: pull for a pull; b: pull for a cut; c: the text names no stroke; d: "missed" on a four names nothing
    assert (r["named"], r["judged"], r["same_kind"], r["exact"]) == (3, 2, 1, 1)
    assert r["wrong_kind"] == {"cut -> pull": 1} and r["same_kind_rate"] == 0.5
