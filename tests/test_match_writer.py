"""The match writer in the Studio: reading the batters' own scores, working out each ball, and adding the video detail later."""

import json
import re
import time

import pytest

from commentary.matchwriter import MatchWriter, check, lines
from commentary.studio import matchwriter as mw
from commentary.studio.scoreboard import Reading, parse_card
from commentary.studio.tracker import BallTracker, State, TrackedBall
from commentary.studio.videoevidence import VideoEvidence, ball_list, pack, unpack
from commentary.videofacts import timing


@pytest.mark.parametrize("text,card", [
    ("ALLEN* 7 (6)\nCONWAY 0 (3)", (("Allen", 7, 6), ("Conway", 0, 3))),
    ("WILLIAMSON* 0Q(7)\nCONWAY 12 (22)", (("Williamson", 0, 7), ("Conway", 12, 22))),  # OCR reads 0 as Q
    ("WILLIAMSON* 74,84)\nLATHAM“ 102 (78)", (("Williamson", 74, 84), ("Latham", 102, 78))),
    ("Root 3(4)   Bairstow 19 (23)", (("Root", 3, 4), ("Bairstow", 19, 23))),
    ("DE KOCK 12 (9)\nVAN DER DUSSEN* 4 (7)", (("De Kock", 12, 9), ("Van Der Dussen", 4, 7))),
    ("CHAPMAN 19 17\nMITCHELL 7 10", (("Chapman", 19, 17), ("Mitchell", 7, 10))),  # West Indies 2026: plain columns
    ("LATHAM O 1\nK CARTY 13 16", (("Latham", 0, 1), ("K Carty", 13, 16))),
    ("CHAPMAN 22 21\nMITCHELL 914", (("Chapman", 22, 21), ("Mitchell", 9, 14))),  # 9 off 14: 91 off 4 cannot be
    ("CHAPMAN 22 21\nMITCHELL 138", ()),  # 1 off 38 or 13 off 8: not known
    ("CHAPMAN 191\nMITCHELL 710", ()), ("RUNS 45 BALLS 38\nMITCHELL 7 10", ()), ("CHAPMAN 19 17", ()),
    ("LAST WICKET ALLEN 12 (8)", ()), ("THIS OVER 0 6 6", ()), ("WILLIAMSON = 553 (57)", ()),
])
def test_batters_own_scores(text, card):
    assert parse_card(text) == card


def read(tracker, rows):
    """rows: (t from, t to, runs, wickets, balls, card). Four readings a second, as upload mode has."""
    out = []
    for a, b, runs, wkts, balls, card in rows:
        for k in range(int((b - a) * 4)):
            r = Reading(t=a + k / 4, runs=runs, wickets=wkts, balls=balls, bowler="Seales", card=card)
            r.striker, r.non_striker = (card[0][0], card[1][0]) if len(card) == 2 else (None, None)
            out += tracker.update(r)
    return out


GILL, DHAWAN = "Gill", "Dhawan"


def test_runs_that_reach_the_board_ten_seconds_late_are_the_same_ball():
    """Measured on WI v IND 2022: the over ticks at 1486 s, the single comes at 1496 s. It used to be a dot and a wide."""
    was = ((DHAWAN, 16, 17), (GILL, 18, 15))
    evs = read(BallTracker(), [(0, 5, 38, 0, 32, was), (5, 15, 38, 0, 33, ((DHAWAN, 16, 17), (GILL, 18, 16))),
                               (15, 30, 39, 0, 33, ((DHAWAN, 16, 17), (GILL, 19, 16)))])
    assert [(e.kind, e.outcome) for e in evs] == [("ball", "dot"), ("correction", "1")]
    (b,) = mw.resolve(evs)
    assert (b.batter, b.runs_bat, b.non_striker) == (GILL, 1, DHAWAN)


def test_a_quick_second_ball_in_edited_highlights_is_not_merged_into_the_first():
    """The 2017 Channel 9 clip: 18.6 goes for four, and the next ball shown, 8 s later, takes a wicket before its over ticks.
    The speed graphic says it was another ball."""
    card = (("Gunarathne", 46, 35), ("Kulasekara", 12, 7))
    rows = [(0, 5, 156, 7, 113, card), (5, 13, 160, 7, 114, (("Gunarathne", 50, 36), ("Kulasekara", 12, 7)))]
    t = BallTracker()
    evs = read(t, rows)
    for k in range(12):
        r = Reading(t=13 + k / 4, runs=160, wickets=8, balls=None if k < 8 else 115, speed=112.8, card=(("Gunarathne", 50, 36),))
        evs += t.update(r)
    evs += read(t, [(16, 19, 160, 8, 115, (("Gunarathne", 50, 36), ("Malinga", 0, 0)))])
    assert [(e.kind, e.outcome) for e in evs] == [("ball", "4"), ("ball", "wicket")]


def test_a_number_on_the_grass_is_not_an_over_count():
    card = ((DHAWAN, 4, 4), (GILL, 0, 0))
    t = BallTracker()
    assert not read(t, [(0, 5, 4, 0, 4, card), (5, 12, None, None, 24, ()), (12, 20, 4, 0, 4, card)])
    assert t.current() == State(4, 0, 4)
    assert not read(t, [(20, 26, 4, 0, 24, card)])  # "4" for 0.4: the point was lost


def ball(i, before, after, outcome, cb, ca, over, **k):
    return TrackedBall(id=i, kind="ball", t=30.0 * i, t_change=30.0 * i - 1, before=State(*before), after=State(*after), outcome=outcome, over=over,
                       striker=k.pop("striker", DHAWAN), non_striker=GILL, bowler=k.pop("bowler", "Seales"), card_before=cb, card_after=ca, **k)


def innings():
    """0.1 dot, 0.2 four, 0.3 single, 0.4 leg bye off Gill, 0.5 Dhawan out, 0.6 Iyer first ball."""
    c = [{DHAWAN: (0, 0), GILL: (0, 0)}, {DHAWAN: (0, 1), GILL: (0, 0)}, {DHAWAN: (4, 2), GILL: (0, 0)}, {DHAWAN: (5, 3), GILL: (0, 0)},
         {DHAWAN: (5, 3), GILL: (0, 1)}, {"Iyer": (0, 0), GILL: (0, 1)}, {"Iyer": (0, 1), GILL: (0, 1)}]
    s = [(0, 0, 0), (0, 0, 1), (4, 0, 2), (5, 0, 3), (6, 0, 4), (6, 1, 5), (6, 1, 6)]
    o = ["dot", "4", "1", "1", "wicket", "dot"]
    return [ball(i + 1, s[i], s[i + 1], o[i], c[i], c[i + 1], f"0.{i + 1}") for i in range(6)]


def test_who_faced_what_came_off_the_bat_and_who_is_out():
    b = mw.resolve(innings())
    assert [x.batter for x in b] == [DHAWAN, DHAWAN, DHAWAN, GILL, DHAWAN, "Iyer"]
    assert [x.runs_bat for x in b] == [0, 4, 1, 0, 0, 0] and [x.unbatted for x in b] == [0, 0, 0, 1, 0, 0]
    assert b[4].dismissed == DHAWAN


def test_the_first_name_on_the_board_is_not_taken_for_the_striker():
    """The WI 2022 board lists the batters in a fixed order. Where a ball cannot be worked out, nobody is named."""
    evs = innings()
    for e in evs:
        e.striker = GILL
    evs[2].card_before = evs[2].card_after = None
    evs[3].card_before = {DHAWAN: (5, 3)}
    assert mw.resolve(evs)[2].batter is None


def test_lines_carry_the_board_and_nothing_else():
    text = [x["text"] for _, x in mw.write_all(innings(), ("India", "West Indies"))]
    assert all(x["checked"] for _, x in mw.write_all(innings(), ("India", "West Indies")))
    assert len(set(text)) == 6 and not re.search("Gill", text[1]) and not re.search(r"\b(?:six|single|dot)\b", text[1], re.I)
    assert "extra" in text[3].lower() and "bye" not in text[3].lower()  # the board does not say which kind
    assert "Dhawan" in text[4] and not re.search("bowled|caught|lbw|stumped|run out", text[4], re.I)  # nor how he was out
    assert not re.search(r"\b(?:drive|pull|cut|full|leg side|off side)", " ".join(text))
    unnamed = " ".join(x["text"] for _, x in mw.write_all(innings()))
    assert mw.NO_TEAM not in unnamed and "Nobody" not in unnamed


FACTS = {2: {"contact": {"value": "bat", "chance": 0.99}, "length": {"value": "not full", "status": "say", "chance": 0.95},
             "shot": {"value": "pull", "status": "say", "chance": 0.94}, "area": {"value": "leg side", "status": "say", "chance": 0.97}, "line": None},
         3: {"contact": {"value": "bat", "chance": 0.99}, "length": None, "line": None, "shot": {"value": "cut", "status": "cautious", "chance": 0.8},
             "area": {"value": "off side front", "status": "say", "chance": 0.95}},
         4: {"contact": {"value": "bat", "chance": 0.99}, "length": None, "line": None, "area": None, "shot": {"value": "drive or push", "status": "cautious", "chance": 0.8}}}


DOUBT = "probab|perhaps|maybe|may have|might|look(?:s|ed)? like|by the look|seem|appear|possib|thereabouts|fullish|shortish|(?:about|around|near) a (?:good )?length|region"


def test_video_detail_goes_into_the_lines_without_a_word_of_doubt():
    out = [x for _, x in mw.write_all(innings(), ("India", "West Indies"), FACTS)]
    assert "pull" in out[1]["text"].lower() and all(x["checked"] for x in out)
    assert out[1]["seen_facts"]["shot"] == {"value": "pull", "sure": True}
    assert "cut" in out[2]["text"].lower() and out[2]["seen_facts"]["shot"] == {"value": "cut", "sure": False}  # less sure, and said just as plainly
    assert not any(re.search(DOUBT, x["text"], re.I) for x in out)
    assert out[3]["seen_facts"] is None  # the board says the runs were not off the bat: the picture does not overrule it


def look(facts, k=1):
    """Ball k of the innings (a four by default) with these facts, and a way to put any sentence to the checker."""
    b = mw.resolve(innings())
    s = [mw.scoring_of(x, ("India", "West Indies")) for x in b]
    past = [mw.settle(mw.BallRecord(str(i), x)) for i, x in enumerate(s[:k])]
    r, v = mw.reconcile(mw.settle(mw.BallRecord(str(k), s[k])), facts)
    c = mw.board_context(past, r, b[k])
    names = [n for n in (s[k].batter, s[k].bowler, s[k].non_striker, "India", "West Indies") if n]
    return lambda text: check(text, text, r, v, c, (1, {"dot"}, None, False, (None, None), 0, True), None, names)


def test_the_checker_refuses_what_was_not_seen():
    nothing = look({})
    assert not nothing("Four runs to Dhawan.") and not nothing("Seales to Dhawan, four runs.")
    for wrong in ("Dhawan pulls for four.", "Full, and it goes for four.", "Outside off, and it goes for four.", "Hit towards cover for four.", "One run.", "No run.", "Six runs!", "Four runs to Kohli.",
                  "Four runs to Dhawan. India 9 for 0 after the over."):
        assert nothing(wrong), wrong


def test_the_checker_refuses_a_word_of_doubt():
    """Ayush, 25 December 2026: say what the models think, even if it is wrong."""
    for status in ("say", "cautious"):
        said = look(facts_of(shot=("cut", status), length=("short", status)))
        assert not said("Short, Dhawan cuts for four.") and said("Short, Dhawan pulls for four.") and said("Full, Dhawan cuts for four.")
        for doubt in ("Short, looked like a cut from Dhawan, for four.", "Short, probably cut by Dhawan for four.", "Short, perhaps a cut from Dhawan, for four.", "Short, maybe a cut for four.",
                      "Short, and that may have been a cut, for four.", "Shortish, Dhawan cuts for four.", "Dhawan cuts for four, by the look of it."):
            assert any("doubt" in x for x in said(doubt)), doubt
    named = look({**facts_of(shot=("drive", "say"), area=("front off", "say")), "name2": {"value": "cover drive", "status": "cautious", "chance": 0.78}})
    assert not named("A cover drive from Dhawan for four.") and named("Looked like a cover drive from Dhawan, for four.") and named("A straight drive from Dhawan for four.")
    assert not any(re.search(DOUBT, x["text"], re.I) for x in lines())


def guess(*names, **more):
    """Facts as the judge hands them over: the likeliest strokes, none of them sure enough to be a fact by itself."""
    return {**facts_of(**more), "guess": {"value": names[0][0], "status": "guess", "chance": names[0][1], "names": [list(n) for n in names]}}


def seen(facts, k=1):
    return mw.reconcile(mw.settle(mw.BallRecord("1", mw.scoring_of(mw.resolve(innings())[k], ("India", "West Indies")))), facts)[1]


def test_the_likeliest_stroke_is_always_named():
    for chance in (0.8, 0.62, 0.5, 0.25):
        assert seen(guess(("cut", chance), ("steer", 0.2))).shot == ("cut", "say")
    assert seen(guess(("cut", 0.62), shot=("pull", "say"))).shot == ("pull", "say")  # a fact is never replaced by a guess
    assert seen(guess(("drive", 0.5), shot=("straight bat", "say"))).shot == ("drive", "say")  # an exact name beats a vague one
    assert seen(guess(("leave", 0.7)), k=0).shot == ("leave", "say")
    assert seen(guess(("cut", 0.62))).sure == () and seen(facts_of(shot=("cut", "say"))).sure == ("shot",)


def test_a_guess_has_to_fit_the_ball():
    assert seen(guess(("defend", 0.7), ("drive", 0.3))).shot == ("drive", "say")  # nobody defends a four
    assert seen(guess(("cut", 0.7), ("flick", 0.6), area=("leg side", "say"))).shot == ("flick", "say")  # it went to leg
    half = seen(guess(("cut", 0.7), ("flick", 0.1), area=("leg side", "cautious")))
    assert half.shot == ("cut", "say") and half.area is None  # a side that was only half seen gives way to a likely stroke
    odd = seen(guess(("cut", 0.7), ("flick", 0.05), area=("leg side", "say")))
    assert odd.shot == ("cut", "say") and odd.area is None  # and so does a sure one before a stroke nobody believes in is named


def test_a_guess_is_told_plainly():
    facts = {i: guess(("cut", 0.42), length=("short", "cautious"), area=("off side", "say")) for i in range(1, 7)}
    for teams in (("India", "West Indies"), (None, None)):
        out = [x for _, x in mw.write_all(innings(), teams, facts)]
        told = [x for x in out if (x["seen_facts"] or {}).get("shot")]
        assert told and all(x["checked"] for x in out)
        for x in told:
            assert x["seen_facts"]["shot"] == {"value": "cut", "sure": False}
            assert re.search(r"\bcuts?\b", x["text"]) and re.search(r"\bshort\b", x["text"], re.I) and not re.search(DOUBT, x["text"], re.I), x["text"]


def test_contact_and_control_are_told_plainly():
    facts = {1: facts_of(shot=("drive", "cautious"), touch=("missed", "cautious"), asmeant=("no", "say")), 2: facts_of(shot=("drive", "say"), touch=("edge", "cautious"))}
    out = [x for _, x in mw.write_all(innings(), ("India", "West Indies"), facts)]
    assert all(x["checked"] for x in out) and re.search("miss|beat", out[0]["text"], re.I) and "drive" in out[0]["text"] and re.search("edge", out[1]["text"], re.I)
    assert not any(re.search(DOUBT, x["text"], re.I) for x in out)


def test_every_line_can_be_used():
    slots = set("bat bowl ns team bat_runs bat_balls score over_runs out_runs runs stand short team_mark D B P S N F V Vs Vd HOW".split())
    assert len(lines()) > 340 and len({x["id"] for x in lines()}) == len(lines())
    for x in lines():
        assert set(re.findall(r"\{(\w+)\}", x["text"])) <= slots and x["text"].count("[") == x["text"].count("]"), x


def test_no_sentence_comes_back_soon():
    seen = facts_of(shot=("defend", "say"), length=("full", "say"), line=("outside off", "say"), area=("off side", "say"))
    w, b = MatchWriter(), mw.resolve(innings())[0]
    s = mw.scoring_of(b, ("India", "West Indies"))
    said = []
    for i in range(60):
        r, v = mw.reconcile(mw.settle(mw.BallRecord(str(i), s)), seen)
        said.append(w.say(r, mw.board_context([], r, b), v))
    assert not any(t in said[max(0, i - 5):i] for i, t in enumerate(said)) and len(set(said)) > 25  # the same ball sixty times over


def test_plain_words_when_no_line_fits():
    w, b = MatchWriter(), mw.resolve(innings())
    w.G, w.T = {}, []
    s = [mw.scoring_of(x, ("India", "West Indies")) for x in b]
    bare = [w.say(mw.settle(mw.BallRecord(str(i), x)), mw.board_context([], mw.settle(mw.BallRecord(str(i), x)), y)) for i, (x, y) in enumerate(zip(s, b, strict=True))]
    assert bare == ["No run.", "Four runs.", "One run.", "Extras.", "Wicket!", "No run."]


def test_a_ball_is_told_in_the_order_of_a_text_feed():
    """Length, line, stroke, direction, result; and no line about a ball that was seen leaves the cricket out."""
    seen = {2: {**facts_of(shot=("drive", "say"), length=("full", "say"), line=("outside off", "say"), area=("front off", "say")), "name2": {"value": "cover drive", "status": "cautious", "chance": 0.8}},
            3: {**facts_of(shot=("flick", "say"), length=("on a length", "cautious"), area=("leg side", "say")), "place2": {"value": "midwicket", "status": "cautious", "chance": 0.8}}}
    out = [x for _, x in mw.write_all(innings(), ("India", "West Indies"), seen)]
    assert all(x["checked"] for x in out)
    a, b = out[1]["text"].lower(), out[2]["text"].lower()
    assert "cover drive" in a and re.search("full|pitched up", a) and "outside off" in a and "four" in a
    assert "on a length" in b or "a length ball" in b
    assert re.search("flick|clip|work|turn|tuck", b) and re.search("(?:to|towards|through) midwicket", b)


def test_live_lines_and_a_late_correction():
    evs, live = innings(), mw.LiveScribe(("India", "West Indies"))
    first = [live.line(evs[:i + 1], evs[i])["text"] for i in range(3)]
    assert all(first)
    late = TrackedBall(**{**evs[2].__dict__, "kind": "correction", "outcome": "2", "after": State(6, 0, 3), "card_after": {DHAWAN: (6, 3), GILL: (0, 0)}})
    again = live.line([*evs[:3], late], late)
    assert again["checked"] and len(live.scribe.past) == 3 and not re.search(r"\b(?:one run|single|four)\b", again["text"].lower())


def test_stroke_times_need_one_clear_match():
    e = lambda at, score, wings=0.3: dict(at=at, score=score, graphic=50.0, change=30.0, wings=wings)  # noqa: E731
    balls = [timing.Change(i, 100.0 * i, 0) for i in range(1, 8)]
    found = [e(100.0 * i - 3, 0.42) for i in range(1, 8)]
    assert timing.assign(balls, found) == {i: 100.0 * i - 3 for i in range(1, 8)}
    assert 4 not in timing.assign(balls, [*found, e(393.0, 0.47)])  # two equal candidates: no time rather than a guess
    low = [e(100.0 * i - 3, 0.42, 0.1) for i in range(1, 8)] + [e(100.0 * i - 9, 0.41, 0.0) for i in range(1, 8)]
    assert len(timing.assign(balls, low)) == 7  # a ground that shows little grass sets its own limit


def test_a_score_box_in_a_top_corner_does_not_hide_the_balls():
    e = lambda at, graphic: dict(at=at, score=0.42, graphic=graphic, change=30.0, wings=0.3)  # noqa: E731
    balls = [timing.Change(i, 100.0 * i, 0) for i in range(1, 15)]
    assert len(timing.assign(balls, [e(100.0 * i - 3, 17.0) for i in range(1, 15)])) == 14  # Channel Nine, 2004: nothing along the bottom
    mixed = [e(100.0 * i - 3, 50.0 if i > 2 else 17.0) for i in range(1, 15)]
    assert set(timing.assign(balls, mixed)) == set(range(3, 15))  # with a bar along the bottom, a picture without it is a replay


def facts_of(**k):
    return {name: {"value": v, "status": st, "chance": 0.95} for name, (v, st) in k.items()}


def test_lines_say_when_a_stroke_did_not_go_as_meant():
    seen = {2: facts_of(shot=("pull", "say"), area=("front leg", "say"), intent=("attack", "say"), asmeant=("yes", "say")),
            3: facts_of(shot=("cut", "say"), intent=("attack", "say"), asmeant=("no", "say"))}
    out = [x for _, x in mw.write_all(innings(), ("India", "West Indies"), seen)]
    assert all(x["checked"] for x in out)
    assert out[2]["seen_facts"]["asmeant"] == {"value": "no", "sure": True}
    assert not re.search(r"neat|(?<!not )(?<!isn't )\bin control", out[2]["text"], re.I)


def test_the_checker_refuses_control_and_places_that_were_not_seen():
    sure = look(facts_of(area=("front leg", "say"), asmeant=("yes", "say")))
    assert not sure("Hit in front of square on the leg side for four.") and not sure("Hit through the leg side for four.")
    assert sure("Hit through the off side for four.") and sure("A false shot from Dhawan, but it goes for four.")
    assert not look(facts_of(area=("front leg", "cautious")))("Hit through the leg side for four.")


def test_an_exact_place_is_said_plainly():
    seen = look({**facts_of(area=("front leg", "say")), "place2": {"value": "midwicket", "status": "cautious", "chance": 0.8}})
    assert not seen("Hit through midwicket for four.") and not seen("Hit to midwicket for four.")
    assert seen("Hit through the covers for four.") and seen("Hit to third man for four.")


def test_words_of_earlier_judges_are_understood():
    old = {2: {**facts_of(shot=("cover drive", "cautious"), length=("full or good", "say"), area=("front off", "say")), "place2": {"value": "midoff", "status": "cautious", "chance": 0.8}, "length2": {"value": "full", "status": "cautious", "chance": 0.8}},
           3: facts_of(shot=("flick", "say"), area=("square", "say"), length=("not full", "say"))}
    out = [x for _, x in mw.write_all(innings(), ("India", "West Indies"), old)]
    assert all(x["checked"] for x in out) and re.search("driv", out[1]["text"].lower()) and "square leg" in out[2]["text"].lower()


def test_clips_seen_by_the_first_judge_still_read():
    assert mw._facts({"area": {"value": "off side front", "status": "say"}, "line": None})["area"]["value"] == "off side"


def test_lengths_of_the_diagram():
    """Judge 8: full under 6 m from the stumps, good length 6 to 7, short of a length 7 to 8, short beyond."""
    def told(ball, value, status="say", **more):
        x = facts_of(length=(value, status), shot=("drive", "say"))
        x["length"].update(metres=5.2, **more)
        row = next(row for b, row in mw.write_all(innings(), ("India", "West Indies"), {ball: x}) if b.ev.id == ball)
        assert row["checked"], row
        return row
    assert re.search("on a (?:good )?length|(?:good-length|a length) ball", told(3, "good length")["text"], re.I)
    assert re.search("on a (?:good )?length|(?:good-length|a length) ball", told(3, "good length", "cautious")["text"], re.I)
    back = told(3, "short of a length", "cautious")
    assert re.search("(?:short|back)[ -]of[ -]a[ -]length", back["text"], re.I) and "just" not in back["text"] and not back["seen_facts"]["length"]["sure"]
    assert "slot" not in told(3, "full", slot=True)["text"].lower()  # a single, and nobody saw the batter attack
    assert told(3, "good length")["seen_facts"]["length"] == {"value": "good length", "sure": True, "metres": 5.2}


def test_the_checker_knows_the_new_lengths():
    good, back = look(facts_of(length=("good length", "cautious"))), look(facts_of(length=("short of a length", "cautious")))
    full, slot = look(facts_of(length=("full", "say"))), look({"length": {"value": "full", "status": "say", "slot": True}})
    said = lambda f, t: [x for x in f(t) if "length" in x or "slot" in x]  # noqa: E731
    assert not said(good, "On a good length. Four.") and said(back, "On a good length. Four.") and said(full, "On a good length. Four.")
    assert not said(back, "Short of a length. Four.") and said(good, "Short of a length. Four.") and said(good, "About a length. Four.")
    assert not said(slot, "In the slot. Four.") and said(full, "In the slot. Four.")


def test_a_full_toss_is_called_a_full_toss():
    facts = {i: {**facts_of(shot=("slog", "cautious"), line=("outside off", "say")), "length": {"value": "full toss", "status": "cautious", "chance": 0.8, "by": "path"}} for i in range(1, 7)}
    out = [x for _, x in mw.write_all(innings(), ("India", "West Indies"), facts)]
    told = [x for x in out if (x["seen_facts"] or {}).get("length")]
    assert told and all(x["checked"] for x in out) and all("full toss" in x["text"].lower() for x in told)
    toss, full = look(facts_of(length=("full toss", "cautious"))), look(facts_of(length=("full", "say")))
    assert not toss("Full toss, and it goes for four.") and toss("Full, and it goes for four.") and full("Full toss, and it goes for four.")


def test_request_and_answer_files(tmp_path):
    ev, evs = VideoEvidence(tmp_path), innings()
    assert ev.health()["status"] == "off" and unpack(json.loads(json.dumps(pack(evs)))) == evs
    rows = ball_list(mw.resolve(evs))
    assert rows[3] == {"id": 4, "t_change": 119.0, "runs": 1, "wicket": False, "runs_bat": 0, "unbatted": 1}
    assert not re.search("Dhawan|Gill|Seales", json.dumps(rows))  # the video models are not told who is playing
    rid = ev.ask(tmp_path, tmp_path / "video.mp4", evs)
    assert ev.facts(tmp_path, rid) is None and ev.state(tmp_path, rid)["state"] == "off"
    (tmp_path / "evidence/facts.json").write_text(json.dumps({"request": rid, "balls": {"2": FACTS[2]}}))
    assert ev.facts(tmp_path, rid) == {2: FACTS[2]}
    assert ev.ask(tmp_path, tmp_path / "video.mp4", evs) == rid  # only the team name changed: the answer still holds
    (tmp_path / "video-evidence.json").write_text(json.dumps({"at": time.time(), "judge": "judge7a"}))
    again = ev.ask(tmp_path, tmp_path / "video.mp4", evs)
    assert again != rid  # a newer judge is running: the clip is watched again
    (tmp_path / "evidence/facts.json").write_text(json.dumps({"request": again, "judge": "judge7a", "balls": {"2": FACTS[2]}}))
    assert ev.ask(tmp_path, tmp_path / "video.mp4", evs) == again
    assert ev.ask(tmp_path, tmp_path / "video.mp4", evs[:5]) != again


@pytest.fixture
def studio(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from commentary.studio import app as studio
    evs = innings()

    class Tracker(BallTracker):
        def update(self, r):
            return [evs[int(r.t)]] if r.t < len(evs) else []

    monkeypatch.setenv("STUDIO_DATA", str(tmp_path))
    monkeypatch.setenv("COMMENTARY_API", "http://127.0.0.1:9")  # nothing listens there, and nothing should be asked
    monkeypatch.setattr(studio.pipeline, "probe", lambda p: {"fps": 25.0, "frames": 5000, "duration": 200.0, "width": 1280, "height": 720})
    monkeypatch.setattr(studio.pipeline, "iter_frames", lambda video, fps: ((float(i), None, i, 8) for i in range(8)))
    monkeypatch.setattr(studio, "read_frame", lambda frame, regions, t, fmt, cache: Reading(t=t))
    monkeypatch.setattr(studio, "BallTracker", Tracker)
    follow = studio.follow_evidence
    monkeypatch.setattr(studio, "follow_evidence", lambda job, ev: follow(job, ev, every=0.05))
    with TestClient(studio.create_app()) as c:
        c.data = tmp_path
        yield c


SETUP = {"regions": {"score": [0.1, 0.9, 0.1, 0.05], "overs": [0.3, 0.9, 0.1, 0.05]}, "batting_team": "India", "bowling_team": "West Indies", "writer": "match"}


def wait(c, job, ok):
    for _ in range(200):
        j = c.get(f"/api/uploads/{job}").json()
        if ok(j):
            return j
        time.sleep(0.05)
    raise AssertionError(j)


def test_an_upload_gets_score_lines_first_and_video_detail_later(studio):
    c = studio
    (c.data / "video-evidence.json").write_text(json.dumps({"at": time.time()}))
    job = c.post("/api/uploads", files={"file": ("clip.mp4", b"x", "video/mp4")}).json()["id"]
    assert c.post(f"/api/uploads/{job}/process", json=SETUP).status_code == 200
    j = wait(c, job, lambda j: j["state"] == "done" and j["evidence"])
    assert len(j["lines"]) == 6 and all(ln["model"] == "match-writer" and ln["text"] for ln in j["lines"])
    assert "pull" not in j["lines"][1]["text"].lower() and j["evidence"]["state"] == "queued"
    d = c.data / "uploads" / job / "evidence"
    req = json.loads((d / "request.json").read_text())
    (d / "status.json").write_text(json.dumps({"request": req["request"], "state": "watching", "done": 2, "total": 6}))
    assert wait(c, job, lambda j: j["evidence"]["state"] == "watching")["evidence"]["done"] == 2
    (d / "facts.json").write_text(json.dumps({"request": req["request"], "balls": {str(k): v for k, v in FACTS.items()}}))
    j = wait(c, job, lambda j: j["evidence"]["state"] == "done")
    assert "pull" in j["lines"][1]["text"].lower() and "pull" in c.get(f"/api/uploads/{job}/captions.vtt").text.lower()
    for _ in range(100):  # "done" is told a moment before the file is written
        try:
            saved = json.loads((c.data / "uploads" / job / "commentary.json").read_text())["evidence"]["state"]
        except ValueError:
            saved = None
        if saved == "done":
            break
        time.sleep(0.02)
    assert saved == "done"


def test_a_helper_that_gives_up_leaves_the_score_lines(studio):
    c = studio
    (c.data / "video-evidence.json").write_text(json.dumps({"at": time.time()}))
    job = c.post("/api/uploads", files={"file": ("clip.mp4", b"x", "video/mp4")}).json()["id"]
    c.post(f"/api/uploads/{job}/process", json=SETUP)
    before = wait(c, job, lambda j: j["state"] == "done" and j["evidence"])["lines"]
    d = c.data / "uploads" / job / "evidence"
    req = json.loads((d / "request.json").read_text())
    (d / "status.json").write_text(json.dumps({"request": req["request"], "state": "failed", "message": "only 6 balls"}))
    j = wait(c, job, lambda j: j["evidence"]["state"] == "failed")
    assert j["lines"] == before and j["evidence"]["message"] == "only 6 balls"


def test_the_scoreboard_is_looked_for_and_a_layout_that_worked_is_kept(studio, monkeypatch):
    from commentary.studio import layout
    c, asked = studio, []
    monkeypatch.setattr(layout, "pictures", lambda video: ([None], [0.0]))
    boxes = {"score": [0.1, 0.9, 0.1, 0.05], "overs": [0.3, 0.9, 0.1, 0.05]}

    def find(frames, times, saved, workers):
        asked.append(set(saved))
        return layout.Found(boxes, "runs/wkts", 9, 10, at=12.0, says={"runs": 15, "wickets": 0, "overs": "2.1"}) if len(asked) == 1 else None

    monkeypatch.setattr(layout, "find", find)
    job = c.post("/api/uploads", files={"file": ("My final.mp4", b"x", "video/mp4")}).json()["id"]
    got = c.post(f"/api/uploads/{job}/layout").json()["found"]
    assert got["regions"] == boxes and got["at"] == 12.0 and got["key"] is None
    c.post(f"/api/uploads/{job}/process", json={**SETUP, "regions": got["regions"], "fmt": got["fmt"]})
    wait(c, job, lambda j: j["state"] == "done")
    for _ in range(100):
        own = [k for k in c.get("/api/presets").json() if k.startswith("mine-")]
        if own:
            break
        time.sleep(0.02)
    assert len(own) == 1 and c.get("/api/presets").json()[own[0]]["label"] == "From My final"
    assert c.post(f"/api/uploads/{job}/layout").json()["found"] is None and own[0] in asked[1]


def test_live_buttons_with_the_match_writer(studio):
    with studio.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "setup", "batting_team": "India", "bowling_team": "Australia", "writer": "match", "start_score": "45/2", "start_overs": "6.3"}))
        assert ws.receive_json()["type"] == "setup_ok"
        for n, out in enumerate(("4", "dot")):
            ws.send_text(json.dumps({"type": "manual", "outcome": out, "t": 30.0 * n + 1, "batter": "Kohli", "bowler": "Starc"}))
            msgs = [ws.receive_json() for _ in range(3)]
            assert [m["type"] for m in msgs] == ["manual_board", "ball", "line"]
            assert msgs[2]["model"] == "match-writer" and msgs[2]["text"] and msgs[2]["guardrail"] == "pass"


def helper(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("video_evidence", Path(__file__).parents[1] / "scripts/video_evidence.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    job = tmp_path / "uploads" / ("a" * 32)
    (job / "evidence").mkdir(parents=True)
    (job / "video.mp4").write_bytes(b"x")
    return m, job


def test_the_helper_takes_each_request_once_and_only_from_upload_folders(tmp_path):
    m, job = helper(tmp_path)
    (tmp_path / "uploads" / "not-an-upload" / "evidence").mkdir(parents=True)
    (tmp_path / "uploads" / "not-an-upload" / "evidence" / "request.json").write_text('{"request": "r"}')
    assert m.pending(tmp_path / "uploads") == []
    m.write(job / "evidence/request.json", {"request": "r1", "video": "video.mp4", "balls": [], "at": 1})
    assert m.pending(tmp_path / "uploads") == [job]
    m.Request(job, m.read(job / "evidence/request.json")).status("done", 5, 5)
    assert m.pending(tmp_path / "uploads") == []
    m.write(job / "evidence/request.json", {"request": "r2", "video": "video.mp4", "balls": [], "at": 2})
    assert m.pending(tmp_path / "uploads") == [job]


def test_what_the_board_tells_the_judge(tmp_path):
    m, _ = helper(tmp_path)
    ball = dict(id=1, runs=1, wicket=False, runs_bat=None, unbatted=0)
    assert m.Request.score(ball) == [1, 0, 0, 0]
    assert m.Request.score({**ball, "runs_bat": 0, "unbatted": 1}) == [0, 0, 1, 0]  # a leg bye is not a run off the bat
    assert m.Request.score({**ball, "runs": 0, "wicket": True}) == [0, 1, 0, 0]


def test_any_clip_is_watched_down_to_one_ball(tmp_path, monkeypatch):
    m, job = helper(tmp_path)
    ball = dict(t_change=9.0, runs=1, wicket=False, runs_bat=None, unbatted=0)
    r = m.Request(job, {"request": "r", "video": "../../elsewhere/video.mp4", "balls": [{**ball, "id": i} for i in range(6)]})
    found = {}
    monkeypatch.setattr(m.Request, "times", lambda self, video, balls: found if video == job / "video.mp4" else 1 / 0)
    with pytest.raises(m.Stop, match="none of the 6 balls"):
        r.run()
    found["3"] = 30.0

    def watch(self, video, work, n):
        raise RuntimeError(f"the video models start on {n} ball")
    monkeypatch.setattr(m.Request, "watch", watch)
    with pytest.raises(RuntimeError, match="start on 1 ball"):
        r.run()


def test_the_second_look_finds_a_ball_the_board_was_a_minute_late_for():
    # India v Bangladesh 2016: 19.3 (the camera cut in just before the ball) and 19.6 (a run out, 60 s with the third umpire)
    from commentary.videofacts import timing as tm
    balls = [tm.Change("5", 383.5, 0, True), tm.Change("6", 632.3, 0, True)]
    e = lambda at, score, wings=0.9, graphic=80.0: dict(at=at, score=score, graphic=graphic, change=20.0, wings=wings)  # noqa: E731
    times = {"5": 376.3}
    assert tm.gaps(balls, times) == {"6": (542.3, 632.3)}
    found = [e(376.3, 0.5), e(573.2, 0.49), e(573.5, 0.48), e(578.0, 0.40), e(590.8, 0.34, wings=0.0), e(615.0, 0.35, graphic=6.0)]
    assert tm.tries(balls, times, found) == {"6": [573.2, 578.0]}  # no crowd, no replay (the score bar is gone), no moment twice
    late = [e(625.0, 0.30), e(550.0, 0.6), e(555.0, 0.6), e(560.0, 0.6), e(565.0, 0.6)]
    assert tm.tries(balls, times, late) == {"6": [625.0, 550.0, 555.0, 560.0]}  # a weak match close to the change is still tried
    ball = lambda n=12, sec=0.6, man=21: dict(ball_path=dict(pictures_with_ball=n, seen_for_s=sec), batter=dict(pictures_with_batter=man, pictures_checked=35))  # noqa: E731
    none = dict(ball_path=None, batter=dict(pictures_with_batter=35, pictures_checked=35))
    assert tm.settle([573.2, 578.0], [ball(), none]) == 573.2
    assert tm.settle([573.2, 578.0], [none, None]) is None
    assert tm.settle([573.2, 578.0], [ball(5, 0.2), ball(30, 1.3, man=1)]) is None  # a glimpse; a ball in the crowd
    assert tm.settle([573.2, 578.0], [ball(), ball(14)]) is None  # two different balls: neither is safe


def test_the_helper_looks_again_only_for_the_balls_it_missed(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    m, job = helper(tmp_path)
    from commentary.videofacts import timing as tm
    r = m.Request(job, {"request": "r", "video": "video.mp4", "balls": []})
    m.write(job / "evidence/request.json", {"request": "r"})
    np.savez(tmp_path / "book.npz", book=np.zeros(1))
    seen = []
    monkeypatch.setattr(tm, "scan", lambda video, balls, book, progress=None, threads=3, parts=None: seen.append(parts) or [
        dict(at=573.2, score=0.49, graphic=80.0, change=25.0, wings=0.95), dict(at=578.0, score=0.4, graphic=80.0, change=21.0, wings=0.97)])

    def runner(self, video, work, n, looking=""):
        rows = [dict(id="6~0", ball_path=dict(pictures_with_ball=14, seen_for_s=0.7), batter=dict(pictures_with_batter=30, pictures_checked=35)),
                dict(id="6~1", ball_path=None, batter=None)]
        assert (work / "balls.csv").read_text("utf-8-sig").splitlines() == ["id,seconds", "6~0,573.200", "6~1,578.000"] and looking
        (work / "run").mkdir()
        (work / "run/balls.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")
    monkeypatch.setattr(m.Request, "runner", runner)
    balls = [tm.Change("5", 383.5, 0, True), tm.Change("6", 632.3, 0, True)]
    assert r.look_again(job / "video.mp4", balls, {"5": 376.3}, [], tmp_path / "book.npz") == {"6": 573.2}
    assert seen == [[(542.3, 632.3)]]
    assert r.look_again(job / "video.mp4", balls, {"5": 376.3, "6": 573.2}, [], tmp_path / "book.npz") == {} and len(seen) == 1
