"""Vision commentator data: joining text commentary to the record, and cutting it to what the model can know."""

from commentary.data.vision_sft import aliases, clean_target, code_runs, join_text, same_player
from commentary.vision_line import facts_text, request_body, tidy, user_text


def test_outcome_codes_give_the_runs_the_record_counts():
    assert [code_runs(c) for c in ("0", "1", "4", "W", "1W", "1w", "1lb", "1b", "2nb", "5nb")] == [0, 1, 4, 0, 1, 1, 1, 1, 2, 5]
    assert code_runs("x") is None


def test_text_names_match_the_record_by_surname_or_initial():
    assert same_player("Harshal", "HV Patel") and same_player("Rohit Sharma", "RG Sharma")
    assert same_player("Moeen Ali", "MM Ali") and same_player("Ravi Bishnoi", "Ravi Bishnoi")
    assert not same_player("Harshal", "SA Yadav") and not same_player("Roy", "JC Buttler")


def _d(uid, team, over, before, after, batter, bowler):
    return {"uid": uid, "batting": team, "over": over, "before": before, "after": after, "batter": batter, "bowler": bowler}


def test_text_rows_join_the_record_in_order_and_disagreements_are_left_out():
    ds = [_d("m-0-0-0", "England", "0.1", (0, 0, 0), (0, 0, 1), "JJ Roy", "Avesh Khan"),
          _d("m-0-0-1", "England", "0.2", (0, 0, 1), (1, 0, 1), "JJ Roy", "Avesh Khan"),
          _d("m-0-0-2", "England", "0.2", (1, 0, 1), (5, 0, 2), "JJ Roy", "Avesh Khan")]
    row = lambda over, code, batter="Roy": {"team": "England", "over": over, "code": code, "bowler": "Avesh Khan",
                                            "batter": batter, "event": "", "text": "x"}
    joined, problems = join_text(ds, [row("0.1", "0"), row("0.2", "1w"), row("0.2", "6")])
    assert list(joined) == ["m-0-0-0", "m-0-0-1"] and problems == ["England 0.2: runs differ (0.2 6 Avesh Khan to Roy)"]


def test_the_target_keeps_what_the_frames_show_and_drops_what_they_cant():
    roles = {"Kohli": {"Kohli", "V Kohli"}, "the bowler": {"Willey", "DJ Willey"}, "the fielder": {"Roy", "JJ Roy", "Pant"}}
    text = ("out, and that was coming! Kohli charges and chips it to mid-off, where Roy dives forward. Pant's pads "
            "were in the way. 131kph, a slower one. Replays show it carried")
    assert clean_target(text, roles) == ("Out, and that was coming! Kohli charges and chips it to mid-off, where the "
                                         "fielder dives forward. the fielder's pads were in the way.")
    assert clean_target("SKY reaches fifty from 30 balls.", {"Suryakumar": aliases("SA Yadav", {"Suryakumar"})}) is None
    assert clean_target("appeal, and Alex Wharf signals wide. Down leg, misses the flick", {}, ["Wharf"]) == (
        "Down leg, misses the flick")


def test_nicknames_and_first_names_are_aliases_but_initials_are_not():
    assert aliases("SA Yadav", {"Suryakumar"}) >= {"SA Yadav", "Yadav", "Suryakumar", "SKY"}
    assert "SA" not in aliases("SA Yadav", set()) and "Ravi" in aliases("Ravi Bishnoi", set())


def _event(**d):
    return {"match_context": {"batting_team": "England", "bowling_team": "India", "over": "16.3", "score": "168/3",
                              "batter": "Malan", "bowler": "Ravi Bishnoi"},
            "delivery": {"speed_kmh": 92.0, "outcome": "wicket", "wicket_type": "caught", **d}}


def test_the_prompt_gives_the_facts_and_says_which_frames_are_which():
    assert facts_text(_event()) == ("Over 16.3: Ravi Bishnoi to Malan. Score before the ball: England 168/3. "
                                    "Speed: 92 km/h. Result: OUT, caught.")
    e = _event(outcome="4", speed_kmh=None)
    e["match_context"].update(batter=None, bowler=None)
    assert facts_text(e) == "Over 16.3. Score before the ball: England 168/3. Result: FOUR."
    assert user_text(_event(), 3, 2, 2).splitlines()[0].endswith("Frames 6-7: just before the scoreboard showed the wicket.")
    body = request_body([b"a", b"b", b"c", b"d", b"e"], _event(outcome="1"), 3, 2)
    assert len(body["messages"][1]["content"]) == 6 and "Result: 1 run." in body["messages"][1]["content"][-1]["text"]


def test_tidy_keeps_one_line_within_the_word_limit():
    long = "Full and wide, driven hard. " + " ".join(["word"] * 45)
    assert tidy(long) == "Full and wide, driven hard." and tidy(' "Short,\n pulled away" ') == "Short, pulled away"
