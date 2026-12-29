"""Building a dataset from a broadcast's separate video and audio: finding the offset between the two from where the
commentators say "four", "six" and "out", and cutting each ball's call out of the transcript."""

import random

import pytest

from commentary.data.broadcast import choose_offset, estimate_offset, loudness_offset, says_outcome, text_between, windows

OUTCOMES = ["dot", "1", "4", "dot", "6", "1", "wicket", "2", "dot", "4", "1", "6", "dot", "1", "wicket", "4"]


def _balls(gap: float = 35.0):
    return [{"t_ref": 20.0 + i * gap, "outcome": o} for i, o in enumerate(OUTCOMES)]


def _words(balls, true_offset: float, seed: int = 0):
    """What a commentary track might hold, in audio time (video time - true_offset)."""
    rng = random.Random(seed)
    say = {"4": "four", "6": "six", "wicket": "out"}
    words = []
    for b in balls:
        a = b["t_ref"] - true_offset
        words += [[a - 0.5, a - 0.2, "bowls", 0.9], [a + 0.3, a + 0.6, "and", 0.9]]
        if b["outcome"] in say:
            t = a + rng.uniform(1.0, 4.0)
            words.append([t, t + 0.3, say[b["outcome"]] + "!", 0.9])
        words.append([a + 15, a + 15.3, "lovely", 0.9])
    for _ in range(4):  # "four" said when nothing happened: a chase equation, a field change
        t = rng.uniform(0, balls[-1]["t_ref"])
        words.append([t, t + 0.3, "four", 0.9])
    return sorted(words)


def test_the_offset_is_found_from_where_boundary_and_wicket_words_fall():
    balls = _balls()
    for true in (0.0, 7.3, -12.6, 41.0):
        est = estimate_offset(_words(balls, true), balls)
        assert abs(est["offset_s"] - true) <= 1.0, (true, est)
        assert est["confident"] and est["matched"] == est["of"] == 7


def test_no_boundary_or_wicket_words_is_not_confident():
    balls = _balls()
    words = [w for w in _words(balls, 5.0) if w[2] not in ("four!", "six!", "out!", "four")]
    assert not estimate_offset(words, balls)["confident"]


def test_balls_only_a_few_seconds_apart_still_line_up():
    balls = _balls(gap=8.0)  # a highlights package: one ball every 8 s
    est = estimate_offset(_words(balls, 2.5, seed=3), balls)
    assert abs(est["offset_s"] - 2.5) <= 1.0 and est["confident"]


def test_the_audio_is_loudest_after_boundaries_and_wickets():
    np = pytest.importorskip("numpy")
    balls = _balls()
    rng = np.random.default_rng(0)
    true = 9.4
    db = rng.normal(-30, 1.5, int((balls[-1]["t_ref"] + 60) / 0.1))
    for b in balls:
        if b["outcome"] in ("4", "6", "wicket"):  # the roar, in audio time
            a = int((b["t_ref"] - true + 3.0) / 0.1)
            db[a:a + 50] += 8
    est = loudness_offset(db, balls)
    assert est["confident"] and abs(est["offset_s"] - true) <= 0.5


def test_the_file_start_times_win_unless_an_estimate_clearly_disagrees():
    sure = {"offset_s": 2.4, "confident": True}
    unsure = {"offset_s": 2.4, "confident": False}
    assert choose_offset(None, unsure, unsure, -0.04) == (-0.04, "file start times (unchecked: neither speech nor loudness was sure)")
    assert choose_offset(None, unsure, sure, 2.0)[0] == 2.0  # agrees within 1.5 s: the exact start times
    assert choose_offset(None, unsure, sure, -0.04)[0] == 2.4  # the audio was cut 2.5 s late: the estimate
    assert choose_offset(None, sure, unsure, 1.0)[0] == 2.4  # speech must agree within 1 s
    assert choose_offset(7.0, sure, sure, -0.04) == (7.0, "given")


def test_a_call_never_runs_into_the_next_ball_and_context_stops_there_too():
    w = windows([10.0, 14.0, 100.0], pre=1.0, call_s=8.0, context_s=45.0)
    assert w[0] == (9.0, 13.0, 13.0)  # the next ball is 4 s later
    assert w[1] == (13.0, 22.0, 67.0)
    assert w[2][0] == 99.0 and w[2][1] == 108.0 and w[2][2] == 153.0


def test_text_between_takes_the_words_that_start_in_the_window():
    words = [[1.0, 1.4, "short", 1], [1.5, 1.9, "and", 1], [2.0, 2.5, "pulled", 1], [9.9, 10.4, "away", 1]]
    starts = [w[0] for w in words]
    assert text_between(starts, words, 1.5, 9.9) == "and pulled"
    assert text_between(starts, words, 20, 30) == ""


def test_says_outcome_only_for_boundaries_and_wickets():
    assert says_outcome("6", "That's gone all the way, SIX!") is True
    assert says_outcome("4", "Driven, no run") is False
    assert says_outcome("wicket", "Edged and taken!") is True
    assert says_outcome("1", "pushed for one") is None


# --- the Cricsheet record: what each ball was


def _d(batter, bowler, bat=0, extras=None, wicket=None, non_striker="X Other"):
    extra_runs = sum((extras or {}).values())
    d = {"batter": batter, "bowler": bowler, "non_striker": non_striker,
         "runs": {"batter": bat, "extras": extra_runs, "total": bat + extra_runs}}
    if extras:
        d["extras"] = extras
    if wicket:
        d["wickets"] = [wicket]
    return d


def _match(tmp_path):
    import json

    inn1 = [{"over": 0, "deliveries": [
        _d("A Roy", "B Kumar"),                                    # 0.1 dot
        _d("A Roy", "B Kumar", extras={"wides": 1}),               # wide: the next legal ball is still 0.2
        _d("A Roy", "B Kumar", bat=4),                             # 0.2 four
        _d("A Roy", "B Kumar", extras={"legbyes": 1}),             # 0.3 leg-bye: the board shows "1"
        _d("C Malan", "B Kumar", wicket={"kind": "caught", "player_out": "C Malan"}),  # 0.4
        _d("D Buttler", "B Kumar", bat=1, wicket={"kind": "run out", "player_out": "A Roy"}, non_striker="A Roy"),
    ]}]
    inn2 = [{"over": 0, "deliveries": [_d("E Sharma", "F Willey"), _d("E Sharma", "F Willey", bat=6)]}]
    data = {"info": {"teams": ["England", "India"], "overs": 20, "balls_per_over": 6},
            "innings": [{"team": "England", "overs": inn1}, {"team": "India", "overs": inn2}]}
    p = tmp_path / "999.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_whisper_is_told_the_names_the_record_has_and_the_ones_it_lacks():
    from commentary.data.broadcast import name_hints

    cs = {"teams": ["England", "India"], "venue": "Trent Bridge",
          "players": ["JJ Roy", "RJW Topley", "V Kohli", "SA Yadav", "Ravi Bishnoi", "Avesh Khan"]}
    assert name_hints(cs) == "England, India, Trent Bridge, Roy, Topley, Kohli, Yadav, Ravi Bishnoi, Avesh Khan"
    assert name_hints(cs, "Suryakumar Yadav, roy , Jos Buttler") == (  # a full name takes the surname's place
        "England, India, Trent Bridge, roy, Topley, Kohli, Suryakumar Yadav, Ravi Bishnoi, Avesh Khan, Jos Buttler")
    assert name_hints(None) is None and name_hints(None, "Jos Buttler") == "Jos Buttler"


def test_the_transcript_cache_is_kept_only_for_the_same_hotwords(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace as NS

    import commentary.data.transcribe as T

    np = pytest.importorskip("numpy")
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"x")
    out = tmp_path / "transcript.json"
    out.write_text(json.dumps({"audio": T._fingerprint(audio), "model": "m", "language_asked": "en", "hotwords": "Roy",
                               "words": ["cached"]}), encoding="utf-8")
    asked = []

    class Model:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, samples, **k):
            asked.append(k["hotwords"])
            return [], NS(language="en", language_probability=1.0, duration=len(samples) / 16000)

    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=Model))
    monkeypatch.setattr(T, "load_audio", lambda *a, **k: np.zeros(16000 * 5, np.float32))
    assert T.transcribe(audio, out, "m", "en", hotwords="Roy", log=lambda m: None)["words"] == ["cached"]
    res = T.transcribe(audio, out, "m", "en", hotwords="Roy, Kohli", log=lambda m: None)
    assert asked == ["Roy, Kohli"] and res["hotwords"] == "Roy, Kohli" and res["words"] == []


def test_the_record_gives_the_board_before_and_after_every_delivery(tmp_path):
    from commentary.data.broadcast import cricsheet_deliveries

    cs = cricsheet_deliveries(_match(tmp_path))
    d = cs["deliveries"]
    assert cs["total_balls"] == 120 and cs["match_id"] == "999"
    assert [(x["over"], x["before"], x["after"], x["outcome"]) for x in d[:4]] == [
        ("0.1", (0, 0, 0), (0, 0, 1), "dot"),
        ("0.2", (0, 0, 1), (1, 0, 1), "wide"),
        ("0.2", (1, 0, 1), (5, 0, 2), "4"),
        ("0.3", (5, 0, 2), (6, 0, 3), None),  # leg-bye: no contract outcome
    ]
    assert d[3]["drop"] and d[4]["wicket_type"] == "caught" and d[4]["after"] == (6, 1, 4)
    assert d[5]["dismissed"] == "A Roy" and d[5]["runs"] == 1
    assert d[6]["innings"] == 1 and d[6]["batting"] == "India" and d[6]["bowling"] == "England" and d[6]["before"] == (0, 0, 0)


def _ev(before, after, t=0.0, legal=True):
    from types import SimpleNamespace as NS

    return {"ev": NS(before=NS(runs=before[0], wickets=before[1], balls=before[2]),
                     after=NS(runs=after[0], wickets=after[1], balls=after[2]), t_change=t, legal=legal)}


def test_each_scoreboard_ball_is_paired_with_the_delivery_that_moved_the_board_the_same_way(tmp_path):
    from commentary.data.broadcast import cricsheet_deliveries, join_cricsheet

    d = cricsheet_deliveries(_match(tmp_path))["deliveries"]
    rows = [
        _ev((0, 0, 0), (0, 0, 1), 10),    # 0.1
        _ev((0, 0, 1), (5, 0, 2), 50),    # the wide and the four read as one change: nothing in the record moves the board so
        _ev((5, 0, 2), (6, 0, 3), 90),    # the leg-bye
        _ev((0, 0, 0), (0, 0, 1), 900),   # second innings, first ball: the same board change as 0.1, found after it
        _ev((0, 0, 1), (6, 0, 2), 940),
    ]
    join_cricsheet(rows, d)
    got = [r["cricsheet"]["uid"] if r["cricsheet"] else None for r in rows]
    assert got == ["999-0-0-0", None, "999-0-0-3", "999-1-0-0", "999-1-0-1"]


def test_the_event_from_the_record_has_the_names_and_the_wicket(tmp_path):
    from commentary.data.broadcast import cricsheet_deliveries, cricsheet_event
    from commentary.schema import Event

    d = cricsheet_deliveries(_match(tmp_path))["deliveries"]
    caught = cricsheet_event(d[4], 131.0)
    Event.model_validate(caught)
    assert caught["match_context"] == {"batting_team": "England", "bowling_team": "India", "over": "0.4", "score": "6/0",
                                       "batter": "C Malan", "bowler": "B Kumar"}
    assert caught["delivery"]["wicket_type"] == "caught" and caught["delivery"]["speed_kmh"] == 131.0
    assert "dismissed" not in caught["delivery"]  # the batter on strike
    run_out = cricsheet_event(d[5], None)["delivery"]
    assert run_out["dismissed"] == "A Roy" and run_out["runs"] == 1


def test_a_ball_that_reached_the_board_in_pieces_or_without_its_over_count_still_matches(tmp_path):
    from commentary.data.broadcast import cricsheet_deliveries, join_cricsheet

    d = cricsheet_deliveries(_match(tmp_path))["deliveries"]
    rows = [
        _ev((0, 0, 0), (0, 0, 0), 10),                # 0.1, over count unreadable: the tracker assumed a legal ball
        _ev((0, 0, 1), (1, 0, 1), 50, legal=False),   # the wide
        _ev((1, 0, 1), (3, 0, 2), 90),                # the four, read as 2 ...
        _ev((3, 0, 2), (5, 0, 2), 94, legal=False),   # ... and 2 more 4 s later (taken for an extra)
        _ev((5, 0, 2), (6, 0, 3), 130),               # the leg-bye
    ]
    join_cricsheet(rows, d)
    assert [r["cricsheet"]["uid"] if r["cricsheet"] else None for r in rows] ==         ["999-0-0-0", "999-0-0-1", "999-0-0-2", None, "999-0-0-3"]
    assert [r["merged"] for r in rows] == [False, False, False, True, False]


def test_changes_far_apart_are_never_merged_into_one_ball(tmp_path):
    from commentary.data.broadcast import cricsheet_deliveries, join_cricsheet

    d = cricsheet_deliveries(_match(tmp_path))["deliveries"]
    rows = [_ev((1, 0, 1), (3, 0, 2), 90), _ev((3, 0, 2), (5, 0, 2), 400, legal=False)]  # 5 min apart
    join_cricsheet(rows, d)
    assert [r["cricsheet"] for r in rows] == [None, None] and not any(r["merged"] for r in rows)


def _fake_build(tmp_path, monkeypatch, said):
    """The whole build, with the transcript and the scoreboard scan faked: 0.1 (a dot), the wide, the four in two
    pieces, and the leg-bye the board shows as a single. said: {scoreboard time: call}."""
    import json

    import commentary.data.broadcast as B
    import commentary.data.transcribe as T
    from commentary.studio.tracker import State, TrackedBall

    np = pytest.importorskip("numpy")

    def ball(i, t, before, after, outcome, legal=True):
        return {"ev": TrackedBall(id=i, kind="ball", t=t + 1, t_change=t, before=State(*before), after=State(*after),
                                  outcome=outcome, legal=legal, over=f"0.{i}", speed=130.0), "delivery": None}

    scan = {"balls": [ball(1, 20, (0, 0, 0), (0, 0, 1), "dot"), ball(2, 50, (0, 0, 1), (1, 0, 1), "wide", legal=False),
                      ball(3, 80, (1, 0, 1), (3, 0, 2), "2"), ball(4, 84, (3, 0, 2), (5, 0, 2), "no-ball", legal=False),
                      ball(5, 120, (5, 0, 2), (6, 0, 3), "1")],
            "resyncs": 0, "deliveries": 0, "frames": 1, "readings": 1, "scan_s": 0.0}
    words = [[t - 3 + 0.3 * k - 1, t - 3 + 0.3 * k - 0.8, w, 0.9] for t, s in said.items() for k, w in enumerate(s.split())]
    tr = {"words": words, "model": "m", "language": "en", "language_probability": 1.0, "duration_s": 200.0, "speech_s": 50.0,
          "transcribe_s": 1.0, "realtime_factor": 0.01}
    monkeypatch.setattr(T, "transcribe", lambda *a, **k: tr)
    monkeypatch.setattr(T, "load_audio", lambda *a, **k: np.zeros(16000 * 200, np.float32))
    monkeypatch.setattr(B, "cached_scan", lambda *a, **k: scan)
    monkeypatch.setattr(B, "container_start", lambda p: 0.0)

    s = B.build("v.mp4", "a.m4a", str(tmp_path / "out"), {}, "runs/wkts", "", "", "m", "en", offset=0.0,
                log=lambda m: None, cricsheet=str(_match(tmp_path)))
    out = {n: [json.loads(x) for x in (tmp_path / "out" / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
           for n in ("balls", "sft", "sft_style")}
    return s, out["balls"], out["sft"], out["sft_style"]


def test_build_with_the_record_writes_its_facts_and_keeps_only_confirmed_calls(tmp_path, monkeypatch):
    s, rows, sft, style = _fake_build(tmp_path, monkeypatch, {
        50: "wide down the leg side, called a wide", 80: "driven through the covers for four",
        120: "off the pad and they take one"})
    assert [(r["over"], r["outcome"], r["outcome_scoreboard"], r["keep"]) for r in rows] == [
        ("0.1", "dot", "dot", False),   # nothing said
        ("0.2", "wide", "wide", True),
        ("0.2", "4", "2", True),        # the record's four, not the board's first piece
        ("0.3", "1", "1", False),       # a leg-bye: the contract can't say it
    ]
    assert rows[2]["event"]["match_context"]["batter"] == "A Roy" and rows[2]["event"]["delivery"]["speed_kmh"] == 130.0
    assert [x["id"] for x in sft] == ["999-0-0-1", "999-0-0-2"]
    assert s["cricsheet"]["balls_matched"] == 4 and s["cricsheet"]["board_changes_merged"] == 1
    assert "A Roy" in (tmp_path / "out" / "review.md").read_text(encoding="utf-8")
    assert style == [] and rows[0]["problems"] == ["nothing said"]


def test_only_calls_that_name_the_outcome_are_kept(tmp_path, monkeypatch):
    """The teacher's bar: a dot must read as a dot, a four as a four. A call that only leaves it unsaid goes to
    sft_style.jsonl; a short or blocked one goes nowhere."""
    s, rows, sft, style = _fake_build(tmp_path, monkeypatch, {
        20: "good length, well left alone outside off", 50: "wide", 80: "can he get it past the sweeper? he does"})
    assert [(r["over"], r["keep"], r["outcome_unsaid"]) for r in rows[:3]] == [
        ("0.1", False, True), ("0.2", False, False), ("0.2", False, True)]
    assert "too short" in rows[1]["problems"]
    assert sft == [] and [x["id"] for x in style] == ["999-0-0-0", "999-0-0-2"]
    assert s["outcome_unsaid"] == 2
    s, rows, sft, style = _fake_build(tmp_path, monkeypatch, {80: "four, what a bloody shit shot that is"})
    assert rows[2]["problems"] == ["blocked word"] and sft == style == []


def test_balls_are_found_again_from_saved_ocr_text_and_paired_with_the_camera(tmp_path):
    """The scan keeps the OCR text; a better parsing rule then needs no new OCR. Here the chase box cuts off
    "balls" ("from 33k"), which the current rules read as 87 balls bowled."""
    from types import SimpleNamespace as NS

    from commentary.data.broadcast import pair_balls, track

    raw = [(t / 2, {"score": "142-3", "overs": "Need 74 from 33k"}) for t in range(0, 20)]
    raw += [(10 + t / 2, {"score": "146-3", "overs": "Need 70 from 32k"}) for t in range(0, 20)]
    events = track(raw, "runs/wkts", 120)
    assert [(e.kind, e.outcome, e.over) for e in events] == [("ball", "4", "14.4")]
    shot = NS(t_shot=6.5, t_end=8.0)
    balls, resyncs = pair_balls(events, [NS(t_shot=2.0, t_end=3.0), shot])
    assert resyncs == 0 and balls[0]["delivery"] is shot
    assert track(raw, "runs/wkts", None) == []  # without the match length the chase box says nothing


def test_a_scan_from_older_finder_rules_keeps_its_ocr_and_times_the_deliveries_again(tmp_path, monkeypatch):
    """The OCR is the slow part (37 min for a T20); when only the delivery finder's rules change, only it re-runs."""
    import pickle

    import commentary.data.broadcast as B
    from commentary.studio.views import FINDER_VERSION

    video = tmp_path / "match.mp4"
    video.write_bytes(b"not really a video")
    st = video.stat()
    key = {"video": "match.mp4", "bytes": st.st_size, "mtime": int(st.st_mtime), "regions": {"score": [0, 0, 1, 1]}, "fps": 4.0}
    raw = [(t / 2, {"score": "10-0", "overs": "1.1"}) for t in range(8)] + [(4 + t / 2, {"score": "14-0", "overs": "1.2"}) for t in range(8)]
    with open(tmp_path / "scan.pkl", "wb") as f:  # as written before the finder had a version
        pickle.dump({"key": key, "scan": {"raw": raw, "finder_deliveries": [], "frames": 100, "readings": 16, "deliveries": 0}}, f)
    calls = []

    def finder(v, fps, log):
        calls.append((v, fps))
        return ["a delivery"]

    monkeypatch.setattr(B, "find_deliveries", finder)
    monkeypatch.setattr(B, "scan_video", lambda *a, **k: pytest.fail("the OCR must not run again"))
    monkeypatch.setattr(B, "pair_balls", lambda events, deliveries: (list(deliveries), 0))
    out = B.cached_scan(tmp_path, str(video), {"score": [0, 0, 1, 1]}, "runs/wkts", 4.0, None, log=lambda *_: None)
    assert calls == [(str(video), 4.0)] and out["balls"] == ["a delivery"] and out["deliveries"] == 1
    saved = pickle.loads((tmp_path / "scan.pkl").read_bytes())["scan"]
    assert saved["finder_version"] == FINDER_VERSION and saved["raw"] == raw
    B.cached_scan(tmp_path, str(video), {"score": [0, 0, 1, 1]}, "runs/wkts", 4.0, None, log=lambda *_: None)
    assert len(calls) == 1  # now current: nothing runs again


def test_an_over_count_that_lost_its_point_is_read_from_the_count_before_it():
    from commentary.data.broadcast import track

    def board(t0, score, overs, n=12):
        return [(t0 + k / 4, {"score": score, "overs": overs}) for k in range(n)]

    # 1.1, then "12 /20" (1.2 with its point lost, not 12 overs), then 1.3
    raw = board(0, "2-1", "P 1.1 /20") + board(10, "2-1", "P 12 /20") + board(20, "3-1", "P 1.3 /20")
    assert [(e.kind, e.outcome, e.over) for e in track(raw, "runs/wkts", 120)] == [("ball", "dot", "1.2"), ("ball", "1", "1.3")]
    # 11.5, then "12 /20": here it is the end of the 12th over
    raw = board(0, "90-3", "11.5 /20") + board(10, "91-3", "12 /20")
    assert [(e.outcome, e.over) for e in track(raw, "runs/wkts", 120)] == [("1", "11.6")]
