"""Semantic cache replay: when a line is reused, when that counts as wrong, and what the numbers mean. No model needed."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from commentary.eval.factcheck import check
from commentary.prompt import STUDENT_SYSTEM, render_event
from commentary.template import template_line

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "semantic_cache_test.py"
spec = importlib.util.spec_from_file_location("semantic_cache_test", SCRIPT)
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def ball(outcome="4", batter="A Example", bowler="B Sample", over="3.1", score="20/0", **delivery):
    event = {
        "match_context": {"batting_team": "Reds", "bowling_team": "Blues", "over": over, "score": score, "batter": batter, "bowler": bowler},
        "delivery": {"speed_kmh": None, "line": None, "length": None, "shot": None, "outcome": outcome, "wicket_type": None, **delivery},
    }
    return {"event": event, "line": template_line(event)}


def test_four_and_six_share_nearly_all_words_but_the_reused_line_is_wrong():
    four, six = ball("4"), ball("6")
    verdict = sc.judge(four, six)
    assert verdict["fact"] and not verdict["player"] and verdict["any"]
    assert not sc.judge(four, four)["any"]


def test_the_fact_checker_does_not_see_a_wrong_name_so_it_is_counted_here():
    source, other_batter = ball(), ball(batter="C Another")
    assert check(other_batter["event"], source["line"]).errors == []
    verdict = sc.judge(source, other_batter)
    assert verdict["player"] and verdict["player_only"] and verdict["any"] and not verdict["fact"]
    assert sc.judge(source, ball(bowler="D Fourth"))["player"]


def test_a_name_counts_as_wrong_only_if_the_line_says_it_and_the_ball_has_somebody_else():
    source = ball()
    assert not sc.judge(source, ball(batter=None, bowler=None))["player"]  # the event does not say who it is
    assert not sc.judge(source, ball(batter="Z Example"))["player"]  # same surname: the listener hears no mistake
    assert not sc.wrong_player("Four! Lovely shot.", source["event"], ball(batter="C Another")["event"])


def test_details_of_the_earlier_ball_are_counted_apart():
    source = ball("dot", speed_kmh=140.0, length="good", line="off stump", shot="left alone")
    same_result = ball("dot", length="yorker", line="off stump")
    verdict = sc.judge(source, same_result)
    assert verdict["detail"] and verdict["detail_only"] and not verdict["any"]
    assert not sc.judge(source, ball("dot"))["detail"]  # nothing given, so nothing to contradict
    assert sc.judge(source, ball("dot", speed_kmh=90.0))["detail"] and not sc.judge(source, ball("dot", speed_kmh=141.0))["detail"]
    assert not sc.wrong_detail("No run.", source["event"], same_result["event"], [])


def test_a_hit_needs_the_threshold_takes_the_nearest_and_stores_nothing():
    #            ball 1 is near 0; ball 2 is near 1 but 1 was a hit, so only 0 is in the cache; ball 3 is nearest to 2
    sims = np.array([[1, 0.95, 0.80, 0.70], [0.95, 1, 0.97, 0.70], [0.80, 0.97, 1, 0.92], [0.70, 0.70, 0.92, 1]])
    assert sc.replay(sims, 0.90) == [None, 0, None, 2]
    assert sc.replay(sims, 0.95) == [None, 0, None, None]  # at least the threshold, so 0.95 itself is a hit
    assert sc.replay(sims, 0.99) == [None] * 4


def test_entries_expire_counted_from_when_they_were_written():
    sims = np.ones((5, 5))
    assert sc.replay(sims, 0.9) == [None, 0, 0, 0, 0]
    assert sc.replay(sims, 0.9, max_age=1) == [None, 0, None, 2, None]


def test_exact_match_cache_answers_only_the_same_text():
    assert sc.replay_exact(["a", "b", "a", "A", "b", "a"]) == [None, None, 0, None, 1, 0]


def test_shares_of_wrong_lines_are_shares_of_the_hits():
    ok = {"fact": False, "player": False, "any": False, "player_only": False, "detail": False, "detail_only": False}
    row = sc.tally([ok, ok, ok, {**ok, "fact": True, "any": True}], 10)
    assert row["hits"]["share"] == 0.4 and row["wrong"]["any"]["share"] == 0.25
    lo, hi = row["wrong"]["any"]["ci95"]
    assert (round(lo, 3), round(hi, 3)) == (0.046, 0.699)  # Wilson for 1 of 4
    assert sc.tally([], 10)["wrong"]["any"] == {"count": 0, "share": None, "ci95": None}


def test_the_lowest_safe_threshold_must_hold_for_every_higher_one_and_an_empty_cache_is_not_safe():
    def row(hits, wrong):
        return {"hits": {"count": hits}, "wrong": {"any": {"share": wrong / hits if hits else None}}}

    assert sc.lowest_safe({0.8: row(500, 1), 0.9: row(300, 60), 0.95: row(200, 1), 0.97: row(150, 0), 0.99: row(0, 0)})["threshold"] == 0.95
    assert sc.lowest_safe({0.9: row(300, 60), 0.95: row(10, 1), 0.99: row(0, 0)}) is None


def test_both_embedded_texts_come_from_the_production_prompt():
    event = ball()["event"]
    assert sc.VARIANTS["user"](event) == render_event(event)
    assert STUDENT_SYSTEM in sc.VARIANTS["system+user"](event) and sc.VARIANTS["system+user"](event).endswith(render_event(event))


def test_fake_embedder_is_repeatable_and_gives_unit_vectors():
    a, b = sc.FakeEmbedder().encode(["one two three", "one two four"]), sc.FakeEmbedder().encode(["one two three", "one two four"])
    assert np.array_equal(a, b) and np.allclose(np.linalg.norm(a, axis=1), 1)
    assert 0 < float(a[0] @ a[1]) < 1


def test_vectors_are_kept_between_runs_without_the_text(tmp_path):
    texts = [f"ball number {i}" for i in range(100)]
    store = sc.VectorStore(tmp_path / "v.npz")
    assert store.fill(texts, sc.FakeEmbedder(), seconds=0) == 100
    assert store.fill(texts, sc.FakeEmbedder(), seconds=30) == 0
    again = sc.VectorStore(tmp_path / "v.npz")
    assert again.fill(texts, None, seconds=30) == 0  # nothing left to embed, so no embedder is needed
    assert np.array_equal(again.matrix(texts), sc.FakeEmbedder().encode(texts))
    with np.load(tmp_path / "v.npz") as f:
        assert all(len(k) == 64 and "ball" not in k for k in f["keys"].tolist())


def test_fake_numbers_cannot_land_in_the_report():
    with pytest.raises(SystemExit):
        sc.main(["--embedder", "fake"])


def test_whole_run_with_invented_balls(tmp_path, monkeypatch):
    test_set = [ball(o, over=f"{i}.1", score=f"{20 + i}/0") for i, o in enumerate(["4", "6", "4", "dot", "1", "4"])]
    match = [ball(o, over=f"0.{i + 1}", score=f"{i}/0") for i, o in enumerate(["1", "dot", "dot", "2", "6"])]
    monkeypatch.setattr(sc, "load_test_set", lambda limit=None: test_set)
    monkeypatch.setattr(sc, "load_matches", lambda count: {"m1": match, "m2": match})
    assert sc.main(["--embedder", "fake", "--out", str(tmp_path)]) == 0
    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    matches = results["sets"]["matches"]
    assert (results["sets"]["test_set"]["balls"], matches["balls"], matches["caches"]) == (6, 10, 2)
    assert matches["exact_match_cache"]["hits"]["count"] == 0  # one cache per match: the twin match does not help
    for entry in matches["variants"].values():
        hits = [hits for _, hits, _ in entry["grid"]]
        assert hits[0] >= hits[-1] and len(hits) == 200 and set(entry["thresholds"]) == {f"{t:.3f}" for t in sc.SHOWN} and set(entry["with_expiry"]) == set(sc.TTLS)
    svg = (tmp_path / "chart.svg").read_text(encoding="utf-8")
    assert "prefers-color-scheme:dark" in svg and "Example" not in svg
    assert "Reds" not in (tmp_path / "results.json").read_text(encoding="utf-8")
