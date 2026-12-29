"""Exercise review preparation against small synthetic match files, without video or other local data."""

import csv
import json
import runpy
from pathlib import Path

import pytest

prepare = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "prepare_strokes.py"))


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ds = tmp_path / "match"
    ds.mkdir()
    attempts = [
        {"extras": {"wides": 1}, "runs": {"batter": 0, "total": 1}},
        {"runs": {"batter": 4, "total": 4}},
        {"runs": {"batter": 0, "total": 0}},
    ]
    for d in attempts:
        d.update(batter="JJ Roy", bowler="A Khan")
    record = {"info": {"teams": ["England", "India"]},
              "innings": [{"team": "England", "overs": [{"over": 0, "deliveries": attempts}]}]}
    (ds / "42.json").write_text(json.dumps(record), encoding="utf-8")
    balls, texts = [], []
    for i, (outcome, text) in enumerate([("wide", "down leg"), ("4", "full, sweeps for four"), ("dot", "defended")]):
        uid = f"42-0-0-{i}"
        balls.append(dict(id=uid, cricsheet=dict(uid=uid), timing="camera" if i < 2 else "scoreboard",
                          t_video=dict(shot=10 + i * 30, scoreboard=15 + i * 40), delivery=dict(id=i),
                          outcome_scoreboard="1" if i == 1 else outcome))
        texts.append(dict(id=uid, reference=text))
    write_lines(ds / "balls.jsonl", balls)
    write_lines(ds / "written.jsonl", texts)
    return ds, balls, texts


def test_cli_keeps_illegal_attempt_and_retry_without_history(match):
    ds, _, _ = match
    out = Path("data/broadcast/stroke_v1/deliveries.csv")
    cmd = ["--match", "T20I", str(ds), "written.jsonl", "--out", str(out),
           "--manifest", "absent.jsonl", "--split-dir", "absent"]
    prepare["main"](cmd)
    with out.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["delivery_id"], r["over_ball"], r["record_outcome"]) for r in rows] == [
        ("42-0-0-0", "0.1", "wide"), ("42-0-0-1", "0.1", "4")]
    assert rows[0]["flags"] == "unknown_stroke"
    assert rows[1]["flags"] == "check_board_gap | check_result | rare_stroke"
    assert rows[1]["weak_shot"] == "sweep" and rows[1]["review_status"] == "unreviewed"
    assert rows[1]["adapter_split"] == "unknown"
    assert not any(rows[1][k] for k in ("change_s", "old_shot_seconds", *prepare["REVIEW"]))
    out.write_text("already reviewed", encoding="utf-8")
    with pytest.raises(SystemExit):
        prepare["main"](cmd)
    assert out.read_text(encoding="utf-8") == "already reviewed"


def test_tsv_historical_flags_and_multiple_targets(match):
    ds, balls, _ = match
    (ds / "text.tsv").write_text(
        "England batting\t0.1\t1w\tKhan\tRoy\twide\tdown leg\n"
        "England batting\t0.1\t4\tKhan\tRoy\tfour\tfull, sweeps for four\n"
        "England batting\t0.2\t0\tKhan\tRoy\tno run\tdefended\n", encoding="utf-8")
    balls[0]["t_video"]["shot"] = 9.4
    write_lines(ds / "before_finder_v2/balls.jsonl", [balls[0]])
    write_lines(ds / "manifest.jsonl", [{"id": balls[0]["id"]}])
    targets = [dict(id="42-0-0-0-" + source, delivery_id=balls[0]["id"]) for source in ("audio", "written")]
    write_lines(ds / "train.jsonl", targets)
    prepare["build"]([("ODI", ds, "text.tsv")], ds / "review.csv", ds / "manifest.jsonl", ds)
    with (ds / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
        a, b = csv.DictReader(stream)
    assert a["change_s"] == "0.6" and a["flags"] == "timing_changed | unknown_stroke"
    assert a["adapter_split"] == "train" and b["flags"].endswith("new_candidate")
    write_lines(ds / "test.jsonl", targets[:1])
    with pytest.raises(ValueError, match="both train and test"):
        prepare["adapter_splits"](ds)


@pytest.mark.parametrize("fault", ["duplicate text", "duplicate ball", "duplicate match", "invalid shot"])
def test_bad_inputs_fail_before_creating_review(match, fault):
    ds, balls, texts = match
    matches = [("ODI", ds, "written.jsonl")]
    if fault == "duplicate text":
        write_lines(ds / "written.jsonl", texts + texts[:1])
    elif fault == "duplicate ball":
        write_lines(ds / "balls.jsonl", balls + balls[:1])
    elif fault == "duplicate match":
        matches *= 2
    else:
        balls[0]["t_video"]["shot"] = -1
        write_lines(ds / "balls.jsonl", balls)
    with pytest.raises(ValueError, match=fault.split()[0]):
        prepare["build"](matches, ds / "review.csv", ds / "manifest.jsonl", ds)
    assert not (ds / "review.csv").exists()
