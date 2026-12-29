import sys
from pathlib import Path

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import train_strokes as model


def test_match_isolation_and_constant_baseline():
    x = np.array([[0,1],[1,0],[1,0],[0,1],[1,0],[0,1]], dtype=float)
    y = np.asarray(["cut","pull","pull","cut","pull","cut"])
    rep, pred = model.evaluate(x,y,["a"]*3+["b"]*3)
    assert pred.tolist()==y.tolist()
    assert rep["folds"]["a"]["training_matches"]==["b"]
    assert rep["folds"]["b"]["training_matches"]==["a"]
    assert rep["constant"]["right"]==2
    assert rep["visual"]["macro_f1"]==1
    assert rep["randomly_reassigned_expected_accuracy"]==pytest.approx(5/9)


def test_cannot_evaluate_single_match():
    with pytest.raises(ValueError,match="two distinct"):
        model.evaluate(np.eye(2),["cut","pull"],["A","A"])


def test_rejected_and_unverified_never_become_human_labels():
    row={"delivery_id":"1-2-3-4","weak_shot":"defend","flags":""}
    uid = row["delivery_id"]
    assert model.selected(row,{},"shot",False) is None
    assert model.selected(row,{},"shot",True)=="defend"
    assert model.selected(row,{uid:{"status":"verified","shot":"cut"}},"shot",False)=="cut"
    for weak in (True,False):
        assert model.selected(row,{uid:{"status":"reject"}},"shot",weak) is None
    row["flags"]="check_board_gap | timing_changed"
    assert model.selected(row,{},"shot",True) is None


def test_time_window():
    pytest.importorskip("cv2")
    from extract_strokes import times
    assert times(1,20,60) == list(range(5,36,2))
    for t,fps in ((0,20),(3,20),(1,8)):
        with pytest.raises(ValueError):
            times(t,fps,60)


def test_independent_verified_fields():
    row = {"delivery_id": "1-2-3-4", "weak_length": "short", "flags": ""}
    reviews = {"1-2-3-4": {"status": "unclear", "contact": "missed", "length": "good"}}
    assert model.selected(row, reviews, "shot", False) is None
    assert model.selected(row, reviews, "side", False) is None
    assert model.selected(row, reviews, "contact", False) == "missed"
    assert model.selected(row, reviews, "length", False) == "good"
    assert model.selected(row, reviews, "length", True) is None


def test_skip_sparse_fields_in_reviewed_training(tmp_path, monkeypatch):
    import json
    ids = [f"{match}-1-0-{n}" for match in (1, 2) for n in (1, 2)]
    rows = [{"delivery_id": uid} for uid in ids]
    reviews = {uid: dict(status="verified", shot=shot) for uid, shot in zip(ids, ["cut", "pull"] * 2)}
    reviews[ids[0]]["length"] = "short"
    (tmp_path / "reviews.json").write_text(json.dumps(reviews))
    monkeypatch.setattr(model, "load_data", lambda *args: (rows, np.eye(4), [1] * 4))
    model.run(tmp_path, "s3d", False)
    metrics = json.loads((tmp_path / "experiments/s3d/verified/metrics.json").read_text())
    assert set(metrics["tasks"]) == {"shot"}
    assert set(metrics["skipped"]) == {"length", "contact", "side"}
