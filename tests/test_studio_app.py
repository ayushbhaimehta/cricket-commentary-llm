"""Studio server pieces that don't need OpenCV or Tesseract: live socket, manual calls, captions, variety."""

import json

import pytest
from fastapi.testclient import TestClient

from commentary.studio import app as studio
from commentary.studio import pipeline


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_DATA", str(tmp_path))
    monkeypatch.setenv("COMMENTARY_API", "http://127.0.0.1:9")  # nothing listens there
    seen = []

    async def fake_line(self, event, variety=None):
        seen.append(event)
        return {"text": f"line for {event['delivery']['outcome']}", "latency_ms": 5, "model": "fake", "guardrail": "pass"}

    monkeypatch.setattr(studio.Commentator, "line", fake_line)
    with TestClient(studio.create_app()) as c:
        c.seen = seen
        yield c


def test_index_presets_and_health_when_the_api_is_down(client):
    assert client.get("/").status_code == 200
    presets = client.get("/api/presets").json()
    assert {"channel9-2017", "icc-2019"} <= presets.keys()
    assert all({"score", "overs"} <= p["regions"].keys() for p in presets.values())
    h = client.get("/api/health").json()
    assert h["studio"] == "ok" and h["api"]["status"] == "unreachable"


def test_upload_rejects_non_video(client):
    r = client.post("/api/uploads", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_unknown_upload_is_404(client):
    assert client.get("/api/uploads/" + "0" * 32).status_code == 404
    assert client.get("/api/uploads/../../etc").status_code == 404


def test_live_socket_called_balls_keep_score(client):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_text(json.dumps({"type": "setup", "batting_team": "India", "bowling_team": "Australia",
                                 "start_score": "45/2", "start_overs": "6.3", "reset_manual": True}))
        assert ws.receive_json()["type"] == "setup_ok"
        ws.send_text(json.dumps({"type": "manual", "outcome": "4", "t": 1.0, "batter": "Kohli", "bowler": "Starc"}))
        msgs = [ws.receive_json() for _ in range(3)]
        assert [m["type"] for m in msgs] == ["manual_board", "ball", "line"]
        assert msgs[0]["score"] == "49/2" and msgs[0]["overs"] == "6.4"
        mc = msgs[1]["event"]["match_context"]
        assert (mc["score"], mc["over"], mc["batter"], mc["bowler"], mc["batting_team"]) == ("45/2", "6.4", "Kohli", "Starc", "India")
        assert msgs[2]["text"] == "line for 4" and msgs[2]["id"] == msgs[1]["id"]

        ws.send_text(json.dumps({"type": "manual", "outcome": "wide", "t": 2.0}))
        msgs = [ws.receive_json() for _ in range(3)]
        assert msgs[0]["score"] == "50/2" and msgs[0]["overs"] == "6.4"  # an extra: no ball added
        assert msgs[1]["event"]["match_context"]["over"] == "6.5"

        ws.send_text(json.dumps({"type": "manual", "outcome": "boundary!"}))
        assert ws.receive_json()["type"] == "error"
    assert len(client.seen) == 2


def test_manual_board():
    b = studio.ManualBoard(100, 2, 60)
    for o, r in [("1", None), ("wide", None), ("wicket", 1), ("no-ball", 4), ("6", None), ("dot", None)]:
        b.apply(o, r)
    assert (b.runs, b.wickets, b.balls) == (100 + 1 + 1 + 1 + 5 + 6, 3, 64)


def test_setup_drops_bad_boxes():
    s = studio.Setup(regions={"score": [0.1, 0.8, 0.1, 0.05], "overs": [0.1, 0.8, 0, 0.05], "bogus": [0, 0, 1, 1], "bowler": [1.2, 0, 0.1, 0.1]})
    assert s.clean_regions() == {"score": [0.1, 0.8, 0.1, 0.05]}


def test_variety_asks_for_a_hotter_line_when_the_ball_repeats():
    v = studio.Variety()
    ev = {"match_context": {"batter": "Gunarathne", "bowler": "Henriques"}, "delivery": {"outcome": "6"}}
    assert v.temperature_for(ev) is None
    v.remember(ev, "Henriques bowls a full delivery and Gunarathne absolutely smashes it over the boundary for six!")
    assert v.temperature_for(ev) == 0.9
    assert v.closeness("Henriques bowls a full delivery and Gunarathne absolutely smashes it over the boundary for six!") == 1.0
    assert v.closeness("Tye to Malinga, a quick single.") < 0.5


def test_caption_cues_and_formats():
    cues = pipeline.caption_cues([{"start": 7.68, "text": "a"}, {"start": 16.3, "text": "b"}, {"start": 17.0, "text": "c"}], duration=20.0)
    assert [(c["start"], c["end"]) for c in cues] == [(7.68, 14.68), (16.3, 17.0), (17.0, 20.0)]
    vtt, srt = pipeline.to_vtt(cues), pipeline.to_srt(cues)
    assert vtt.startswith("WEBVTT") and "00:00:07.680 --> 00:00:14.680" in vtt
    assert "00:00:07,680 --> 00:00:14,680" in srt and srt.splitlines()[0] == "1"
    assert pipeline.caption_cues([{"start": 1.0, "text": "x"}, {"start": 1.1, "text": "y"}])[0]["text"] == "y"  # too short to show
