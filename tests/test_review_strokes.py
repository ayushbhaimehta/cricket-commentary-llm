import http.client
import importlib.util
import json
from pathlib import Path
from threading import Thread

import pytest

spec = importlib.util.spec_from_file_location("review_strokes", Path(__file__).resolve().parents[1] / "scripts/review_strokes.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
UID = "1276906-0-0-1"


@pytest.fixture
def site(tmp_path):
    queue = tmp_path / "deliveries.csv"
    queue.write_text(f"delivery_id,weak_shot,flags\n{UID},defend,\n", encoding="utf-8")
    frame = tmp_path / "frames" / UID / "00.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"localjpg")
    with review.make_server(queue, 0) as server:
        assert server.server_address[0] == "127.0.0.1"
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()

        def request(path, body=None, **headers):
            client = http.client.HTTPConnection(*server.server_address, timeout=3)
            client.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body),
                           {"Content-Type": "application/json", "X-Review": "stroke", **headers})
            result = client.getresponse()
            data = result.read()
            client.close()
            return result.status, data

        try:
            yield request
        finally:
            server.shutdown()
            thread.join()


def test_save(site, tmp_path):
    assert b"Stroke review" in site("/")[1]
    assert site(f"/frame/{UID}/00.jpg") == (200, b"localjpg")
    body = dict(delivery_id=UID, status="verified", shot="pull", notes=" yes ")
    assert site("/review", body)[0] == 200
    actual = json.loads((tmp_path / "reviews.json").read_text())
    assert actual == {UID: dict(status="verified", shot="pull", notes="yes")}
    assert site("/review", body)[0] == 409
    assert json.loads(site("/queue")[1])["saved"] == actual
    for status in ("unclear", "reject"):
        body["status"] = status
        body["previous"] = actual[UID]
        assert site("/review", body)[0] == 200
        actual = json.loads(site("/queue")[1])["saved"]
        assert actual[UID]["shot"] is None
    with review.make_server(tmp_path / "deliveries.csv", 0):
        pass
    assert (tmp_path / "deliveries.csv").read_text().endswith("defend,\n")


def test_limits(site, tmp_path):
    for path in ("/reviews.json", "/frame/../../00.jpg", f"/frame/{UID}/16.jpg", "/frame/1-2-3-4/00.jpg"):
        assert site(path)[0] == 404
    body = dict(delivery_id=UID, status="verified", shot="drive")
    for change in (dict(shot="bad"), dict(status="spam"), dict(delivery_id="../"), dict(notes="A" * 1501)):
        assert site("/review", {**body, **change})[0] == 400
    assert site("/review", body, Origin="http://other.invalid")[0] == 403
    assert site("/review", body, **{"X-Review": ""})[0] == 403
    assert site("/queue", Host="other.invalid")[0] == 403
    assert not (tmp_path / "reviews.json").exists()


def test_optional_observations_and_rejection(site):
    opts = json.loads(site("/queue")[1])["details"]
    assert set(opts) == {"contact", "side", "length"}
    body = dict(delivery_id=UID, status="unclear", contact="hit", length="good", side="off")
    for key in opts:
        assert site("/review", {**body, key: "invented"})[0] == 400
    status, data = site("/review", body)
    assert status == 200
    previous = json.loads(data)
    assert previous["shot"] is None
    assert all(previous[key] == body[key] for key in opts)
    status, data = site("/review", {**body, "status": "reject", "previous": previous})
    assert status == 200 and not set(opts).intersection(json.loads(data))
