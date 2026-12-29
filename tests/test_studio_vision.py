"""Vision answers: schema, parsing, the contract fields they fill, and pairing balls to deliveries."""

import asyncio
import json

import httpx
import pytest

from commentary.schema import Event
from commentary.studio import app as studio
from commentary.studio import vision
from commentary.studio.tracker import State, TrackedBall
from commentary.studio.views import Delivery, DeliveryFinder, FramePlan


def _ans(**kw):
    """An answer as the model sends it (the enum strings)."""
    a = {"batter_hand": "right-handed", "length": "short", "shot": "pull or hook", "contact": "hit it", "in_air": "no",
         "ball_went": "to the right of the picture", "side": "leg side"}
    a.update(kw)
    return json.dumps(a)


def test_only_a_wicket_whose_type_is_unknown_asks_how_the_batter_was_out():
    assert "dismissal" not in vision.schema()["properties"]
    assert "run out" in vision.schema(dismissal=True)["properties"]["dismissal"]["enum"]
    assert "dismissal" in vision.request_body([b"j"], 1, 0, outcome="wicket")["response_format"]["schema"]["properties"]
    assert "dismissal" not in vision.request_body([b"j"], 1, 0, outcome="6")["response_format"]["schema"]["properties"]
    assert "dismissal" not in vision.request_body(["file:a.jpg"], 1, 0, outcome="wicket", wicket_type="caught")["response_format"]["schema"]["properties"]


def test_prompt_numbers_the_frames_and_gives_the_outcome_only_when_known():
    p = vision.prompt(3, 2, 2, "wicket")
    assert "Frames 1-3" in p and "Frames 4-5" in p and "Frames 6-7: just before the scoreboard showed the wicket" in p
    assert "went for a wicket." in p and "How was the batter out?" in p
    assert "6 runs (a six)" in vision.prompt(4, 2, 0, "6") and "How was" not in vision.prompt(4, 2, 0, "6")
    assert "scoreboard" not in vision.prompt(4, 2, 0)  # read ahead of the board: no outcome yet


@pytest.mark.parametrize(
    "said,outcome,want",
    [
        ({}, "6", {"length": "short", "shot": "pull"}),
        ({"shot": "drive", "side": "off side", "length": "full"}, "dot", {"length": "full", "shot": "cover drive"}),
        ({"shot": "drive", "in_air": "yes"}, "4", {"length": "short", "shot": "lofted drive"}),
        ({"shot": "drive", "side": "straight"}, "6", {"length": "short", "shot": "lofted drive"}),  # a six is in the air
        ({"shot": "flick or glance", "contact": "swung and missed"}, "dot", {"length": "short", "shot": "missed flick"}),
        ({"shot": "unclear", "contact": "swung and missed"}, "dot", {"length": "short", "shot": "played and missed"}),
        ({"shot": "no shot (left it alone)", "contact": "no shot", "length": "good length"}, "dot", {"length": "good", "shot": "left alone"}),
        ({"contact": "swung and missed"}, "4", {"length": "short"}),  # the board says it was hit: no shot claim
        ({"shot": "defensive block or push", "side": "leg side"}, "1", {"length": "short", "shot": "nudge to leg"}),
        ({"shot": "flick or glance", "side": "behind (keeper or slips)"}, "1", {"length": "short", "shot": "glance"}),
        ({"shot": "cut", "side": "behind (keeper or slips)"}, "4", {"length": "short", "shot": "late cut"}),
        ({"shot": "pull or hook", "contact": "edged it", "in_air": "yes"}, "dot", {"length": "short", "shot": "top-edged hook"}),
        # the side read from the picture and the batter's hand, when the side itself is unclear
        ({"shot": "drive", "side": "unclear", "ball_went": "to the left of the picture"}, "2", {"length": "short", "shot": "cover drive"}),
        ({"shot": "drive", "side": "unclear", "ball_went": "to the left of the picture", "batter_hand": "left-handed"}, "2",
         {"length": "short", "shot": "on drive"}),
        ({"shot": "unclear", "contact": "unclear", "length": "unclear"}, "dot", {}),
    ],
)
def test_answer_to_the_commentary_model_s_words(said, outcome, want):
    assert vision.to_delivery(vision.parse(_ans(**said)), outcome) == want


def test_a_wicket_s_dismissal_goes_in_only_on_a_wicket():
    a = json.loads(_ans(shot="slog (big cross-bat swing)", in_air="yes"))
    a["dismissal"] = "caught"
    parsed = vision.parse(json.dumps(a))
    assert vision.to_delivery(parsed, "wicket") == {"length": "short", "shot": "slog", "wicket_type": "caught"}
    assert "wicket_type" not in vision.to_delivery(parsed, "4")
    assert vision.to_delivery(None, "4") == {}


def test_parse_rejects_values_off_the_list():
    assert vision.parse(_ans())["shot"] == "pull"
    assert vision.parse("Sure! " + _ans() + " Hope that helps") is not None
    assert vision.parse(_ans(shot="helicopter shot")) is None
    assert vision.parse(_ans(in_air=True)) is None
    assert vision.parse("no json here") is None and vision.parse("[1, 2]") is None


def test_request_body_shape():
    body = vision.request_body([b"\xff\xd8a", b"\xff\xd8b"], 1, 1, outcome="4")
    content = body["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image_url", "image_url", "text"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["temperature"] == 0.0 and body["response_format"]["schema"]["required"] == list(vision.FIELDS)
    assert vision.counts(5, 4, 2) == (4, 1, 0) and vision.counts(8, 4, 2) == (4, 2, 2)


def test_reader_reports_server_answer_and_failures():
    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        assert sent["messages"][0]["content"][-1]["type"] == "text"
        return httpx.Response(200, json={"choices": [{"message": {"content": _ans(shot="cut", side="off side")}}],
                                         "usage": {"prompt_tokens": 600}, "timings": {"prompt_ms": 900.0, "predicted_ms": 300.0}})

    res = vision._result(httpx.Client(transport=httpx.MockTransport(handler)).post("http://x/v1/chat/completions", json=vision.request_body([b"j"], 1, 0, outcome="4")), 0.0, "4")
    assert res["ok"] and res["fields"] == {"length": "short", "shot": "cut"} and res["prompt_tokens"] == 600
    bad = vision._result(httpx.Response(500, text="boom"), 0.0, "4")
    assert not bad["ok"] and bad["error"].startswith("HTTP 500") and bad["fields"] == {}


def _ball(i, t_change, outcome="4", kind="ball"):
    s = State(100, 2, 60)
    return TrackedBall(id=i, kind=kind, t=t_change + 2, t_change=t_change, before=s, after=s, outcome=outcome, legal=True, runs=None, over="10.1")


def test_pairing_uses_each_delivery_once_and_keeps_it_for_corrections():
    f = DeliveryFinder(buffer=False)
    f.deliveries = [Delivery(1, 2.0, 4.8, 4.5, 0.6, 8), Delivery(2, 30.0, 32.0, 31.8, 0.6, 8)]
    pair = studio.Pairing(f)
    assert pair(_ball(1, 9.0)).id == 1
    assert pair(_ball(2, 20.0)) is None  # nothing new was bowled on camera before this change
    assert pair(_ball(3, 37.0)).id == 2
    assert pair(_ball(1, 40.0, "wicket", kind="correction")).id == 1
    assert pair(_ball(9, 50.0, kind="resync")) is None


def test_vision_fills_only_empty_fields_and_the_event_stays_valid():
    ev = _ball(1, 9.0, "wicket").to_event("India", "Australia")
    ev["delivery"]["wicket_type"] = "lbw"  # e.g. typed by a user: not overwritten
    studio.Vision.apply(ev, {"fields": {"shot": "pull", "wicket_type": "caught"}})
    assert ev["delivery"]["shot"] == "pull" and ev["delivery"]["wicket_type"] == "lbw"
    Event.model_validate(ev)
    assert studio.Vision.apply(ev, None) is None
    assert studio.Vision.apply(ev, {"ok": False, "fields": {}}) is None


def test_only_the_fields_turned_on_reach_the_line():
    res = {"ok": True, "fields": {"shot": "slog", "wicket_type": "caught"}}
    ev = _ball(1, 9.0, "wicket").to_event("India", "Australia")
    assert studio.Vision.apply(ev, res, studio.Vision(None).use) is None  # default: shown, not used
    assert not ev["delivery"].get("shot") and not ev["delivery"].get("wicket_type")
    only = studio.Vision(None, use="wicket_type, nonsense")
    assert only.use == ("wicket_type",) and studio.Vision(None, use="length,shot").use == ("length", "shot")
    assert studio.Vision.apply(ev, res, only.use) == {"wicket_type": "caught"} and not ev["delivery"].get("shot")


def test_vision_is_skipped_when_off_or_unreachable():
    async def check():
        off = studio.Vision(None)
        assert not await off.available() and (await off.health())["status"] == "off"
        down = studio.Vision("http://127.0.0.1:9")  # nothing listens there
        assert not await down.available()
        await down.aclose()

    asyncio.run(check())


def test_frame_plan_counts_shot_frames():
    assert FramePlan().n_shot() == 3 and FramePlan(shot=(0.0,)).n_shot() == 1


def test_live_reads_one_at_a_time_and_late_answers_still_arrive():
    async def check():
        v = studio.Vision("http://x", budget_s=0.2)
        gate = asyncio.Event()

        async def slow_read(frames, ev):
            await gate.wait()
            return {"ok": True, "fields": {"shot": "pull"}, "latency_ms": 900}

        v.read = slow_read
        late = []
        first = await v.read_live([(1.0, b"j")], _ball(1, 9.0), 0.05, on_late=late.append)
        assert first["error"].startswith("no answer within") and first["frames_t"] == [1.0]
        # the server is still on ball 1: ball 2 goes without vision instead of queueing behind it
        second = await v.read_live([(2.0, b"j")], _ball(2, 19.0), 0.05)
        assert second["error"] == "still reading the previous ball"
        gate.set()
        await asyncio.sleep(0.01)
        assert late == [{"ok": True, "fields": {"shot": "pull"}, "latency_ms": 900}]
        third = await v.read_live([(3.0, b"j")], _ball(3, 29.0), 1.0)
        assert third["fields"] == {"shot": "pull"}
        await v.aclose()

    asyncio.run(check())


def test_live_uses_the_answer_read_before_the_board_and_asks_again_on_a_wicket():
    async def check():
        v = studio.Vision("http://x", budget_s=1.0)

        async def up():
            return True

        v.available = up
        s = studio.LiveSession.__new__(studio.LiveSession)
        s.vision, s.finder = v, DeliveryFinder(buffer=False)
        d = Delivery(1, 2.0, 4.8, 4.5, 0.6, 8)
        answer = vision.parse(_ans(shot="drive", side="off side", length="full"))

        async def read_before_the_board():
            return {"ok": True, "answer": answer, "fields": vision.to_delivery(answer, None), "latency_ms": 900}

        asked = []

        async def with_outcome(ev, dd, t0):
            asked.append(ev.outcome)
            return {"ok": True, "answer": {**answer, "dismissal": "caught"}, "fields": {"shot": "cover drive", "wicket_type": "caught"}}

        s._see_with_outcome = with_outcome
        s.ahead = {1: asyncio.create_task(read_before_the_board())}
        res = await s.see(_ball(1, 9.0, "4"), d)
        assert res["ahead"] and res["fields"] == {"length": "full", "shot": "cover drive"} and asked == []
        s.ahead = {1: asyncio.create_task(read_before_the_board())}
        res = await s.see(_ball(2, 9.0, "wicket"), d)
        assert asked == ["wicket"] and res["fields"]["wicket_type"] == "caught"

        async def fails(ev, dd, t0):
            return {"ok": False, "error": "no answer within 1 s", "fields": {}, "latency_ms": None}

        s._see_with_outcome = fails
        s.ahead = {1: asyncio.create_task(read_before_the_board())}
        res = await s.see(_ball(3, 9.0, "wicket"), d)
        assert res["ahead"] and res["fields"] == {"length": "full", "shot": "cover drive"}  # no wicket type, but the shot stays

        # a read still going when the budget runs out: no second request behind it; its answer is shown when it comes
        sent = []

        async def send(msg):
            sent.append(msg)

        async def slow():
            await asyncio.sleep(1.5)
            return await read_before_the_board()

        s._see_with_outcome, s.send, s.tasks = with_outcome, send, set()
        asked.clear()
        s.ahead = {1: asyncio.create_task(slow())}
        res = await s.see(_ball(4, 9.0, "4"), d)
        assert not res["ok"] and res["ahead"] and "within 1 s" in res["error"] and asked == []
        await asyncio.sleep(0.8)
        assert sent and sent[0]["late"] and sent[0]["fields"]["shot"] == "cover drive" and sent[0]["id"] == 4

    asyncio.run(check())
