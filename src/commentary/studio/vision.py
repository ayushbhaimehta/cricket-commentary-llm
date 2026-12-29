"""Read the stroke, the length, and how a wicket fell, from a delivery's frames with a vision-language model.

The model runs in llama.cpp's server (OpenAI-style chat API, frames sent as JPEG data URLs). Its answer is held to
a JSON schema by the server's grammar, so it can only pick listed values, "unclear" among them. The questions are
the ones `commentary.eval.shot_bench` measures on hundreds of labelled broadcast balls (reports/vision/).

The answer is turned into the commentary model's own words: one of the shot strings it was trained on ("cover
drive", "nudge to leg", "missed flick") and the contract's length. The scoreboard stays the authority on what
happened (runs, wicket or not); vision only adds how, and an answer that contradicts the board (a six "missed")
gives no shot.

Live, the frames are read as soon as the camera has followed the ball, before the scoreboard changes, so the
question can't include the outcome (`outcome=None`). A wicket then gets a second, short question with the
outcome and the frames from just before the board changed: how the batter was out.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx

# What the model may answer, and the label each answer means. "unclear" is always allowed and means no claim.
SHOT = {"drive": "drive", "cut": "cut", "pull or hook": "pull", "sweep": "sweep", "flick or glance": "flick",
        "defensive block or push": "defend", "slog (big cross-bat swing)": "slog", "scoop or ramp": "scoop",
        "no shot (left it alone)": "leave", "unclear": None}
CONTACT = {"hit it": "hit", "edged it": "edged", "swung and missed": "missed", "no shot": "left",
           "hit the body or pad": "body", "unclear": None}
LENGTH = {"full": "full", "good length": "good", "short": "short", "unclear": None}
AIR = {"yes": True, "no": False, "unclear": None}
WENT = {"to the left of the picture": "left", "to the right of the picture": "right",
        "straight back past the bowler": "straight", "behind the batter": "behind", "not hit": None, "unclear": None}
SIDE = {"off side": "off", "leg side": "leg", "straight": "straight", "behind (keeper or slips)": "behind",
        "not hit": None, "unclear": None}
HAND = {"right-handed": "right", "left-handed": "left", "unclear": None}
FIELDS = {"batter_hand": HAND, "length": LENGTH, "shot": SHOT, "contact": CONTACT, "in_air": AIR,
          "ball_went": WENT, "side": SIDE}
DISMISSAL = {"bowled": "bowled", "caught": "caught", "caught and bowled": "caught and bowled", "lbw": "lbw",
             "run out": "run out", "stumped": "stumped", "unclear": None}

GUIDE = (
    "Shots: drive = straight bat swung through the line, ball along the ground or lofted. cut = horizontal bat "
    "slapping the ball to the off side. pull or hook = horizontal bat to a short ball, to the leg side. sweep = "
    "down on one knee, bat swept across. flick or glance = wristy turn of a straight bat to the leg side. defensive "
    "block or push = little or no backlift, ball dropped or pushed gently. slog = big cross-bat heave. scoop or ramp "
    "= ball lifted over the keeper. no shot = bat held away, ball left alone.\n"
    "Sides: a right-handed batter's off side is on the left of the picture from this camera, the leg side on the "
    "right; for a left-handed batter it is the other way round."
)


def schema(dismissal: bool = False) -> dict[str, Any]:
    fields = {**FIELDS, "dismissal": DISMISSAL} if dismissal else FIELDS
    return {"type": "object", "properties": {k: {"type": "string", "enum": list(v)} for k, v in fields.items()},
            "required": list(fields)}


def outcome_words(outcome: str, wicket_type: str | None = None) -> str:
    if outcome == "wicket":
        return "a wicket" + (f" ({wicket_type})" if wicket_type else "")
    if outcome == "dot":
        return "no run"
    if outcome in ("wide", "no-ball"):
        return f"a {outcome}"
    n = int(outcome)
    return f"{n} run{'s' if n != 1 else ''}" + (" (a six)" if n == 6 else " (a four)" if n == 4 else "")


def prompt(n_shot: int, n_after: int, n_extra: int, outcome: str | None = None, wicket_type: str | None = None) -> str:
    parts = [f"These {n_shot + n_after + n_extra} frames are from a TV broadcast of one cricket delivery, in time order.",
             f"Frames 1-{n_shot}: the camera behind the bowler, zoomed onto the batter at the far end, who faces the "
             "camera, from just before the ball arrives to just after."]
    if n_after:
        parts.append(f"Frames {n_shot + 1}-{n_shot + n_after}: the next seconds, as the camera follows the ball.")
    if n_extra:
        parts.append(f"Frames {n_shot + n_after + 1}-{n_shot + n_after + n_extra}: just before the scoreboard showed the wicket.")
    if outcome:
        parts.append(f"The scoreboard says this ball went for {outcome_words(outcome, wicket_type)}.")
    parts += [GUIDE,
              "Which hand does the batter bat with? Where did the ball pitch? Which shot did the batter play, and did "
              "the bat hit the ball? Did the ball go up in the air off the bat? Where did it go: in the picture, and "
              "which side of the field? Say unclear when the frames don't show it."
              + (" How was the batter out?" if outcome == "wicket" and not wicket_type else "")
              + " Answer with JSON only."]
    return "\n".join(parts)


def data_url(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def request_body(frames: list[bytes | str], n_shot: int, n_after: int, n_extra: int = 0, outcome: str | None = None,
                 wicket_type: str | None = None, max_tokens: int = 140) -> dict[str, Any]:
    """llama.cpp chat body. Frames are JPEG bytes, or URL strings (the benchmark's "file:<name>", inlined later).
    On a wicket whose type isn't known, the schema also asks how the batter was out."""
    urls = [f if isinstance(f, str) else data_url(f) for f in frames]
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
    content.append({"type": "text", "text": prompt(n_shot, n_after, n_extra, outcome, wicket_type)})
    return {"messages": [{"role": "user", "content": content}], "temperature": 0.0, "max_tokens": max_tokens,
            "response_format": {"type": "json_object", "schema": schema(outcome == "wicket" and not wicket_type)},
            # thinking models: answer straight away
            "chat_template_kwargs": {"enable_thinking": False}}


def parse(text: str) -> dict[str, Any] | None:
    """The answer as labels ({"shot": "pull", "side": "leg", ...}, None for unclear); None if unreadable."""
    try:
        d = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(d, dict) or not all(d.get(k) in v for k, v in FIELDS.items()):
        return None
    out = {k: FIELDS[k][d[k]] for k in FIELDS}
    hand, went = out["batter_hand"], out["ball_went"]
    flip = {"left": "off", "right": "leg"} if hand == "right" else {"left": "leg", "right": "off"} if hand == "left" else {}
    out["side_from_picture"] = went if went in ("straight", "behind") else flip.get(went)
    if "dismissal" in d:
        out["dismissal"] = DISMISSAL.get(d["dismissal"])
    return out


def shot_name(a: dict[str, Any]) -> str | None:
    """The answer in the commentary model's own shot words (strings from its training events); None: no claim."""
    fam, contact, air = a.get("shot"), a.get("contact"), a.get("in_air")
    side = a.get("side") or a.get("side_from_picture")
    if contact == "left" or fam == "leave":
        return "left alone" if contact in ("left", None) else None
    if contact == "missed":
        return {"drive": "missed drive", "flick": "missed flick", "sweep": "missed sweep"}.get(fam, "played and missed")
    if contact == "body" or fam is None:
        return None
    if fam == "drive":
        if contact == "edged":
            return "edged drive"
        return "lofted drive" if air else {"off": "cover drive", "straight": "straight drive", "leg": "on drive"}.get(side, "drive")
    if fam == "cut":
        return "upper cut" if air else "late cut" if side == "behind" else "cut"
    if fam == "pull":
        return ("top-edged hook" if air else "mistimed pull") if contact == "edged" else "pull"
    if fam == "sweep":
        return "slog sweep" if air else "sweep"
    if fam == "flick":
        return "glance" if side == "behind" else "flick"
    if fam == "defend":
        return {"leg": "nudge to leg", "off": "push into the off side"}.get(side, "defensive push")
    return fam  # slog, scoop


def to_delivery(answer: dict[str, Any] | None, outcome: str | None) -> dict[str, Any]:
    """The contract fields this answer can fill: length, shot, and wicket_type on a wicket ball."""
    if not answer:
        return {}
    out: dict[str, Any] = {"length": answer["length"]} if answer.get("length") else {}
    if outcome in ("4", "6") and answer.get("contact") in ("missed", "left", "body"):
        return out  # the board says it was hit (byes for four are possible but rare): no shot claim
    name = shot_name({**answer, "in_air": True} if outcome == "6" else answer)
    if name:
        out["shot"] = name
    if outcome == "wicket" and answer.get("dismissal"):
        out["wicket_type"] = answer["dismissal"]
    return out


def counts(n_frames: int, n_shot: int, n_after: int) -> tuple[int, int, int]:
    """(shot, after, extra) frames among n_frames, when some planned frames couldn't be had."""
    s = min(n_shot, n_frames)
    a = min(n_after, n_frames - s)
    return s, a, n_frames - s - a


def _result(resp: httpx.Response | None, t0: float, outcome: str | None, error: str | None = None) -> dict[str, Any]:
    ms = round((time.perf_counter() - t0) * 1000)
    if resp is None:
        return {"ok": False, "error": error, "latency_ms": ms, "fields": {}}
    if resp.status_code != 200:
        return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:200]}", "latency_ms": ms, "fields": {}}
    body = resp.json()
    text = body["choices"][0]["message"].get("content") or ""
    answer = parse(text)
    timings = body.get("timings") or {}
    return {
        "ok": answer is not None, "error": None if answer else f"unparsed: {text[:200]}", "latency_ms": ms,
        "answer": answer, "fields": to_delivery(answer, outcome), "raw": text,
        "prompt_tokens": (body.get("usage") or {}).get("prompt_tokens"), "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
    }


class ShotReader:
    """Client for a llama.cpp server started with --mmproj."""

    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def read(self, frames: list[bytes], n_shot: int, n_after: int, outcome: str | None = None) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        body = request_body(frames, *counts(len(frames), n_shot, n_after), outcome=outcome)
        t0 = time.perf_counter()
        try:
            resp = await self._client.post(f"{self.base_url}/v1/chat/completions", json=body)
        except httpx.HTTPError as e:
            return _result(None, t0, outcome, f"{type(e).__name__}: {e}")
        return _result(resp, t0, outcome)

    def read_sync(self, frames: list[bytes], n_shot: int, n_after: int, outcome: str | None = None) -> dict[str, Any]:
        body = request_body(frames, *counts(len(frames), n_shot, n_after), outcome=outcome)
        t0 = time.perf_counter()
        try:
            resp = httpx.post(f"{self.base_url}/v1/chat/completions", json=body, timeout=self.timeout)
        except httpx.HTTPError as e:
            return _result(None, t0, outcome, f"{type(e).__name__}: {e}")
        return _result(resp, t0, outcome)

    async def health(self) -> dict[str, Any]:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        try:
            r = await self._client.get(f"{self.base_url}/health", timeout=3.0)
            return {"status": "ok" if r.status_code == 200 else f"HTTP {r.status_code}"}
        except httpx.HTTPError:
            return {"status": "unreachable"}

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
