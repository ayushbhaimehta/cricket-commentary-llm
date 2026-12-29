"""The vision commentator's prompt: a delivery's frames plus the facts the scoreboard gives, in, one line out.

The same text is used to build the fine-tuning data (commentary.data.vision_sft) and by the Studio at run time,
so the model sees at inference exactly what it was trained on. The facts stay the authority on what happened;
the frames are for how it happened (the length, the shot, where the ball went, the fielding).
"""

from __future__ import annotations

import base64
import re
from typing import Any

SYSTEM = (
    "You are a cricket TV commentator. Write one line of ball-by-ball commentary, at most 40 words, for the "
    "delivery in the frames. The facts given are certain: the runs, boundary and wicket must match them. Describe "
    "what the frames show: the length, the shot, where the ball went, the fielding. Don't add speeds, numbers or "
    "names that aren't given."
)
MAX_WORDS = 40


def result_words(d: dict[str, Any]) -> str:
    outcome = d["outcome"]
    if outcome == "wicket":
        how = d.get("wicket_type")
        runs = d.get("runs")
        return "OUT" + (f", {how}" if how else "") + (f" (after {runs} run{'s' if runs != 1 else ''})" if runs else "")
    if outcome == "dot":
        return "no run"
    if outcome == "wide":
        return "a wide"
    if outcome == "no-ball":
        return "a no-ball"
    n = int(outcome)
    if n in (4, 6) and d.get("boundary") is not False:
        return "FOUR" if n == 4 else "SIX"
    return f"{n} run{'s' if n != 1 else ''}"


def frames_text(n_shot: int, n_after: int, n_extra: int = 0) -> str:
    parts = [f"Frames 1-{n_shot}: the camera behind the bowler as the ball reaches the batter at the far end."]
    if n_after:
        parts.append(f"Frames {n_shot + 1}-{n_shot + n_after}: the next seconds, as the camera follows the ball.")
    if n_extra:
        k = n_shot + n_after
        parts.append(f"Frames {k + 1}-{k + n_extra}: just before the scoreboard showed the wicket.")
    return " ".join(parts)


def facts_text(event: dict[str, Any]) -> str:
    mc, d = event["match_context"], event["delivery"]
    who = f"{mc['bowler']} to {mc['batter']}" if mc.get("bowler") and mc.get("batter") else (
        f"to {mc['batter']}" if mc.get("batter") else (f"{mc['bowler']} bowling" if mc.get("bowler") else ""))
    lines = [f"Over {mc['over']}" + (f": {who}." if who else "."),
             f"Score before the ball: {mc.get('batting_team') or 'Batting side'} {mc['score']}."]
    if d.get("speed_kmh"):
        lines.append(f"Speed: {round(d['speed_kmh'])} km/h.")
    lines.append(f"Result: {result_words(d)}.")
    return " ".join(lines)


def user_text(event: dict[str, Any], n_shot: int, n_after: int, n_extra: int = 0) -> str:
    return frames_text(n_shot, n_after, n_extra) + "\n" + facts_text(event)


def data_url(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def request_body(frames: list[bytes], event: dict[str, Any], n_shot: int, n_after: int,
                 max_tokens: int = 80) -> dict[str, Any]:
    """OpenAI-style chat request for llama.cpp's server, frames as JPEG data URLs."""
    n_extra = max(0, len(frames) - n_shot - n_after)
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": data_url(f)}} for f in frames]
    content.append({"type": "text", "text": user_text(event, n_shot, n_after, n_extra)})
    return {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        "temperature": 0.3, "top_p": 0.9, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def tidy(text: str) -> str:
    """One line, at most MAX_WORDS words, cut at the last sentence end that fits."""
    text = re.sub(r"\s+", " ", (text or "").strip().strip('"'))
    words = text.split()
    if len(words) <= MAX_WORDS:
        return text
    cut = " ".join(words[:MAX_WORDS])
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return cut[: end + 1] if end > 20 else cut
