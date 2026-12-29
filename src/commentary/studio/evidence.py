"""Check English Studio captions against the fields actually passed to the writer.

This is a missing-evidence check, not a classifier of the footage. A populated field
may itself be wrong. Never use unapproved or late vision readings as evidence.
"""

from __future__ import annotations

import re
from typing import Any

from commentary.data.shot_labels import length_of, shot_of

# Irregular forms and contact descriptions outside the training labeler's stroke families.
_STROKE = re.compile(
    r"\b(?:swept|drove|nudging|defense|edg(?:e[ds]?|ing)|nick(?:s|ed)?|play(?:s|ed)? and miss(?:es|ed)?"
    r"|(?:meet(?:s|ing)?|met) (?:it|the (?:ball|delivery))|(?:make[s]?|made|making) contact"
    r"|(?:keeps?|kept|keeping) (?:it|the ball) down|connect(?:s|ed|ing)?(?: beautifully| well| cleanly| with the ball)?"
    r"|(?:gets?|got) (?:the |some )?bat (?:on|to) (?:it|the ball))\b",
    re.I,
)


def unsupported_fields(event: dict[str, Any], text: str | None) -> list[str]:
    """Flag a named stroke or length without a corresponding event field."""
    if not text:
        return []
    d, mc = event["delivery"], event["match_context"]
    # Avoid interpreting a player's surname (e.g. Matt Short) as the ball's length.
    for key in ("bowler", "batter"):
        name = (mc.get(key) or "").split()
        if name and name[-1].lower() == "short":
            text = re.sub(r"\b(?:Short|SHORT)\b(?![- ](?:ball|delivery|of|pitched|length)\b)", "player", text)
    missing = []
    if d.get("outcome") == "dot" and re.search(
        r"\b(?:keep(?:s|ing)?|kept) (?:the )?(?:scoreboard|score) (?:ticking|moving)\b", text, re.I
    ):
        missing.append("score_change")
    if d.get("outcome") not in ("wide", "no-ball") and not d.get("extras") and re.search(
        r"\b(?:takes? advantage of (?:the |an )?extra(?!\s+(?:cover|bounce|pace|turn|run|yard|time))"
        r"|(?:credited|given|awarded) as (?:an? )?(?:extra|wide|no[- ]ball|leg[- ]bye|bye)s?)\b", text, re.I
    ):
        missing.append("extras")
    if not (d.get("shot") or "").strip() and (shot_of(text) or _STROKE.search(text)):
        missing.append("shot")
    if not (d.get("length") or "").strip() and length_of(text):
        missing.append("length")
    if not d.get("line") and re.search(
        r"\b(?:outside (?:the )?(?:off|leg)|down (?:the )?leg side|on (?:the )?(?:middle|leg|off) stump)\b", text, re.I
    ):
        missing.append("line")
    if not d.get("variation") and re.search(
        r"\b(?:googly|off[- ]break|leg[- ]break|slower (?:one|ball|delivery)|in[- ]?swinger|out[- ]?swinger"
        r"|knuckle ?ball|doosra|carrom ball|(?:off|leg)[- ]cutter)\b", text, re.I
    ):
        missing.append("variation")
    speeds = re.findall(r"\b(\d{1,3}(?:\.\d+)?)\s*(?:km/h|kph|kmph)\b", text, re.I)
    if speeds and (d.get("speed_kmh") is None or any(float(k) != float(d["speed_kmh"]) for k in speeds)):
        missing.append("speed_kmh")
    if d.get("outcome") == "wicket" and not d.get("wicket_type") and re.search(
        r"\b(?:caught|clean bowled|is bowled|run[- ]out|stumped|lbw|leg before)\b", text, re.I
    ):
        missing.append("wicket_type")
    # The current event has no target, innings duration or confirmed match-end flag.
    if re.search(r"\b(?:end(?:s|ed|ing)? (?:of )?the innings|innings (?:ends|is over)|wins? the match)\b", text, re.I):
        missing.append("match_state")
    if d.get("boundary") is False and re.search(r"\b(?:over the (?:rope|boundary)|maximum|loft(?:s|ed)?)\b", text, re.I):
        missing.append("boundary")
    return missing


def factual_line(event: dict[str, Any]) -> str:
    """Use only event facts. A four-run change alone need not be a boundary."""
    d, mc = event["delivery"], event["match_context"]
    parts = []
    if mc.get("bowler") and mc.get("batter"):
        parts.append(f"{mc['bowler']} to {mc['batter']}")
    if d.get("speed_kmh") is not None:
        parts.append(f"{d['speed_kmh']:g} km/h")
    if d.get("length"):
        parts.append("good length" if d["length"] == "good" else d["length"])
    parts.extend(d[k] for k in ("line", "shot") if (d.get(k) or "").strip())
    outcome = d["outcome"]
    if outcome == "wicket":
        parts.append(f"{d['dismissed']} out" if d.get("dismissed") else "wicket")
        if d.get("wicket_type"):
            parts.append(d["wicket_type"])
    elif outcome in ("dot", "wide", "no-ball"):
        parts.append("no run" if outcome == "dot" else outcome)
    else:
        words = ("one run", "two runs", "three runs", "four runs", "five runs", "six runs", "seven runs")
        parts.append(words[int(outcome) - 1])
    if outcome in ("wicket", "wide", "no-ball") and d.get("runs"):
        parts.append(f"{d['runs']} additional run{'s' if d['runs'] != 1 else ''}")
    line = ", ".join(parts)
    return line[0].upper() + line[1:] + "."
