"""Single source of truth for how an event is turned into a prompt.

The same `render_event` + `STUDENT_SYSTEM` are used for (1) building the SFT dataset,
(2) evaluating base vs fine-tuned models, and (3) serving. Sharing one module removes
train/serve skew: the model sees byte-identical prompts in training and production.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

# v1.1 only adds text when a contract-v1.1 field carries information (non-striker dismissed, runs
# completed on a wicket ball, a 4/6 that was not a boundary, 5 or 7 runs). Every v1 event renders
# byte-identically to v1, so v1 training rows and the v1 test set keep their exact prompts.
PROMPT_VERSION = "v1.1"

STUDENT_SYSTEM = (
    "You are a cricket TV commentator. Write exactly one line of live ball-by-ball commentary "
    "(at most 30 words) for the delivery described. Be faithful to the facts: the runs, boundary "
    "and wicket must match the outcome. Use only details that are given; never invent speeds, "
    "shots, fielders or player names."
)

_OUTCOME_TEXT = {
    "dot": "dot ball (no run)",
    "1": "1 run",
    "2": "2 runs",
    "3": "3 runs",
    "4": "FOUR (boundary, 4 runs)",
    "5": "5 runs (NOT a boundary: run or overthrows)",
    "6": "SIX (over the boundary, 6 runs)",
    "7": "7 runs (NOT a boundary: run or overthrows)",
    "wicket": "WICKET",
    "wide": "wide (extra run to the batting side)",
    "no-ball": "no-ball (extra run; the next ball is a free hit)",
}


def _as_dict(event: Any) -> Mapping[str, Any]:
    if hasattr(event, "model_dump"):
        return event.model_dump()
    return event


def _fmt_speed(speed: float) -> str:
    s = f"{float(speed):.1f}".rstrip("0").rstrip(".")
    return f"{s} km/h"


def render_event(event: Any) -> str:
    """Render the contract JSON into a compact, deterministic text block (about 40-60 tokens)."""
    e = _as_dict(event)
    mc, d = e["match_context"], e["delivery"]

    lines = [
        f"{mc['batting_team']} {mc['score']} (before this ball) v {mc['bowling_team']}, over {mc['over']}",
        f"Batter: {mc.get('batter') or 'not given'}. Bowler: {mc.get('bowler') or 'not given'}.",
    ]

    details = []
    if d.get("speed_kmh") is not None:
        details.append(_fmt_speed(d["speed_kmh"]))
    if d.get("length"):
        details.append(f"{d['length']} length" if d["length"] in ("good",) else d["length"])
    if d.get("line"):
        details.append(d["line"])
    delivery_line = "Delivery: " + (", ".join(details) if details else "no ball-tracking data") + "."
    if d.get("shot"):
        delivery_line += f" Shot: {d['shot']}."
    lines.append(delivery_line)

    o = d["outcome"]
    if o in ("4", "6") and d.get("boundary") is False:
        outcome = f"{o} runs (NOT a boundary: run or overthrows)"
    else:
        outcome = _OUTCOME_TEXT[o]
    if o == "wicket" and d.get("wicket_type"):
        outcome += f" ({d['wicket_type']})"
    if o == "wicket" and d.get("runs"):
        outcome += f", after {d['runs']} completed run{'s' if d['runs'] > 1 else ''}"
    lines.append(f"Outcome: {outcome}")
    out = non_striker_out(e)
    if out == NON_STRIKER:
        lines.append("Out: the non-striker, not the batter on strike.")
    elif out:
        lines.append(f"Out: {out} (the non-striker), not {mc.get('batter') or 'the batter on strike'}.")
    return "\n".join(lines)


NON_STRIKER = "non-striker"  # `dismissed` value when the name is unknown but it was not the batter on strike


def non_striker_out(event: Any) -> str | None:
    """Who is out when it is someone other than the batter on strike (contract v1.1), else None.

    Returns the player's name, or NON_STRIKER when the client only knows it was the other batter.
    """
    e = _as_dict(event)
    d, batter = e["delivery"], e["match_context"].get("batter")
    who = (d.get("dismissed") or "").strip()
    if d.get("outcome") != "wicket" or not who or (batter and who == batter.strip()):
        return None
    return NON_STRIKER if who.lower() in ("non-striker", "the non-striker", "non striker") else who


def build_messages(event: Any, system: str = STUDENT_SYSTEM) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": render_event(event)},
    ]


_PREFIX = re.compile(r"^(commentary|commentator|line|output)\s*[:\-]\s*", re.I)


def postprocess(text: str, max_words: int = 45) -> str:
    """Normalise a raw generation into one clean commentary line."""
    text = (text or "").replace("\r", "")
    first = next((ln.strip() for ln in text.split("\n") if ln.strip()), "")
    first = _PREFIX.sub("", first)
    if len(first) >= 2 and first[0] in "\"'“" and first[-1] in "\"'”":
        first = first[1:-1].strip()
    first = re.sub(r"\s+", " ", first)
    words = first.split(" ")
    if len(words) > max_words:
        first = " ".join(words[:max_words]).rstrip(",;:") + "..."
    return first
