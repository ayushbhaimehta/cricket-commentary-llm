"""Deterministic template commentary that always passes the fact check.

Used as (1) the guardrail fallback when the model's line fails the fact check, (2) the `fake`
serving backend so the cricket-vision app can integrate before a model is deployed, and
(3) placeholder targets for CPU smoke tests of the training script. Never used as training data.
"""

from __future__ import annotations

from typing import Any

from .eval.factcheck import check
from .prompt import NON_STRIKER, non_striker_out


def _surname(name: str | None, default: str) -> str:
    if not name:
        return default
    parts = name.split()
    return parts[-1] if parts else default


def template_line(event: Any) -> str:
    """A line for this event that passes the fact check.

    The client's own words can make it false: a shot "and that's OUT, caught at slip" on a dot ball. Then the line is made
    without the client's words, and each of them is put back if the line stays true.
    """
    e = event.model_dump() if hasattr(event, "model_dump") else event

    def line_without(fields: list[tuple[str, str]]) -> str | None:
        line = _full_line(_without(e, fields))
        return line if check(e, line).fact_ok else None

    if line := line_without([]):
        return line
    left_out = [(part, field) for part, field in _FREE_TEXT if e[part].get(field)]
    if _wicket_type(e["delivery"]) in _WICKET_ENDINGS:  # a word of ours, and the check asks for it
        left_out = [f for f in left_out if f != ("delivery", "wicket_type")]
    best = line_without(left_out)
    if best is None:
        return _bare_line(e)
    for text in list(left_out):
        fewer = [f for f in left_out if f != text]
        if line := line_without(fewer):
            best, left_out = line, fewer
    return best


# in the order in which they are put back: the names matter most, the shot is the freest text
_FREE_TEXT = [("match_context", "batter"), ("match_context", "bowler"), ("delivery", "dismissed"), ("delivery", "wicket_type"), ("delivery", "shot")]


def _without(e: Any, fields: list[tuple[str, str]]) -> dict[str, Any]:
    out = {"match_context": dict(e["match_context"]), "delivery": dict(e["delivery"])}
    for part, field in fields:
        out[part][field] = None
    # Who is out follows from two names, so leaving one out must not change it.
    if not non_striker_out(e):
        out["delivery"]["dismissed"] = None
    elif ("delivery", "dismissed") in fields:
        out["delivery"]["dismissed"] = NON_STRIKER
    return out


def _bare_line(e: Any) -> str:
    """Only the result, in words of our own: the last resort.

    The check also looks for the batter's name shortly before words like "is out", and a client can send any word as a name.
    So the word for the dismissal comes first here, with nothing before it.
    """
    d = e["delivery"]
    if d["outcome"] != "wicket":
        text = _ending(d)
        return text[0].upper() + text[1:]
    kind = _wicket_type(d)
    how = kind.capitalize() if kind in _WICKET_ENDINGS else "Wicket"
    return f"{how}! The {'non-striker' if non_striker_out(e) else 'batter'} is gone."


def _full_line(e: Any) -> str:
    mc, d = e["match_context"], e["delivery"]
    bowler = _surname(mc.get("bowler"), "The bowler")
    batter = _surname(mc.get("batter"), "the batter")

    desc = []
    if d.get("speed_kmh") is not None:
        desc.append(f"{round(d['speed_kmh'])} km/h")
    if d.get("length"):
        desc.append("good length" if d["length"] == "good" else d["length"])
    if d.get("line"):
        desc.append(d["line"])
    lead = f"{bowler} to {batter}" + (f", {', '.join(desc)}" if desc else "")
    shot = f", {d['shot']}" if d.get("shot") else ""

    o = d["outcome"]
    wt = _wicket_type(d)
    out = non_striker_out(e)
    if o == "wicket" and out:
        who = "the non-striker" if out == NON_STRIKER else f"{_surname(out, 'the non-striker')}, the non-striker,"
        end = f"and {who} is run out!" if wt == "run out" else f"and {who} is out{f', {wt}' if wt else ''}!"
    elif o == "wicket":
        end = _WICKET_ENDINGS.get(wt, "and he's OUT! Wicket.")
    else:
        end = _ending(d)
    return f"{lead}{shot}, {end}"


_WICKET_ENDINGS = {
    "bowled": "and he's bowled! The stumps are rattled.",
    "caught": "and it's caught! He has to go.",
    "caught and bowled": "caught and bowled! He has to go.",
    "lbw": "trapped in front, lbw! He has to go.",
    "run out": "and he's run out! Direct hit.",
    "stumped": "and he's stumped! Out of his crease.",
    "hit wicket": "hit wicket! He's out.",
}
_ENDINGS = {
    "dot": "no run.",
    "1": "they take a single.",
    "2": "they come back for two.",
    "3": "they run three.",
    "4": "and that's FOUR to the boundary!",
    "5": "and with the overthrows that's five runs.",
    "6": "and that's a SIX, into the stands!",
    "7": "and with the overthrows that's seven runs.",
    "wide": "and the umpire signals a wide.",
    "no-ball": "and it's a no-ball, free hit to come.",
}


def _wicket_type(d: Any) -> str:
    return (d.get("wicket_type") or "").lower()


def _ending(d: Any) -> str:
    o = d["outcome"]
    if o in ("4", "6") and d.get("boundary") is False:
        return f"and with the overthrows that's {'four' if o == '4' else 'six'} runs."
    return _ENDINGS[o]
