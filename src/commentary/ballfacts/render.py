"""From a ball's record to words: the event the fine-tuned writer reads, a plain template, and the write-check-retry loop."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .check import NUM, Problem, _surname, problems
from .record import CAUTIOUS, SAY, BallRecord

VERB = {"drive": "drives", "cut": "cuts", "pull": "pulls", "sweep": "sweeps", "flick": "flicks", "push": "pushes", "defend": "defends", "slog": "slogs", "scoop": "scoops"}
NOUN = {"drive": "drive", "cut": "cut", "pull": "pull", "sweep": "sweep", "flick": "flick", "push": "push", "defend": "defensive shot", "slog": "slog", "scoop": "scoop", "leave": "leave"}
COUNT = {v: k for k, v in NUM.items()}
KNOWN_SHOT = {("drive", "cover"): "cover drive", ("drive", "straight"): "straight drive", ("drive", "mid-on"): "on drive"}


def _towards(place: str) -> str:
    return {"off side": "into the off side", "leg side": "into the leg side", "straight": "straight down the ground", "behind": "behind the wicket"}.get(place, f"towards {place}")


def shot_words(r: BallRecord) -> Optional[str]:
    """What was tried and what happened, in the writer's own short shot field. Only facts that may be said outright."""
    tried = r.attempted.value if r.attempted.status == SAY else None
    act = r.actual.value if r.actual.status == SAY else None
    if act == "left" or tried == "leave":
        return "left alone" if act == "left" else None
    if act == "hit" or (act is None and r.contact.says("bat") and r.contact.status == SAY):
        if not tried:
            return None
        place = r.direction.value if r.direction.status == SAY else None
        if (tried, place) in KNOWN_SHOT:
            return KNOWN_SHOT[tried, place]
        word = "defensive block" if tried == "defend" else NOUN[tried]
        return f"{word} {_towards(place)}" if place else word
    if act == "edged":
        return f"edged {NOUN[tried]}" if tried else "edged"
    if act == "body":
        return f"missed {NOUN[tried]}, hit on the {'pad' if r.scoring.wicket_type == 'lbw' else 'body'}" if tried else f"hit on the {'pad' if r.scoring.wicket_type == 'lbw' else 'body'}"
    if act in ("missed", "no contact"):
        return f"missed {NOUN[tried]}" if tried else "played and missed" if act == "missed" else None
    return f"attempted {NOUN[tried]}" if tried else None


def to_event(r: BallRecord) -> tuple[Optional[dict[str, Any]], str]:
    """The writer's event (contract v1.1), or None and the reason it cannot carry this ball truthfully."""
    s = r.scoring
    if s.extra("byes") or s.extra("legbyes"):
        return None, "the writer's format has no byes or leg byes"
    if s.inferred:
        return None, "the scoring itself is a guess"
    if s.extras and s.outcome in ("wide", "no-ball") and s.total != 1 or (s.outcome == "no-ball" and s.runs_bat):
        return None, "the writer's format cannot say how many extras"
    if s.outcome == "no-ball" and not s.free_hit:
        return None, "the writer's prompt promises a free hit"
    if s.wicket_type == "run out" and not s.dismissed:
        return None, "who was run out is not known"
    if s.outcome == "wicket" and s.extras:
        return None, "the writer's format cannot say a wicket and an extra"
    d: dict[str, Any] = {"speed_kmh": s.speed_kmh, "line": r.line.value if r.line.status == SAY else None,
                         "length": r.length.value if r.length.status == SAY else None, "shot": shot_words(r), "outcome": s.outcome}
    if s.outcome == "wicket":
        d["wicket_type"] = s.wicket_type
        if s.dismissed and s.dismissed != s.batter:
            d["dismissed"] = s.dismissed
        if s.runs_with_wicket:
            d["runs"] = s.runs_with_wicket
    if s.boundary is not None and s.outcome in ("4", "5", "6", "7"):
        d["boundary"] = s.boundary
    return {"match_context": {"batting_team": s.batting_team, "bowling_team": s.bowling_team, "over": s.over, "score": s.score, "batter": s.batter, "bowler": s.bowler}, "delivery": d}, ""


def tail(r: BallRecord) -> str:
    """One hedged sentence for the best fact that may only be said cautiously, added after the writer's line."""
    if r.actual.status == CAUTIOUS and r.actual.value == "edged":
        return "It looked like an edge."
    if r.contact.value == "none" and r.contact.status == CAUTIOUS and r.scoring.outcome == "dot":
        return "It looked like there was no bat on it."
    if r.attempted.status == CAUTIOUS:
        return f"It looked like a {NOUN[r.attempted.value]}."
    return ""


def _short(name: Optional[str], other: Optional[str], default: str) -> str:
    """The surname, or the whole name when both batters share it."""
    if not name:
        return default
    return name if other and _surname(name) == _surname(other) else _surname(name)


def template(r: BallRecord) -> str:
    """Plain, always supported. A few wordings, chosen by the ball's id, so a broadcast does not repeat one sentence."""
    s, pick = r.scoring, int(hashlib.sha256(r.ball_id.encode()).hexdigest(), 16)
    bat, bowl, ns = _short(s.batter, s.non_striker, "The batter"), _short(s.bowler, None, "the bowler"), _short(s.non_striker, s.batter, "The non-striker")
    if s.dismissed and s.dismissed != s.batter:
        ns = ns if s.dismissed == s.non_striker else s.dismissed
    n = r.length.value if r.length.known and r.length.status == SAY else None
    ball = {"full": "Full ball", "short": "Short ball", "good": "Good length", "yorker": "Yorker", "bouncer": "Bouncer"}.get(n, "")
    if s.speed_kmh is not None:
        ball = f"{ball or 'Delivery'} at {s.speed_kmh:.0f} km/h"
    if r.line.status == SAY and r.line.value:
        ball = f"{ball or 'Ball'} {'on ' if r.line.value in ('off stump', 'middle', 'leg stump') else ''}{r.line.value}"

    sure = r.attempted.status == SAY and r.attempted.known
    tried, act = r.attempted.value if sure else None, r.actual.value if r.actual.status == SAY else None
    do = ""
    if act == "left":
        do = f"{bat} leaves it alone"
    elif act == "body":
        hurt = "pad" if s.wicket_type == "lbw" else "body"
        do = f"{bat} goes for the {NOUN[tried]} and is hit on the {hurt}" if tried else f"{bat} is hit on the {hurt}"
    elif act == "edged":
        do = f"{bat} goes for the {NOUN[tried]} and gets an edge" if tried else f"{bat} edges it"
        if r.direction.known and r.direction.status == SAY:
            do += " " + _towards(r.direction.value)
    elif act in ("missed", "no contact"):
        do = f"{bat} goes for the {NOUN[tried]} and misses" if tried else "" if s.outcome == "wide" or s.wicket_type == "stumped" else f"no bat on it from {bat if s.batter else 'the batter'}"
    elif tried and tried != "leave":
        place = f" {_towards(r.direction.value)}" if r.direction.known and r.direction.status == SAY else ""
        done = act == "hit" or r.contact.says("bat") and r.contact.status == SAY
        do = (f"{bat} defends" if tried == "defend" else f"{bat} {VERB[tried]} it") + place if done else f"{bat} goes for the {NOUN[tried]}"
    elif s.outcome == "dot" and r.contact.says("bat") and r.contact.status == SAY:
        do = f"{bat} gets bat on it"

    t, w = s.total, COUNT.get(s.total, str(s.total))
    if s.outcome == "wicket":
        who = bat if not s.dismissed or s.dismissed == s.batter else (f"{ns}, the non-striker," if ns != "The non-striker" else ns)
        how = {"lbw": "is out lbw", "bowled": "is bowled", "caught": "is caught", "caught and bowled": f"is caught and bowled by {bowl}", "stumped": "is stumped", "run out": "is run out"}.get(s.wicket_type, "is out")
        if s.wicket_type == "run out" and not s.dismissed:
            end = "there is a run out"
        else:
            end = f"{who} {how}"
        if s.runs_with_wicket:
            end = f"they complete {COUNT[s.runs_with_wicket]} run{'s' if s.runs_with_wicket > 1 else ''}, and then {end}"
    elif s.inferred:
        end = f"{w} extra{'s' if t > 1 else ''} to the total, and it looked like a {s.outcome}"
    elif s.extra("byes") or s.extra("legbyes"):
        k = "bye" if s.extra("byes") else "leg bye"
        end = f"{w} {k}{'s' if t > 1 else ''}" + (", away to the boundary" if s.boundary else "")
    elif s.outcome == "wide":
        end = "it is a wide" + (f", {w} runs in all" if t > 1 else ", one extra run")
    elif s.outcome == "no-ball":
        end = "it is a no-ball" + (f", {w} runs in all" if t > 1 else ", one extra run")
    elif s.outcome == "dot":
        end = ("no run", "no run from it", "and there is no run")[pick % 3]
    elif s.outcome in ("4", "6") and s.boundary is not False:
        end = (("four runs", "FOUR, away to the boundary", "that is four"), ("six runs", "SIX, over the rope", "that is six"))[s.outcome == "6"][pick % 3]
    elif s.boundary is False:
        end = f"{w} runs with the overthrows" if s.overthrows else f"{w} runs, and it is not a boundary"
    else:
        end = {1: ("one run", "a single", "they take one run"), 2: ("two runs", "they come back for two", "they take two runs"), 3: ("three runs", "they run three", "they take three runs")}[t][pick % 3]
    if s.outcome == "wicket" and do and do.startswith(bat) and end.startswith(bat + " is"):
        end = "and" + end[len(bat):]
    names = f"{bowl[0].upper()+bowl[1:]} to {bat[0].lower()+bat[1:] if bat == 'The batter' else bat}"
    first = [x for x in (ball, do) if x]
    parts = [names] + first + [end] if not (do.startswith(bat) and first) else first + [end]
    line = ", ".join(p if i == 0 else p[0].lower()+p[1:] if p.split()[0].lower() in ("full", "short", "good", "yorker", "bouncer", "delivery", "ball", "the") else p for i, p in enumerate(parts))
    line = line[0].upper() + line[1:] + "."
    return f"{line} {tail(r)}".strip()


@dataclass
class Line:
    text: str
    route: str  # "first" | "retry" | "template" (both lines refused) | "direct" (the writer cannot carry this ball) | "error"
    raw: list[str] = field(default_factory=list)
    refused: list[list[Problem]] = field(default_factory=list)
    reason: str = ""


def write(r: BallRecord, generate: Callable[[dict[str, Any], int], str], colour: str = "strict") -> Line:
    """generate(event, attempt) -> the writer's line. One retry, then the template. Every spoken line has passed the check."""
    event, why = to_event(r)
    if event is None:
        return Line(template(r), "direct", reason=why)
    out = Line("", "template")
    extra = tail(r)
    for attempt in (0, 1):
        try:
            raw = generate(event, attempt)
        except Exception as e:  # noqa: BLE001 - a dead model server must not silence the ball
            return Line(template(r), "error", out.raw, out.refused, repr(e))
        out.raw.append(raw)
        found = problems(r, raw, colour=colour)
        if not found:
            full = f"{raw} {extra}".strip()
            out.text, out.route = (full if not problems(r, full, colour=colour) else raw), ("first", "retry")[attempt]
            return out
        out.refused.append(found)
    out.text = template(r)
    return out
