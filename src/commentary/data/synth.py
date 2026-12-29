"""Synthesize the ball-tracking fields Cricsheet does not record (speed, line, length, shot).

Cricsheet only tells us WHAT happened (runs, wicket, extras), not HOW the ball was bowled or hit.
The production caller (computer vision on match video) will send speed/line/length/shot when it
can estimate them and null when it cannot, so the training data must contain both cases.

Approach (documented in README "Data"):
* Every synthetic value is drawn from a seeded RNG keyed on the delivery uid -> fully reproducible.
* Bowler type (pace vs spin) comes from `bowlers.infer` (usage-pattern heuristic, 40/40 on a
  held-out list of known bowlers). Bowlers with too few balls fall back to a deterministic hash.
* line/length/shot are sampled from hand-written conditional tables so they are plausible for the
  real outcome (e.g. a "bowled" dismissal is on the stumps; a wide is wide outside off or down leg;
  spinners never bowl bouncers).
* Field presence is randomised: ~45% fully tracked, ~20% no tracking at all, ~35% partial; batter
  and bowler names are nulled ~20% of the time. This teaches the model to use details when given
  and NOT to invent them when absent (checked by the eval's hallucination metric).
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Optional

PACE_SHARE = 0.65


def _rng(key: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return random.Random(seed)


def bowler_type(bowler: str) -> str:
    h = int.from_bytes(hashlib.sha256(("type:" + bowler).encode()).digest()[:4], "big")
    return "pace" if (h % 1000) / 1000 < PACE_SHARE else "spin"


def _pick(rng: random.Random, table: dict[str, float]) -> str:
    keys = list(table)
    return rng.choices(keys, weights=[table[k] for k in keys], k=1)[0]


def _speed(rng: random.Random, kind: str) -> float:
    if kind == "pace":
        v = rng.gauss(136.0, 6.0)
        v = max(118.0, min(156.0, v))
    else:
        v = rng.gauss(88.0, 5.0)
        v = max(72.0, min(102.0, v))
    return round(v, 1)


ALL_LINES = {"wide outside off": 0.05, "outside off": 0.35, "off stump": 0.25, "middle": 0.15, "leg stump": 0.12, "down leg": 0.08}
STUMP_LINES = {"off stump": 0.45, "middle": 0.35, "leg stump": 0.2}

PACE_LENGTHS = {"yorker": 0.1, "full": 0.25, "good": 0.35, "short": 0.2, "bouncer": 0.1}
SPIN_LENGTHS = {"yorker": 0.03, "full": 0.3, "good": 0.5, "short": 0.17}


def _line_length(rng: random.Random, outcome: str, wtype: Optional[str], kind: str) -> tuple[str, str]:
    lengths = dict(PACE_LENGTHS if kind == "pace" else SPIN_LENGTHS)
    if outcome == "wide":
        line = _pick(rng, {"wide outside off": 0.7, "down leg": 0.3})
        return line, _pick(rng, lengths)
    if outcome == "wicket" and wtype in ("bowled", "lbw"):
        allowed = {k: v for k, v in lengths.items() if k in ("yorker", "full", "good")}
        return _pick(rng, STUMP_LINES), _pick(rng, allowed)
    if outcome == "wicket" and wtype == "stumped":
        return _pick(rng, {"outside off": 0.5, "off stump": 0.3, "leg stump": 0.2}), _pick(rng, {"full": 0.5, "good": 0.5})
    if outcome == "6":
        boost = {"short": 1.5, "full": 1.5, "good": 0.7, "bouncer": 0.6, "yorker": 0.2}
        lengths = {k: v * boost.get(k, 1.0) for k, v in lengths.items()}
    if outcome == "4":
        boost = {"short": 1.3, "full": 1.4, "yorker": 0.4}
        lengths = {k: v * boost.get(k, 1.0) for k, v in lengths.items()}
    if outcome == "dot":
        boost = {"good": 1.5, "yorker": 1.5, "bouncer": 1.3}
        lengths = {k: v * boost.get(k, 1.0) for k, v in lengths.items()}
    lines = {k: v for k, v in ALL_LINES.items() if k != "wide outside off" or outcome in ("dot", "4")}
    return _pick(rng, lines), _pick(rng, lengths)


def _shot(rng: random.Random, outcome: str, wtype: Optional[str], line: Optional[str], length: Optional[str], kind: str) -> Optional[str]:
    if outcome == "wide":
        return None
    off = line in ("wide outside off", "outside off", "off stump")
    leg = line in ("leg stump", "down leg", "middle")

    if outcome == "wicket":
        table = {
            "bowled": {"missed drive": 3, "played across the line": 3, "defensive push": 2, "left alone": 1},
            "lbw": {"missed flick": 3, "played across the line": 3, "padded up": 2},
            "stumped": {"charged down the pitch": 4, "missed sweep": 2},
            "caught": {"edged drive": 3, "mistimed pull": 2, "lofted drive": 2, "top-edged hook": 1, "slog sweep": 1, "flick": 1},
            "caught and bowled": {"leading edge": 3, "mistimed drive": 2},
            "run out": {"push into the off side": 2, "nudge to leg": 2, "defensive push": 1},
        }.get(wtype or "", {"mistimed drive": 1, "defensive push": 1})
        return _pick(rng, {k: float(v) for k, v in table.items()})

    if length in ("short", "bouncer"):
        table = {"pull": 3, "cut": 2, "upper cut": 1} if off else {"pull": 3, "flick": 1}
        if kind == "pace":
            table["hook"] = 2
        if outcome == "dot":
            table = {"ducked under it": 3, "left alone": 2, "defensive push": 2, "pull": 1}
    elif length in ("full", "yorker"):
        table = {"cover drive" if off else "on drive": 3, "straight drive": 2, "flick" if leg else "square drive": 2}
        if outcome == "6":
            table = {"lofted drive": 3, "slog sweep" if kind == "spin" else "scoop": 2, "slog": 2}
        if outcome == "dot":
            table = {"dug out": 2, "defensive push": 3, "drive straight to the fielder": 2}
    else:  # good length or unknown
        table = {"defensive push": 2, "nudge": 2, "late cut" if off else "glance": 2, "punch": 2, "sweep" if kind == "spin" else "drive": 1}
        if outcome == "6":
            table = {"slog sweep" if kind == "spin" else "slog": 3, "lofted drive": 2}
        if outcome == "dot":
            table = {"defensive push": 4, "left alone": 2, "played and missed": 2}
    return _pick(rng, {k: float(v) for k, v in table.items() if v > 0})


def synthesize(raw: Any, kinds: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """Build a contract event dict from a RawDelivery, adding synthetic tracking fields."""
    rng = _rng(raw.uid)
    kind = (kinds or {}).get(raw.bowler) or bowler_type(raw.bowler)

    line, length = _line_length(rng, raw.outcome, raw.wicket_type, kind)
    speed = _speed(rng, kind)
    shot = _shot(rng, raw.outcome, raw.wicket_type, line, length, kind)

    mode = rng.random()
    if mode < 0.45:  # fully tracked
        keep = {"speed", "line", "length", "shot"}
    elif mode < 0.65:  # no tracking at all
        keep = set()
    else:  # partial tracking
        keep = {f for f in ("speed", "line", "length", "shot") if rng.random() < 0.5}
    if "shot" in keep and rng.random() < 0.25:  # shot classification is the hardest CV task
        keep.discard("shot")

    batter = raw.batter if rng.random() >= 0.2 else None
    bowler = raw.bowler if rng.random() >= 0.2 else None

    return {
        "match_context": {
            "batting_team": raw.batting_team,
            "bowling_team": raw.bowling_team,
            "over": raw.over,
            "score": raw.score,
            "batter": batter,
            "bowler": bowler,
        },
        "delivery": {
            "speed_kmh": speed if "speed" in keep else None,
            "line": line if "line" in keep else None,
            "length": length if "length" in keep else None,
            "shot": shot if "shot" in keep else None,
            "outcome": raw.outcome,
            "wicket_type": raw.wicket_type if raw.outcome == "wicket" else None,
        },
    }
