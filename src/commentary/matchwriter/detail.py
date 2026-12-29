"""Facts of the judge in the form the writer takes: agreed with the scoreboard by seen6, plus the full name of the stroke and the exact place.
How sure the judge is decides which fact gives way when two do not fit; after that every fact is said plainly, right or wrong (Ayush, 25 December 2026)."""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Optional
from . import seen as S6
from .seen import Seen, remember as _remember
FAMILY = {"cover drive": ("drive", "drive or push", "straight bat"), "straight drive": ("drive", "drive or push", "straight bat"), "square cut": ("cut",)}
SIDE = {"cover": "off", "point": "off", "third man": "off", "mid-off": "off", "midwicket": "leg", "square leg": "leg", "fine leg": "leg", "mid-on": "leg"}
FIT = {"cover drive": ("off side", "front off"), "straight drive": ("down the ground", "front off", "front leg", "off side", "leg side"), "square cut": ("off side", "front off", "behind off")}
NOT = {("cut", "cover"), ("cut", "mid-off"), ("steer", "cover"), ("steer", "mid-off"), ("sweep", "mid-on"), ("flick", "mid-off"), ("pull", "mid-on"), ("sweep", "mid-off"), ("drive", "third man"), ("defend", "third man"), ("quiet", "third man")}

# words of the judges before this one, for clips they have already watched
VAGUE = ("straight bat", "quiet", "drive or push")
LIKELY, FAIR, SOME = .75, .4, .2 # from LIKELY a drive or cut may get its full name; a stroke below FAIR does not beat what was seen of the side it went to

OLD_PLACE = {"midoff": "mid-off", "midon": "mid-on", "square": "square leg", "third": "third man", "fine": "fine leg"}
WIDE = {"third": "behind off", "point": "off side", "cover": "front off", "midoff": "front off", "midon": "front leg", "midwicket": "front leg", "square": "leg side", "fine": "behind leg", "straight": "down the ground"}

@dataclass(frozen=True)
class Seen7(Seen):
    name2: Optional[tuple] = None
    slot: bool = False      # 4 to 6 metres from the stumps, to a batter who went after it
    sure: tuple = ()        # the facts the judge was at least 90% sure of; for showing, the words do not depend on it

def named(r, x):
    """The stroke by its exact name: the likeliest one that fits the score, and what is sure of the ball. -> facts, chance of that stroke.
    A sure "defended or pushed" stays as it is when the guess says the same: the line calls it a defensive shot."""
    names = ((x or {}).get("guess") or {}).get("names") or []; v = S6.reconcile(r, x)[1] if names else None
    if not names or v.shot and v.shot[0] not in VAGUE: return x, None
    firm = {k: f for k, f in x.items() if k not in ("area", "intent", "touch") or not f or f.get("status") == "say"}
    alone = {k: f for k, f in firm.items() if k != "area"}
    for facts, low in ((x, FAIR), (firm, SOME), (alone, 0.)):        # first beside everything that was seen; if nothing fits, what was only half seen gives way, and at last the side it went to
        for w, p in names:
            if p < low: break
            if w == "defend" and v.shot and v.shot[0] == "quiet": return x, None
            y = {**facts, "shot": {"value": w, "status": "cautious"}}; z = S6.reconcile(r, y)[1]
            if z.shot and z.shot[0] == w: return y, p
    return x, None

def reconcile(r, x):
    """Same agreement with the score as before; then the two soft words, only where they fit what is left."""
    x, chance = named(r, x)
    y = {k: v for k, v in (x or {}).items() if k not in ("place2", "name2", "length2")}; r2, v = S6.reconcile(r, y); g = lambda k: (x[k]["value"], "cautious") if x and x.get(k) else None
    p, n = g("place2"), g("name2")
    if p: p = (OLD_PLACE.get(p[0], p[0]), "cautious")
    if v.area and v.area[0] in WIDE: p = p or (OLD_PLACE.get(v.area[0], v.area[0]), "cautious") if v.area[0] != "straight" else p; v = replace(v, area=(WIDE[v.area[0]], v.area[1]))
    if v.shot and v.shot[0] in S6.DRIVES: n = n or ((v.shot[0], "cautious") if v.shot[0] in FAMILY else None); v = replace(v, shot=("drive", v.shot[1]))
    if p and p[0] not in SIDE: p = None
    if chance and not n and v.shot and v.shot[0] == "drive" and p and p[0] == "cover": n = ("cover drive", "cautious")      # a drive that went towards cover
    if v.length and v.length[0] not in ("full toss", "full", "good length", "short", "short of a length", "on a length"): v = replace(v, length=("full", "cautious") if v.length[0] == "full or good" and x.get("length2") else ("short of a length", v.length[1]) if v.length[0] == "back" else None)
    if p and not (v.area and S6.side_of(v.area[0]) in (SIDE[p[0]], None)): p = None
    if p and v.shot and (v.shot[0], p[0]) in NOT: p = None
    if n and not (v.shot and v.shot[0] in FAMILY[n[0]] and v.area and v.area[0] in FIT[n[0]]) : n = None
    if n and (v.asmeant and v.asmeant[0] == "no" or v.touch): n = None
    if n and p and (n[0], p[0]) not in (("cover drive", "cover"), ("square cut", "point"), ("straight drive", "mid-off"), ("straight drive", "mid-on")): p = None
    if chance and chance < LIKELY and n and n[0] != "cover drive": n = None      # the other full names are too often wrong on a guess
    keep = {k: getattr(v, k) for k in v.__dataclass_fields__ if k not in ("place2", "slot", "name2", "sure")}
    slot = bool(v.length == ("full", "say") and (x.get("length") or {}).get("slot") and ((r.scoring.runs_bat or 0) in (4, 6) or v.intent and v.intent[0] == "attack" or v.shot and v.shot[0] == "slog"))
    sure = tuple(k for k, f in keep.items() if isinstance(f, tuple) and len(f) == 2 and f[1] == "say"); plain = lambda f: (f[0], "say") if f else None
    keep.update({k: plain(keep[k]) for k in ("shot", "length", "line", "area", "touch")})
    return r2, Seen7(**keep, place2=plain(p), name2=plain(n), slot=slot, sure=sure)

def remember(past, r, v): return _remember(past, r, v)
