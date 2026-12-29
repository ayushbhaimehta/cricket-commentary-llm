"""What the pictures and sound showed of a ball, made to agree with the scoreboard, plus what the last few balls showed.
Every fact is (value, status): 'say' = plainly, 'cautious' = only with a hedge. Values:
 shot    cover drive, straight drive, on drive, square drive, drive, punch, push, defend, leave, cut, pull, sweep, flick, steer, slog; broader: quiet, straight bat, drive or push
 length  full, good, back, short; broader: full or good (a good length or fuller), short of a length          line  outside off, stumps, leg
 area    third, point, cover, midoff, straight, midon, midwicket, square, fine; broader: down the ground, front off, front leg, behind off, behind leg, off side, leg side
 length2 full, hedged, beside a sure "full or good"
 place2  an exact place inside a wide area, always hedged
 intent  attack, place, defend, leave       touch  timed, clean, mistimed, edge, missed, body       asmeant  yes, no"""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Optional
from commentary.ballfacts.record import CAUTIOUS, NOTHING, SAY, BallRecord, Fact, settle

DRIVES = {"cover drive": "cover", "straight drive": "straight", "on drive": "midon", "square drive": "point", "off drive": "midoff"}
OFF = ("third", "point", "cover", "midoff", "off side", "front off", "behind off"); LEG = ("midon", "midwicket", "square", "fine", "leg side", "front leg", "behind leg")
FITS = {"cover drive": ("front off",), "straight drive": ("down the ground",), "on drive": ("front leg", "down the ground"), "square drive": ("front off", "behind off"), "off drive": ("front off", "down the ground")}
INSIDE = {"down the ground": ("midoff", "straight", "midon"), "front off": ("cover", "midoff"), "front leg": ("midon", "midwicket"), "behind off": ("third",), "behind leg": ("fine",),
          "off side": ("third", "point", "cover", "midoff"), "leg side": ("midon", "midwicket", "square", "fine")}
SIDE = {"pull": "leg", "flick": "leg", "sweep": "leg", "cut": "off", "steer": "off", "cover drive": "off", "square drive": "off", "off drive": "off", "on drive": "leg"}    # where the stroke is meant to go
BASE = {k: "drive" for k in DRIVES}                                                  # names the older record knows
KNOWN = ("drive", "cut", "pull", "sweep", "flick", "push", "defend", "slog", "leave")
SRC = "final judge: video, sound and scoreboard"

@dataclass(frozen=True)
class Seen:
    shot: Optional[tuple] = None
    length: Optional[tuple] = None
    area: Optional[tuple] = None
    line: Optional[tuple] = None
    intent: Optional[tuple] = None
    touch: Optional[tuple] = None
    asmeant: Optional[tuple] = None
    place2: Optional[tuple] = None
    length2: Optional[tuple] = None
    astray: bool = False                # the ball went to the other side from where this stroke is meant to go
    same_length: int = 0
    changed: Optional[str] = None
    same_shot: bool = False
    notes: tuple = ()
    @property
    def any(self): return any((self.shot, self.length, self.area, self.line, self.intent, self.touch, self.asmeant))

def side_of(area): return "off" if area in OFF else "leg" if area in LEG else None

def reconcile(r: BallRecord, x: dict) -> tuple[BallRecord, Seen]:
    s = r.scoring; f = {k: ((x[k]["value"], x[k]["status"]) if x and x.get(k) else None) for k in ("shot", "length", "area", "line", "intent", "touch", "asmeant")}; notes = []
    two = (x["place2"]["value"], "cautious") if x and x.get("place2") else None
    def drop(k, why):
        if f[k]: notes.append(f"{k} {f[k][0]} left out: {why}"); f[k] = None
    say = lambda k: bool(f[k]) and f[k][1] == "say"
    if s.extras or s.outcome in ("wide", "no-ball") or s.inferred:
        for k in f: drop(k, "extras")
        return replace(r, attempted=NOTHING, direction=NOTHING), Seen(notes=tuple(notes))
    runs, out = s.runs_bat or 0, s.outcome == "wicket"; four = runs in (4, 6) and s.boundary is not False
    if out:
        for k in ("area", "touch", "asmeant", "intent"): drop(k, "wicket")
        if f["shot"] and f["shot"][0] in ("leave", "defend", "quiet", "straight bat", "drive or push", "push", "steer"): drop("shot", "wicket")
    if runs:
        if f["touch"] and f["touch"][0] in ("missed", "body"): drop("touch", "runs off the bat")
        if f["shot"] and f["shot"][0] == "leave": drop("shot", "runs off the bat")
        if f["intent"] and f["intent"][0] == "leave": drop("intent", "runs off the bat")
    if four:
        if f["shot"] and f["shot"][0] in ("quiet", "defend"): drop("shot", "a boundary")
        if f["intent"] and f["intent"][0] == "defend": drop("intent", "a boundary")
    sure_bat = r.contact.known and r.contact.value == "bat" and r.contact.status == SAY
    if f["shot"] and f["shot"][0] == "leave":
        if sure_bat or (f["touch"] and f["touch"][0] in ("timed", "clean", "mistimed", "edge")): drop("shot", "the bat touched it")
        else: [drop(k, "a leave") for k in ("area", "touch", "asmeant", "intent")]
    if f["touch"] and f["touch"][0] in ("missed", "body"): drop("area", "no bat on it")
    if f["shot"] and f["shot"][0] in DRIVES and f["area"] and f["area"][0] not in FITS[f["shot"][0]] and f["area"][0] not in (DRIVES[f["shot"][0]], "off side" if SIDE.get(f["shot"][0]) == "off" else "leg side"):
        if say("shot") and not say("area"): drop("area", "does not fit the drive")
        else: f["shot"] = ("drive", f["shot"][1])
    wrong = bool(f["touch"]) and f["touch"][0] in ("edge", "mistimed") or bool(f["asmeant"]) and f["asmeant"][0] == "no"; astray = False
    if f["shot"] and f["area"] and SIDE.get(f["shot"][0]) and side_of(f["area"][0]) and side_of(f["area"][0]) != SIDE[f["shot"][0]]:
        if wrong and say("shot") and say("area"): astray = True
        elif say("shot") and not say("area"): drop("area", "does not fit the shot")
        elif say("area") and not say("shot"): drop("shot", "does not fit where it went")
        else: drop("shot", "shot and place do not fit"); drop("area", "shot and place do not fit")
    if f["shot"] and f["area"] and f["shot"][0] in ("cut", "sweep", "steer", "flick", "pull") and f["area"][0] in ("down the ground", "straight"): drop("area", "does not fit the shot")
    if f["shot"] and f["length"] and (f["shot"][0], f["length"][0]) in (("pull", "full"), ("cut", "full")): drop("length", "does not fit the shot")
    if f["shot"] and f["intent"]:
        a, b = f["shot"][0], f["intent"][0]
        if (a in ("defend", "quiet") and b == "attack") or (a in ("slog", "pull") and b == "defend"): drop("intent" if say("shot") else "shot", "shot and intent do not fit")
    if f["touch"] and f["asmeant"]:
        if f["touch"][0] in ("edge", "mistimed", "missed", "body") and f["asmeant"][0] == "yes": drop("asmeant", "does not fit the contact")
        elif f["touch"][0] in ("timed", "clean") and f["asmeant"][0] == "no": drop("touch" if not say("touch") else "asmeant", "contact and outcome do not fit")
    if two and not (f["area"] and two[0] in INSIDE.get(f["area"][0], ())): two = None
    if two and f["shot"] and (f["shot"][0], two[0]) in (("cut", "cover"), ("cut", "midoff"), ("steer", "cover"), ("steer", "midoff"), ("sweep", "midon"), ("flick", "midoff")): two = None
    long = ("full", "cautious") if x and x.get("length2") and f["length"] == ("full or good", "say") and not (f["shot"] and f["shot"][0] in ("pull", "cut")) else None
    st = {"say": SAY, "cautious": CAUTIOUS}; g = f["shot"]; name = BASE.get(g[0], g[0]) if g else None
    att = Fact(name, None, SRC, st[g[1]]) if name in KNOWN else NOTHING; sd = side_of(f["area"][0]) if f["area"] else None
    way = Fact({"off": "off side", "leg": "leg side"}[sd], None, SRC, st[f["area"][1]]) if sd else NOTHING
    r2 = settle(replace(r, attempted=att, direction=way))
    return r2, Seen(**f, place2=two, length2=long, astray=astray, notes=tuple(notes))

def remember(past: list, r: BallRecord, v: Seen) -> Seen:
    """Only plain facts on both balls count."""
    s = r.scoring; ov = s.over.split(".")[0]; run, chg, same = 0, None, False; F = lambda w: w.length[0] in ("full", "full or good", "full toss")
    if v.length and v.length[1] == "say":
        run = 1
        for q, w in reversed(past):
            if q.scoring.over.split(".")[0] != ov or q.scoring.bowler != s.bowler or not (w.length and w.length == v.length): break
            run += 1
        if past and run == 1:
            q, w = past[-1]
            if q.scoring.over.split(".")[0] == ov and q.scoring.bowler == s.bowler and w.length and w.length[1] == "say" and F(w) != F(v): chg = "fuller" if F(v) else "shorter"
    if v.shot and v.shot[1] == "say" and s.batter:
        q = next((w for a, w in reversed(past[-8:]) if a.scoring.batter == s.batter), None); same = bool(q and q.shot == v.shot)
    return replace(v, same_length=run, changed=chg, same_shot=same)
