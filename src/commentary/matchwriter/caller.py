"""Writer 6: picks a line written by hand (well, by many hands) whose conditions this ball meets, and fills in names and numbers.

A line says nothing beyond its conditions; two independent readers listed what it claims before it was let in (bank/join.py). So the work here is
to choose well: say what was seen, link to the ball before, never repeat, and keep routine balls short."""
from __future__ import annotations
import copy, hashlib, json, re
from pathlib import Path
from commentary.ballfacts.record import BallRecord
from .context import Context, rope
from .phrases import Names, num
from .seen import Seen

SHOT = {"cover drive": "drive", "straight drive": "drive", "on drive": "drive", "square drive": "drive", "off drive": "drive", "quiet": "soft", "straight bat": "straightbat", "drive or push": "drivepush"}
IS = {"soft": {"soft", "defend", "push"}, "straightbat": {"straightbat", "drive", "push", "defend", "punch", "soft", "drivepush"}, "drivepush": {"drivepush", "drive", "push", "punch"}}      # what a broad word covers
PLACE = {"off side": ("off",), "leg side": ("leg",), "front off": ("off", "front_off"), "front leg": ("leg", "front_leg"), "behind off": ("off", "behind_off"), "behind leg": ("leg", "behind_leg"), "down the ground": ("straight",),
         "third": ("off", "behind_off"), "point": ("off",), "cover": ("off", "front_off"), "midoff": ("off", "front_off", "straight"), "straight": ("straight",), "midon": ("leg", "front_leg", "straight"), "midwicket": ("leg", "front_leg"), "square": ("leg",), "fine": ("leg", "behind_leg")}
REGION = {"cover": "cover", "midoff": "midoff", "midon": "midon", "midwicket": "midwicket", "point": "point", "third": "third", "square": "square_leg", "fine": "fine_leg"}      # always hedged
LENGTH = {"full": ("full", "fuller"), "full or good": ("fuller",), "good": ("fuller",), "short": ("short",), "short of a length": ("back",), "back": ("back",)}; LINE = {"outside off": "outside_off", "stumps": "straight", "leg": "leg"}
HOW = {"bowled": "bowled", "caught": "caught", "caught and bowled": "caught_bowled", "lbw": "lbw", "stumped": "stumped", "run out": "run_out"}
WORTH = dict(shot=3.4, place=1.7, region=5.2, length=1.3, line=1.0, intent=1.0, control=.8, touch=3.4, how=8, same_shot=1.6, prev=1.3, new_batter=3.0, off_mark=2.2, bat_mark=20, back_to_back=3.2, free_hit=5, bowler_wickets=2.5, dots=1.6, last_ball=.6)
SEEN = 3.4                                      # how much a line that says what was seen is preferred
TIRE = dict(length=5.0, region=5.0, unsure=6.5, i=6.0, dots=4.0, line=3.0, prev=1.6, bare=4.0, straightbat=9.0, off=3.4, leg=3.0, lead=4.0, place=1.0, square=6.0, norun=2.6, nothing=3.0, shot=.8, soft=3.0, flick=1.6)      # a detail told a ball or two ago is not told again at once
EASE = {"#contrast": 24, "#take": 40, "#plainly": 60, "#board": 30}                                                # turns of thought a listener soon notices: balls to wait
GRAND = re.compile(r"\b(?:lovely|superb|beautiful|contempt|masterful|magnificent|gorgeous|glorious|terrific|perfect(?:ly)?)\b", re.I)
CTX = ("last_ball", "same_shot", "new_batter", "off_mark", "back_to_back", "free_hit")

def ball(r: BallRecord, v: Seen, c: Context, m: "Memory") -> dict:
    """Everything a line may ask for. A seen fact is (values, 'say' or 'cautious')."""
    s = r.scoring; x = s.extras or {}; wk = s.outcome == "wicket"
    res = ("wicket" if wk else "extra" if s.inferred else ("wides" if s.total > 1 else "wide") if s.outcome == "wide" else ("noballrun" if (s.runs_bat or 0) > 0 else "noball") if s.outcome == "no-ball" else "dot" if s.outcome == "dot" else ("bye" if x["byes"] == 1 else "byes") if x.get("byes") else ("legbye" if x["legbyes"] == 1 else "legbyes") if x.get("legbyes") else "unbatted" if x.get("unbatted") else str(s.runs_bat if s.runs_bat is not None else s.total))
    if res in ("4", "6") and not rope(s): res = "ran" + res
    b = dict(result=res); put = lambda k, vals, f: b.__setitem__(k, (set(vals), f[1]))
    if wk and s.wicket_type in HOW: b["how"] = HOW[s.wicket_type]
    if v.shot: put("shot", {SHOT.get(v.shot[0], v.shot[0])}, v.shot)
    if v.area: put("place", PLACE.get(v.area[0], ()), v.area)
    q = v.place2 or v.area
    if q and q[0] in REGION: put("region", {REGION[q[0]]}, (q[0], "cautious"))
    if v.length and v.length[0] in LENGTH: put("length", LENGTH[v.length[0]], v.length)
    if v.length2: put("length2", {"full"}, v.length2)
    if v.line: put("line", {LINE[v.line[0]]}, v.line)
    if v.intent and v.intent[0] != "leave": put("intent", {v.intent[0]}, v.intent)
    if v.asmeant: put("control", {v.asmeant[0]}, v.asmeant)
    if v.touch and v.touch[0] in ("missed", "edge", "body"): put("touch", {v.touch[0]}, v.touch)
    b["last_ball"] = c.over_end; b["dots"] = m.dots + (res == "dot") if m.count_dots else 0;                      # on a scoring ball: the dots just before it
    b["prev"] = m.prev if (s.batter, s.bowler) == m.who and s.batter else m.prev & {"wicket"}      # "after the boundary" only to the same batter from the same bowler
    b["same_shot"] = bool(v.shot and v.shot[1] == "say" and m.shot.get(s.batter) == v.shot[0]); b["back_to_back"] = res in ("4", "6") and "boundary" in m.prev
    b["new_batter"] = bool(s.batter) and c.bat_balls == 1; b["off_mark"] = c.bat_before == 0 and (c.bat_after or 0) > 0; b["bat_mark"] = c.bat_mark if c.bat_mark in (50, 100) else None
    b["free_hit"] = bool(s.free_hit) and (m.free or res in ("noball", "noballrun")); b["bowler_wickets"] = c.bowler_wickets; b["over_wickets"] = c.over_wickets; b["team_mark"] = bool(c.team_mark)
    b["nineties"] = c.bat_before is not None and c.bat_after is not None and c.bat_before < 90 <= c.bat_after < 100; first = s.over.endswith(".1") and s.bowler and s.bowler != m.who[1]; ov = int(s.over.split(".")[0])
    b["change"] = None if not first else "back" if ov - m.last_over.get(s.bowler, ov) >= 4 else "new" if s.bowler not in m.last_over and c.inn_ok and m.whole and ov >= 2 else None
    pair = c.team_runs - m.stand0 if not wk and m.stand0 is not None else 0; b["stand_mark"] = pair // 50 * 50 if s.batter and s.non_striker and pair // 50 > (pair - s.total) // 50 else 0
    stand = c.team_runs - m.stand0 if wk and m.stand0 is not None and s.dismissed else 0
    b["stand"] = stand if stand >= 50 else 0; o = c.out_runs if wk and s.dismissed and c.out_runs is not None else None; b["short_of"] = 100 if o is not None and 90 <= o < 100 else 50 if o is not None and 45 <= o < 50 else None
    return b

def fits(w: dict, b: dict) -> bool:
    """Every condition of the line holds for this ball."""
    un = set(w.get("unsure", ()))
    for k, q in w.items():
        if k == "unsure": continue
        vals = [str(x) for x in q] if isinstance(q, list) else [str(q)]
        if k == "result":
            if b["result"] not in vals: return False
        elif k in ("shot", "place", "region", "length", "line", "intent", "control", "touch"):
            f = b["length2"] if k == "length" and k in un and b.get("length2") else b.get(k)
            if not f or (f[1] == "say") == (k in un): return False
            if k == "shot":
                if not any(f[0] & IS.get(x, {x}) for x in vals): return False
            elif not f[0] & set(vals): return False
        elif k == "how":
            if b.get("how") not in vals: return False
        elif k == "prev":
            if q not in b["prev"]: return False
        elif k == "dots":
            if b["dots"] < q: return False
        elif k in ("bat_mark", "bowler_wickets", "short_of", "change"):
            if b.get(k) != q: return False
        elif k in ("stand", "team_mark", "stand_mark", "nineties"):
            if not b.get(k): return False
        elif k in CTX:
            if not b[k]: return False
        else: return False
    return True

class Memory:
    def __init__(self): self.dots, self.prev, self.shot, self.free, self.side, self.used, self.lines, self.last_len, self.told = 0, set(), {}, False, None, {}, [], [], []; self.who, self.stand0, self.count_dots, self.motif, self.last_over, self.whole = (None, None), None, True, {}, {}, False
    def after(self, r: BallRecord, v: Seen, b: dict):
        s = r.scoring; res = b["result"]
        if self.side != s.batting_team: self.shot = {}; self.stand0 = None; self.last_over = {}; self.whole = s.score == "0/0"
        runs = int(s.score.split("/")[0]) + s.total
        if s.score == "0/0": self.stand0 = 0
        if res == "wicket": self.stand0 = runs
        if s.bowler: self.last_over[s.bowler] = int(s.over.split(".")[0])
        self.count_dots = res != "wicket" and (self.count_dots or res != "dot"); self.who = (s.batter, s.bowler)      # a run of dots that began with a wicket is not counted out loud
        self.dots, self.side = (self.dots + 1 if res == "dot" else 0), s.batting_team; self.prev = {"boundary"} if res in ("4", "6") else {"wicket"} if res == "wicket" else {"dot"} if res == "dot" else set()
        if v.touch == ("missed", "say"): self.prev.add("missed")
        if s.batter: self.shot[s.batter] = v.shot[0] if v.shot and v.shot[1] == "say" else None
        self.free = res in ("noball", "noballrun") or (self.free and res in ("wide", "wides", "extra"))

NOBODY = {"Nobody United", "The fielding side"}      # stand-ins for a team name the board does not show
def fill(text: str, r: BallRecord, n: Names, c: Context, b: dict) -> str | None:
    """Names and numbers, or None when one of them is not known."""
    s = r.scoring; he = {"he": ("he", "him", "his"), "she": ("she", "her", "her")}.get(s.pronoun); wk = b["result"] == "wicket"
    v = dict(bat=(n.out if s.dismissed else None) if wk else n.b if s.batter else None, bowl=n.w if s.bowler else None, ns=n.n if s.non_striker else None, team=None if s.batting_team in NOBODY else s.batting_team, field=None if s.bowling_team in NOBODY else s.bowling_team, bat_runs=c.bat_after, bat_balls=c.bat_balls, score=f"{c.team_runs} all out" if c.team_wickets == 10 else f"{c.team_runs} for {c.team_wickets}" if c.team_runs is not None and c.team_wickets is not None else None,
             over_runs=num(c.over_runs) if c.over_ok and c.over_runs else "no" if c.over_ok else None, dots=num(b["dots"]) if b["dots"] else None, runs=num(s.total), stand=b.get("stand") or b.get("stand_mark") or None, short=num(b["short_of"] - c.out_runs) if b.get("short_of") else None, team_mark=c.team_mark, out_runs=c.out_runs, he=he and he[0], him=he and he[1], his=he and he[2])
    if any(v[k] is None for k in re.findall(r"\{(\w+)\}", text)): return None
    t = re.sub(r"\{(\w+)\}", lambda m: str(v[m[1]]), text); return re.sub(r"(^|[.!?] )([a-z])", lambda m: m[1] + m[2].upper(), t)

LAST = re.compile(r"one more|\bnext\b|\bnew\b|another go|one away|slips? to|\bon \{score\}|\{score\} now|leaves|keep losing|time to")      # not when the side is all out
PROUD = re.compile(r"better off|richer|further on|to show for it|more to show|see out|still together|behind \{bat\}|nicely|alongside|more for \{team\}|is worth")      # not after an over with a wicket in it
PLAIN = {"wides": "Wides.", "noballrun": "No-ball, with runs off the bat.", "bye": "One bye.", "legbye": "One leg bye.", "dot": "No run.", "1": "One run.", "wicket": "Wicket!", "wide": "Wide.", "noball": "No-ball.", "byes": "Byes.", "legbyes": "Leg byes.", "unbatted": "Extras.", "extra": "An extra.",
         "ran4": "Four runs, all of them run.", "ran6": "Six runs, but not over the rope."}                                              # when no line fits
STOP = set("a an the and but it is that to of for in on he his him one no run runs with at this there up off by from so just s".split())
words = lambda t: {w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP}

def kinds(x: dict) -> set:
    """What a line tells, for spacing: the kinds of fact, and the values that wear out fast."""
    w = x["when"]; out = set(w) | {str(z) for k in ("shot", "place") if k in w for z in (w[k] if isinstance(w[k], list) else [w[k]])}
    if w.get("place") in ("front_off", "behind_off"): out.add("off")
    if w.get("place") in ("front_leg", "behind_leg"): out.add("leg")
    t = x["text"].lower(); out |= {k for k, q in (("norun", "no run"), ("nothing", "nothing"), ("square", "square")) if q in t}
    if re.match(r"(?:off side|leg side|to (?:the )?(?:leg|off)|into the|out to|down the|away to|in front|on the (?:off|leg))", t): out.add("lead")
    return out | {k for k in ("bare", "i") if x.get(k)}

class Caller6:
    def __init__(self, bank: str | Path | list, taste: dict | None = None):
        L = bank if isinstance(bank, list) else [json.loads(x) for x in open(bank, encoding="utf8") if x.strip()]; self.m = Memory(); self.by = {}; self.tags = []
        for x in L:
            if x.get("tag"): self.tags.append(x); continue
            R = x["when"]["result"]
            for k in (R if isinstance(R, list) else [R]): self.by.setdefault(str(k), []).append(x)
        self.was = None; self.folk = {}; self.count = 0; self.picked = None; self.tagged = []; self.taste = taste or {}
    def names(self, r):
        n = Names(r); s = r.scoring
        for who in (s.batter, s.bowler, s.non_striker, s.dismissed):
            if who: self.folk.setdefault(who.split()[-1], set()).add(who)
        full = lambda short, who: who if who and short != who and len(self.folk.get(who.split()[-1], ())) > 1 else short
        n.b, n.w, n.n, n.out = full(n.b, s.batter), full(n.w, s.bowler), full(n.n, s.non_striker), full(n.out, s.dismissed); return n
    def undo(self):
        """The board has corrected the last ball: forget it."""
        if self.was: self.m, self.count = self.was; self.was = None
    def gap(self):
        """Balls are missing here (a cut in the video): what was said is remembered, the balls are not."""
        self.m.dots, self.m.prev, self.m.shot, self.m.free, self.m.who, self.m.stand0, self.m.count_dots, self.m.whole = 0, set(), {}, False, (None, None), None, True, False; self.was = None
    def worth(self, w, b):
        un = set(w.get("unsure", ())); t = 0.
        for k, q in w.items():
            if k in ("result", "unsure"): continue
            g = WORTH.get(k, 0)
            if k == "place" and str(q) in ("front_off", "front_leg", "behind_off", "behind_leg", "straight"): g += .5
            if k == "shot" and str(q) in IS: g -= 2.0 if str(q) == "straightbat" else 1.6
            if k == "length" and str(q) == "fuller": g = .5
            if k == "length" and k in un and str(q) == "full": g = 2.4
            t += g * (.45 if k in un else 1)
        return t
    def pick(self, pool, r, n, c, b, jit, room=30):
        best = None; recent = self.m.lines[-7:]; heads = [x.split()[0].lower() if x else "" for x in recent]
        for x in pool:
            w = x["when"]
            if not fits(w, b): continue
            if "{ns}" in x["text"] and c.over_end and not w.get("last_ball"): continue                                              # the strike changes hands with the over
            if x.get("praise") == "B" and ((b.get("control") or ((), 0))[0] == {"no"} or set((b.get("touch") or ((), 0))[0]) & {"missed", "edge", "body"}): continue      # no bouquet for a mishit
            if x.get("ctl") and (b.get("control") or ((), 0))[0] == {"no"}: continue                                          # it went wrong: no word that says it was meant
            if w.get("prev") == "dot" and "dots" not in w and b["dots"] >= (3 if b["result"] == "dot" else 2): continue                 # "after the dot": there was more than one
            if x.get("praise") == "W" and b["result"] == "dot" and ((b.get("control") or ((), 0))[0] == {"yes"} or not any(k in b for k in ("shot", "place", "touch", "length", "control"))): continue      # nobody saw how good the ball was
            if b["over_wickets"] and w.get("last_ball") and PROUD.search(x["text"]): continue
            sure = (b.get("control") or ((), ""))
            if GRAND.search(x["text"]) and b["result"] != "wicket" and not b["bat_mark"] and not (sure[0] == {"yes"} and sure[1] == "say"): continue      # big praise needs a stroke surely in control
            if re.search(r"good ball|well bowled", x["text"], re.I) and b["result"] == "dot" and sure[0] != {"no"} and not b.get("touch"): continue
            if "go past" in x["text"] and c.team_runs == c.team_mark: continue
            if c.over_runs == 0 and re.search(r"\{over_runs\}(?! runs?\b)", x["text"]): continue                                        # "no runs", never "no off the over"
            if c.team_wickets == 10 and LAST.search(x["text"]): continue
            if "last ball" in x["text"].lower() and "prev" in w and c.over_end: continue                                             # the ball before, or the last of the over?
            t = fill(x["text"], r, n, c, b)
            if t is None: continue
            age = self.count - self.m.used.get(x["id"], -9999); p = (6.0 if age < 9 else 1.0 if age < 25 else 0) if x.get("plain") else 45.0 if age < 120 else 16.0 if age < 330 else 0
            if t.split()[0].lower() in heads[-3:]: p += 1.6
            W = words(x["text"]); p += sum(1.1 * len(W & words(o)) / (1 + a) for a, o in enumerate(reversed(recent)))
            size = len(t.split()); quiet = b["result"] in ("dot", "1") and not (b["bat_mark"] or b["new_batter"]); p += max(0, size - (11 if quiet else 20)) * .28 + (.5 * max(0, size - 8) if quiet and self.m.last_len and self.m.last_len[-1] > 10 else 0)
            p += x.get("spice", 0) * (1.0 + 2.5 * sum(self.m.used.get("spice:" + str(self.count - k), 0) for k in range(1, 9)))      # a joke is worth more when it is rare
            named = "{bat}" in x["text"]; p -= 1.8 if named and not any("{bat}" in o for o in recent[-2:]) else 0; p += .8 if named and all("{bat}" in o for o in recent[-2:]) and len(recent) > 1 else 0      # say who, but not every time
            p += sum(g / (1 + a) for k, g in TIRE.items() if k in (h := kinds(x)) for a, o in enumerate(reversed(self.m.told[-6:])) if k in o)
            p += sum((7.0 * (self.count - self.m.motif.get(g, -999) < EASE[g])) if g in EASE else 3.0 * (self.count - self.m.motif.get(g, -999) < 150) for g in x.get("motif", ())) + (1.0 if x.get("bare") else 0) + (1.5 if x.get("i") else 0) + (3.0 if x.get("vague") else 0)
            if b["result"] == "6" and not re.search(r"\bsix|maximum", x["text"], re.I): p += 5
            if (w.get("new_batter") or w.get("off_mark")) and not named: p += 4
            if b["result"] == "wicket" and "{out_runs}" in x["text"]: p -= 2
            s = self.worth(w, b) * SEEN * (1.8 if b["result"] in ("4", "6") else 1) - p + 2.6 * jit(x["id"]) + .5 * (x.get("quality", 2) - 2)
            if best is None or s > best[0]: best = (s, x, t)
        return best
    def say(self, r: BallRecord, c: Context, v: Seen = Seen()) -> str:
        self.was = copy.deepcopy(self.m), self.count; self.before = (self.m.dots, set(self.m.prev), self.m.shot.get(r.scoring.batter), self.m.free, self.m.who, 0 if r.scoring.score == "0/0" else self.m.stand0, self.m.count_dots); n = self.names(r); b = ball(r, v, c, self.m); jit = lambda k: int(hashlib.sha256(f"{r.ball_id}|{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        res = b["result"]; pool = self.by.get(res, []); who = [x for x in pool if "{bat}" in x["text"]] if res == "wicket" and r.scoring.dismissed else []; got = who and self.pick(who, r, n, c, b, jit) or self.pick(pool, r, n, c, b, jit);      # at a wicket, say who is out
        self.ball = b; self.picked = got and got[1]; self.tagged = []
        if not got: text = PLAIN.get(res) or f"{num(int(res)).capitalize()} runs."
        else: text = got[2]
        slots = lambda x: set(re.findall(r"\{(\w+)\}", x["text"])) if x else set(); said = slots(self.picked); has = lambda k: [x for x in self.tags if k in x["when"]]; plan = []
        if res == "wicket":                                                                                     # who and how is said; now what it means: the near miss, the stand, the bowler's tally, the score
            if b["short_of"]: plan.append(has("short_of"))
            if b["stand"] and "partnership" not in text: plan.append(has("stand"))
            if (c.bowler_wickets or 0) >= 2 and "bowler_wickets" not in (self.picked or {"when": {}})["when"] and len(plan) < 2: plan.append([x for x in has("bowler_wickets") if "{score}" not in x["text"]])
            plan = plan[:1]; plan.append([x for x in self.tags if set(x["when"]) == {"result"} and "{score}" in x["text"]])
        elif b["nineties"] and not {"bat_runs"} & said: plan.append(has("nineties"))
        elif b["stand_mark"]: plan.append(has("stand_mark"))
        elif b["team_mark"] and "score" not in said: plan.append(has("team_mark"))
        elif c.over_end and "last_ball" not in (self.picked or {"when": {}})["when"] and jit("over") < .38: plan.append(has("last_ball"))
        elif res == "dot" and b["dots"] in (4, 6) and "dots" not in (self.picked or {"when": {}})["when"] and jit("dots") < .5: plan.append(has("dots"))
        if b["change"] and res != "wicket" and "bowl" not in said: plan.append([x for x in self.tags if x["when"].get("change") == b["change"]])
        for k, pool in enumerate(plan):
            pool = [x for x in pool if not slots(x) & said & {"score", "over_runs", "bat_runs", "dots", "out_runs"}]; g = self.pick(pool, r, n, c, b, lambda q, k=k: jit(f"t{k}{q}")) if pool else None
            if g: text = g[2] + " " + text if g[1].get("first") else text + " " + g[2]; self.tagged.append(g[1]); said |= slots(g[1]); self.m.used[g[1]["id"]] = self.count
        if self.picked: self.m.used[self.picked["id"]] = self.count; self.m.used["spice:" + str(self.count)] = int(self.picked.get("spice", 0) > 0)
        self.m.told.append(kinds(self.picked) if self.picked else set()); [self.m.motif.__setitem__(g, self.count) for x in (self.picked, *self.tagged) if x for g in x.get("motif", ())]; self.count += 1; self.m.lines.append(self.picked["text"] if self.picked else text); self.m.last_len.append(len(text.split())); self.m.after(r, v, b); return text
