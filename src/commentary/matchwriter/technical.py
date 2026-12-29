"""Writer 7: the cricket first. Every ball with something seen gets a line that says the delivery, the stroke and where it went; the score's story (wickets, fifties, stands, overs) comes after it. No jokes.
All lines are in lines.txt, written by hand; parts in [ ] fall away when that detail is not known. Everything is said plainly: no probably, perhaps or looked like."""
from __future__ import annotations
import copy, hashlib, re
from pathlib import Path
from . import caller as S6
from .caller import Caller6, Memory, ball, fill, num, words
from .detail import Seen7

HERE = Path(__file__).resolve().parent
RES = {"dot": "0", "1": "1", "2": "2", "3": "3", "4": "4", "6": "6", "ran4": None, "ran6": None}
# ---- the words for a fact
LEN = {"full toss": ("full toss",), "full": ("full", "full", "pitched up"), "good length": ("on a good length", "on a good length", "on a length"), "short": ("short",), "short of a length": ("short of a length", "back of a length"), "on a length": ("on a length",)}
LINE = {"outside off": ("outside off", "outside off", "outside off stump"), "stumps": ("on the stumps",), "leg": ("on the pads",)}
THING = {"full toss": ("a full toss",), "full": ("a full ball", "a full delivery"), "good length": ("a good-length ball", "a length ball"), "short": ("a short ball", "a short one"), "short of a length": ("a ball short of a length", "a back-of-a-length ball"), "on a length": ("a length ball",)}
SPOT = {  # exact place -> on a dot | for one to three | four | six
 "cover": (("to cover", "towards cover"), ("to cover", "towards cover", "into the covers"), ("through the covers", "through cover"), ("over cover", "over the covers")),
 "midwicket": (("to midwicket", "towards midwicket"), ("to midwicket", "towards midwicket", "through midwicket"), ("through midwicket",), ("over midwicket",)),
 "point": (("to point", "towards point"),) * 2 + (("through point", "past point"), ("over point",)),
 "square leg": (("to square leg", "towards square leg"),) * 2 + (("through square leg", "past square leg"), ("over square leg",)),
 "third man": (("towards third man",), ("to third man", "towards third man", "down to third man"), ("to third man", "down to third man"), ("over third man",)),
 "mid-off": (("to mid-off", "towards mid-off"),) * 2 + (("past mid-off",), ("over mid-off",)), "mid-on": (("to mid-on", "towards mid-on"),) * 2 + (("past mid-on",), ("over mid-on",)),
 "fine leg": (("towards fine leg",), ("to fine leg", "towards fine leg", "down to fine leg"), ("to fine leg", "down to fine leg"), ("over fine leg",))}
AREA = {  # wide place -> on a dot | for one to three | four | six
 "off side": (("to the off side", "into the off side"), ("to the off side", "into the off side", "through the off side"), ("through the off side",), ("over the off side",)),
 "leg side": (("to the leg side", "into the leg side", "to leg"), ("to leg", "into the leg side", "through the leg side"), ("through the leg side",), ("over the leg side",)),
 "front off": (("into the off side", "in front of square on the off side"), ("in front of square on the off side", "through the off side"), ("through the off side, in front of square,", "through the off side"), ("over the off side",)),
 "front leg": (("into the leg side", "in front of square on the leg side"), ("in front of square on the leg side", "through the leg side"), ("through the leg side, in front of square,", "through the leg side"), ("over the leg side",)),
 "down the ground": (("straight", "back down the pitch"), ("down the ground", "back down the ground"), ("down the ground",), ("over the straight boundary", "down the ground")),
 "behind off": (("behind square on the off side",),) * 3 + (("over the off side, behind square",),), "behind leg": (("behind square on the leg side",),) * 3 + (("over the leg side, behind square",),)}
VERB = {"drive": (("drive", "drives", "driven"),), "flick": (("flick", "flicks", "flicked"), ("clip", "clips", "clipped"), ("work", "works", "worked"), ("turn", "turns", "turned"), ("tuck", "tucks", "tucked")), "cut": (("cut", "cuts", "cut"),), "pull": (("pull", "pulls", "pulled"),), "sweep": (("sweep", "sweeps", "swept"),),
        "steer": (("steer", "steers", "steered"), ("guide", "guides", "guided")), "slog": (("slog", "slogs", "slogged"),), "punch": (("punch", "punches", "punched"),), "push": (("push", "pushes", "pushed"),), "defend": (("defend", "defends", "defended"), ("block", "blocks", "blocked"))}
IT = {"flick", "clip", "work", "turn", "tuck", "steer", "guide"}      # verbs that want an object
THE = {k: "a " + ("defensive shot" if k == "defend" else k) for k in VERB} | {"straight bat": "a straight-bat shot", "quiet": "a soft stroke", "drive or push": "a push or a drive"}
HOWS = {"caught": "caught off", "bowled": "bowled by", "lbw": "lbw to", "stumped": "stumped off", "out": "out to", "caught_bowled": "caught and bowled by"}
GROUP = {"quiet": "soft", "drive or push": "push or drive"}
VAGUE = ("straight bat", "quiet", "drive or push")
CLASH = re.compile(r"\baway away\b|\bplayed straight\b|straight bat[^.]*\b(?:straight|down the ground)\b|boundary[^.]*boundary|\bto leg to |straight[^.]*straight|towards[^.]*towards|it (?:in front|behind) of? ?square [^.]* for one, and|works? {0}$|\b(?:shot|drive|cut|pull|flick|sweep|steer|slog|punch|push) from [\w' -]+? (?:straight|back down)\b|(?:defensive shot|defends|defended|blocks it|blocked)[^.]*(?:through|down the ground|past )", re.I)

def load(path=HERE / "lines.txt"):
    """Lines by (group, results); the extra sentences ("tag") by their condition."""
    G, T, key, n = {}, [], None, 0
    for l in open(path, encoding="utf8"):
        l = l.rstrip("\n")
        if not l.strip() or l.startswith("#"): continue
        if l.startswith("=="): a, b = l[2:].split("|"); key = (a.strip(), tuple(b.strip().split(","))); continue
        need = re.match(r"@(\w+) ", l); t = l[need.end():] if need else l; n += 1
        if key[0].startswith("tag "): k = key[0].split(); T.append(dict(id=f"t{n:03d}", text=t, tag=k[1], value=k[2] if len(k) > 2 else None))
        else: G.setdefault(key, []).append(dict(id=f"t{n:03d}", text=t, need=need[1] if need else None, group=key[0]))
    return G, T

def delivery(v, before=None):
    """The ball as a phrase and as a thing, with every way of saying it. before: the length of the ball just before, same bowler and over, both sure."""
    L, K = v.length, v.line; l = LEN.get(L[0]) if L else None; k = LINE.get(K[0]) if K else None; full = lambda a: a == "full"
    if v.slot and l: l = ("in the slot", "full")
    elif before and l:
        if L[0] == before and L[0] in ("full", "short", "short of a length"): l = (f"{L[0]} again",)
        elif L[0] == before == "good length": l = ("on a good length again",)
        elif full(L[0]) and before in ("good length", "short", "short of a length"): l = ("fuller this time",)
        elif before in ("full", "good length") and L[0] in ("short", "short of a length"): l = ("shorter this time",)
    j = lambda a, b: f"{a} {b}" if "time" not in a else f"{a}, {b}"
    D = [j(a, b) for a in l for b in k] if l and k else [a.rstrip(",") for a in (l or k or ())]; th = ("a ball in the slot", "a full ball") if v.slot and l else THING.get(L[0]) if L else ("a ball", "one", "a delivery") if k else ()
    return D, [f"{a} {b}" if k else a for a in th for b in (k or ("",))]

def place(v, res, soft):
    i = 0 if res == "0" else 1 if res in "123" else 2 if res == "4" else 3; out = []
    if v.place2:
        out = list(SPOT[v.place2[0]][i])
    if v.shot and v.shot[0] == "slog" and not (v.area and "leg" in v.area[0]): return []                                    # a slog goes across the line
    if v.area and not out: out = ["back down the pitch"] if soft and not i and v.area[0] == "down the ground" else list(AREA[v.area[0]][i])
    return out

PART = re.compile(r"\[([^\[\]]*)\]")
def tidy(t):
    t = re.sub(r"\s+", " ", t).strip(); t = re.sub(r"\s+([,.!?])", r"\1", t); t = re.sub(r",([.!?,])", r"\1", t); t = re.sub(r"\.\.", ".", t)
    return re.sub(r"(^|[.!?] )([a-z])", lambda m: m[1] + m[2].upper(), t)

class Caller7(Caller6):
    def __init__(self, tech=None):
        super().__init__([]); self.G, self.T = load(tech or HERE / "lines.txt"); self.hist = []; self.last = {}; self.prev_len = None
    def undo(self):
        if self.was: self.hist, self.last, self.prev_len = self.was7
        super().undo()
    def gap(self): super().gap(); self.prev_len = None
    def groups(self, v, b, res):
        """Which groups of lines tell this ball, with the stroke as a thing where a line needs it, and how much each is liked."""
        sh = v.shot; swing = bool(sh) and sh[0] not in VAGUE and sh[0] not in ("leave", "defend"); the = THE.get(sh[0]) if sh else None; t = v.touch      # swing: a stroke with an exact name that one can go for
        if b["result"] == "wicket": return [(b.get("how") or "out", the if swing else None, 0.), ("noname", None, -20.)] + ([("nonameshot", the, -14.0)] if swing else [])
        if res is None: return [(b["result"], None, 0.)]
        if t and t[0] == "missed" and res == "0": return ([("shotmissed", the, 6.0)] if swing else [("defendmissed", None, 6.0)] if sh and sh[0] in ("defend", "quiet") else []) + [("missed", None, 1.0)]
        if t and t[0] == "edge": return ([("edgeshot", the, 6.0)] if swing and sh[0] != "steer" else []) + [("edge", None, 1.0)]
        if v.asmeant == ("no", "say") and not (sh and sh[0] == "leave"): return ([("falseshot", the, 5.0)] if swing else [("falsedefend", None, 5.0)] if sh and sh[0] in ("defend", "quiet") else []) + [("false", None, 0.)]
        g = []; sq = bool(sh) and sh[0] in ("steer", "slog")
        if v.name2: g.append(("named", "a " + v.name2[0], 5.6))
        if swing: g.append(("stroke", the, 1.6))
        elif sh: g.append((GROUP.get(sh[0], sh[0]), None, 1.6 if sh[0] in ("defend", "leave") else .7))
        if swing and b["same_shot"] and self.just and not sq: g.append(("again", the, 2.2))
        if swing and v.intent == ("attack", "say") and res in "0123" and not sq: g.append(("attackshot", the, 1.5))
        if not sh or sh[0] in ("straight bat", "drive or push"): g += [("none", None, .2), ("bare", None, -4.)]
        return g + [("bare", None, -8.)]
    def choose(self, v, b, r, n, c, jit):
        res = RES.get(b["result"]); s_ = r.scoring; same = (s_.bowler, s_.over.split(".")[0]) if s_.bowler else None; bl = self.prev_len[1] if self.prev_len and same and self.prev_len[0] == same and self.hist and self.hist[-1].get("n") == self.count - 1 and (self.hist[-1].get("D") or self.hist[-1].get("B")) else None; self.just = bool(self.hist) and self.hist[-1].get("n") == self.count - 1 and self.hist[-1]["group"] in ("stroke", "again", "attackshot") and self.m.who == (s_.batter, s_.bowler)
        D, B = delivery(v, bl); P = place(v, res, bool(v.shot and v.shot[0] in ("defend", "quiet", "straight bat"))) if res else []; rec = self.hist[-8:][::-1]; best = None; ago = lambda k, s: next((i for i, h in enumerate(rec) if h.get(k) == s), 99)
        fresh = lambda k, L: sorted(L, key=lambda s: (-min(ago(k, s), 6), jit(f"{k}{s}")))[:3] if L else [None]; dv = (2.2 if v.length else 0) + (1.0 if v.line else 0); pv = 1.7 if v.place2 else 1.1 if P else 0; quiet = res in ("0", "1"); key_res = res or b["result"]; seen_any = bool(D or P)
        d_, th, p_ = fresh("D", D), fresh("B", B)[0], fresh("P", P)
        for g, S, w0 in self.groups(v, b, res):
            for key, L in self.G.items():
                if key[0] != g or key_res not in key[1]: continue
                for x in L:
                    if x["need"] == "full" and not (v.length and v.length[0] == "full") or x["need"] == "off" and not (v.line and v.line[0] == "outside off"): continue
                    done = set()
                    for keepD, keepP in ((1, 1), (1, 0), (0, 1)) if quiet and D and P else ((1, 1),):
                        for alt in range(3):
                            d, p = d_[alt % len(d_)], p_[alt % len(p_)]; val = {"{D}": d if keepD else None, "{P}": p if keepP else None}
                            u = PART.sub(lambda m: "" if any(q in m[1] and val.get(q) is None for q in ("{D}", "{P}")) else m[1], x["text"])
                            if any(q in u and val[q] is None for q in val) or "{B}" in u and (not th or "{D}" in u) or ("{S}" in u or "{F}" in u or "{N}" in u) and not S or "{N}" in u and not (v.shot and v.shot[0] in VERB) or "{N}" in u and v.shot[0] == "defend" or re.match(r"\s*and ", u) or "{N}" in u and g == "again" and (v.shot[0] == "flick" and False): continue
                            hasD, hasB, hasP = "{D}" in u, "{B}" in u, "{P}" in u; start = re.split(r"[ ,.!]", u.strip())[0]; head = "D" if u.startswith("{D}") else "bat" if u.startswith("{bat}") else "bowl" if u.startswith("{bowl}") else "res" if start in ("Four", "Six", "Beaten", "Bowled", "Caught", "Wicket", "Lbw", "Stumped") else "stroke"
                            q = (u if b.get("how") else u.replace("{HOW} {bowl}", "out")).replace("{HOW}", HOWS.get(b.get("how") or "out", "")).replace("{D}", d or "").replace("{B}", th or "").replace("{P}", p or "").replace("{F}" if g == "named" else "{S}", S or "").replace("{N}", v.shot[0] if v.shot else "")
                            if "{V" in u: vb = VERB[v.shot[0]]; vb = sorted(vb, key=lambda s: (-min(ago("V", s[0]), 6), jit("V" + s[0])))[alt % len(vb)] if len(vb) > 1 else vb[0]; q = re.sub(r"\{Vs\}(?! (?:a|an|one) )", vb[1] + (" it" if vb[0] in IT else ""), q).replace("{Vs}", vb[1]).replace("{Vd}", vb[2]).replace("{V}", vb[0])
                            else: vb = None
                            f = fill(q, r, n, c, b)
                            if f is None: break
                            f = tidy(f)
                            if f in done or CLASH.search(f): continue
                            done.add(f); s = w0 + dv * (hasD or hasB) + pv * hasP + 2.4 * (b["result"] == "wicket" and ("{N}" in u or "{S}" in u)) + 2.2 * jit(x["id"] + str(keepD) + str(keepP)) - .15 * alt; age = self.count - self.last.get(x["id"], -999)
                            s -= (9 if age < 12 else 4 if age < 40 else 1.5 if age < 90 else 0) if g != "bare" else (6 if age < 4 else 2 if age < 12 else 0)
                            s -= sum(k for k, h in zip((1.0, .5, .3), rec) if h["head"] == head and head != "D") + .5 * (head == "bat") + .4 * (head == "res") + sum(k for k, h in zip((1.2, .7, .4), rec) if "no run" in f.lower() and "no run" in h["text"].lower())
                            s -= sum(k for k, h in zip((1.6, .9, .5), rec) if hasD and h.get("D") == d or hasP and h.get("P") == p) + .16 * max(0, len(f.split()) - (12 if quiet else 15)); W = words(u) - {"bat", "runs", "d", "p", "b", "s", "bowl", "n", "vs", "vd", "v", "f"}
                            s -= sum(.55 * len(W & words(h["raw"])) / (1 + i) for i, h in enumerate(rec[:4])); s += 1.6 * ("{bat}" in u) if s_.batter or s_.dismissed else 0
                            if g != "bare" and any(h["text"] == f for h in rec): s -= 14                                    # never the very same sentence within eight lines
                            if best is None or s > best[0]: best = (s, x, f, dict(head=head, V=vb and vb[0], D=d if hasD else None, B=th if hasB else None, P=p if hasP else None, text=f, raw=u, group=g))
        return best
    def tag(self, name, r, n, c, b, jit, said, value=None):
        """One extra sentence from the score."""
        L = [x for x in self.T if x["tag"] == name and (value is None or x["value"] == str(value))]; best = None
        for x in L:
            sl = set(re.findall(r"\{(\w+)\}", x["text"]))
            if sl & said & {"score", "over_runs", "bat_runs", "dots", "out_runs"} or name == "last_ball" and "{over_runs}" in x["text"] and not c.over_runs: continue
            f = fill(x["text"], r, n, c, b)
            if f is None: continue
            s = jit("tag" + x["id"]) - min(3, 30 / (1 + self.count - self.last.get(x["id"], -999)))
            if best is None or s > best[0]: best = (s, x, tidy(f), sl)
        if not best: return None
        self.last[best[1]["id"]] = self.count; self.tagged.append(best[1]); said |= best[3]; return best[2]
    def say(self, r, c, v=Seen7()):
        s = r.scoring; self.was = copy.deepcopy(self.m), self.count; self.was7 = list(self.hist), dict(self.last), self.prev_len
        self.before = (self.m.dots, set(self.m.prev), self.m.shot.get(s.batter), self.m.free, self.m.who, 0 if s.score == "0/0" else self.m.stand0, self.m.count_dots); self.before_len = self.prev_len
        n = self.names(r); b = ball(r, v, c, self.m); jit = lambda k: int(hashlib.sha256(f"{r.ball_id}|{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF; got = self.choose(v, b, r, n, c, jit); self.ball = b; self.tagged = []; res = b["result"]
        text = got[2] if got else S6.PLAIN.get(res) or f"{num(int(res)).capitalize()} runs."; self.picked = got and got[1]; self.told = got[3] if got else {}; said = set(re.findall(r"\{(\w+)\}", self.told.get("raw", ""))); add = []; put = lambda k, value=None: (lambda t: add.append(t) if t else None)(self.tag(k, r, n, c, b, jit, said, value))
        lead = None
        if res == "wicket":
            if b["short_of"]: put("short_of", b["short_of"])
            elif b["stand"]: put("stand")
            elif (c.bowler_wickets or 0) in (2, 3, 4, 5): put("bowler_wickets", c.bowler_wickets)
            (None if c.over_end else put("score"))
        if res == "wicket": (put("maidenw") if c.over_end and c.over_ok and c.over_runs == 0 else put("last_ball") if c.over_end else None)
        else:
            if b["bat_mark"]: put("bat_mark", b["bat_mark"])
            elif b["nineties"]: put("nineties")
            if b["team_mark"]: put("team_mark")
            elif b["stand_mark"]: put("stand_mark")
            if b["free_hit"] and res in RES and not add: put("free_hit")
            if c.over_end and c.over_ok and c.over_runs == 0: put("maidenw" if b["over_wickets"] else "maiden")
            elif c.over_end: put("last_ball")
        if b["change"] and res != "wicket" and "bowl" not in said: lead = self.tag("change", r, n, c, b, jit, said, b["change"])
        text = " ".join([*([lead] if lead else []), text, *add])
        if got: self.hist.append(got[3]); del self.hist[:-12]; self.last[got[1]["id"]] = self.count
        self.prev_len = ((s.bowler, s.over.split(".")[0]), v.length[0]) if s.bowler and v.length and v.length[1] == "say" else None
        self.count += 1; self.m.after(r, v, b); return text
