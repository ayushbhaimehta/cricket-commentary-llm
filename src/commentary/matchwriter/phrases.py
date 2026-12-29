"""The phrase writer: many short true phrasings of a ball, a fact from the scorebook when it adds something, and a memory of what was just said.

`options(record, context)` lists what may be said. `Caller.say(record, context)` picks what sounds least like the recent lines.
Every phrase is written from the record's facts, so nothing here needs a language model.
"""
from __future__ import annotations
import difflib, hashlib, re
from collections import deque
from typing import Optional
from commentary.ballfacts.check import NUM, _surname
from commentary.ballfacts.record import CAUTIOUS, SAY, BallRecord
from commentary.ballfacts.render import NOUN, _short, _towards
from .context import NOT_BOWLER, Context, legal, off_bat, rope

W = {0: "nothing", **{v: k for k, v in NUM.items()}, 8: "eight", 9: "nine", 10: "ten"}
def num(n): return W.get(n, str(n))
def runs(n): return "one run" if n == 1 else f"{num(n)} runs"
def cap(t): return t[:1].upper() + t[1:]
def a_(t): return f"an {t}" if t[0] in "aeiou" else f"a {t}"
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
VERBS = {"drive": ("drives",), "cut": ("cuts",), "pull": ("pulls",), "sweep": ("sweeps",), "flick": ("flicks", "clips"), "push": ("pushes",), "defend": ("defends", "blocks"), "slog": ("slogs",), "scoop": ("scoops",)}
BALL = {"full": "Full", "short": "Short", "good": "Good length", "yorker": "Yorker", "bouncer": "Bouncer"}


class Names:
    def __init__(self, r: BallRecord):
        s = r.scoring; self.s = s
        self.b = _short(s.batter, s.non_striker, "the batter"); self.w = _short(s.bowler, None, "the bowler"); self.n = _short(s.non_striker, s.batter, "the non-striker"); self.t = s.batting_team
        if s.bowler:
            if s.batter and _surname(s.batter) == _surname(s.bowler): self.b, self.w = s.batter, s.bowler
            if s.non_striker and _surname(s.non_striker) == _surname(s.bowler): self.n, self.w = s.non_striker, s.bowler
        self.out = None if not s.dismissed else self.b if s.dismissed == s.batter else self.n if s.dismissed == s.non_striker else _short(s.dismissed, s.batter, "")


def stroke(r: BallRecord, n: Names) -> list[tuple[str, str]]:
    """What the batter did, only when it may be said outright. (key, clause without a full stop)."""
    sure = r.attempted.status == SAY and r.attempted.known; tried = r.attempted.value if sure else None; act = r.actual.value if r.actual.status == SAY else None
    way = r.direction.value if r.direction.known and r.direction.status == SAY else None; to = f" {_towards(way)}" if way else ""; b = n.b
    if act == "left" or tried == "leave": return [("left1", f"{b} leaves it alone"), ("left2", f"{b} lets it go"), ("left3", f"left alone by {b}")] if act == "left" else []
    if act == "body":
        if r.scoring.wicket_type == "lbw": return [("body5", f"{b} misses with the {NOUN[tried]}")] if tried else []
        where = "body"
        return [("body1", f"{b} goes for the {NOUN[tried]} and is hit on the {where}"), ("body2", f"{b} misses the {NOUN[tried]} and it hits the {where}")] if tried else [("body3", f"{b} is hit on the {where}"), ("body4", f"that one hits {b} on the {where}")]
    if act == "edged": return [("edge1", f"{b} goes for the {NOUN[tried]} and edges it{to}"), ("edge2", f"an edge from {b}, going for the {NOUN[tried]}")] if tried else [("edge3", f"{b} edges it{to}"), ("edge4", f"that's an edge from {b}")]
    if act in ("missed", "no contact"): return [("miss1", f"{b} goes for the {NOUN[tried]} and misses"), ("miss2", f"{b} tries the {NOUN[tried]} and doesn't get to it")] if tried else [("miss3", f"no bat on it from {b}")] if r.contact.status == SAY and r.scoring.outcome not in ("wide",) else []
    if tried:
        hit = act == "hit" or r.contact.says("bat") and r.contact.status == SAY
        if not hit: return [("try1", f"{b} goes for the {NOUN[tried]}")]
        out = [(f"verb-{v}", f"{b} {v}{to}" if tried == "defend" or to else f"{b} {v} it") for v in VERBS[tried]]
        return out + ([("noun1", f"{a_(NOUN[tried])} from {b}{to}")] if tried != "defend" else [])
    return []


def maybe(r: BallRecord, n: Names) -> list[tuple[str, str]]:
    """The seen or heard facts that may only be said with a hedge. Whole sentences."""
    out, b = [], n.b
    if r.contact.value == "none" and r.contact.status == CAUTIOUS and r.scoring.outcome == "dot":
        if r.attempted.status == CAUTIOUS and r.attempted.value == "leave": return [("h-left1", f"Looked like {b} let that one go."), ("h-left2", "That looked like a leave.")]
        return [("h-none1", "It looked like there was no bat on that."), ("h-none2", f"{b} may not have got any bat on it."), ("h-none3", f"Looked like {b} didn't touch that one."), ("h-none4", "Perhaps no bat on it.")]
    if r.actual.status == CAUTIOUS and r.actual.value == "edged": out += [("h-edge", "It looked like an edge.")]
    side = f"{'off' if r.direction.value == 'off side' else 'leg'} side" if r.direction.status == CAUTIOUS and r.direction.value in ("off side", "leg side") else None
    if r.attempted.status == CAUTIOUS and r.attempted.value != "leave":
        x = NOUN[r.attempted.value]; out += [("h-shot1", f"It looked like {a_(x)}."), ("h-shot2", f"{cap(a_(x))}, by the look of it."), ("h-shot3", f"That may have been {a_(x)}."), ("h-shot4", f"Probably {a_(x)}.")]
        if side: out += [("h-both1", f"Looked like {a_(x)} to the {side}."), ("h-both2", f"{cap(a_(x))} to the {side}, by the look of it.")]
    elif side and r.scoring.outcome != "dot": out += [("h-side1", f"That looked to go to the {side}."), ("h-side4", f"It seemed to go to the {side}.")]
    return out


def main(r: BallRecord, n: Names, c: Context) -> list[tuple[str, str]]:
    """The ball itself. Whole sentences; the outcome is always said."""
    s, b, w, B, T = r.scoring, n.b, n.w, cap(n.b), n.t; o, do = s.outcome, stroke(r, n); hit = r.contact.says("bat") and r.contact.status == SAY; who = s.batter is not None; bowl = s.bowler is not None; out = []
    def add(k, t): out.append((k, cap(t)))
    if o == "wicket": return wicket(r, n, c, do)
    if s.inferred: return [("inf1", f"{cap(num(s.total))} added to the total, and it looked like {a_(o)}."), ("inf2", f"The score goes up by {num(s.total)}. That looked like {a_(o)}.")]
    if s.extras or o in ("wide", "no-ball"): return extras(r, n, do)
    if o == "dot":
        for k, d in do: add("d-"+k, f"{d}, no run."); add("e-"+k, f"{d}. No run."); add("f-"+k, f"no run, {d}.") if k.startswith(("left1", "miss1", "body3")) else None
        if do: return out
        if hit and who: [add(*x) for x in (("dh1", f"{b} gets bat on it, no run."), ("dh2", f"{b} plays it, no run."), ("dh3", f"played by {b}, and there's no run."), ("dh4", f"bat on ball from {b}, but no run."), ("dh5", f"{b} gets something on it, no run."), ("dh6", f"{w} to {b}, played, no run."))]
        for x in (("d1", "No run."), ("d2", "Dot ball."), ("d3", f"{w} to {b}, no run."), ("d4", f"no run from {b}."), ("d5", f"nothing off that one from {w}."), ("d6", f"{b} doesn't score off that one."), ("d7", f"a dot ball from {w}."), ("d8", "Nothing from it."), ("d9", f"{w} gives nothing away there."), ("d10", f"{b} can't score off that one."), ("d11", f"that's a dot, {w} to {b}."), ("d12", f"{w} keeps {b} scoreless on that one.")): add(*x)
        return out
    k_, t_ = int(o), num(int(o)); four = rope(s)
    if s.boundary is False or s.overthrows or k_ in (5, 7):
        end = "with the overthrows" if s.overthrows else "with no boundary" if s.boundary is False else "all told"
        for k, d in do: add("o-"+k, f"{d}, and it's {runs(k_)} {end}.")
        add("o1", f"{runs(k_)} to {b}, {end}."); add("o2", f"they get {t_} from it, {end}."); return out
    if four:
        big = "FOUR" if four == 4 else "SIX"
        for k, d in do: add("b-"+k, f"{big}! {cap(d)}."); add("g-"+k, f"{d}, and that's {t_}."); add("i-"+k, f"{d}, {'over the rope for six' if four == 6 else 'away for four'}.")
        L = [("b1", f"{big}! {B} finds the boundary."), ("b2", f"{big} for {b}!"), ("b3", f"{b} hits {w} for {t_}."), ("b4", f"{big}! That's off {w}."), ("b5", f"there's {'a boundary' if four == 4 else 'a six'} for {b}."), ("b12", f"{big}! {cap(w)} is hit {'to the boundary' if four == 4 else 'over the rope'} by {b}."), ("b13", f"{big}! {B} gets {w} away."), ("b11", f"{big}, and it's {b} who gets it.")]
        L += [("b7", f"{b} gets it to the rope. Four."), ("b8", f"that's four, {w} to {b}."), ("b9", f"away to the boundary, four to {b}."), ("b10", f"{b} picks up four."), ("b6", f"four runs to {b}, off {w}.")] if four == 4 else [("b7", f"{b} clears the rope. Six!"), ("b8", f"over the rope! {B} hits a six."), ("b9", f"{w} goes for six."), ("b10", f"six more, and it's {b} who hit it.")]
        for x in L: (add(*x) if not do else None)
        return out
    if k_ in (4, 6): return [("n1", f"{cap(runs(k_))} to {T}.")]
    for k, d in do:
        add("r-"+k, f"{d} for {'a single' if k_ == 1 else t_}."); add("s-"+k, f"{d}, {runs(k_)}."); add("t-"+k, f"{d}, and they {'take one' if k_ == 1 else 'come back for two' if k_ == 2 else 'run three'}.")
    if do: return out
    if k_ == 1: L = (("s1", f"{b} takes a single."), ("s2", f"one run to {b}."), ("s3", f"just the single for {b}."), ("s4", f"{w} to {b}, one run."), ("s5", f"{b} gets one off {w}."), ("s6", "They take one."), ("s7", f"a single off {w}."), ("s8", f"{b} picks up a run."), ("s9", "They cross for a single."), ("s10", f"one more to {T}."), ("s11", f"{b} plays it and they run one." if hit and who else f"they run one off {w}."), ("s12", f"single taken by {b}."), ("s13", f"that's one for {b}."))
    elif k_ == 2: L = (("w1", f"{b} gets two."), ("w2", f"two runs to {b}, off {w}."), ("w3", "They come back for the second."), ("w4", f"{w} to {b}, and they run two."), ("w5", f"{b} picks up a couple."), ("w6", f"a couple more to {T}."), ("w7", "Two runs, there and back."), ("w8", f"that's two for {b}."))
    else: L = (("x1", f"{b} gets three."), ("x2", f"three runs, {w} to {b}."), ("x3", "They run three."), ("x4", f"they come back for a third, three to {b}."), ("x5", f"three more to {T}."))
    for x in L: add(*x)
    return out


def extras(r, n, do):
    s, b, w, B = r.scoring, n.b, n.w, cap(n.b); out = []
    def add(k, t): out.append((k, cap(t)))
    t, bat, wd, nb, by, lb = s.total, s.runs_bat or 0, s.extra("wides"), s.extra("noballs"), s.extra("byes"), s.extra("legbyes"); free = " Free hit to come." if s.free_hit else ""
    if s.outcome == "wide" or wd:
        if t == 1: [add(*x) for x in (("wd1", f"wide from {w}, one extra."), ("wd2", "That's a wide."), ("wd3", f"{w} bowls a wide."), ("wd4", f"wide, and {n.t} get an extra run."), ("wd5", "Wide called."))]
        else: add("wd6", f"wide, and it costs {w} {num(t)} in all."); add("wd7", f"wide from {w}, {runs(t)} from it.")
        return out
    if s.outcome == "no-ball" or nb:
        if t == 1: add("nb1", f"no-ball from {w}.{free}"); add("nb2", f"that's a no-ball, one extra.{free}")
        elif bat: more = f"{num(bat)} to {b}" ; add("nb3", f"no-ball, and {more} as well, {num(t)} in all.{free}"); add("nb4", f"no-ball from {w}, plus {more}. That's {num(t)} from it.{free}")
        else: add("nb5", f"no-ball from {w}, and {num(t)} extras in all.{free}")
        return out
    ub = s.extra("unbatted")
    if ub: # a scoreboard: not off the bat, but it does not say whether byes or leg byes
        z = f", {runs(bat)} off the bat" if bat else ""; w1 = "One extra" if ub == 1 else f"{cap(num(ub))} extras"
        return [("eu1", f"{w1}{z}, not off the bat." if not z else f"{w1}{z}."), ("eu2", f"{w1} off {w}'s bowling{z}.")]
    kind = "leg bye" if lb else "bye" if by else "penalty run"; k = lb or by or t; what = f"{num(k)} {kind}{'s' if k > 1 else ''}"; go = ", away to the boundary" if s.boundary else ""
    for q, d in do:
        if not (kind == "bye" and q == "miss3"): add("eb-"+q, f"{d}, {what}{go}.")
    add("eb1", f"{what}{go}."); add("eb2", f"{what} off {w}'s bowling{go}."); add("eb3", f"{'no bat on it, ' if kind == 'bye' else ''}{what} to {n.t}{go}.")
    if t != k + bat: return [("eb5", f"{cap(num(t))} extras in all.")]
    return out


def wicket(r, n, c, do):
    s, b, w = r.scoring, n.b, n.w; wt, who = s.wicket_type, n.out; out = []; past = f", after {runs(s.runs_with_wicket)} completed" if s.runs_with_wicket else ""
    def add(k, t): out.append((k, cap(t)))
    wd = ", off a wide" if s.extra("wides") else ", off a no-ball" if s.extra("noballs") else ""
    lead = [cap(d) + ". " for _, d in do] or [""]; f = c.out_runs; score = f" for {f}" if f is not None else ""
    for i, l in enumerate(lead):
        j = f"-{i}"
        if wt == "bowled": add("k1"+j, f"{l}Bowled! {cap(b)} is out{score}."); add("k2"+j, f"{l}OUT! {cap(w)} bowls {b}{score}."); add("k3"+j, f"{l}Bowled him! {cap(b)} goes{score}." if s.pronoun == "he" else f"{l}Bowled! {cap(b)} goes{score}.")
        elif wt == "caught": add("k4"+j, f"{l}Caught! {cap(b)} is out{score}."); add("k5"+j, f"{l}OUT! {cap(w)} has {b} caught{score}."); add("k6"+j, f"{l}Caught, and {b} goes{score}.")
        elif wt == "caught and bowled": add("k7"+j, f"{l}Caught and bowled! {cap(w)} gets {b}{score}."); add("k8"+j, f"{l}OUT! {cap(w)} takes the catch off his own bowling, {b} goes{score}." if s.pronoun == "he" else f"{l}Caught and bowled by {w}, {b} goes{score}.")
        elif wt == "lbw": add("k9"+j, f"{l}LBW! {cap(b)} is out{score}."); add("k10"+j, f"{l}Given lbw, and {b} goes{score}."); add("k11"+j, f"{l}OUT, lbw! {cap(w)} gets {b}{score}.")
        elif wt == "stumped": add("k12"+j, f"{l}Stumped{wd}! {cap(b)} is out{score}."); add("k13"+j, f"{l}OUT! {cap(b)} is stumped off {w}'s bowling{score}{wd}.")
        elif wt == "run out":
            if who: add("k14"+j, f"{l}Run out! {cap(who)} has to go{score}{past}{wd}."); add("k15"+j, f"{l}OUT! {cap(who)} is run out{score}{past}{wd}.")
            else: add("k16"+j, f"{l}Run out! There's a wicket down{past}{wd}."); add("k17"+j, f"{l}OUT! That's a run-out{past}{wd}.")
        elif wt and wt.startswith("retired"): add("k18"+j, f"{cap(who or b)} retires{' hurt' if 'hurt' in wt else ' out' if wt == 'retired out' else ''}{score}.")
        elif s.source == "scoreboard" and not who: add("k20"+j, f"{l}OUT! There's a wicket down{past}{wd}."); add("k21"+j, f"{l}OUT! {n.t} lose a wicket{past}{wd}.")
        elif s.source == "scoreboard": add("k19"+j, f"{l}OUT! {cap(who)} is gone{score}{past}{wd}."); add("k22"+j, f"{l}OUT! {cap(who)} has to go{score}{past}{wd}."); add("k23"+j, f"{l}OUT! That's the end of {who}{score}{past}{wd}.")
        else: add("k19"+j, f"{l}OUT! {cap(who or b)} is gone{', '+wt if wt else ''}{score}.")
    told = s.runs_with_wicket if wt == "run out" or s.source == "scoreboard" else 0   # what the sentence has already said about runs
    if wd and wt in ("run out", "stumped"): told += 1
    if s.total > told: out = [(k, t + f" {cap(runs(s.total))} came from the ball.") for k, t in out]
    return out


def tails(r: BallRecord, n: Names, c: Context) -> list[tuple[str, str, int]]:
    """Scorebook facts worth adding: (key, sentence, weight). Weight 9 is always said, 0 is filler for a varied line."""
    s, b, w, B, T = r.scoring, n.b, n.w, cap(n.b), n.t; out = []; tot = f"{c.team_runs} for {c.team_wickets}"; wk = s.outcome == "wicket"
    def add(k, t, p): out.append((k, t, p))
    if c.bat_mark and not wk: m = c.bat_mark; name = {50: "fifty", 100: "a hundred"}.get(m, str(m)); add("m1", f"That's {name} for {b}, off {c.bat_balls} balls!", 9); add("m2", f"{B} goes to {name} from {c.bat_balls} balls!", 9)
    if wk and c.inn_ok:
        if s.wicket_type not in ("retired hurt", "retired not out"):
            if c.team_wickets >= 10: add("w10", f"{T} are all out for {c.team_runs}.", 9)
            else: add("wt1", f"{T} are {tot}.", 8); add("wt2", f"{T} {tot}.", 8); add("wt3", f"That leaves {T} {tot}.", 8)
            if (c.bowler_wickets or 0) >= 2: add("wb1", f"That's {num(c.bowler_wickets)} for {w}.", 9); add("wb2", f"A {ORD.get(c.bowler_wickets, '')} wicket for {w}.", 9)
            if c.out_runs == 0 and c.out_balls == 1 and s.dismissed == s.batter: add("w0", f"First ball!", 9)
    if c.over_end and c.over_ok:
        x = c.over_runs
        if c.maiden: add("o1", f"That's a maiden from {w}.", 9)
        else:
            if c.partner_runs is not None and not wk and s.non_striker and s.batter: add("o7", f"After {c.overs_done} overs, {T} {tot}, {b} {c.bat_after} and {n.n} {c.partner_runs}." if c.overs_done > 1 else f"One over gone, {T} {tot}.", 7.5)
            add("o8", f"End of over {c.overs_done}, {T} {tot}.", 7)
            z = "no runs" if not x else runs(x); add("o2", f"End of the over, {num(x)} from it.", 7); add("o3", f"{cap(z)} off the over.", 7); add("o4", f"{cap(z)} from the over, {T} {tot}.", 7); add("o5", f"That's the over, {T} {tot}.", 7); add("o6", f"The over goes for {num(x)}." if x else "Nothing off the over.", 7)
    if c.over_ok and s.outcome == "dot":
        q = c.quiet
        if q >= 3 and not c.over_end: add("q1", f"That's {num(q)} dots in a row.", 6); add("q2", f"{cap(num(q))} dots in a row now.", 6); add("q3", f"No run from the last {num(q)}.", 6)
        elif q == 2 and not c.over_end: add("q4", "Two dots in a row.", 3); add("q5", f"Another dot from {w}." if s.bowler else "Another dot.", 3)
    if c.team_mark and c.team_mark % 50 == 0 and not wk: add("t1", f"That's the {c.team_mark} up for {T}.", 9); add("t2", f"{T} go past {c.team_mark}." if c.team_runs > c.team_mark else f"{T} reach {c.team_mark}.", 9)
    if rope(s) and c.inn_ok:
        if c.rope_run == 2: add("b1", "Back-to-back boundaries!", 8); add("b2", f"Two in two for {b}!", 8)
        elif c.rope_run >= 3: add("b3", f"That's {num(c.rope_run)} boundaries in a row!", 9)
        k = "four" if rope(s) == 4 else "six"
        if 2 <= c.rope_count <= 10 : add("b4", f"{'His' if s.pronoun == 'he' else 'Her'} {ORD[c.rope_count]} {k}." if s.pronoun else f"The {ORD[c.rope_count]} {k} of {b}'s innings.", 5); add("b5", f"{B} has {num(c.rope_count)} {'fours' if k == 'four' else 'sixes'} now.", 5)
    if c.inn_ok and s.batter and not wk and not c.bat_mark:
        z, y, x = c.bat_before, c.bat_after, c.bat_balls
        if y > z:
            if z == 0: add("p1", f"{B} is off the mark.", 7)
            else: add("p2", f"{B} moves to {y}.", 4); add("p3", f"{B} is on {y} now.", 4); add("p4", f"{B} has {y}.", 3); add("p5", f"{B} goes to {y}, from {x} balls.", 4)
        elif s.outcome == "dot":
            if x == 1: add("p6", f"First ball for {b}.", 6)
            elif y == 0 and x >= 4: add("p7", f"{B} is yet to score after {num(x)} balls.", 4)
            elif y: add("p8", f"{B} stays on {y}.", 2); add("p9", f"{B} is still on {y}, from {x} balls.", 2)
    if c.next_on_strike and s.runs_bat % 2 == 1:
        add("n1", f"{B} keeps the strike.", 4) if c.over_end else add("n2", f"That puts {n.n} on strike.", 3)
    if c.team_runs and not wk and not c.over_end and s.total: add("z1", f"{T} {tot}.", 2); add("z2", f"{T} move to {tot}.", 2)
    return out


def joined(r: BallRecord, n: Names, c: Context) -> list[tuple[tuple, str, float]]:
    """The ball and one scorebook or hedged fact in a single sentence: (keys, sentence, weight)."""
    s, b, w, B, T = r.scoring, n.b, n.w, cap(n.b), n.t; o = s.outcome; out = []; tot = f"{c.team_runs} for {c.team_wickets}"
    if s.extras or s.inferred or o not in ("dot", "1", "2", "3", "4", "6") or s.overthrows or s.boundary is False: return []
    def add(ks, t, p): out.append((tuple(ks.split()), cap(t), p))
    do = [d for k, d in stroke(r, n) if k.startswith("verb")]; bat = s.batter is not None; got = off_bat(s); x = {1: "a single", 2: "two", 3: "three", 4: "four", 6: "six"}.get(got); four = rope(s); z, y = c.bat_before, c.bat_after
    a = {1: "a single", 2: "a couple", 3: "a three", 4: "a four", 6: "a six"}.get(got); know = c.inn_ok and bat; hit = r.contact.says("bat") and r.contact.status == SAY
    if know and got and not c.bat_mark and not c.over_end and not c.team_mark:
        if z == 0:
            add("j1 p1", f"{b} is off the mark with {a}.", 7); add("j2 p1", f"{b} gets going with {a} off {w}.", 7)
            if four: add("j3 p1", f"{'FOUR' if four == 4 else 'SIX'}! {B} is off the mark.", 7)
        elif not four:
            add("j4 p2", f"{a} takes {b} to {y}.", 4); add("j5 p2", f"{b} moves to {y} with {a}.", 4); add("j6 p3", f"{runs(got)} for {b}, now on {y}.", 4); add("j7 p2", f"{b} takes {a} off {w} to go to {y}.", 4)
            for d in do: add("j8 p2", f"{d} for {x}, and moves to {y}.", 5)
        else:
            big = "FOUR" if four == 4 else "SIX"; add("j9 p2", f"{big}! {B} moves to {y}.", 5); add("j10 p2", f"{x} more runs for {b}, up to {y}.", 5); add("j11 p2", f"{b} hits {w} for {x} and goes to {y}.", 5)
            if c.rope_run == 2: add("j12 b1", f"{big}! Back-to-back boundaries for {b}.", 9); add("j13 b2", f"another boundary for {b}, {'four' if four == 4 else 'six'} this time.", 9)
    if know and got and c.bat_mark and not c.over_end:
        m = {50: "fifty", 100: "a hundred"}.get(c.bat_mark, str(c.bat_mark)); add("j14 m1", f"{'FOUR' if four == 4 else 'SIX' if four else cap(x)}, and that's {m} for {b}, off {c.bat_balls} balls!", 10); add("j15 m2", f"{b} brings up {m} with {a}, off {c.bat_balls} balls!", 10)
    if c.next_on_strike and got in (1, 3) and not c.over_end and n.n != "the non-striker": add("j16 n2", f"{a} brings {n.n} on strike.", 3); add("j17 n2", f"{b} takes {x}, and {n.n} will face the next one.", 3)
    if o == "dot" and know and c.bat_balls == 1 and not c.over_end: add("j18 p6", f"no run from the first ball {b} faces.", 6); add("j19 p6", f"{b} is in, and there's no run off the first ball.", 5)
    if o == "dot" and c.over_ok and c.quiet == 2 and not c.over_end: add("j20 q5", f"another dot{' from '+w if s.bowler else ''}.", 4); add("j21 q4", f"no run again, that's two in a row.", 4); add("j22 q5", f"and again, no run for {b}." if bat and r_same(c) else "no run again.", 4)
    if o == "dot" and c.over_ok and c.quiet >= 3 and not c.over_end: add("j23 q1", f"{num(c.quiet)} dots in a row now, {w} to {b}.", 7); add("j24 q2", f"no run, and that's {num(c.quiet)} in a row{' from '+w if s.bowler else ''}.", 7); add("j25 q3", f"{w} makes it {num(c.quiet)} dots in a row." if s.bowler else f"that makes it {num(c.quiet)} dots in a row.", 7)
    if c.over_end and c.over_ok and not c.bat_mark and not c.team_mark and not (four and c.rope_run > 1):
        k = c.over_runs; e = "no runs" if not k else runs(k)
        if o == "dot" and not c.maiden: add("j26 o2", f"no run off the last ball, {'nothing' if not k else num(k)} from the over.", 8); add("j27 o5", f"a dot to finish, {T} {tot}.", 8); add("j28 o4", f"{w} ends the over with a dot, {e} from it." if s.bowler else f"the over ends with a dot, {e} from it.", 8)
        elif got and got < 4: add("j29 o2", f"{b} takes {x} off the last ball, {num(k)} from the over." if k > got else f"{x} off the last ball, and that's all from the over.", 8); add("j30 n1", f"{b} takes {x} to {'keep the strike' if got in (1, 3) else 'end the over'}, {T} {tot}.", 8)
        elif four: add("j31 o2", f"{'FOUR' if four == 4 else 'SIX'} to end the over! {cap(num(k))} from it." if k > got else f"{'FOUR' if four == 4 else 'SIX'} to end the over! {B} hits {w}.", 8); add("j32 o4", f"{b} finishes the over with {a}, {T} {tot}.", 8)
        elif c.maiden: add("j33 o1", f"no run, and that's a maiden from {w}.", 10); add("j34 o1", f"{w} finishes a maiden.", 10)
    v = r.attempted.value if r.attempted.status == CAUTIOUS and r.attempted.value != "leave" else None; side = r.direction.value if r.direction.status == CAUTIOUS else None
    if (v or side) and not c.over_end and bat and hit and not (c.bat_mark or c.team_mark):
        nn = a_(NOUN[v]) if v else None; res = "no run" if o == "dot" else runs(got) if got < 4 else x
        if four:
            big = "FOUR" if four == 4 else "SIX"; end = "to the boundary" if four == 4 else "over the rope"
            if v: add("h-j6", f"{big}! That looked like {nn} from {b}.", 6); add("h-j7", f"{big} for {b}, with what looked like {nn}.", 6)
            if side: add("h-j8", f"{big}! {B} hits it {end}, probably on the {side}.", 5); add("h-j9", f"{big} for {b}, and it looked to go to the {side}.", 5)
            if v and side: add("h-j10", f"{big}! Looked like {nn} from {b}, to the {side}.", 7)
            return out
        if v: add("h-j1", f"looked like {nn} from {b}, {res}.", 5); add("h-j2", f"{res} for {b}, off what looked like {nn}." if o != "dot" else f"probably {nn} from {b}, no run.", 5)
        if side: add("h-j3", f"{b} seemed to play that to the {side}, {res}.", 3); (add("h-j4", f"{res} to {b}, probably on the {side}.", 4) if o != "dot" else None)
        if v and side: add("h-j5", f"looked like {nn} to the {side}, {res}{' to '+b if o != 'dot' else ''}.", 6)
    return out


def r_same(c: Context) -> bool:
    return c.bat_balls is not None and c.bat_balls >= 2


def flat(text: str, r: BallRecord) -> str:
    """Names and score numbers out, so that two lines of the same shape count as the same."""
    s = r.scoring
    for name, tag in ((s.batter, "BAT"), (s.bowler, "BOWL"), (s.non_striker, "NS"), (s.batting_team, "TEAM"), (s.bowling_team, "SIDE")):
        if name:
            text = text.replace(name, tag); last = name.split()[-1]
            if tag in ("BAT", "BOWL", "NS"): text = re.sub(rf"\b{re.escape(last)}\b", tag, text)
    return text


COUNTS = {"q1", "q2", "q3", "q4", "q5", "j20", "j21", "j22", "j23", "j24", "j25"}  # counting dots: not on every ball
SCORE = {"wt1", "wt2", "wt3", "o4", "o5", "o7", "o8", "z1", "z2", "j27", "j30", "j32"}  # keys whose sentence gives the total


def second_mention(first: str, rest: list[str], n: Names, pronoun: Optional[str]) -> str:
    """"Kohli takes a single. He moves to 38." Only when the batter is the one player named so far."""
    B, out = cap(n.b), [first]
    for t in rest:
        said = " ".join(out); others = [x for x in (n.w, n.n) if not x.startswith("the ")]
        if pronoun and n.s.batter and re.match(rf"{re.escape(B)} (?:moves|is|has|goes|stays|keeps)\b", t) and n.b.lower() in said.lower() and not any(x.lower() in said.lower() for x in others): t = ("He" if pronoun == "he" else "She") + t[len(B):]
        out.append(t)
    return " ".join(out)


class Caller:
    """Keeps the last lines and picks the wording least like them. Same ball, same memory, same line: no random numbers."""

    def __init__(self, keep: int = 30):
        self.used: deque = deque(maxlen=keep); self.lines: deque = deque(maxlen=keep)

    def _tired(self, key: str) -> float:
        for age, ks in enumerate(reversed(self.used), 1):
            if key in ks: return 12.0 / age
        return 0.0

    def say(self, r: BallRecord, c: Context, extra_main: Optional[list[tuple[str, str]]] = None) -> str:
        n = Names(r); M = main(r, n, c) + (extra_main or []); T = tails(r, n, c); H = [(k, t, 2.5) for k, t in maybe(r, n)]; big = r.scoring.outcome == "wicket" or rope(r.scoring)
        must = [x for x in T if x[2] >= 7]; best = None; jit = lambda k: int(hashlib.sha256(f"{r.ball_id}|{k}".encode()).hexdigest()[:6], 16) / 0xFFFFFF
        near = list(self.used)[-3:]; hedged_last = sum(any(k.startswith("h-") for k in ks) for ks in near); counted = bool(near) and any(k in COUNTS for k in near[-1]); named = [x for x in (r.scoring.batter,) if x]; tail_last = bool(self.used) and len(self.used[-1]) > 1
        combos: list[tuple] = [()] if not must else []
        combos += [(x,) for x in T + H]
        lead = [x for x in must if x[2] == 9] or must
        combos += [(x, y) for x in (H if not big else []) + lead for y in must if x[0] != y[0] and not (x[0][0] == y[0][0] and x in T)]
        ready = [((mk,), mt, ts, 0.0) for mk, mt in M for ts in combos]
        top = any(t[2] == 9 for t in T)
        for ks, jt, p in joined(r, n, c):   # a joined sentence may still take one more fact, never the one it carries
            if not must or p >= (9 if top else 7): ready.append((ks, jt, (), p))
            ready += [(ks, jt, (t,), p) for t in must if t[0][0] not in {k[0] for k in ks[1:]} and (not top or t[2] == 9 or p >= 9)]
        if r.scoring.outcome == "wicket" and must:   # the new score is always said, once; then the bowler's tally and the end of the over
            sc = [t for t in T if t[0] in ("wt1", "wt2", "wt3", "w10")]; tally = [(t,) for t in T if t[0] in ("wb1", "wb2", "w0")] or [()]; ov = [(t,) for t in T if t[0] in ("o1", "o2", "o3", "o6")] or [()]
            if sc: ready = [((mk,), mt, y + (x,) + z, 9.0) for mk, mt in M for x in sc for y in tally for z in ov]
        for mks, mt, ts, p in ready:
            if True:
                if must and p < 7 and not any(t[2] >= 7 for t in ts): continue
                if top and p < 9 and not any(t[2] == 9 for t in ts): continue
                keys = mks + tuple(t[0] for t in ts); text = second_mention(mt, [t[1] for t in ts], n, r.scoring.pronoun); size = len(text.split())
                if size > 34 or sum(k in SCORE for k in keys) > 1 or {k[0] for k in keys} >= {"o", "n"} and "n1" in keys: continue
                v = 2.0 * sum(self._tired(k) for k in keys) + jit("|".join(keys)) * 1.5
                v -= sum(.45 * t[2] for t in ts) + .5 * p
                v += 1.5 * max(0, len(ts) - 1) + (1.2 if tail_last and (ts or p) and not must else 0) + (2.0 * hedged_last if any(k.startswith("h-") for k in keys) else 0) + (4.0 if counted and any(k in COUNTS for k in keys) else 0)
                v += (2.5 if named and n.b not in text and r.scoring.outcome in "1234" and not r.scoring.extras else 0) + 3.0 * max(0, len(re.findall(r"(?i)\bno run\b", text)) - 1)
                v += .12 * max(0, size - (12 if not big else 22))
                names = [x for x in (n.b, n.w, n.n) if not x.startswith("the ")]
                for x in names: v += 2.5 * max(0, len(re.findall(rf"\b{re.escape(x)}\b", text)) - 1)
                f = flat(text, r); first = f.split()[0]
                for age, old in enumerate(reversed(self.lines), 1):
                    if age <= 3 and old.split()[0] == first: v += 3.0 / age
                    q = difflib.SequenceMatcher(None, f, old)
                    if q.real_quick_ratio() >= .75 and q.quick_ratio() >= .75 and q.ratio() >= .75: v += 9.0 / (1 + age / 10)
                if best is None or v < best[0]: best = (v, keys, text, f)
        _, keys, text, f = best; self.used.append(keys); self.lines.append(f)
        return text
