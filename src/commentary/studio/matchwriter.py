"""Commentary for the Studio from the match writer (commentary.matchwriter): no language model, one line per ball.

A TV scoreboard gives totals, not a scorecard. `resolve` works out the rest from the batters' own scores where the board
shows them: whose balls-faced count went up faced the ball, the rise in their score is what came off the bat, and the name
that gave way to a new one after a wicket is the batter who is out. What cannot be worked out is left out of the line.

`facts` are what the video and sound models saw (scripts/video_evidence.py). Without them the lines use the score alone.
Every line is checked against its evidence by separate code; one that fails is replaced by a plain factual line.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from commentary.ballfacts.record import NOTHING, BallRecord, Scoring, observed, settle
from commentary.matchwriter import Context, MatchWriter, Seen, check, context, reconcile, remember
from commentary.matchwriter.context import off_bat, passed, rope
from commentary.studio.tracker import TrackedBall

Card = dict[str, tuple[int, int]]
NO_TEAM = "Nobody United"  # stands in for a missing team name inside the writer, which then picks lines that name no team
SIDE = "The fielding side"
MARK_TRUST = 0.9  # the board's "on strike" mark is believed where it agrees this often with the balls-faced counts


@dataclass
class Ball:
    """One ball as the board shows it, with the names and runs that could be worked out."""

    ev: TrackedBall
    batter: str | None = None
    non_striker: str | None = None
    bowler: str | None = None
    runs_bat: int | None = None
    unbatted: int = 0  # runs on a legal ball that the batter did not get: byes or leg byes
    dismissed: str | None = None
    before: Card | None = None
    after: Card | None = None


def latest(events: Sequence[TrackedBall]) -> list[TrackedBall]:
    """One entry per ball: a correction takes the place of the ball it corrects."""
    out: dict[int, TrackedBall] = {}
    for ev in events:
        out[ev.id] = ev
    return sorted(out.values(), key=lambda e: e.id)


def spellings(events: Sequence[TrackedBall]) -> dict[str, str]:
    """OCR spells a name in several ways over a match. Each spelling -> the commonest one it resembles."""
    n: Counter[str] = Counter()
    for ev in events:
        n.update(x for x in (ev.striker, ev.non_striker, ev.bowler) if x)
        n.update(list(ev.card_before or {}))
    out: dict[str, str] = {}
    for name, k in n.most_common():
        near = [m for m in out.values() if n[m] >= 3 * k and difflib.SequenceMatcher(None, name.lower(), m.lower()).ratio() >= 0.8]
        out[name] = near[0] if near else name
    return out


def _facing(before: Card, after: Card) -> str | None:
    """The batter whose balls-faced count went up by one, when the other's did not move."""
    up = [n for n in before if n in after and after[n][1] == before[n][1] + 1 and after[n][0] >= before[n][0]]
    still = [n for n in before if n in after and after[n] == before[n]]
    return up[0] if len(up) == 1 and len(still) == len([n for n in before if n in after]) - 1 else None


def resolve(events: Sequence[TrackedBall]) -> list[Ball]:
    evs, same = latest(events), spellings(events)
    clean = lambda c: {same.get(n, n): v for n, v in c.items()} if c else None  # noqa: E731
    out: list[Ball] = []
    for i, ev in enumerate(evs):
        b = Ball(ev, bowler=same.get(ev.bowler or "", ev.bowler), before=clean(ev.card_before), after=clean(ev.card_after))
        nxt = evs[i + 1] if i + 1 < len(evs) else None
        if nxt is not None and nxt.kind != "resync" and nxt.before == ev.after and nxt.card_before:
            b.after = clean(nxt.card_before)  # the board just before the next ball: every figure has caught up
        out.append(b)
        if ev.kind == "resync" or not b.before or not b.after:
            continue
        total = ev.after.runs - ev.before.runs
        who = _facing(b.before, b.after)
        if ev.outcome == "wicket":
            gone, new = [n for n in b.before if n not in b.after], [n for n in b.after if n not in b.before]
            if len(b.before) == 2 and len(gone) == 1 and len(new) == 1:
                b.dismissed = gone[0]
                stayed = next(n for n in b.before if n != gone[0])
                b.batter = stayed if who == stayed else gone[0] if b.after[stayed] == b.before[stayed] else None
                if who == stayed:
                    b.runs_bat = b.after[stayed][0] - b.before[stayed][0]
                elif b.batter and not total:
                    b.runs_bat = 0
        elif ev.legal and who is not None:
            got = b.after[who][0] - b.before[who][0]
            if 0 <= got <= total:
                b.batter, b.runs_bat, b.unbatted = who, got, total - got
        if b.batter:
            b.non_striker = next((n for n in b.before if n != b.batter), None)
    # an over has one bowler, and some boards change the name only after its first ball
    overs: dict[tuple[int, int], list[Ball]] = {}
    part = 0
    for b in out:
        part += b.ev.kind == "resync"
        if b.ev.kind != "resync" and b.ev.over:
            overs.setdefault((part, int(b.ev.over.split(".")[0])), []).append(b)
    for balls in overs.values():
        names = [b.bowler for b in balls if b.bowler]
        if names:
            top = Counter(names).most_common()
            best = names[-1] if len(top) > 1 and top[0][1] == top[1][1] else top[0][0]
            for b in balls:
                b.bowler = best
    # the board's own strike mark stands in where nothing on this clip speaks against it; a board without a mark only gives
    # its first name, which counts only once it has proved right
    known = [b for b in out if b.batter]
    agree = sum(same.get(b.ev.striker or "", b.ev.striker) == b.batter for b in known)
    any_card = any(b.before for b in out)
    proved = len(known) >= 6 and agree >= MARK_TRUST * len(known)
    if proved or not any_card or agree >= MARK_TRUST * len(known):
        for b in out:
            if not b.batter and b.ev.kind != "resync" and (proved or not any_card or b.ev.marked):
                b.batter = same.get(b.ev.striker or "", b.ev.striker)
                b.non_striker = same.get(b.ev.non_striker or "", b.ev.non_striker)
                b.non_striker = None if b.non_striker == b.batter else b.non_striker
    return out


def scoring_of(b: Ball, teams: tuple[str, str], free_hit: bool | None = None, pronoun: str | None = None) -> Scoring:
    ev, out = b.ev, b.ev.outcome or "dot"
    runs_bat, extras = (b.runs_bat, {"unbatted": b.unbatted} if b.unbatted else None) if ev.legal else (None, None)
    return Scoring(
        batting_team=teams[0], bowling_team=teams[1], over=ev.over or "0.1", score=f"{ev.before.runs}/{ev.before.wickets}",
        outcome=out, batter=b.batter, bowler=b.bowler if b.bowler not in (b.batter, b.non_striker) else None,
        non_striker=b.non_striker, runs_bat=runs_bat, extras=extras, dismissed=b.dismissed,
        runs_with_wicket=(ev.after.runs - ev.before.runs) if out == "wicket" else 0,
        boundary=False if ev.boundary is False else True if out in ("4", "6") and runs_bat in (4, 6) else None,
        overthrows=ev.boundary is False, speed_kmh=ev.speed, free_hit=free_hit, pronoun=pronoun,
        inferred=ev.inferred and not ev.legal, source="scoreboard")


def board_context(past: Sequence[BallRecord], r: BallRecord, b: Ball) -> Context:
    """The scorebook facts around a ball. Batters' scores come from the board itself, never from adding up the balls seen:
    a clip may start mid-innings, and a bye would be added to the batter."""
    s = r.scoring
    c = context(past, r)
    wk = s.outcome == "wicket"
    whole = c.inn_ok  # every ball of the innings is in the clip
    blank: dict[str, Any] = dict(bat_before=None, bat_after=None, bat_balls=None, bat_mark=None, partner_runs=None,
                                 out_runs=None, out_balls=None, rope_run=0, inn_ok=False)
    if not whole:
        blank.update(rope_count=0, bowler_wickets=None)
    c = replace(c, **blank)
    if wk:
        c = replace(c, inn_ok=True)  # only opens the score after the wicket, which the board shows
        if b.dismissed and b.before and b.batter:
            runs, balls = b.before[b.dismissed]
            own = b.batter == b.dismissed
            c = replace(c, out_runs=runs + (s.runs_bat or 0) if own else runs, out_balls=balls + 1 if own else balls)
        return c
    if s.batter and b.batter and b.before and b.after and s.batter in b.before and s.batter in b.after and s.runs_bat is not None:
        (r0, _), (r1, n1) = b.before[s.batter], b.after[s.batter]
        run = 0
        if rope(s):
            run = 1
            for x in reversed(past):
                if x.scoring.batter == s.batter and rope(x.scoring):
                    run += 1
                else:
                    break
        c = replace(c, inn_ok=True, bat_before=r0, bat_after=r1, bat_balls=n1, bat_mark=passed(r0, r1),
                    partner_runs=b.after.get(s.non_striker or "", (None, 0))[0], rope_run=run)
    return c


def contact_of(x: dict[str, Any] | None):
    q = (x or {}).get("contact") or {}
    return observed("contact", q.get("value"), q.get("chance"), "sound and video") if q.get("value") else NOTHING


OLDER = {"off side front": "off side", "drive to the off side": "drive"}  # names the first video judge used; clips it saw are still on disk


def _facts(x: dict[str, Any] | None) -> dict[str, Any]:
    return {k: {**f, "value": OLDER.get(f["value"], f["value"])} if isinstance(f, dict) and "value" in f else f for k, f in (x or {}).items()}


def plain_line(s: Scoring) -> str:
    n = s.total
    what = "Wicket" if s.outcome == "wicket" else "No run" if not n else "One run" if n == 1 else f"{n} runs"
    return what + (f", {s.bowler} to {s.batter}." if s.batter and s.bowler else ".")


class Scribe:
    """Writes a match ball by ball, remembering what it said and saw. Same balls and facts, same lines."""

    def __init__(self, teams: tuple[str | None, str | None] = (None, None), free_hit: bool | None = None, pronoun: str | None = None):
        self.teams = (teams[0] or NO_TEAM, teams[1] or SIDE)
        self.free_hit, self.pronoun = free_hit, pronoun
        self.writer = MatchWriter()
        self.past: list[tuple[BallRecord, Seen]] = []

    def reset(self) -> None:
        """A gap in the match (a highlights cut, a new innings): what was said is remembered, the balls are not."""
        self.past = []
        self.writer.gap()

    def undo(self) -> None:
        """Forget the last ball: the scoreboard has corrected it, and it will be written again."""
        if self.past:
            self.past.pop()
            self.writer.undo()

    def line(self, b: Ball, x: dict[str, Any] | None = None) -> dict[str, Any]:
        s = scoring_of(b, self.teams, self.free_hit, self.pronoun)
        r = settle(BallRecord(str(b.ev.id), s, contact=contact_of(x)))
        r, v = reconcile(r, _facts(x))
        v = remember(self.past, r, v)
        c = board_context([p for p, _ in self.past], r, b)
        text = self.writer.say(r, c, v)
        w = self.writer
        names = [n for n in (s.batter, s.bowler, s.non_striker, s.dismissed, *self.teams) if n and n not in (NO_TEAM, SIDE)]
        # read back by separate code: is every cricket word in it a fact of this ball, is there no word of doubt, and are names and numbers right?
        reasons = check(text, w.told.get("text") or text, r, v, c, w.before, w.before_len[1] if w.before_len else None, names)
        if reasons:
            text = plain_line(s)
        self.past.append((r, v))
        seen = {k: {"value": f[0], "sure": k in v.sure} for k in ("length", "line", "shot", "name2", "area", "place2", "intent", "touch", "asmeant") if (f := getattr(v, k))}
        far = ((x or {}).get("length") or {}).get("metres")
        if far is not None and "length" in seen:
            seen["length"]["metres"] = far  # where it pitched, from the batter's stumps
        return {"text": text, "seen_facts": seen or None, "checked": not reasons, "problems": reasons or None}


def write_all(events: Sequence[TrackedBall], teams: tuple[str | None, str | None] = (None, None),
              facts: dict[int, dict[str, Any]] | None = None, free_hit: bool | None = None,
              pronoun: str | None = None) -> list[tuple[Ball, dict[str, Any]]]:
    """Every line of a clip, in order."""
    scribe, out = Scribe(teams, free_hit, pronoun), []
    for b in resolve(events):
        if b.ev.kind == "resync":
            scribe.reset()
            continue
        out.append((b, scribe.line(b, (facts or {}).get(b.ev.id))))
    return out


class LiveScribe:
    """The same writer for a live feed: one ball at a time, score only (the video models are too slow for live)."""

    def __init__(self, teams: tuple[str | None, str | None] = (None, None), pronoun: str | None = None):
        self.scribe = Scribe(teams, pronoun=pronoun)
        self.done: list[int] = []

    def line(self, events: Sequence[TrackedBall], ev: TrackedBall) -> dict[str, Any]:
        recent = list(events)[-80:]
        if ev.id in self.done[-1:]:
            self.scribe.undo()
        elif self.done and any(e.kind == "resync" and self.done[-1] < e.id < ev.id for e in recent):
            self.scribe.reset()
        ball = next((b for b in resolve(recent) if b.ev.id == ev.id), None) or Ball(ev, batter=ev.striker, bowler=ev.bowler)
        self.done.append(ev.id)
        return self.scribe.line(ball)


__all__ = ["Ball", "LiveScribe", "Scribe", "board_context", "latest", "off_bat", "resolve", "scoring_of", "spellings", "write_all"]
