"""One evidence record per ball, and the book that keeps one record per ball.

A record holds confirmed scoring facts plus observed facts. Every observed fact has a value, a confidence, a source and a
status: SAY it, say it CAUTIOUSly ("it looked like a cut"), or OMIT it. What the batter TRIED (`attempted`) and what
HAPPENED (`actual`) are separate facts and are never merged: "tries to drive, gets an edge".

`settle` applies the scoring facts to the observed ones: runs off the bat prove contact, byes prove there was none, and an
observation that contradicts the scoring is dropped, never argued with.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional

SAY, CAUTIOUS, OMIT = "say", "cautious", "omit"

SHOTS = ("drive", "cut", "pull", "sweep", "flick", "push", "defend", "slog", "scoop", "leave")
ACTUAL = ("hit", "edged", "missed", "left", "body", "no contact")  # "no contact": the bat did not touch it, no more known
LENGTHS = ("yorker", "full", "good", "short", "bouncer")
LINES = ("wide outside off", "outside off", "off stump", "middle", "leg stump", "down leg")
SIDE = {**dict.fromkeys(("third man", "backward point", "point", "cover point", "cover", "extra cover", "mid-off", "long-off", "gully", "slip", "off side"), "off side"),
        **dict.fromkeys(("fine leg", "backward square leg", "square leg", "midwicket", "mid-on", "long-on", "short leg", "leg side"), "leg side"),
        "straight": "straight", "behind": "behind"}
# precision on the four training matches (leave one match out) decides these; see plan.md
SAY_AT, CAUTIOUS_AT = 0.90, 0.70
# Measured on those matches at a stated confidence of 0.90 or more: bat contact 98.9% right (1,361 balls), no contact 84.8% (46),
# shot 88.5% (52). The last two miss the 90% mark, so evidence from the models may only be said cautiously for them.
CAPPED = {("contact", "none"), ("attempted", None), ("actual", "missed"), ("actual", "no contact")}


def status_for(confidence: Optional[float], say: float = SAY_AT, cautious: float = CAUTIOUS_AT) -> str:
    if confidence is None:
        return OMIT
    return SAY if confidence >= say else CAUTIOUS if confidence >= cautious else OMIT


@dataclass(frozen=True)
class Fact:
    value: Any = None
    confidence: Optional[float] = None
    source: str = ""
    status: str = OMIT
    note: str = ""

    @property
    def known(self) -> bool:
        return self.value is not None and self.status != OMIT

    def says(self, *values: Any) -> bool:
        return self.known and (not values or self.value in values)

    def dropped(self, why: str) -> "Fact":
        return replace(self, status=OMIT, note=why)


NOTHING = Fact()


def observed(kind: str, value: Any, confidence: Optional[float], source: str) -> Fact:
    """A fact from a model. `kind` is the record field it is for."""
    status = status_for(confidence) if value is not None else OMIT
    if status == SAY and ((kind, value) in CAPPED or (kind, None) in CAPPED):
        status = CAUTIOUS
    return Fact(value, confidence, source, status)


@dataclass(frozen=True)
class Scoring:
    """What the scorecard or the settled scoreboard says. The only part that may state runs, wickets and names."""

    batting_team: str
    bowling_team: str
    over: str
    score: str  # before the ball, "98/3"
    outcome: str  # the commentary contract's outcome: dot, 1..7, wicket, wide, no-ball
    batter: Optional[str] = None
    bowler: Optional[str] = None
    non_striker: Optional[str] = None
    runs_bat: Optional[int] = None  # None: the source cannot tell runs off the bat from byes (a TV scoreboard)
    extras: Optional[dict[str, int]] = None  # wides, noballs, byes, legbyes; None: the source cannot tell. "unbatted": runs
    # that a scoreboard shows were not the batter's on a legal ball (byes or leg byes, it does not say which)
    wicket_type: Optional[str] = None
    dismissed: Optional[str] = None
    runs_with_wicket: int = 0
    boundary: Optional[bool] = None
    overthrows: bool = False
    speed_kmh: Optional[float] = None
    free_hit: Optional[bool] = None  # None: the playing conditions are not known (there is no free hit in a Test)
    pronoun: Optional[str] = None  # "he" or "she", from the competition. Never guessed from a name
    inferred: bool = False  # the board does not say it directly (a wide or a no-ball worked out from +1 run and no new ball)
    source: str = "scorecard"

    @property
    def total(self) -> int:
        if self.outcome == "wicket":
            return self.runs_with_wicket + sum((self.extras or {}).values())
        if self.extras:
            return (self.runs_bat or 0) + sum(self.extras.values())
        return {"dot": 0, "wide": 1, "no-ball": 1 + (self.runs_bat or 0)}.get(self.outcome) if self.outcome in ("dot", "wide", "no-ball") else int(self.outcome)

    def extra(self, kind: str) -> int:
        return (self.extras or {}).get(kind, 0)


@dataclass(frozen=True)
class BallRecord:
    ball_id: str
    scoring: Scoring
    contact: Fact = NOTHING  # "bat" or "none"
    attempted: Fact = NOTHING
    actual: Fact = NOTHING
    length: Fact = NOTHING
    direction: Fact = NOTHING
    line: Fact = NOTHING
    version: int = 1
    notes: tuple[str, ...] = ()


def settle(r: BallRecord) -> BallRecord:
    """Make the observed facts agree with the confirmed scoring. Pure: returns a new record."""
    s, notes = r.scoring, list(r.notes)
    con, act, att, way = r.contact, r.actual, r.attempted, r.direction
    if act.value is not None and con.value is None:  # what happened already says whether the bat touched it
        con = replace(act, value="bat" if act.value in ("hit", "edged") else "none")

    def fact(value: Any, why: str, p: float = 1.0) -> Fact:
        return Fact(value, p, "scoring: " + why, status_for(p))

    proven = None
    off_bat = (s.runs_bat or 0) > 0 or (s.runs_with_wicket > 0 and s.outcome == "wicket" and s.extras is None and s.runs_bat is None and s.source == "scorecard")
    if off_bat:
        proven = fact("bat", "runs off the bat")
    elif s.wicket_type in ("caught", "caught and bowled"):
        proven = fact("bat", "caught")
    elif s.wicket_type in ("lbw", "stumped") or s.outcome == "wide" or s.extra("byes") or s.extra("legbyes") or s.extra("unbatted") or s.extra("wides"):
        proven = fact("none", s.wicket_type or "wide, bye or leg bye")
    if proven:
        if con.known and con.value != proven.value:
            notes.append(f"contact evidence said {con.value}, the scoring proves {proven.value}")
        if act.known and (act.value in ("hit", "edged")) != (proven.value == "bat"):
            act = act.dropped("contradicts the scoring")
        con = proven
        if (s.wicket_type == "lbw" or s.extra("legbyes")) and act.value != "body":
            act = fact("body", "lbw or leg bye")
    elif s.outcome in "1234567" and s.runs_bat is None:
        # a TV board shows only the total; nearly every run is off the bat, but strong contrary evidence leaves it open
        if con.known and con.value == "none":
            notes.append("runs on the board but no bat heard: byes, leg byes or a missed sound, so contact is left out")
            con, act, att = con.dropped("contradicts the board"), act.dropped("contradicts the board"), att.dropped("contact in doubt")
        elif not con.known:
            con = Fact("bat", 0.98, "runs on the board, nearly always off the bat", SAY)
    if not act.known and con.known and con.value == "none":
        if att.says("leave") and att.status == SAY:
            act = replace(con, value="left")
        else:
            act = replace(con, value="no contact")
    if att.known and att.value == "leave" and con.known and con.value == "bat":
        att = att.dropped("contradicts contact")
        notes.append("a leave cannot touch the bat")
    if att.known and att.value != "leave" and act.known and act.value == "left":
        att = att.dropped("contradicts a leave")
    if way.known and not (con.known and con.value == "bat"):
        way = way.dropped("no contact established")
    return replace(r, contact=con, actual=act, attempted=att, direction=way, notes=tuple(dict.fromkeys(notes)))


@dataclass
class BallBook:
    """One record per ball. Only a scoring message can open a ball. Pictures and sound can only add to one."""

    records: dict[str, BallRecord] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    alias: dict[str, str] = field(default_factory=dict)  # a second id for a ball already in the book
    window: dict[str, tuple[float, float]] = field(default_factory=dict)  # ball -> (previous change, this change) in video time
    log: list[tuple[str, str]] = field(default_factory=list)
    last_change: float = float("-inf")
    waiting: list[tuple[float, dict[str, Fact]]] = field(default_factory=list)

    def score(self, ball_id: str, s: Scoring, t_change: Optional[float] = None, legal: Optional[bool] = None) -> tuple[str, BallRecord]:
        """A scoring message. Returns ("new" | "same" | "corrected", record)."""
        key = self.alias.get(ball_id, ball_id)
        if key not in self.records and self.order:
            last = self.records[self.order[-1]].scoring
            was_legal = last.outcome not in ("wide", "no-ball")
            same_slot = last.over == s.over and (last.batting_team, last.score) == (s.batting_team, s.score)
            # The same over.ball after a legal ball, or the very same score before it, is the same ball called twice.
            if same_slot or (last.over == s.over and last.batting_team == s.batting_team and was_legal):
                key = self.alias[ball_id] = self.order[-1]
                self.log.append((ball_id, f"same ball as {key}"))
        if key in self.records:
            old = self.records[key]
            if old.scoring == s:
                return "same", old
            if same_facts(old.scoring, s):
                self.records[key] = replace(old, scoring=s)
                return "same", self.records[key]
            # Start again from the raw observations: the old scoring may have dropped one the new scoring allows.
            raw = self._raw.get(key, {})
            new = settle(BallRecord(key, replace(s, score=old.scoring.score, over=old.scoring.over), **raw, version=old.version + 1))
            self.records[key] = new
            self.log.append((key, "corrected"))
            return "corrected", new
        rec = settle(BallRecord(ball_id, s))
        self.records[ball_id] = rec
        self.order.append(ball_id)
        self._raw[ball_id] = {}
        if t_change is not None:
            self.window[ball_id] = (self.last_change, t_change)
            self.last_change = t_change
            held, self.waiting = self.waiting, []
            for t, facts in held:
                if t < t_change:
                    self._add(ball_id, facts)
        return "new", self.records[ball_id]

    def observe(self, t: float, facts: dict[str, Fact], replay: bool = False) -> Optional[str]:
        """Evidence seen or heard at video time t. Goes to the ball being bowled then; never opens a ball.
        Returns the ball it went to, or None (replay, already seen, or waiting for the scoreboard)."""
        if replay:
            self.log.append((f"t={t:g}", "replay ignored"))
            return None
        for ball, (lo, hi) in self.window.items():
            if lo < t < hi:
                return ball if self._add(ball, facts) else None
        if t >= self.last_change:
            self.waiting.append((t, facts))
        return None

    def _add(self, ball: str, facts: dict[str, Fact]) -> bool:
        """The first look counts. A second look (perhaps an unmarked replay) that disagrees removes the fact: one of
        the two is another ball or a mistake, and nothing here can tell which."""
        raw, changed = self._raw[ball], False
        for k, v in facts.items():
            if k not in raw:
                raw[k], changed = v, True
            elif raw[k].known and v.known and raw[k].value != v.value:
                raw[k], changed = raw[k].dropped("two looks disagree"), True
                self.log.append((ball, f"two looks disagree on {k}"))
        if not changed:
            self.log.append((ball, "second look ignored"))
            return False
        old = self.records[ball]
        self.records[ball] = settle(BallRecord(ball, old.scoring, **raw, version=old.version))
        return True

    _raw: dict[str, dict[str, Fact]] = field(default_factory=dict)


def same_facts(a: Scoring, b: Scoring) -> bool:
    """A repeat that only adds or loses a name or a speed is not a correction to announce."""
    keys: Iterable[str] = ("outcome", "runs_bat", "extras", "wicket_type", "dismissed", "runs_with_wicket", "boundary", "overthrows")
    return all(getattr(a, k) == getattr(b, k) for k in keys)
