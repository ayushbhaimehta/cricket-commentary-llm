"""Turn a stream of scoreboard readings into ball events for the commentary API.

What a ball did shows up as a change on the scoreboard:
  legal balls +1, runs +r, wickets +0   -> "dot" (r = 0) or "1".."7"
  legal balls +1, wickets +1            -> "wicket" (runs before a run-out go in delivery.runs)
  legal balls +0, runs +1               -> "wide"     (inferred: the scoreboard can't tell a wide from a no-ball)
  legal balls +0, runs +2..7            -> "no-ball"  (inferred)
  legal balls +0, wickets +1            -> "wicket" off an illegal ball (stumped off a wide, run out off a no-ball)

OCR noise and boards that update in pieces (the over count a second before the score, or a speed graphic that
covers the over count for a few seconds) make this a small state machine:
  * a value counts only after `k` identical readings in a row (debounce);
  * a legal ball is sent once the board has been still for `settle_legal` seconds, an extra only after the over
    count has been read unchanged for `settle_extra` seconds (it may still be on its way);
  * if the board moves again within `correct_window` seconds (and no new speed graphic says another ball was
    bowled) and the total change still fits one ball, the last ball is re-sent as a correction (e.g. the over
    ticked first and the 4 arrived late); up to `late_window` seconds, only for one more wicket or exactly 4/6
    more runs with no new ball (a third-umpire run-out, overthrows signalled late);
  * exactly 4 or 6 runs with no new ball is sent as a legal boundary whose over count is late (an extra with
    a boundary adds 5 or 7), and the late tick is then absorbed; no extra is called while the board is hidden;
  * a change that can't be one ball (a highlights cut that skips balls, a new innings) re-bases silently
    after `resync_after` seconds, and is reported as kind="resync".
Context (score before the ball, striker, bowler) comes from the board as it stood before the change; the speed
is the newest speed graphic seen since the previous ball.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from commentary.studio.scoreboard import Reading, balls_to_overs


@dataclass(frozen=True)
class State:
    runs: int
    wickets: int
    balls: int  # legal balls bowled

    @property
    def score(self) -> str:
        return f"{self.runs}/{self.wickets}"


def ball_label(balls_done: int) -> str:
    """The ball being bowled after `balls_done` legal balls: 108 -> "18.1", 113 -> "18.6"."""
    return f"{balls_done // 6}.{balls_done % 6 + 1}"


def classify(before: State, after: State) -> tuple[str, bool, int | None, bool] | None:
    """-> (outcome, legal, runs_completed_or_None, inferred), or None if the change can't be one ball."""
    db, dr, dw = after.balls - before.balls, after.runs - before.runs, after.wickets - before.wickets
    if db not in (0, 1) or dw not in (0, 1) or not 0 <= dr <= 7 or (db == dr == dw == 0):
        return None
    if db == 1:
        if dw:
            return "wicket", True, (dr or None), False
        return ("dot" if dr == 0 else str(dr)), True, None, False
    if dw:
        return "wicket", False, (dr or None), True
    return ("wide" if dr == 1 else "no-ball"), False, None, True


def late_piece(prev: State, cur: State) -> bool:
    """A change with no new ball that is far likelier a late update to the last ball than a new illegal ball:
    one more wicket and no runs (a run-out decision), or exactly 4 or 6 more runs (overthrows, a late boundary).
    A wide or no-ball adds 1, 1+runs, or 5/7 with a boundary, so 4 and 6 without a ball are rare."""
    if cur.balls != prev.balls:
        return False
    dr, dw = cur.runs - prev.runs, cur.wickets - prev.wickets
    return (dw == 1 and dr == 0) or (dw == 0 and dr in (4, 6))


@dataclass
class TrackedBall:
    id: int
    kind: str  # "ball" | "correction" | "resync"
    t: float  # stream time it was sent
    t_change: float  # stream time the board first showed the change
    before: State
    after: State
    outcome: str | None = None
    legal: bool = True
    runs: int | None = None
    inferred: bool = False
    over: str | None = None
    striker: str | None = None
    non_striker: str | None = None
    bowler: str | None = None
    speed: float | None = None
    boundary: bool | None = None  # False: a 4/6 that reached the board in pieces long apart (run + overthrows)
    marked: bool = False  # `striker` comes from a mark on the board (else it is only the first name shown)
    t_before: float | None = None  # stream time the board was last read as it stood before the ball
    card_before: dict[str, tuple[int, int]] | None = None  # batters' own (runs, balls faced) before the ball
    card_after: dict[str, tuple[int, int]] | None = None  # and when it was sent (may lag the total on some boards)

    def to_event(self, batting_team: str, bowling_team: str) -> dict[str, Any]:
        d: dict[str, Any] = {"speed_kmh": self.speed, "line": None, "length": None, "shot": None, "outcome": self.outcome}
        if self.runs is not None:
            d["runs"] = self.runs
        if self.boundary is not None:
            d["boundary"] = self.boundary
        return {
            "match_context": {
                "batting_team": batting_team or "Batting side",
                "bowling_team": bowling_team or "Bowling side",
                "over": self.over,
                "score": f"{self.before.runs}/{self.before.wickets}",
                "batter": self.striker,
                "bowler": self.bowler,
            },
            "delivery": d,
        }

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["before"] = {"score": self.before.score, "overs": balls_to_overs(self.before.balls)}
        d["after"] = {"score": self.after.score, "overs": balls_to_overs(self.after.balls)}
        return d


class _Stable:
    """A value that changes only after k identical readings in a row; None readings are ignored."""

    def __init__(self, k: int):
        self.k = k
        self.value: Any = None
        self.since: float | None = None
        self._cand: Any = None
        self._n = 0
        self._t: float | None = None

    def feed(self, v: Any, t: float) -> bool:
        if v is None:
            return False
        if v == self.value:
            self._cand, self._n = None, 0
            return False
        if v == self._cand:
            self._n += 1
        else:
            self._cand, self._n, self._t = v, 1, t
        if self._n >= self.k:
            self.value, self.since = v, self._t
            self._cand, self._n = None, 0
            return True
        return False


@dataclass
class BallTracker:
    k: int = 2
    settle_legal: float = 0.8
    settle_extra: float = 6.0
    correct_window: float = 5.0
    next_ball_after: tuple[float, float] = (12.0, 6.0)  # nobody bowls again this soon after a wicket, or after other runs, reach the board
    late_window: float = 60.0  # how long a run-out decision or an overthrow signal may take to reach the board
    resync_after: float = 3.0
    backward_after: float = 90.0
    unknown_overs_after: float = 8.0  # over count unreadable this long: assume a legal ball
    settle_card: float = 3.0  # and the batters' own scores by this long after the total
    late_runs: float = 15.0  # boards that show the batters' balls faced: runs may follow the over count by this long

    base: State | None = None
    events: list[TrackedBall] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._score = _Stable(self.k)
        self._balls = _Stable(self.k)
        self._striker = _Stable(self.k)
        self._non_striker = _Stable(self.k)
        self._bowler = _Stable(self.k)
        self._ctx: tuple[str | None, str | None, str | None] = (None, None, None)
        self._cards: dict[str, _Stable] = {}
        self._pair = _Stable(self.k)  # the names on the board
        self._card_base: dict[str, tuple[int, int]] | None = None
        self._t_base: float | None = None
        self._marked = False
        self._pending_since: float | None = None
        self._last_change = 0.0
        self._balls_reads_since_pending = 0
        self._speeds: list[tuple[float, float]] = []  # (first seen, km/h), distinct consecutive values
        self._last_ball: TrackedBall | None = None
        self._next_id = 1
        self._last_emit_t = float("-inf")
        self._owed_tick = False
        self._board_visible = False
        self._late: tuple[TrackedBall, float] | None = None  # the last ball before a late piece was added to it, and when that came

    # --- public

    def current(self) -> State | None:
        s, b = self._score.value, self._balls.value
        return State(s[0], s[1], b) if s is not None and b is not None else None

    def context(self) -> dict[str, Any]:
        """What the board says now (for manual outcome buttons and the UI)."""
        cur = self.current() or self.base
        return {
            "score": cur.score if cur else None,
            "overs": balls_to_overs(cur.balls) if cur else None,
            "next_ball": ball_label(cur.balls) if cur else None,
            "striker": self._striker.value,
            "non_striker": self._non_striker.value,
            "bowler": self._bowler.value,
            "speed": self._speeds[-1][1] if self._speeds else None,
        }

    def update(self, r: Reading) -> list[TrackedBall]:
        t = r.t
        score = (r.runs, r.wickets) if r.runs is not None and r.wickets is not None else None
        self._board_visible = score is not None
        balls = r.balls
        if score is None and self.base is not None and balls not in (self.base.balls, self.base.balls + 1):
            balls = None  # no score bar: a lone number is something else (grass, a crowd shot, another graphic)
        if balls is not None and self.base is not None and balls % 6 == 0 and balls not in (self.base.balls, self.base.balls + 1):
            whole = f"{balls // 6:02d}"  # "71" for 7.1, "4" for 0.4: the point was lost, and the board was at 7.0 or 0.3
            fixed = int(whole[:-1]) * 6 + int(whole[-1])
            if int(whole[-1]) <= 6 and fixed in (self.base.balls, self.base.balls + 1):
                balls = fixed
        moved = self._score.feed(score, t) | self._balls.feed(balls, t)
        if score is not None:  # with no score bar on screen, a "name" is something in the crowd
            self._striker.feed(r.striker, t)
            if r.striker is not None:
                self._marked = r.marked
            self._non_striker.feed(r.non_striker, t)
            self._bowler.feed(r.bowler, t)
        if r.card and score is not None:
            self._pair.feed(tuple(sorted(n for n, _, _ in r.card)), t)
            for n, runs, balls in r.card:
                self._cards.setdefault(n, _Stable(self.k)).feed((runs, balls), t)
        if r.speed is not None and (not self._speeds or self._speeds[-1][1] != r.speed):
            self._speeds.append((t, r.speed))
            self._speeds = self._speeds[-8:]
        if moved:
            self._last_change = t
        cur = self.current()
        if cur is None:
            return []
        if self.base is None:
            self.base = cur
            self._ctx, self._card_base = self._names(), self._card()
            return []
        if self._owed_tick and cur.balls > self.base.balls:
            # the over count catching up with a ball already sent as legal: not a new ball
            self.base = State(self.base.runs, self.base.wickets, self.base.balls + 1)
            self._owed_tick = False
        if cur == self.base:
            self._pending_since = None
            self._ctx, self._card_base = self._names(), self._card()  # may update between balls (new batter, new over)
            if self._board_visible and score == (cur.runs, cur.wickets):
                self._t_base = t
            return []
        if self._pending_since is None:
            since = []
            if self._score.value != (self.base.runs, self.base.wickets):
                since.append(self._score.since)
            if self._balls.value != self.base.balls:
                since.append(self._balls.since)
            self._pending_since = min((s for s in since if s is not None), default=t)
            self._balls_reads_since_pending = 0
        if r.balls is not None:
            self._balls_reads_since_pending += 1

        if taken := self._was_a_new_ball(cur, t):
            return taken

        # a late piece of the last ball: the 4 a second after the over count, the over count after a "wide", or
        # (up to late_window) a run-out given by the third umpire or overthrows signalled after the runs
        last = self._last_ball
        age = t - self._last_emit_t
        # "late" only if the over count has been read unchanged and no new speed graphic says a ball was bowled:
        # boards that cover the over count with the speed (Channel 9) show a wicket before the ball ticks over
        new_speed = any(ts > self._last_emit_t for ts, _ in self._speeds)  # a speed graphic = a new delivery
        no_new_ball = self._balls_reads_since_pending >= self.k and not new_speed
        if last is not None and last.kind != "resync" and (
            (age <= self.correct_window and not new_speed) or (age <= self.late_window and no_new_ball and late_piece(last.after, cur))
            or self._came_late(last, cur)
        ):
            c = classify(last.before, cur)
            if c is not None and c[:3] != (last.outcome, last.legal, last.runs):
                if self._settled(cur, last.before, t):
                    return [self._emit(last.before, cur, c, t, reuse=last, late=age > self.correct_window and not self._came_late(last, cur))]
                return []

        c = classify(self.base, cur)
        if c is None:
            # forward jumps (a highlights cut) re-base quickly; a board going backwards is almost always a graphic
            # misread as numbers, so only a long-lasting one (a new innings) re-bases
            backward = cur.runs < self.base.runs or cur.wickets < self.base.wickets or cur.balls < self.base.balls
            wait = self.backward_after if backward else self.resync_after
            if t - self._pending_since >= wait and t - self._last_change >= self.settle_legal:
                ev = TrackedBall(id=self._take_id(), kind="resync", t=t, t_change=self._pending_since, before=self.base, after=cur)
                self.events.append(ev)
                self._rebase(cur, ev, t)
                return [ev]
            return []
        if self._settled(cur, self.base, t):
            return [self._emit(self.base, cur, c, t)]
        return []

    def manual(self, outcome: str, t: float, runs: int | None = None) -> TrackedBall:
        """A ball the user called with the outcome buttons; context is the board as it stands."""
        cur = self.current() or self.base or State(0, 0, 0)
        st, ns, bw = self._names()
        ev = TrackedBall(id=self._take_id(), kind="ball", t=t, t_change=t, before=cur, after=cur, outcome=outcome,
                         legal=outcome not in ("wide", "no-ball"), runs=runs, inferred=False, over=ball_label(cur.balls),
                         striker=st, non_striker=ns, bowler=bw, speed=self._take_speed(t))
        self.events.append(ev)
        self._last_emit_t = t
        return ev

    # --- internals

    def _was_a_new_ball(self, cur: State, t: float) -> list[TrackedBall]:
        """A wicket (or a 4) was added to the last ball as a late piece, and moments later the over count ticks with nothing
        else changed. No ball is bowled that soon: the board was slow with the over count, and the wicket was this new ball
        (India v Bangladesh 2016: the wicket showed 5 s before the over count moved)."""
        if self._late is None or cur != State(self.base.runs, self.base.wickets, self.base.balls + 1):
            return []
        was, since = self._late
        c = classify(was.after, cur)
        if c is None or self._pending_since - since > self.next_ball_after[0 if cur.wickets > was.after.wickets else 1] or not self._settled(cur, self.base, t):
            return []
        back = replace(was, kind="correction")  # with its own time, so its caption comes before that of the new ball
        self.events.append(back)
        self._last_ball, self._pending_since, self._t_base = back, since, since
        return [back, self._emit(was.after, cur, c, t)]

    def _came_late(self, last: TrackedBall, cur: State) -> bool:
        """The over count ticked, and the runs or the wicket came seconds later, sometimes counting up one by one (measured
        on two 2022 boards: up to 12.5 s). Only for boards that show the batters' own scores, which decide it where they can:
        one ball faced since, and its runs are all the runs that were added. Where they have not caught up yet, a change
        within 11 s is the same ball unless a new speed graphic came: edited highlights do show two balls 8 s apart."""
        then, now = last.card_before, self._card()
        if not (last.legal and then and now and cur.balls == last.after.balls and self._pending_since is not None):
            return False
        gap = self._pending_since - last.t_change
        if gap > self.late_runs:
            return False
        if set(then) == set(now):
            faced = sum(b for _, b in now.values()) - sum(b for _, b in then.values())
            if faced > 1:
                return False
            if faced == 1 and sum(r for r, _ in now.values()) - sum(r for r, _ in then.values()) == cur.runs - last.before.runs:
                return True
        return gap <= 11.0 and not any(ts > self._last_emit_t for ts, _ in self._speeds)

    def _card(self) -> dict[str, tuple[int, int]] | None:
        out = {n: self._cards[n].value for n in self._pair.value or () if self._cards[n].value is not None}
        return out or None

    def _names(self) -> tuple[str | None, str | None, str | None]:
        return self._striker.value, self._non_striker.value, self._bowler.value

    def _settled(self, cur: State, before: State, t: float) -> bool:
        quiet = t - self._last_change
        if cur.balls != before.balls:
            was, now = self._card_base, self._card()
            behind = bool(was and now) and set(was) == set(now) and sum(b for _, b in now.values()) <= sum(b for _, b in was.values())
            return quiet >= (self.settle_card if behind and cur.wickets == before.wickets else self.settle_legal)
        # no over-count change yet: an extra, unless the count just hasn't been read (speed graphic on top of it)
        # or is about to tick (Channel 9 counts a six up 164, 165 ... 170 and ticks the over ~5 s later). Most
        # extras add 1 run; 2+ runs without a new ball wait longer before being called a no-ball.
        if not self._board_visible:
            return False  # the board is off screen (replay, ad, end of clip): wait for it rather than guess
        if self._balls_reads_since_pending >= self.k:
            wait = self.settle_extra if cur.runs - before.runs <= 1 else self.unknown_overs_after
            return quiet >= self.settle_legal and t - self._pending_since >= wait
        return t - self._pending_since >= self.unknown_overs_after

    def _emit(self, before: State, cur: State, c: tuple[str, bool, int | None, bool], t: float,
              reuse: TrackedBall | None = None, late: bool = False) -> TrackedBall:
        outcome, legal, runs, inferred = c
        self._late = (reuse, self._pending_since if self._pending_since is not None else t) if reuse is not None and late else None
        boundary_like = cur.wickets == before.wickets and cur.runs - before.runs in (4, 6)
        if not legal and reuse is None and (self._balls_reads_since_pending < self.k or boundary_like):
            # the over count was never readable, or exactly 4/6 came with no new ball (an extra with a boundary
            # adds 5 or 7): a legal ball whose over count is late is far likelier, flagged as a guess
            outcome = "wicket" if cur.wickets > before.wickets else ("dot" if cur.runs == before.runs else str(cur.runs - before.runs))
            legal, inferred = True, True
        if reuse is not None:
            # 2 run, then +4 overthrows half a minute later: a "6" on the board, but not over the rope
            boundary = False if late and outcome in ("4", "6") and reuse.outcome not in ("4", "6") else reuse.boundary
            ev = TrackedBall(id=reuse.id, kind="correction", t=t, t_change=reuse.t_change, before=before, after=cur,
                             outcome=outcome, legal=legal, runs=runs, inferred=inferred, over=reuse.over,
                             striker=reuse.striker, non_striker=reuse.non_striker, bowler=reuse.bowler, speed=reuse.speed,
                             boundary=boundary, marked=reuse.marked, t_before=reuse.t_before, card_before=reuse.card_before, card_after=self._card())
        else:
            st, ns, bw = self._ctx
            ev = TrackedBall(id=self._take_id(), kind="ball", t=t, t_change=self._pending_since if self._pending_since is not None else t,
                             before=before, after=cur, outcome=outcome, legal=legal, runs=runs, inferred=inferred,
                             over=ball_label(before.balls), striker=st, non_striker=ns, bowler=bw, speed=self._take_speed(t),
                             marked=self._marked, t_before=self._t_base, card_before=self._card_base, card_after=self._card())
        self.events.append(ev)
        self._rebase(cur, ev, t)
        self._owed_tick = ev.legal and cur.balls == before.balls  # sent as legal before the over count moved
        return ev

    def _rebase(self, cur: State, ev: TrackedBall, t: float) -> None:
        if ev.outcome == "wicket" and ev.kind in ("ball", "correction") and self._striker.value == ev.striker:
            # the batter on strike may be the one out: no name beats the wrong name until the board shows the new one
            self._striker.value = None
        self.base = cur
        self._pending_since = None
        self._last_ball = ev
        self._ctx, self._card_base = self._names(), self._card()
        self._t_base = t
        if ev.kind != "correction":
            self._last_emit_t = t

    def _take_speed(self, now: float) -> float | None:
        """Newest speed graphic first shown since the previous ball was sent."""
        fresh = [s for ts, s in self._speeds if self._last_emit_t < ts <= now + 1e-9]
        return fresh[-1] if fresh else None

    def _take_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i
