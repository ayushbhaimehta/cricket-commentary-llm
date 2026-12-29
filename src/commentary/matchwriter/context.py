"""True facts from the scorebook around one ball: the over, the batter's score, milestones, who faces next.

Everything is worked out from the balls before it in the same innings. If a ball is missing, the facts that need it are left out:
`over_ok` says every ball of this over is in the book, `inn_ok` says every ball of the innings is.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence
from commentary.ballfacts.record import BallRecord

NOT_BOWLER = ("run out", "retired hurt", "retired out", "retired not out", "obstructing the field", "timed out", "handled the ball")


def extra(s, *kinds): return sum(s.extra(k) for k in kinds)
def legal(s): return s.outcome not in ("wide", "no-ball") and not extra(s, "wides", "noballs")
def off_bat(s):
    if s.runs_bat is not None: return s.runs_bat
    return s.total if s.extras is None and s.outcome in "1234567" else 0
def faced(s): return s.outcome != "wide" and not extra(s, "wides")
def conceded(s): return s.total - extra(s, "byes", "legbyes", "penalty", "unbatted")
def rope(s): return off_bat(s) if off_bat(s) in (4, 6) and s.boundary is not False and not s.overthrows and s.outcome != "wicket" else 0


@dataclass(frozen=True)
class Context:
    over_ok: bool = False
    inn_ok: bool = False
    ball_no: int = 0  # legal balls in this over, this one included
    over_end: bool = False
    over_runs: int = 0
    over_wickets: int = 0
    maiden: bool = False
    quiet: int = 0  # balls in a row in this over, this one included, that added nothing and took no wicket
    bat_before: Optional[int] = None
    bat_after: Optional[int] = None
    bat_balls: Optional[int] = None  # faced, this one included
    out_runs: Optional[int] = None  # the dismissed player's final score
    out_balls: Optional[int] = None
    rope_count: int = 0  # the batter's fours (or sixes) so far, if this ball is one
    rope_run: int = 0  # boundaries by this batter off consecutive balls, this one included
    bat_mark: Optional[int] = None  # 50, 100... passed on this ball
    team_mark: Optional[int] = None
    team_runs: int = 0
    team_wickets: int = 0
    bowler_wickets: Optional[int] = None  # this one included, only on a wicket that is the bowler's
    next_on_strike: Optional[str] = None
    partner_runs: Optional[int] = None  # the non-striker's score
    overs_done: int = 0  # whole overs bowled once this ball is over, if it ends one


def passed(a: int, b: int, step: int = 50) -> Optional[int]:
    return b // step * step if b // step > a // step else None


def context(before: Sequence[BallRecord], r: BallRecord, last_of_innings: bool = False) -> Context:
    s = r.scoring; past = [x.scoring for x in before]; a, w = map(int, s.score.split("/"))
    hurt = s.wicket_type in ("retired hurt", "retired not out"); fell = s.outcome == "wicket" and not hurt
    inn_ok = sum(x.total for x in past) == a and sum(x.outcome == "wicket" and x.wicket_type not in ("retired hurt", "retired not out") for x in past) == w
    over_no = s.over.split(".")[0]; ov = [x for x in past if x.over.split(".")[0] == over_no]
    # the balls of this over in the book must account for every run since its first ball, and that ball must be the first
    over_ok = inn_ok or bool(ov) and ov[0].over.endswith(".1") and int(ov[0].score.split("/")[0]) + sum(x.total for x in ov) == a and sum(legal(x) for x in ov) + 1 == int(s.over.split(".")[1]) or not ov and s.over.endswith(".1")
    now = ov + [s]; n = sum(map(legal, now)); end = legal(s) and n == 6
    quiet = 0
    for x in reversed(now):
        if x.total or x.outcome == "wicket": break
        quiet += 1
    k = dict(over_ok=over_ok, inn_ok=inn_ok, ball_no=n, over_end=end, over_runs=sum(x.total for x in now), over_wickets=sum(x.outcome == "wicket" for x in now), quiet=quiet, team_runs=a + s.total, team_wickets=w + fell, overs_done=int(over_no) + 1 if end else 0, team_mark=passed(a, a + s.total))
    k["maiden"] = bool(over_ok and end and s.bowler and all(x.bowler == s.bowler for x in now) and not sum(map(conceded, now)))
    if inn_ok and s.batter and all(x.batter for x in past):
        mine = [x for x in past if x.batter == s.batter]; b0 = sum(map(off_bat, mine)); b1 = b0 + off_bat(s)
        k.update(bat_before=b0, bat_after=b1, bat_balls=sum(map(faced, mine)) + faced(s), bat_mark=passed(b0, b1), partner_runs=sum(off_bat(x) for x in past if x.batter == s.non_striker) if s.non_striker else None)
        if rope(s):
            k["rope_count"] = 1 + sum(rope(x) == rope(s) for x in mine); run = 1
            for x in reversed(past):
                if x.batter == s.batter and rope(x): run += 1
                else: break
            k["rope_run"] = run
        if fell and s.dismissed:
            his = [x for x in past + [s] if x.batter == s.dismissed]; k.update(out_runs=sum(map(off_bat, his)), out_balls=sum(map(faced, his)))
        if fell and s.bowler and s.wicket_type and s.wicket_type not in NOT_BOWLER:
            k["bowler_wickets"] = 1 + sum(x.outcome == "wicket" and x.bowler == s.bowler and x.wicket_type not in NOT_BOWLER and x.wicket_type is not None for x in past)
    if s.outcome in ("1", "2", "3") and not s.extras and s.runs_bat and over_ok and s.batter and s.non_striker and not s.overthrows and not last_of_innings:
        odd = s.runs_bat % 2 == 1; k["next_on_strike"] = s.batter if odd == end else s.non_striker
    return Context(**k)
