"""The shared event contract (also used by the sibling cricket-vision app).

Keep this stable. Any change must be recorded in README.md under "API contract".
"""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Line = Literal["wide outside off", "outside off", "off stump", "middle", "leg stump", "down leg"]
Length = Literal["yorker", "full", "good", "short", "bouncer"]
# "5" and "7" (contract v1.1) are overthrow / all-run totals; they are never boundaries.
Outcome = Literal["dot", "1", "2", "3", "4", "5", "6", "7", "wicket", "wide", "no-ball"]

LINES: tuple[str, ...] = Line.__args__  # type: ignore[attr-defined]
LENGTHS: tuple[str, ...] = Length.__args__  # type: ignore[attr-defined]
OUTCOMES: tuple[str, ...] = Outcome.__args__  # type: ignore[attr-defined]

# Line breaks, control characters, halves of broken characters, and the signs model servers build their own markers from
# ("<|im_end|>"). In a name they would let a client add lines or end the message in the prompt.
_UNSAFE = re.compile(r"[<>|\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")


def clean_text(value: Any) -> Any:
    """Free text without the characters above; nothing left counts as not given.

    Cleaned and not refused, because names read from a scoreboard picture may hold a stray "|". Text without such
    characters is returned exactly as it came, so its prompt stays the one the model was trained and tested on.
    """
    if not isinstance(value, str) or not _UNSAFE.search(value):
        return value
    return " ".join(_UNSAFE.sub(" ", value).split()) or None


class MatchContext(BaseModel):
    # Unknown extra fields are ignored rather than rejected, so callers can evolve independently.
    model_config = ConfigDict(extra="ignore")

    batting_team: str = Field(min_length=1, max_length=80)
    bowling_team: str = Field(min_length=1, max_length=80)
    over: str = Field(pattern=r"^\d{1,3}\.\d{1,2}$", description='Over.ball before this delivery counts, e.g. "12.3"')
    score: str = Field(pattern=r"^\d{1,4}/\d{1,2}$", description='Batting score before this delivery, e.g. "98/3"')
    batter: Optional[str] = Field(default=None, max_length=80)
    bowler: Optional[str] = Field(default=None, max_length=80)

    @field_validator("batting_team", "bowling_team", "batter", "bowler", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> Any:
        return clean_text(value)


class Delivery(BaseModel):
    model_config = ConfigDict(extra="ignore")

    speed_kmh: Optional[float] = Field(default=None, ge=0, le=200)
    line: Optional[Line] = None
    length: Optional[Length] = None
    shot: Optional[str] = Field(default=None, max_length=60)
    outcome: Outcome
    wicket_type: Optional[str] = Field(default=None, max_length=40)
    # contract v1.1, all optional: a v1 client that omits them gets exactly the v1 behaviour
    dismissed: Optional[str] = Field(default=None, max_length=80, description="Player out on a wicket ball; omitted = the batter on strike")
    runs: Optional[int] = Field(default=None, ge=0, le=7, description="Runs completed off this ball, e.g. 1 before a run-out")
    boundary: Optional[bool] = Field(default=None, description="false = a 4 or 6 that was all run or came from overthrows")

    @field_validator("shot", "wicket_type", "dismissed", mode="before")
    @classmethod
    def _clean(cls, value: Any) -> Any:
        return clean_text(value)


class Event(BaseModel):
    model_config = ConfigDict(extra="ignore")

    match_context: MatchContext
    delivery: Delivery


class CommentaryResponse(BaseModel):
    text: str
    latency_ms: int
    model: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model: str
    backend: str
    backend_reachable: bool
