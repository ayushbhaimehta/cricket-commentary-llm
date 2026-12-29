"""Commentary written from what is known about a ball: the score, the earlier balls, and what the video and sound models saw.

No language model. Each line follows the order of a live text feed: length, line, stroke, direction, result. The sentences are in
lines.txt, written by hand; the part for a detail nobody saw falls away. Everything is said
plainly, right or wrong: the likeliest stroke that fits the ball is named on every ball that was seen (right 80% of the time on
matches held out), and a word of doubt is a fault. Length, line, direction and contact need 75% measured reliability.
Tested wording: Pilot 18, version 7, plain since 25 December 2026 (work/pilot18/writer7 and plain10 in the research folder)."""
from .check_line import check
from .context import Context, context
from .detail import Seen7 as Seen
from .detail import reconcile, remember
from .technical import Caller7, load


def lines() -> list[dict]:
    """Every sentence of the writer, with the group it belongs to."""
    groups, tags = load()
    return [{**x, "results": k[1]} for k, v in groups.items() for x in v] + tags


def MatchWriter() -> Caller7:
    return Caller7()


__all__ = ["Context", "MatchWriter", "Seen", "check", "context", "lines", "reconcile", "remember"]
