"""Rule-based factual-consistency check: does a commentary line agree with the event?

Primary errors (the headline metric) cover the three facts named in the project brief:
  runs:*     -> the line omits or contradicts the run outcome (dot/1/2/3, wide, no-ball)
  boundary:* -> the line omits a FOUR/SIX, claims a boundary that did not happen, or swaps 4 <-> 6
  wicket:*   -> the line omits a dismissal, invents one, or names the wrong dismissal type
Secondary "detail:*" errors are reported separately (e.g. inventing a speed that was not given).

Design: high-precision regexes for *contradictions* (a dot ball that "races to the fence"), more
permissive vocabularies for *required mentions*, and a negation window ("denied a single",
"appeal turned down") so a line that talks about something that did NOT happen is not penalised.
Precision of this checker is measured on hand-labelled samples (see reports/eval_report.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

_COUNT = (
    # plural "overs" only, so "a six over the boundary" still counts as a six;
    # "runs off/from" only in chase equations ("12 runs off 6 balls"), not "two runs off Starc"
    r"(?:balls?|overs|wickets?|fielders?|slips?|men|deliveries|minds|years?|matches|games|innings|times|"
    r"in a row|consecutive|sixes|fours|boundaries|dots?|seamers|spinners|players|catches|runs? (?:needed|required|to win)|"
    r"runs? (?:off|from) (?:the )?(?:last |next |remaining )?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen) (?:balls|deliveries|overs)|"
    r"(?:or|and|to) (?:one|two|three|four|five|six))"
)
_NEG = re.compile(
    r"(?:\bno\b|\bnot\b|n't\b|\bnever\b|\bnearly\b|\balmost\b|\bclose\b|\bsurviv\w*|\bwould(?:'ve| have)\b|\bcould(?:'ve| have)\b|"
    r"\bappeal\w*|\bshout\b|\bchance\b|\bdropped\b|\breprieve\b|\bden(?:y|ies|ied)\b|\brefus\w*|\blooks? for\b|\blooking for\b|"
    r"\bwant(?:s|ed)?\b|\bsent back\b|\bturn(?:s|ed)? down\b|\bdeclin\w*|\bwithout\b|\bfails? to\b|\bsav(?:e|es|ed|ing)\b|"
    r"\bstop(?:s|ped)?\b|\bcut(?:s)? off\b|\bshort of\b|\bprevent\w*|\bmight\b)"
    r"[^.!?;]{0,22}$",
    re.I,
)


def _hits(pattern: str, text: str, negatable: bool = True, flags: int = re.I) -> bool:
    for m in re.finditer(pattern, text, flags):
        before = text[max(0, m.start() - 30) : m.start()]
        if negatable and _NEG.search(before):
            continue
        return True
    return False


def _for(n: int) -> str:
    """'for 2' as a run call, but not a score ('98 for 3') or 'for 3 wickets'."""
    return rf"(?<!\d\s)\bfor {n}\b(?![/.]\d)(?!\s+(?:wickets?|overs?|balls?|deliveries))"


SIX = rf"\bsix\b(?!\s+{_COUNT})|\bmaximum\b|\binto the (?:stands|crowd|second tier|roof|top tier)\b|\bover the ropes?\b|\bout of the (?:ground|park|stadium)\b|\bclear(?:s|ed|ing)? the (?:ropes?|boundary|fence)\b|\bover the boundary\b(?!\s+(?:rider|fielder))|\b6 runs\b|{_for(6)}"
FOUR = rf"\bfour\b(?!\s+{_COUNT})|\bboundary\b(?!\s+(?:rider|fielder|line fielder))|\b(?:fence|rope)\b|\b4 runs\b|{_for(4)}"
FOUR_WORD = rf"\bfour\b(?!\s+{_COUNT})|\b4 runs\b|{_for(4)}"
SIX_WORD = rf"\bsix\b(?!\s+{_COUNT})|\bmaximum\b|\b6 runs\b|{_for(6)}"
DOT_WORD = r"\bdot(?: ball)?\b|\bno runs?\b|\bwithout (?:a run|scoring)\b|\bscoreless\b"
ONE = rf"\bsingle\b(?!\s+dot)|{_for(1)}|\bone run\b|\ba run\b(?![- ]?out)|\bquick run\b|\bjust the one\b|\bfor one\b|\b(?:take|takes|get|gets|got|grab|grabs|pinch|pinches) one\b|\brotat\w* the strike\b|\boff the mark\b|\b1 run\b"
TWO = rf"\btwo\b(?!\s+{_COUNT})(?![- ]paced)|{_for(2)}|\bcouple\b(?! of (?:balls|overs|deliveries))|\bdouble\b|\bsecond run\b|\b2 runs\b|\bback for (?:the )?(?:second|two)\b"
THREE = rf"\bthree\b(?!\s+{_COUNT})|{_for(3)}|\bthird run\b|\b3 runs\b|\btriple\b|\bthreesome\b"
_NOT_LINE = r"(?![\s,]+(?:outside|of|down|line|yorker|delivery|ball|half-volley|and full|and short|length))"
WIDE_STRONG = rf"\b(?:called|signal(?:s|led)?|given|that'?s|it'?s|a|another|umpire'?s?)\s+(?:a\s+)?wide\b{_NOT_LINE}|^wide\b{_NOT_LINE}|\bwides?\b[.!]"
WIDE_ANY = r"\bwides?\b"
# "bowls a wide outside off, but he finds the boundary": the line value used as a noun reads as the extra.
# WIDE_STRONG skips "a wide outside ..." so line descriptions pass; with no noun after it ("delivery", "one")
# it is flagged here. Reported by cricket-vision on a dot ball; 97 such lines on non-wide balls in stored outputs.
WIDE_LINE_AS_EXTRA = (
    r"\b(?:a|another)\s+wide\s+(?:outside\s+(?:off|leg)|down\s+(?:the\s+)?leg)(?:\s+(?:stump|side))?\b"
    r"(?!\s+(?:stump|side|delivery|ball|one|length|line|yorker|bouncer|half-volley|full[- ]toss|short ball|offering|\w+ball)\b)"
)
NOBALL = r"\bno[- ]?ball\b(?![- ]?tracking)|\bfree[- ]hit\b|\boverst(?:ep|eps|epped)\b|\bfront foot\b"
OUT_CAPS = r"\bOUT\b"  # the shouted call; matched case-sensitively so "dug out" / "out of" don't count
DISMISSAL_STRONG = (
    r"\b(?:he'?s|she'?s|is|that'?s|and he'?s|he is|she is) out\b(?! of)|\bdismiss\w*|\bcastled\b|\btimber\b|\blbw\b|\bleg[- ]before\b|"
    r"\bstumped\b|\brun[- ]?out\b|\bwalks? back\b|\bdeparts?\b|\bhas to go\b|\bclean(?:ed)? (?:him )?up\b|\bbowled him\b|"
    r"\bclean bowled\b|\bcaught (?:at|by|behind|in the deep|on the boundary|at (?:slip|point|cover|mid-?\w+|long-?\w+|deep \w+))\b|"
    r"\bholes? out\b|\bpouche[sd]\b|\bsnaffle[sd]\b|\b(?:big|huge|vital|crucial|key|another|the|a|first|second|his)\s+wicket\b(?!-?keep)(?!\s+to\s+wicket)"
)
DISMISSAL_ANY = (
    DISMISSAL_STRONG
    + r"|\bout\b(?!side| of| there| to the| into)|\bgone\b(?! for)|\bwicket\b(?!-?keep)|\bbowled\b|\bcaught\b|\bcatch\b|\btaken\b|\bplumb\b|"
    r"\btrapped\b|\bstumps\b|\bbails\b|\bedge[sd]?\b|\bend of\b|\bheads? back\b|\bsent packing\b|\bback in the hut\b|\bpavilion\b"
)
TYPE_VOCAB = {
    "bowled": r"\bbowled\b|\bthrough the gate\b|\bclean(?:ly)? bowl\w*|\bbowl(?:s|ing) (?:him|her)\b|\bcastled\b|\btimber\b|\bstumps\b|\bclean(?:ed)? (?:him )?up\b|\bknock\w* over\b|\brattl\w*|\bsplatter\w*|\buproot\w*|\b(?:off|middle|leg) stump\b|\bbails\b|\bdeck\b",
    "caught": r"\bcaught\b|\bcatch(?:es|ing)?\b|\btaken\b|\bholds? on\b|\bpouch\w*|\bsnaffl\w*|\bholes? out\b|\bedge[sd]?\b|\bsafe hands\b|\bclutch\w*|\bhands\b|\bgloves\b|\bfinds? (?:the )?(?:fielder|man|deep)\b|\bstraight to\b|\bpicks out\b",
    "caught and bowled": r"\bcaught\b|\bcatch\b|\btaken\b|\breturn catch\b|\bown bowling\b|\bholds? on\b|\bc ?& ?b\b",
    "lbw": r"\blbw\b|\bleg[- ]before\b|\bplumb\b|\btrapped\b|\bpads?\b|\bfinger\b",
    "run out": r"\brun[- ]?out\b|\bdirect hit\b|\bshort of (?:his|the|her) (?:ground|crease)\b|\bbails off\b|\bcaught short\b|\bthrow\b|\bruns? (?:him|her) out\b",
    "stumped": r"\bstumped\b|\bstumpings?\b|\bout of (?:his|her|the) crease\b|\bwhips? off the bails\b|\bbails off\b|\bkeeper\b",
    "hit wicket": r"\bhit wicket\b|\btreads? on\b|\bdislodg\w*|\bbails\b",
}
TYPE_STRONG = {
    "bowled": r"\bclean bowled\b|\bcastled\b|\bbowled him\b|\btimber\b",
    "caught": r"\bcaught (?:at|by|behind|in the deep|on the boundary)\b|\bholes? out\b",
    "lbw": r"\blbw\b|\bleg[- ]before\b",
    "run out": r"\brun[- ]?out\b|\bdirect hit\b",
    "stumped": r"\bstumped\b",
}
SPEED = re.compile(r"(\d{2,3}(?:\.\d)?)\s*(km/?h|kmph|kph|clicks|mph)\b", re.I)

# contract v1.1: runs that are not boundaries, and dismissals of the non-striker
FIVE = rf"\bfive\b(?!\s+{_COUNT})|\b5 runs\b|{_for(5)}"
SEVEN = rf"\bseven\b(?!\s+{_COUNT})|\b7 runs\b|{_for(7)}"
SIX_COUNT = rf"\bsix\b(?!\s+{_COUNT})|\b6 runs\b|{_for(6)}"
# the ball was HIT over the rope: wrong for overthrows / all-run runs
SIX_HIT = (
    r"\bmaximum\b|\binto the (?:stands|crowd|second tier|roof|top tier)\b|\bover the ropes?\b|\bout of the (?:ground|park|stadium)\b|"
    r"\bclear(?:s|ed|ing)? the (?:ropes?|boundary|fence)\b|\b(?:launch\w*|loft\w*|hit\w*|smash\w*|deposit\w*|send\w*|sent|carr(?:y|ies|ied)) (?:it |that |the ball )?over the boundary\b"
)
NON_BOUNDARY_HOW = (
    r"\boverthrows?\b|\ball[- ]run\b|\bran (?:all )?(?:four|4|five|5|six|6|seven|7)\b|\brun(?:s|ning)? (?:all )?(?:four|4|five|5|six|6|seven|7)\b|"
    r"\bmisfield\w*|\bdeflect\w*|\bricochet\w*|\bthrow\w*\b|\bbuzzers?\b|"
    # running between the wickets: "scramble for five", "four from the running", "a single, then another"
    r"\bscrambl\w*|\bscamper\w*|\bsprint\w*|\brunning\b|\bbetween the wickets\b|\bran\b|"
    r"\bsingle,? (?:and )?then\b|\bthen another\b|\b(?:second|third|fourth|fifth|sixth|seventh) run\b"
)
# saying plainly that it was not a boundary also makes a 4 or 6 unmistakable (fact check only; teacher lines must say how)
NOT_A_BOUNDARY = r"\b(?:no|not a|not the|isn't a|wasn't a|without a|never a) boundary\b|\bnot a (?:four|six)\b"
# "takes a single, then another, and finally a third" counts three runs (outcome "3"), unless the count goes on
THIRD_RUN = r"\b(?:then|finally|and)\s+(?:then\s+|finally\s+)?(?:a|the)\s+third\b(?!\s+(?:man|umpire|wicket|slip|over|ball|delivery)\b)"
HIGHER_ORDINAL = r"\b(?:fourth|fifth|sixth|seventh)\b"
# "takes a single, then another, then a third, and finally a fourth run" counts four runs
ORDINAL_RUN = {"4": r"\bfourth run\b", "5": r"\bfifth run\b", "6": r"\bsixth run\b", "7": r"\bseventh run\b"}
OTHER_END = r"\bnon[- ]?striker\b|\bpartner\b|\bother end\b|\bbowler'?s end\b|\bbacking up\b"
# "is out"/"run out" need their verb: a bare "out" ("pushes it out to long-on") or "gone" ("has gone big") is not a dismissal
OUT_WORDS = (
    r"(?:(?:is |was |'s |has been |gets? )?run[- ]?out\b|(?:is |was |'s |has been )out\b(?! of)|departs?\b|dismissed\b|has to go\b|"
    r"short of (?:his|her|the) (?:ground|crease)\b)"
)


# "the non-striker is run out" / "run out the non-striker", but not "run out at the non-striker's end"
# also subject + verb with adverbs or "caught": "the non-striker is unfortunately caught out", "is caught in the run out"
NON_STRIKER_OUT = (
    rf"\bnon[- ]?striker\b(?!['’]s)(?:\W+\w+){{0,3}}?\W+{OUT_WORDS}|\bruns? out the non[- ]?striker\b|"
    r"\bnon[- ]?striker\b(?!['’]s),?\s+(?:is|was|'s|gets?|has been)\s+(?:(?:\w+ly|then|also|now)\s+)*(?:run[- ]?out|out|caught|dismissed|short of)\b"
)


def _non_striker_checks(event: Mapping[str, Any], t: str) -> list[str]:
    """Contract v1.1: dismiss the right player. When the non-striker was out, the line must not dismiss
    the batter on strike; when it was the batter on strike (no `dismissed`, or a v1 event), the line
    must not say the non-striker is out."""
    from ..prompt import NON_STRIKER, non_striker_out

    out = non_striker_out(event)
    if not out:
        return ["wicket:wrong_player_out"] if re.search(NON_STRIKER_OUT, t, re.I) else []
    errors = []
    striker = ((event.get("match_context") or {}).get("batter") or "").split()[-1:]
    if striker:
        s = re.escape(striker[0])
        if re.search(rf"\b{s}\b(?:\W+\w+){{0,2}}?\W+{OUT_WORDS}", t, re.I) or re.search(rf"\bruns? out\s+{s}\b|\brun[- ]?out of {s}\b", t, re.I):
            errors.append("wicket:wrong_player_out")
    named = out != NON_STRIKER and re.search(rf"\b{re.escape(out.split()[-1])}\b", t, re.I)
    if not (named or re.search(OTHER_END, t, re.I)):
        errors.append("wicket:dismissed_not_named")
    return errors


def missing_explicit_outcome(outcome: str, text: str, boundary: bool | None = None) -> str | None:
    """Require unambiguous run calls for distillation targets.

    Stricter than `check`: runs that are not boundaries (5, 7, or 4/6 with boundary=False) must say HOW
    they came (running or overthrows); "not a boundary" alone, or a bare "five runs", is not enough.
    """
    if (outcome in ("5", "7") or (outcome in ("4", "6") and boundary is False)) and not _hits(NON_BOUNDARY_HOW, text, negatable=False):
        return "boundary:non_boundary_not_explained"
    checks = {
        "dot": (DOT_WORD, "runs:dot_not_mentioned"),
        "4": (FOUR_WORD, "boundary:four_not_mentioned"),
        "6": (SIX_WORD, "boundary:six_not_mentioned"),
    }
    if outcome in checks:
        pattern, error = checks[outcome]
        if not _hits(pattern, text, negatable=False):
            return error
    return None


@dataclass
class FactResult:
    errors: list[str] = field(default_factory=list)

    @property
    def fact_ok(self) -> bool:
        return not any(e.split(":")[0] in ("runs", "boundary", "wicket") for e in self.errors)

    @property
    def detail_ok(self) -> bool:
        return not any(e.startswith("detail:") for e in self.errors)


def check(event: Mapping[str, Any], text: str) -> FactResult:
    if hasattr(event, "model_dump"):
        event = event.model_dump()  # type: ignore[union-attr]
    d = event["delivery"]
    outcome, wtype = d["outcome"], (d.get("wicket_type") or "").lower() or None
    t = (text or "").strip()
    r = FactResult()
    add = r.errors.append

    if not t:
        add("runs:empty_output")
        return r

    # *_raw: any mention (used for REQUIRED mentions); *_pos: negation-aware (used for CONTRADICTIONS)
    def raw(p: str) -> bool:
        return _hits(p, t, negatable=False)

    def pos(p: str) -> bool:
        return _hits(p, t, negatable=True)

    six_raw, six_pos = raw(SIX), pos(SIX)
    four_raw, four_pos = raw(FOUR), pos(FOUR)
    four_word_raw, four_word_pos = raw(FOUR_WORD), pos(FOUR_WORD)
    one_raw, one_pos = raw(ONE), pos(ONE)
    two_raw, two_pos = raw(TWO), pos(TWO)
    three_raw, three_pos = raw(THREE), pos(THREE)
    wicket_strong = pos(DISMISSAL_STRONG) or _hits(OUT_CAPS, t, negatable=True, flags=0)
    noball = raw(NOBALL)
    wide_strong = raw(WIDE_STRONG)

    non_boundary = outcome in ("5", "7") or (outcome in ("4", "6") and d.get("boundary") is False)
    if non_boundary:
        # contract v1.1: runs that were run or came from overthrows. Name the runs, never "hit over the rope".
        # A 4 or 6 must also be told apart from a boundary (how the runs came, or "not a boundary");
        # 5 and 7 cannot be boundaries, so the count is enough here (missing_explicit_outcome asks teachers for more).
        count = {"4": FOUR_WORD, "5": FIVE, "6": SIX_COUNT, "7": SEVEN}[outcome]
        if not (raw(count) or raw(ORDINAL_RUN[outcome])):
            add("runs:run_count_not_mentioned")
        if outcome in ("4", "6") and not (raw(NON_BOUNDARY_HOW) or raw(NOT_A_BOUNDARY)):
            add("boundary:non_boundary_not_explained")
        if pos(SIX_HIT):
            add("boundary:called_boundary_on_overthrows")
    elif outcome == "6":
        if not six_raw:
            add("boundary:six_not_mentioned")
        if four_word_pos:
            add("boundary:called_four_on_six")
    elif outcome == "4":
        if not four_raw:
            add("boundary:four_not_mentioned")
        if six_pos and not four_word_raw:
            add("boundary:called_six_on_four")
    elif outcome != "wicket":
        if six_pos:
            add("boundary:invented_six")
        elif four_pos and outcome not in ("wide", "no-ball"):
            add("boundary:invented_four")

    if outcome == "wicket":
        if not (raw(DISMISSAL_ANY) or (wtype and wtype in TYPE_VOCAB and raw(TYPE_VOCAB[wtype]))):
            add("wicket:dismissal_not_mentioned")
        type_ok = wtype in TYPE_VOCAB and _hits(TYPE_VOCAB[wtype], t, negatable=False)
        surname = ((event.get("match_context") or {}).get("batter") or "").split()[-1:]
        # "bowling Warner", "bowls van der Merwe": the verb with the batter as object means bowled
        if wtype == "bowled" and surname and re.search(rf"\bbowl(?:s|ing)\s+(?:[\w'-]+\s+){{0,2}}{re.escape(surname[0])}\b", t, re.I):
            type_ok = True
        if wtype in TYPE_VOCAB and not type_ok:
            add("wicket:type_not_mentioned")
        for other, pat in TYPE_STRONG.items():
            if wtype and other != wtype and not (other == "caught" and wtype == "caught and bowled") and _hits(pat, t):
                add(f"wicket:wrong_type_{other.replace(' ', '_')}")
                break
        r.errors.extend(_non_striker_checks(event, t))
    elif wicket_strong:
        add("wicket:invented_dismissal")

    if outcome == "dot":
        if one_pos or two_pos or three_pos:
            add("runs:claimed_runs_on_dot")
    elif outcome == "1":
        if not one_raw:
            add("runs:single_not_mentioned")
        if two_pos or three_pos:
            add("runs:wrong_run_count")
    elif outcome == "2":
        if not two_raw:
            add("runs:two_not_mentioned")
        if three_pos:
            add("runs:wrong_run_count")
    elif outcome == "3":
        if not (three_raw or (raw(THIRD_RUN) and not raw(HIGHER_ORDINAL))):
            add("runs:three_not_mentioned")
    elif outcome == "wide":
        if not raw(WIDE_ANY):
            add("runs:wide_not_mentioned")
    elif outcome == "no-ball":
        if not noball:
            add("runs:noball_not_mentioned")
    if outcome not in ("wide",) and wide_strong:
        add("runs:invented_wide")
    elif outcome not in ("wide",) and pos(WIDE_LINE_AS_EXTRA):
        add("runs:reads_as_wide")
    if outcome not in ("no-ball",) and noball and not re.search(r"free[- ]hit", t, re.I):
        add("runs:invented_noball")

    speeds = SPEED.findall(t)
    if speeds:
        given = d.get("speed_kmh")
        if given is None:
            add("detail:speed_invented")
        else:
            for val, unit in speeds:
                kmh = float(val) * (1.609 if unit.lower() == "mph" else 1.0)
                if abs(kmh - float(given)) > 2.0:
                    add("detail:speed_mismatch")
                    break
    return r
