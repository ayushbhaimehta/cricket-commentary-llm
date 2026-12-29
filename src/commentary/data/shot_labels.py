"""Shot labels read from ball-by-ball text commentary, to measure (and later train) what a vision model sees.

    python -m commentary.data.shot_labels ROWS.jsonl --out labels.jsonl

Written commentary says, for nearly every ball, the length, the stroke, whether the bat hit, missed, edged or left
the ball, whether it went in the air, and where it went:

    "length ball outside off, Moeen goes for the cut but fails to keep it down. Beats the cover fielder"
    -> length good, shot cut, contact hit, in the air, off side

These are fixed rules over the human text (no model in the loop), so the labels are the commentator's, and a
field the text doesn't settle is left as None rather than guessed. The shot families are the ones a camera can
tell apart; `commentary.studio.vision` maps its 20 shot names onto the same families.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

FAMILIES = ("drive", "cut", "pull", "sweep", "flick", "defend", "slog", "scoop", "leave")
CONTACTS = ("hit", "edged", "missed", "left", "body")
SIDES = ("off", "leg", "straight", "behind")
LENGTHS = ("full", "good", "short")


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(p, re.I)


# Length of the delivery. The leftmost phrase in the text wins: commentary opens with the length ("back of a length,
# pulled..."), and later words are about other things ("short midwicket", "a short boundary").
_NOT_POSITION = r"(?!\s*(?:fine|third|leg|mid|cover|extra|point|square|boundary|run|single|of (?:the|him|mid|cover|a fielder)))"
_LENGTH = [
    ("full", _rx(r"\bfull[- ]?toss|\bbeamer|\byorker|\bblock[- ]?hole")),
    ("short", _rx(r"\bback of (?:a|the) length|\bshort of (?:a |good )?length|\bbanged in|\bhard length"
                   r"|\bshortens? (?:his|the|it)|\bshortened\b|\bdrops? (?:it|this) short|\bdug in")),
    ("short", _rx(r"\bbouncer|\bbumper|\bshort[- ]pitched|\bshort(?:er|ish)?\b" + _NOT_POSITION)),
    ("full", _rx(r"\bfull(?:er|ish)?\b|\bhalf[- ]volley|\bover[- ]?pitched|\bpitched up|\btossed up|\bflighted")),
    ("good", _rx(r"\blength\b")),
]

# Strokes, most specific first. A specific stroke named anywhere wins over a generic one ("clubs the cut" is a cut,
# "lofted drive" a drive); "slog" and "defend" are what's left of a big swing and a soft one.
_SHOTS = [
    ("sweep", _rx(r"\b(?:reverse[- ]|slog[- ]|paddle[- ])?swe(?:ep|eps|ept|eping)\b|\bpaddle[ds]?\b")),
    ("scoop", _rx(r"\bscoop(?:s|ed)?\b|\bramp(?:s|ed)?\b|\bdil-?scoop")),
    ("pull", _rx(r"\bpull(?:s|ed|ing)?\b|\bhook(?:s|ed|ing)?\b")),
    ("cut", _rx(r"\b(?:upper[- ]|late[- ]|square[- ])?cut(?:s|ting)?\b(?!\s+(?:it |that |this |the ball )?(?:off|down|short|out|in)\b)"
                r"|\bslash(?:es|ed|ing)?\b|\bslap(?:s|ped)?\b"
                r"|\bchop(?:s|ped|ping)?\b(?!\s+(?:it |that |this |the ball )?on(?:to)?\b)")),  # "chops on": played on
    ("drive", _rx(r"\bdriv(?:e|es|en|ing)\b|\bpunch(?:es|ed|ing)?\b|\bdrill(?:s|ed)?\b")),
    ("flick", _rx(r"\bflick(?:s|ed|ing)?\b|\bwhip(?:s|ped|ping)?\b|\bclip(?:s|ped)?\b|\bglance[ds]?\b|\bglides?\b|\bglided\b"
                  r"|\btuck(?:s|ed)?\b|\bwork(?:s|ed)?\s+(?:it|this|that|the ball)\b"
                  r"|\bturn(?:s|ed)?\s+(?:it\s+|this\s+|that\s+)?(?:to|towards|round|around)\b"
                  r"|\bnurdle[ds]?\b|\boff (?:his|the) (?:pads|hips?|legs|toes)\b|\bwrist(?:s|y|ily)\b")),
    ("slog", _rx(r"\bslog(?:s|ged|ging)?\b|\bheave[sd]?\b|\bhoick|\bhoist|\bloft(?:s|ed)?\b|\blaunch(?:es|ed)?\b|\bsmash(?:es|ed)?\b"
                 r"|\bclub(?:s|bed)?\b|\bthump(?:s|ed)?\b|\bbludgeon|\bwallop|\bbiff|\bswat(?:s|ted)?\b|\bflog(?:s|ged)?\b"
                 r"|\bmow(?:s|ed)?\b|\bblat|\bpump(?:s|ed)\b|\bcarve[sd]?\b|\bswipe[sd]?\b|\bhack(?:s|ed)?\b|\bmuscle[sd]?\b"
                 r"|\bbash(?:es|ed)?\b|\bhammer(?:s|ed)?\b|\bclobber|\bthrash(?:es|ed)?\b|\bfree(?:s)? (?:his|the) arms|\bswings? (?:hard|big|across)"
                 r"|\bwipe[sd]?\b|\b(?:wild|big|almighty|huge|massive|mighty) swing")),
    ("defend", _rx(r"\bdefen(?:d|ds|ded|ding|ce|sive)|\bblock(?:s|ed)?\b|\bdead[- ]bat|\bpush(?:es|ed)?\b|\bprod(?:s|ded)?\b"
                   r"|\bpok(?:e|es|ed)\b|\bnudge[sd]?\b|\btap(?:s|ped)?\b|\bdab(?:s|bed)?\b|\bsteer(?:s|ed)?\b|\bjam(?:s|med)?\b"
                   r"|\bdig(?:s)? (?:it|this|that) out|\bkeeps? (?:it|this|that) out|\bsmother(?:s|ed)?|\bbunt(?:s|ed)?\b"
                   r"|\bpats?\b|\bguide[sd]?\b|\bopens? (?:the|his) (?:bat[- ])?face|\bstab(?:s|bed)?\b|\bdrops? (?:it|this) down")),
    ("leave", _rx(r"\bleaves?\b|\bleft (?:alone|it|this|that)\b|\bshoulders? arms|\bshouldering|\bno shot\b|\blets? (?:it|this|that) go"
                  r"|\bwatch(?:es)? (?:it|this) (?:go|through|pass)|\bduck(?:s|ed)?\b(?! out)|\bsways?\b|\bsway(?:s|ed)? (?:out|away)")),
]
_GENERIC = {"slog", "defend", "leave"}

# "past the edge" and "beats the edge" are misses, so they are read (and removed) before edges are looked for.
_MISS = _rx(r"\bpast the (?:outside |inside )?edge|\bbeat(?:s|en)? (?:on )?(?:the )?(?:outside |inside )?edge|\bpast the bat"
            r"|swing(?:s)? and (?:a )?miss|plays? and miss|played and miss|\bfails? to (?:connect|make contact|lay bat|get bat)"
            r"|\bno (?:contact|connection)|\bwithout (?:making )?contact|\bwhistles past|\bzips past|\bthrough the gate|\bnothing doing"
            r"|\bbeat(?:s|en)?\b(?!\s+(?:the|a|his)\s+(?:fielder|man|dive|diving|cover|throw|keeper|sweeper|fine|square|mid|point"
            r"|deep|chase|field|infield|fielders|bowler|boundary|rope)\b)"
            r"|\bmiss(?:es|ed)\b(?!\s+(?:out|the stumps|his mark|the mark|a chance|the chance|the catch|a catch|the stumping"
            r"|the run[- ]?out|a run[- ]?out|the direct|the target|his yorker|the yorker|his length|the length|the line)\b)")
_EDGE = _rx(r"\b(?:outside|inside|thick|top|leading|bottom|faint|thin|under)[- ]edge[ds]?\b|\bedge[ds]?\b(?!\s+of\b)"
            r"|\bnick(?:s|ed)?\b|\bfeather(?:s|ed)?\b|\bgloved?\b|\bsplice\b|\btickle[ds]?\b")
# The bowler's aim, not what happened: "Shami keeps it full in search of an edge".
_EDGE_AIM = _rx(r"\b(?:in (?:the )?search of|search(?:es|ing)? for|look(?:s|ing)? for|hunt(?:s|ing)? for|seek(?:s|ing)?|fishing for"
                r"|after) (?:an?|the) (?:outside |inside )?edge")
_BODY = _rx(r"\blbw\b|\bleg[- ]?byes?\b|\bon the (?:back |front )?(?:pad|pads|thigh|body|helmet|glove|gloves|shoulder|hip|ribs|arm|chest)\b"
            r"|\bhits? (?:him|the batter)\b|\bstruck (?:on|in|high)|\brapped\b|\bwears (?:it|one|that)\b|\bthud")

_AIR = _rx(r"\bin the air\b|\baerial\b|\bloft(?:s|ed)?\b|\bup and over\b|\bover (?:the )?(?:top|covers?|extra[- ]cover|point|mid[- ]?wicket"
           r"|square leg|fine leg|third man|mid[- ]?on|mid[- ]?off|long[- ]?on|long[- ]?off|bowler|keeper|infield|ropes?|boundary"
           r"|fielder|man|slips?|fence|cordon|his head|(?:short|wide|backward|deep|square|a leaping|the leaping)\b)"
           r"|\bskie[ds]\b|\bsky(?:ward|wards)?\b|\bhigh\b|\bchip(?:s|ped)?\b|\buppish|\bstands\b|\binto the (?:crowd|roof|tier)"
           r"|\bmaximum\b|\bcaught\b|\bcatch\b|\btop[- ]edge|\bballoon|\bpop(?:s|ped)? up|\blob(?:s|bed)?\b|\bhoist|\blaunch(?:es|ed)?\b"
           r"|\b(?:fails?|failed|couldn't|could not|didn't|did not|doesn't|does not|not) (?:to )?keep (?:it|that|this) down"
           r"|\bsteepler|\blooping\b|\bdoll(?:y|ied)\b|\bspoon(?:s|ed)?\b|\bclear(?:s|ed)? (?:the|a) (?:ropes?|boundary|fence|infield|in-field)")
_GROUND = _rx(r"\balong the ground|\bkeeps? (?:it |that |this )?down\b|\bkept (?:it |that |this )?down\b|\bon the (?:bounce|ground|floor|carpet)"
              r"|\brolls?\b|\brolling\b|\bbounces? (?:before|in front|over|short|once|twice)|\bskid(?:s|ded)? away|\bdrill(?:s|ed)?\b"
              r"|\bscuttl|\bsquirt|\btrickle|\bgrubber|\bbobbl")

# Where the ball went. Phrases about the delivery's line ("outside off", "down the leg side") are removed first, so
# what is left of "off"/"leg" is about the field.
_LINE_WORDS = _rx(r"outside (?:the )?off(?: stump)?|wide (?:of|outside) off|(?:on|around|at|angl(?:ed|ing) (?:into|in towards|towards|across)) (?:the )?(?:off|middle|leg)(?![- ]side)"
                  r"(?:[- ]and[- ](?:off|middle|leg))?(?: stumps?)?|\b(?:off|middle|leg)[- ]stump|down (?:the )?leg(?:[- ]side)?|outside leg"
                  r"|on (?:the |his )?pads|\bthe (?:off|leg) side (?:line|of the pitch)"
                  r"|\b(?:steps?|stepped|moves?|moved|shuffles?|shuffled|walks?|walked|backs? away|backed away|makes? room)\s+"
                  r"(?:across\s+)?(?:to|towards|outside)\s+(?:the\s+)?(?:off|leg)(?:[- ]side|[- ]stump)?")
_POSITION = _rx(
    r"\b(third[- ]man|backward point|extra[- ]cover|cover[- ]point|deep cover|sweeper cover|cover sweeper|covers?|point|gully|slips?"
    r"|mid[- ]?off|long[- ]?off|off[- ]side|fine[- ]leg|backward square(?: leg)?|deep square(?: leg)?|square[- ]leg|mid[- ]?wicket"
    r"|mid[- ]?on|long[- ]?on|leg[- ]side|on[- ]side|cow corner|leg gully|short leg|down the ground|straight (?:back|down|past)"
    r"|back (?:to|past|over) the bowler|past the bowler|over the bowler|the bowler's (?:head|feet|end|left|right)|sight[- ]?screen"
    r"|non-striker|wicket-?keeper|keeper|(?<=to )leg|(?<=towards )leg)\b")
_SIDE = [("off", _rx(r"third|point|cover|gully|slip|mid[- ]?off|long[- ]?off|off[- ]side")),
         ("leg", _rx(r"fine|square|wicket|mid[- ]?on|long[- ]?on|leg|on[- ]side|cow")),
         ("straight", _rx(r"ground|straight|bowler|sight|striker")),
         ("behind", _rx(r"keeper"))]


def _first(patterns: list[tuple[str, re.Pattern[str]]], text: str) -> tuple[str, int] | None:
    best = None
    for name, rx in patterns:
        m = rx.search(text)
        if m and (best is None or m.start() < best[1]):
            best = (name, m.start())
    return best


def length_of(text: str) -> str | None:
    hit = _first(_LENGTH, text)
    return hit[0] if hit else None


def shot_of(text: str) -> str | None:
    found = [(name, m.start()) for name, rx in _SHOTS if (m := rx.search(text))]
    specific = [f for f in found if f[0] not in _GENERIC]
    pick = specific or [f for f in found if f[0] == "slog"] or [f for f in found if f[0] == "defend"] or found
    return min(pick, key=lambda f: f[1])[0] if pick else None


def contact_of(text: str, shot: str | None) -> str | None:
    text = _EDGE_AIM.sub(" ", text)
    if _EDGE.search(_MISS.sub(" ", text)):
        return "edged"
    if _MISS.search(text):
        return "missed"
    if shot == "leave":
        return "left"
    if _BODY.search(text) and shot is None:
        return "body"
    return "hit" if shot else None


def in_air_of(text: str, outcome: str | None, wicket_type: str | None) -> bool | None:
    if outcome == "6" or wicket_type in ("caught", "caught and bowled"):
        return True
    if wicket_type in ("bowled", "lbw", "stumped"):
        return False
    if _AIR.search(text):
        return True
    if _GROUND.search(text):
        return False
    return None


def side_of(text: str) -> tuple[str | None, str | None]:
    """(side, the position named), for the first fielding position the text sends the ball to."""
    m = _POSITION.search(_LINE_WORDS.sub(" ", text))
    if not m:
        return None, None
    where = m.group(1).lower()
    for side, rx in _SIDE:
        if rx.search(where):
            return side, where
    return None, where


def labels(text: str, outcome: str | None = None, wicket_type: str | None = None) -> dict[str, Any]:
    """The labels one line of commentary supports; None where it doesn't say."""
    shot = shot_of(text)
    contact = contact_of(text, shot)
    side, where = side_of(text) if contact in ("hit", "edged") else (None, None)
    return {"length": length_of(text), "shot": shot, "contact": contact,
            "in_air": in_air_of(text, outcome, wicket_type) if contact in ("hit", "edged") or outcome == "6" else None,
            "side": side, "where": where}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", help="jsonl with id, text (or reference), and optionally outcome and wicket_type")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.rows).read_text(encoding="utf-8").splitlines() if x.strip()]
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            text = r.get("text") or r.get("reference") or ""
            f.write(json.dumps({"id": r["id"], **labels(text, r.get("outcome"), r.get("wicket_type"))}) + "\n")
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
