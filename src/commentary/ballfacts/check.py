"""Does a commentary line say anything the ball's record does not support?

The line is read phrase by phrase. Each phrase that makes a claim (a shot, contact, a place, a number of runs...) is
compared with the record and taken out. Whatever is left must be plain linking words from a fixed list, so a claim nobody
thought of is refused rather than waved through. This checks words against the record. It cannot tell whether the record
itself is right.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .record import CAUTIOUS, SIDE, SAY, BallRecord, Fact

SHOT = {
    "sweep": r"(?:slog[- ]|paddle[- ]|reverse[- ])?(?:sweep(?:s|ing)?|swept)|paddles?",
    "scoop": r"scoop(?:s|ed|ing)?|ramp(?:s|ed)?",
    "pull": r"pull(?:s|ed|ing)?|hook(?:s|ed|ing)?",
    "cut": r"(?:late |upper |square )?cut(?:s|ting)?|slash(?:es|ed|ing)?|slap(?:s|ped)?|chop(?:s|ped)?",
    "drive": r"driv(?:e|es|ing|en)|drove|punch(?:es|ed|ing)?|drill(?:s|ed)?",
    "flick": r"flick(?:s|ed|ing)?|clip(?:s|ped)?|glanc(?:e|es|ed)|tuck(?:s|ed)?|whip(?:s|ped)?|works?(?= (?:it|this|that)\b)|turns(?= (?:it|this|that)\b)",
    "push": r"push(?:es|ed|ing)?|nudg(?:e|es|ed|ing)|guid(?:e|es|ed|ing)|steer(?:s|ed)?|dab(?:s|bed)?|tap(?:s|ped)?|prod(?:s|ded)?|pok(?:e|es|ed)",
    "defend": r"defen(?:d|ds|ded|ding|ce|se|sive)|block(?:s|ed|ing)?|dead[- ]bat(?:s|ted)?|fend(?:s|ed)?|smother(?:s|ed)?|dig(?:s|ging)? (?:it |that |this )?out|dug (?:it |that |this )?out|digs",
    "slog": r"slog(?:s|ged|ging)?|launch(?:es|ed|ing)?|heav(?:e|es|ed)|hoick(?:s|ed)?"
            r"|blast(?:s|ed|ing)?|slam(?:s|med)?|bash(?:es|ed)?|swat(?:s|ted)?|muscl(?:es|ed)|crack(?:s|ed)?|whack(?:s|ed)?|wallop(?:s|ed)?|swip(?:es|ed)|crunch(?:es|ed)?|smack(?:s|ed)?|bludgeon(?:s|ed)?|tonk(?:s|ed)?",
}
FINER_SHOT = r"(?:late|upper|square)[ -]cut|(?:slog|paddle|reverse)[ -]sw"  # the record holds only the family: cut, sweep
SWING = r"swing(?:s|ing)?|swung"
LEAVE = (r"(?:leaves?|left|leaving) (?:it |that |this |the (?:ball|delivery) |that one |this one )?alone|(?:leaves?|leaving) (?:it|that|this)(?: one)?(?: go)?|lets? (?:it|that|this)(?: one)? (?:go|pass)"
         r"|no shot(?: offered| played)?|shoulders? arms|does not (?:offer|play) a shot")
EVADE = r"duck(?:s|ed|ing)?(?: under)?|sway(?:s|ed)?(?: out of the way)?|padded up|pads up|charg(?:es|ed|ing)(?: down the (?:pitch|track|ground))?|(?:comes|steps) down the (?:pitch|track)|on the (?:front|back) foot|(?:front|back) foot"
OBJ = r"(?:it|this|that|the (?:(?:\w+ ){0,3}?)(?:ball|delivery|one)|(?:this|that) (?:one|ball|delivery))"
TRY = (r"(?:tr(?:y|ies|ied|ying)|attempt(?:s|ed|ing)?|look(?:s|ed|ing)?|want(?:s|ed|ing)?|went|go(?:es|ing)?|aim(?:s|ed|ing)?|shap(?:es|ed|ing)|fail(?:s|ed)?|unable) "
       r"(?:to|for|at)(?: (?:a|an|the|play|play a|play the))?(?: big| full| attempted)?|attempted|missed|misses (?:the|a)|miss(?:es|ed) (?:out )?on (?:the|a)|(?:beaten|edge\w*) (?:on )?(?:the|a)|edged|(?:edge|nick) (?:on|from|off) (?:the|a)")

PLACE = {  # longest first; value is the record's name for the place
    "backward point": r"backward point", "cover point": r"cover[- ]point", "extra cover": r"extra[- ]covers?", "third man": r"third[- ]man|deep third|short third",
    "mid-off": r"mid[- ]?off", "long-off": r"long[- ]?off", "mid-on": r"mid[- ]?on", "long-on": r"long[- ]?on", "midwicket": r"mid[- ]?wicket|cow corner",
    "backward square leg": r"backward square(?: leg)?", "square leg": r"square[- ]leg|deep square", "fine leg": r"fine[- ]leg|long leg", "short leg": r"short[- ]leg",
    "gully": r"gully", "slip": r"(?:first |second |third )?slips?|the cordon", "point": r"point", "cover": r"covers?",
    "straight": r"(?:straight )?down the ground|straight back(?: (?:to|past|over) the bowler)?|back (?:to|past|over) the bowler|straight down|past the bowler|straight",
    "off side": r"off[- ]?side", "leg side": r"leg[- ]?side|on[- ]?side|(?<=to )leg", "behind": r"behind(?: the wicket| square| the stumps)?|past the keeper|to the keeper",
}
FINER = {"cover point": "point", "backward point": "point", "extra cover": "cover", "backward square leg": "square leg"}
STRAIGHTISH = ("straight", "long-off", "long-on", "mid-off", "mid-on")

HEDGE = re.compile(r"\b(?:look(?:s|ed) (?:like|to be|as if|as though)|(?:seem|appear)(?:s|ed)?(?: to)?|perhaps|maybe|possibly|probably|(?:may|might|could) (?:well )?(?:have|be)(?: been)?)\b")
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
N = r"(?:\d+|one|two|three|four|five|six|seven)"

CROWD = (r"crowds?|fans?|spectators?|stands|roars?|roaring|erupts?|erupted|applau\w+|cheer\w*|celebrat\w*|on (?:its|their) feet|delight\w*|frustrat\w*|nerv\w+|confiden\w+|pressure|anxi\w+"
         r"|reliev\w*|relief|angr\w+|furious\w*|happy|happily|disappoint\w*|pain|joy\w*|despair\w*|worr\w+|patien\w+|calm\w*|compos\w+|aggressi\w+|desperat\w+|stunned|shock\w*|tense\w*|tension"
         r"|drama\w*|momentum|intent|restless|electric|frenzy|thrill\w*|freely|determin\w+|comfortabl\w+|wild\w*|chaos|unfortunat\w*|trouble\w*|struggl\w+")
MATCH = (r"(?:to )?end(?:s|ing)? (?:of )?(?:the )?(?:over|innings|partnership|spell)|innings|partnership|fift(?:y|ies)|half[- ]century|centur(?:y|ies)|milestones?|off the mark|maiden(?: over)?|hat[- ]?trick"
         r"|targets?|need(?:s|ed)?(?: to)?|requir\w+|victory|w[io]ns?(?: the)?(?: match| game)?|chas(?:e|es|ing)|run[- ]rate|back[- ]to[- ]back|in a row|consecutive|successive|first|last|early|powerplay|tight over|mix[- ]?up"
         r"|breakthrough|crucial|vital|key|important|another|yet another|again|once more|just what|spell|reach(?:es)? (?:his|her|their)|brings? up|holding|contain\w*")
SKILL = (r"swing(?:s|ing)? (?:it )?(?:away|in|late|back|both ways)|(?:in|out|re)[- ]?swing\w*|seam\w*|spin(?:s|ning|ner)?|turn(?:s|ing)?|googl\w+|(?:off|leg)[- ](?:cutter|break|spin)|cutters?|bounc(?:e|es|ing)|nip\w*"
         r"|drift\w*|revers\w+|variation|slower (?:ball|one|delivery)|slow(?:er|ly)?|knuckle ?ball|carrom ball|arm ball|flight(?:ed|s)?|deviat\w+|late movement|movement|skid\w*|keeps low")
PACE = r"quick(?:er)?(?! (?:single|run|two|three|couple))|fast(?:er)?|pac(?:e|y)|rapid|express|searing|scorch\w+|hurr(?:y|ies|ied)|zips?|rockets?|thunderbolt|fires|sharp(?! single)"
COLOURS = ("strict", "boundaries")
FORCE_VERB = (r"(?:smash|thrash|crunch|launch|bash)(?:es|ed|ing)?|(?:thump|hammer|crack|blast|belt|pound|whack|wallop|smack|bludgeon|tonk)(?:s|ed|ing)?"
              r"|club(?:s|bed|bing)?|slam(?:s|med|ming)?|muscl(?:es?|ed|ing)")
TIMING = r"beautifully|perfectly|sweetly|crisp(?:ly)?|cleanly|nicely|powerful(?:ly)?|firmly"
FORCE = (rf"{FORCE_VERB}|sw(?:ings?|inging|ung) (?:very |really |so )?hard|(?:(?:{TIMING}|well)[ -])?(?:timed|times (?:it|that)|timing)|{TIMING}|middle[sd] (?:it|that)|(?:out )?of the middle(?: of the bat)?"
         r"|sweet spot|(?:out )?of the screws|clean(?= (?:hit|strike|contact|connection))|(?:with )?(?:full |real |great |raw |brute )?power|hard(?! (?:length|luck|chance|to\b))")
QUALITY = (r"(?:smash|thrash|crunch)(?:es|ed|ing)?|(?:club|thump|hammer|crack|blast|belt|pound)(?:s|bed|ed|ing)?|"
           r"(?:beautifully|perfectly|sweetly|crisp(?:ly)?|cleanly|nicely|powerful(?:ly)?|expertly|hard|well)?[ -]?(?:timed|times (?:it|the|that)|timing)|middle[sd]? (?:it|that)|(?:out )?of the middle(?: of the bat)?"
           r"|middle of (?:the|his|her) bat|sweet spot|(?:out )?of the screws|beautifully|perfectly|sweetly|crisp(?:ly)?|cleanly|clean|nicely|powerful(?:ly)?|expertly|(?<!running )hard|firmly|with power|well[- ]placed|precis\w+|mistim\w+|gently|solidly(?! defen)")
FIELD = (r"fielders?|fieldsm[ae]n|fielding|infield|field|div(?:e|es|ing)|misfield\w*|fumbl\w+|(?:brilliant |good |great |diving )?stop(?:s|ped)?|sav(?:e|es|ed|ing)|(?:wild |direct )?throw(?:s|n)?|direct hit|(?:wicket[- ]?)?keepers?"
         r"|safe hands|cuts? (?:it |that )?off|pick(?:s|ed) (?:it )?up|return(?:s|ed)?|relay|rope[- ]?side|effort|gloves?|hands|catcher|deflect\w*|ricochet\w*")
AIR = r"loft(?:s|ed|ing)?|in the air|aerial|high|sk(?:y|ies|ied)|chip(?:s|ped)?|lob(?:s|bed)?|along the ground|into the ground|on the bounce|sails?|sailing|soar\w*|fl(?:ies|ying)|airborne"
FAR = r"(?:second|top|upper) tier|into the (?:stands|crowd|night|roof)|out of the (?:ground|park|stadium)|met(?:re|er)s?|yards?|roof"
NEAR = r"appeal\w*|shout|review\w*|drs|third umpire|drop(?:s|ped)|chances?|surviv\w+|reprieve|nearly|almost|just (?:past|over|wide of)|narrowly|safely(?: home)?|not out|intact|(?:miss|beat)(?:es|ed|s)? (?:the |his |her )?(?:\w+ )?stumps?|lucky|escap\w+"
STUMP = r"(?:off|middle|leg)[- ]stump|cartwheel\w*|through the gate|gate|bails|shatter\w*|rattl\w+|(?:hits?|into|onto|on to) (?:the )?(?:top of )?(?:the )?(?:off |middle |leg )?stumps?|chops? (?:it )?on(?:to)?"
NOT_THE_BOWLERS = ("run out", "retired hurt", "retired out", "obstructing the field", "timed out")
OUT_WORD = r"out|gone|caught|bowled|stumped|lbw|leg before(?: wicket)?|run out|dismissed|departs?|has to go|walks? (?:back|off)|castled|trapped(?: in front)?|plumb|sent packing|removed"

NEUTRAL = set("""a an the and but or as at by for from in into of off on onto over to up with without after before while when where that this it its is are was were be been being has have had do does did
he she him her his they them their there here then so now all no not one ones just only also too very still out away through past towards toward down back round around between
ball balls delivery deliveries bowl bowls bowled bowler batter batters batsman batsmen batting side bat pitch crease wicket shot stroke play plays played playing face faces facing faced
go goes going went gone get gets getting got give gives given giving take takes taking taken make makes making made come comes coming came run runs running ran see sees put puts bring brings move moves send sends sending sent
manage manages managed find finds finding collect collects pick picks add adds added adding total score scored scoring tally board number result results resulting give gives given call called calls signal signals signalled umpire
deliver delivers delivered bowling follow follows followed followup end other partner strike striker non-striker completed complete completes completing off
oh well what great good lovely superb brilliant excellent fine nice fantastic magnificent glorious absolutely simply really simple neat clever terrific wonderful big huge massive mighty effort
sneak sneaks squeeze squeezes scamper scampers scramble scrambles jog jogs hustle quick easy more solid solidly some setting set means finally somehow stay stays completely chooses choose falls fall dismissal dismissing packing send wickets finds unable keep keeping kept everyone everybody extra extras additional total sundries towards
race races racing roll rolls rolling reach reaches reaching trickle trickles all way tried trying try tries attempt attempts attempted attempting offer offers offered look looks looked like seem seems seemed appear appears appeared perhaps maybe possibly probably
umpire's free next first-class under who which against team teams hmm nothing something thing opponents happens bowling's as if though will would could can meet meets met end's concede concedes conceded gather gathers advantage hard
""".split()) - {"another", "wicket", "bowled", "extra", "extras", "effort", "gone", "out"}
CAPS_OK = {"FOUR", "SIX", "OUT", "LBW", "WICKET", "WIDE", "BOWLED", "CAUGHT", "EDGED", "I", "RUN", "STUMPED"}
NAME = {"batter": "zbatter", "bowler": "zbowler", "ns": "zpartner", "out": "zpartner", "bat": "zbatside", "bowl": "zbowlside", "amb": "zsomeone"}


@dataclass(frozen=True)
class Problem:
    kind: str
    words: str
    why: str


PARTICLES = {"du", "de", "da", "di", "van", "von", "der", "den", "ten", "ter", "la", "le", "el", "al", "ul", "ur"}


def _surname(n: Optional[str]) -> Optional[str]:
    """Du Plessis, van der Dussen, Shamsi."""
    if not n or not n.split():
        return None
    words = n.split()
    i = len(words) - 1
    while i > 0 and words[i - 1].lower() in PARTICLES and not words[i - 1].isupper():  # "DA Warner": initials
        i -= 1
    return " ".join(words[i:])


def _names(r: BallRecord, text: str) -> tuple[str, list[Problem]]:
    """Swap the names in the record for tokens; report any other name."""
    s = r.scoring
    people = {"batter": s.batter, "bowler": s.bowler, "ns": s.non_striker}
    if s.dismissed and s.dismissed not in (s.batter, s.non_striker):
        people["out"] = s.dismissed
    subs: list[tuple[str, str]] = [(n, NAME[k]) for k, n in people.items() if n]
    last: dict[str, list[str]] = {}
    for k, n in people.items():
        if n:
            last.setdefault(_surname(n), []).append(NAME[k])
    subs += [(n, t[0] if len(set(t)) == 1 else NAME["amb"]) for n, t in last.items()]
    subs += [(n, NAME[k]) for k, n in (("bat", s.batting_team), ("bowl", s.bowling_team)) if n]
    for name, token in sorted(subs, key=lambda x: -len(x[0])):
        if name.lower() in ("short", "long", "good", "full"):  # a surname that is also a cricket word
            text = re.sub(rf"\b{name}\b(?!\s+(?:ball|delivery|one|length|leg|on|off|and at)\b|-)", token, text)
        else:
            first = f"(?i:{name[0]})" if name.split()[0].lower() in PARTICLES else re.escape(name[0])  # "Du Plessis" opens a sentence
            text = re.sub(rf"(?<!\w){first}{re.escape(name[1:])}(?:['’]s)?(?!\w)", token, text)
    parts = {p for n in people.values() if n for p in n.split()} | {p for n in (s.batting_team, s.bowling_team) if n for p in n.split()}
    for p in sorted(parts, key=len, reverse=True):  # "Afzal" in "Afzal Khan", "de" in "de Kock"
        part = re.escape(p) if len(p) > 3 else f"(?i:{re.escape(p)})"
        text = re.sub(rf"(?<![\w/]){part}(?= (?:z(?:batter|bowler|partner|someone|batside|bowlside)|[A-Z]))", " ", text)
    bad = []
    for m in re.finditer(r"[A-Z][\w'’-]*", text):
        w, before = m.group(), text[: m.start()].rstrip()
        if w in CAPS_OK or not before or before[-1] in ".!?:\"“":
            continue
        if w.lower() not in ("no-ball", "wide", "lbw"):
            bad.append(Problem("names", w, "not a name in the record"))
    return text, bad


class _Reader:
    def __init__(self, r: BallRecord, text: str, colour: str = "strict"):
        self.r, self.s, self.colour = r, r.scoring, colour
        self.problems: list[Problem] = []
        text, bad = _names(r, text)
        self.problems += bad
        text = re.sub(r"\s+", " ", text.replace("’", "'").replace("—", ", ").replace("–", ", "))
        text = re.sub(r"\b(does|did|is|was|do|has|could|can)n't\b", r"\1 not", text, flags=re.I)
        self.full = self.t = text.lower()
        self.hedges = [m.span() for m in HEDGE.finditer(self.full)]
        self.said: set[str] = set()

    def add(self, kind: str, words: str, why: str) -> None:
        self.problems.append(Problem(kind, words.strip(), why))

    def hedged(self, at: int) -> bool:
        """A hedge up to six words earlier in the same clause covers the claim."""
        for a, b in self.hedges:
            gap = self.full[b:at]
            if b <= at and not re.search(r"[.!?;,]", gap) and len(gap.split()) <= 6:
                return True
        return False

    def take(self, pattern: str, act: Callable[[re.Match], None], keep: bool = False) -> None:
        """Read every match of `pattern`, then blank it (same length, so positions stay true)."""
        for m in re.finditer(rf"(?<![\w-])(?:{pattern})(?![\w-])", self.t):
            act(m)
            if not keep:
                self.t = self.t[: m.start()] + "\x00" * (m.end() - m.start()) + self.t[m.end():]

    def need(self, fact: Fact, ok: bool, m: re.Match, kind: str, what: str) -> bool:
        if not (fact.known and ok):
            self.add(kind, m.group(), f"{what} is not in the record" if not fact.known else f"the record says {fact.value}")
            return False
        if fact.status == CAUTIOUS and not self.hedged(m.start()):
            self.add("hedge", m.group(), f"{what} may only be said cautiously")
            return False
        return True

    def never(self, kind: str, why: str) -> Callable[[re.Match], None]:
        return lambda m: self.add(kind, m.group(), why)

    # --- the claims

    def run(self) -> list[Problem]:
        r, s = self.r, self.s
        wicket = s.outcome == "wicket"
        self.take(r"(?:short|full|good|wide|quick|slow) of (?:his|her|the) (?:ground|crease)", lambda m: None if s.wicket_type in ("run out", "stumped") else self.add("wicket", m.group(), "nobody was short of the crease"))
        self._score_line()
        self._speed()
        self.take(r"swing (?:for|to|in favou?r of|towards) (?:the )?(?:zbatside|zbowlside|team|side|match|game)", self.never("match", "the match situation is not in the record"))
        self.take(CROWD, self.never("crowd", "crowd, feelings and mood are not observed"))
        if self.colour == "boundaries" and self._hit_to_the_rope():
            self._force()
        self._extras()
        self._contact()
        self._shot()
        self._line()
        self.take(FAR, self.never("air", "where or how far it went is not measured"))
        self._direction()
        self._length()
        self.take(STUMP, lambda m: self.add("wicket", m.group(), "how the stumps were hit is not in the record"))
        self._wicket(wicket)
        self._runs()
        self.take(MATCH, self.never("match", "earlier balls and the match situation are not in the record"))
        self.take(FIELD, lambda m: None if (s.overthrows and re.fullmatch(r"throws?", m.group())) else self.add("fielding", m.group(), "fielding is not observed"))
        self.take(QUALITY, self.never("quality", "how well it was struck is not measured"))
        self.take(SKILL, self.never("variation", "movement and variation are not in the record"))
        self.take(AIR, lambda m: None if s.outcome == "6" and s.boundary is not False else self.add("air", m.group(), "in the air or along the ground is not observed"))
        self._roles()
        self._required()
        self._leftover()
        return list(dict.fromkeys(self.problems))

    def _hit_to_the_rope(self) -> bool:
        """A four or six off the bat that nothing in the record calls an edge."""
        s, act = self.s, self.r.actual
        off_bat = not s.extras and s.runs_bat in (None, s.total) and self.r.contact.says("bat") and self.r.contact.status == SAY
        return s.outcome in ("4", "6") and s.boundary is not False and not s.overthrows and off_bat and not (act.known and act.value != "hit")

    def _force(self) -> None:
        """How hard or how well it was struck: let through as colour. Not when it is denied, and not about the bowling."""
        def colour(m: re.Match) -> bool:
            clause = re.split(r"[.!?;,]|\band\b", self.full[: m.start()])[-1]
            return not re.search(r"\b(?:not|never|without|no|fail\w*|hardly|barely|bowl(?:s|ed|ing)?|deliver(?:s|ed|ing)?)\b", clause)

        for m in re.finditer(rf"(?<![\w-])(?:{FORCE})(?![\w-])", self.t):
            if colour(m):
                self.t = self.t[: m.start()] + "\x00" * (m.end() - m.start()) + self.t[m.end():]

    def _score_line(self) -> None:
        s = self.s
        a, w = map(int, s.score.split("/"))
        after = (a + s.total, w + (s.outcome == "wicket"))

        def score(m: re.Match) -> None:
            got = tuple(int(x) for x in re.findall(r"\d+", m.group()))
            if got not in ((a, w), after):
                self.add("runs", m.group(), f"the score is {a}/{w} before and {after[0]}/{after[1]} after")
            elif got == (a, w) and got != after and re.search(r"(?:move|moves|now|up|take|takes|goes?|reach\w*) (?:\w+ )?(?:on )?to\s*$", self.t[: m.start()]):
                self.add("runs", m.group(), "that was the score before the ball")

        self.take(r"\d+(?:/| for )\d+", score)

    def _speed(self) -> None:
        v = self.s.speed_kmh

        def speed(m: re.Match) -> None:
            k = float(re.match(r"[\d.]+", m.group()).group()) * (1.609 if "mph" in m.group() or "mile" in m.group() else 1.0)
            if v is None or abs(k - v) > 1.0:
                self.add("speed", m.group(), "no speed in the record" if v is None else f"the record says {v:g} km/h")

        self.take(r"\d+(?:\.\d+)? ?(?:km/?h|kph|kmph|mph|clicks|kilomet(?:re|er)s(?: per hour| an hour)?|miles an hour)", speed)
        self.take(PACE, lambda m: None if (v or 0) >= 135 and m.group() not in ("rapid", "express") else self.add("speed", m.group(), "no speed in the record supports it"))

    def _extras(self) -> None:
        s = self.s

        def extra(kind: str, label: str) -> Callable[[re.Match], None]:
            def f(m: re.Match) -> None:
                self.said.add(kind)
                have = s.extra(kind) or (s.extras is None and s.outcome == {"wides": "wide", "noballs": "no-ball"}.get(kind))
                if not have:
                    self.add("extras", m.group(), f"no {label} in the record")
                elif s.inferred and not self.hedged(m.start()):
                    self.add("hedge", m.group(), f"the board only suggests a {label}")
                n = re.match(rf"({N})\b", m.group())
                if n and have and (NUM.get(n.group(1)) or int(n.group(1)) if n.group(1).isdigit() or n.group(1) in NUM else 0) != s.extra(kind):
                    self.add("runs", m.group(), f"the record says {s.extra(kind)}")
            return f

        self.take(r"free hit(?: to (?:follow|come))?", lambda m: None if s.free_hit else self.add("extras", m.group(), "a free hit is not in the record"))
        self.take(r"(?:for height|overstep\w*|front foot no[- ]?ball)", self.never("extras", "the reason for the no-ball is not in the record"))
        self.take(rf"(?:(?:{N}|a|a single) )?leg[- ]?byes?", extra("legbyes", "leg bye"))
        self.take(rf"(?:(?:{N}|a|a single) )?byes?", extra("byes", "bye"))
        self.take(r"no[- ]ball", extra("noballs", "no-ball"))
        self.take(r"wide(?= (?:outside|down|of))", lambda m: None if s.outcome == "wide" or self.r.line.value == "wide outside off" else self.add("line", m.group(), "line is not in the record"))
        self.take(r"wides?", extra("wides", "wide"))
        self.take(r"overthrows?", lambda m: None if s.overthrows else self.add("extras", m.group(), "no overthrows in the record"))

        def generic(m: re.Match) -> None:
            if not (s.extras or s.outcome in ("wide", "no-ball")):
                self.add("extras", m.group(), "no extras in the record")
            elif re.search(r"\bone\b", m.group()) and s.total != 1 or re.search(r"\ban\b", m.group()) and s.total > 1:
                self.add("runs", m.group(), f"the ball added {s.total}")

        self.take(r"(?:just )?(?:the )?(?:(?:one|an) )?extras?(?: runs?)?(?! cover)", generic)

    def _contact(self) -> None:
        r, s = self.r, self.s
        con, act = r.contact, r.actual
        offered = r.attempted.known and r.attempted.value != "leave"

        def leave(m: re.Match) -> None:
            self.said.add("left")
            self.need(act, act.value == "left", m, "shot" if not act.known else "contact", "leaving the ball")

        def body(m: re.Match) -> None:
            self.said.add("body")
            if self.need(act, act.value == "body", m, "contact", "a hit on the body") and re.search(r"helmet|shoulder|thigh|ribs|chest|arm|glove|knee", m.group()):
                self.add("contact", m.group(), "which part was hit is not in the record")
            if "pad" in m.group() and act.value == "body" and s.wicket_type != "lbw":
                self.add("contact", m.group(), "the record says body, not pad")

        def none(m: re.Match) -> None:
            self.said.add("missed")
            self.need(con, con.value == "none", m, "contact", "a miss")

        def miss(m: re.Match) -> None:
            self.said.add("missed")
            if self.need(con, con.value == "none", m, "contact", "a miss") and not (offered or act.value == "missed"):
                self.add("contact", m.group(), "no stroke is in the record, so it was not a miss")

        def edge(m: re.Match) -> None:
            before = self.t[max(0, m.start() - 12): m.start()]
            if re.search(r"\bno (?:\w+ )?$|\bnot $|\bwithout (?:a |an )?$", before):
                if not (con.known and (con.value == "none" or act.value == "hit")):
                    self.add("contact", m.group(), "whether there was an edge is not in the record")
                return
            self.said.add("edged")
            if self.need(act, act.value == "edged", m, "contact", "an edge") and re.match(r"thick|thin|faint|inside|outside|top|bottom|leading|healthy|fine", m.group()):
                self.add("contact", m.group(), "what kind of edge is not in the record")

        def hit(m: re.Match) -> None:
            self.said.add("hit")
            if not self.need(con, con.value == "bat", m, "contact", "contact"):
                return
            if act.known and act.value == "edged" and "edged" not in self.said:
                self.add("contact", m.group(), "the record says edged")

        self.take(r"plays? (?:the |a |that |this )?(?:(?:good |full |short )(?:length )?)?(?:shot|stroke|ball|delivery|bouncer|yorker)|(?:keeps?|kept) (?:it|that|the ball) (?:down|out)", lambda m: self.need(con, con.value == "bat", m, "contact", "contact") and None)
        for m in re.finditer(r"\b(leaves?|left|leaving) (?:the|that|this) (?:[\w-]+ ){1,3}?(?:ball|delivery|one) (alone)\b", self.t):  # keep the words between: they may name a length
            leave(m)
            for g in (1, 2):
                self.t = self.t[: m.start(g)] + "\x00" * (m.end(g) - m.start(g)) + self.t[m.end(g):]
        self.take(LEAVE, leave)
        self.take(r"(?:is |was |gets? )?(?:hit|struck|rapped|wears (?:it|that|one)) (?:on|in|flush on) the (?:\w+ )?\w+|(?:hits?|strikes?|thuds? into) (?:him|her|the (?:pads?|body|batter))|off (?:the |his |her )?(?:pads?|body|thigh|legs)", body)
        self.take(r"(?:thick |thin |faint |inside |outside |top |bottom |leading |healthy |fine )?(?:edge[sd]?|edging|nick(?:s|ed)?|snick(?:s|ed)?|feather(?:s|ed)?|tickle[sd]?)", edge)
        self.take(r"no (?:contact|connection|bat)(?: (?:on|with|there|from))?(?: (?:it|that|this|the ball|the bat))?|(?:does|did) not (?:make (?:any )?contact|connect|get (?:any |a )?bat(?: (?:on|to) (?:it|that))?|touch it)|without (?:making )?contact|fails? to (?:connect|make contact)", none)
        self.take(r"miss(?:es|ed|ing)?(?= (?:the|his|her|a) (?:\w+ )?stumps?)|misses out", self.never("wicket", "a near miss is not in the record"))
        self.take(r"beat(?:s|en)?(?= (?:mid|cover|point|the (?:field|div|infield|keeper|man|\w+ field)))", self.never("fielding", "fielding is not observed"))
        self.take(r"(?:beat(?:s|en)?|goes past|past|beats) (?:the |his |her )?(?:outside |inside )?(?:bat|edge)|beat(?:en|s)?|(?:plays? and )?miss(?:es|ed|ing)?", miss)
        self.take(r"(?:gets?|got|getting|puts?) (?:the |some |a )?bat (?:on|to)(?: it| that| the ball)?|(?:makes?|made|making|good) (?:clean |good |solid )?contact|connect(?:s|ed|ing)?|hit(?:s|ting)?|(?:is |was )?struck|off the bat"
                  r"|meets? (?:it|the ball)|find(?:s|ing)? the (?:boundary|fence|rope|gap)|send(?:s|ing)? (?:it|the ball|that)|sent (?:it|the ball)|clear(?:s|ed|ing)? the (?:rope|ropes|boundary|fence)|into the gap|finds? (?:a |the )?gaps?"
                  rf"|strikes? {OBJ}|put(?:s)? it away|dispatch\w*|deposit\w*|collect(?:s|ed)?(?= (?:it|a boundary|four|six))", hit)

    def _shot(self) -> None:
        r = self.r
        att, act, con = r.attempted, r.actual, r.contact

        def shot(family: str) -> Callable[[re.Match], None]:
            def f(m: re.Match) -> None:
                before, after = self.full[: m.start()], self.full[m.end():]
                self.said.add("shot")
                if family == "leave":
                    return
                ok = self.need(att, att.value == family, m, "shot", "the shot")
                if not ok:
                    return
                self.said.add("attempted")
                if re.match(FINER_SHOT, m.group()):
                    self.add("shot", m.group(), f"the record says only {family}")
                trying = re.search(rf"\b(?:{TRY})\s$", before) or self.hedged(m.start()) and not re.match(rf"\s?{OBJ}\b", after)
                done = act.value == "hit" and act.known or not act.known and con.known and con.value == "bat"
                if trying or done:
                    return
                if not act.known:
                    self.add("contact", m.group(), "say he went for it: whether he hit it is not in the record")
                elif act.value in ("edged", "missed", "body", "no contact"):
                    # "drives and misses" is fine; "drives it" and a bare "drives" are not
                    clause = re.split(r"[.!?]", after)[0]
                    word = {"edged": r"edge|nick|snick", "missed": r"miss|beat|no contact|not make contact|not connect", "no contact": r"miss|beat|no contact|not make contact|not connect", "body": r"hit on|struck|wears|off the"}[act.value]
                    if re.match(rf"\s?{OBJ}\b", after) or not re.search(word, clause):
                        self.add("contact", m.group(), f"the shot was tried but the record says {act.value}")
            return f

        for family in ("sweep", "scoop", "pull", "cut", "drive", "flick", "push", "defend", "slog"):
            self.take(rf"(?:{SHOT[family]})(?! (?:short|the innings))(?: shot| stroke)?", shot(family))
        ball_swing = r"swing(?:s|ing)? (?:it )?(?:away|in|late|back|both)"
        self.take(ball_swing, self.never("variation", "movement is not in the record"))
        self.take(SWING, lambda m: None if att.says("drive", "cut", "pull", "sweep", "flick", "slog", "scoop") and att.status == SAY else self.add("shot", m.group(), "a swing of the bat is not in the record"))
        self.take(EVADE, self.never("shot", "footwork and evasive movement are not observed"))

    def _direction(self) -> None:
        way, s = self.r.direction, self.s

        def place(name: str) -> Callable[[re.Match], None]:
            def f(m: re.Match) -> None:
                have = way.value
                ok = have == name or name == SIDE.get(have) or FINER.get(have) == name or (name == "straight" and have in STRAIGHTISH)
                if re.search(r"\b(?:deep|short|silly|wide)\s$", self.t[: m.start()]):
                    ok = False
                self.need(way, ok, m, "direction", "where it went")
                if re.search(r"\bover (?:the )?$", self.t[: m.start()]) and s.outcome != "6":
                    self.add("air", "over " + m.group(), "in the air is not observed")
            return f

        for name, pattern in PLACE.items():
            if name == "leg side":
                pattern += r"|(?<=down )leg"
            guard = r"(?! in front)"
            if name in ("straight",):
                guard = r"(?! (?:away|to the boundary))"
            self.take(rf"(?:{pattern}){guard}", place(name))
        self.take(r"(?:in front of |behind )?square", self.never("direction", "where it went is not in the record"))

    def _length(self) -> None:
        r = self.r
        n = r.length

        def length(name: str) -> Callable[[re.Match], None]:
            wide = {"full": ("full", "yorker"), "short": ("short", "bouncer")}
            return lambda m: self.need(n, n.value in wide.get(name, (name,)), m, "length", "length") and None

        self.take(r"overpitched|half[- ]volley|full[- ]toss|back of a length|short of a (?:good )?length|in the slot|pitched up|tossed up", self.never("length", "finer than the record's length"))
        self.take(r"yorkers?", length("yorker"))
        self.take(r"bouncers?", length("bouncer"))
        self.take(r"(?:on a |a )?good[- ]length", length("good"))
        self.take(r"full(?:er)?(?: length)?", length("full"))
        self.take(r"short(?:er)?(?:[- ]pitched| length)?", length("short"))
        self.take(r"length", length("good"))

    def _line(self) -> None:
        ln = self.r.line
        for v in ("wide outside off", "outside off", "off stump", "leg stump", "middle stump", "down leg", "down the leg", "outside leg"):
            name = {"middle stump": "middle", "down the leg": "down leg"}.get(v, v)
            self.take(rf"(?:on |around |just |down )?(?:the )?{v}(?: stump| side)?", lambda m, name=name: self.need(ln, ln.value == name or (name, ln.value) == ("outside off", "wide outside off"), m, "line", "line") and None)
        for v, name in ((r"on (?:the )?middle(?: and leg)?|middle(?= (?:ball|delivery|one)\b)", "middle"), (r"on (?:the )?leg", "leg stump")):
            self.take(v, lambda m, name=name: self.need(ln, ln.value == name and "and leg" not in m.group(), m, "line", "line") and None)
        self.take(r"on the stumps|at the stumps", self.never("line", "line is not in the record"))

    def _wicket(self, wicket: bool) -> None:
        s, t = self.s, s_type(self.s.wicket_type)
        victim = NAME["batter"] if not s.dismissed or s.dismissed == s.batter else NAME["ns"]
        self.take(r"well bowled|good bowling", lambda m: None)
        self.take(NEAR, self.never("wicket", "appeals, reviews, chances and near misses are not in the record"))
        text = self.full
        if wicket:
            if s.wicket_type == "run out" and not s.dismissed:
                victim = "nobody known"
            for who in (NAME["batter"], NAME["ns"], NAME["bowler"], "non-striker"):
                for m in re.finditer(rf"\b{who}\b,?(?: the non-striker,)?(?: (?:is|was|has been|gets|then|also|are|will be))* (?:{OUT_WORD})\b(?! by {who})", text):
                    if (NAME["ns"] if who == "non-striker" else who) != victim:
                        self.add("wicket", m.group(), "the wrong player is out")

        def kind(name: str) -> Callable[[re.Match], None]:
            def f(m: re.Match) -> None:
                self.said.add("wicket")
                if not wicket:
                    self.add("wicket", m.group(), "no wicket fell")
                elif s.wicket_type is None:
                    self.add("wicket", m.group(), "how the wicket fell is not in the record")
                elif name not in t:
                    self.add("wicket", m.group(), f"the record says {s.wicket_type}")
            return f

        if s.wicket_type in NOT_THE_BOWLERS:
            who = rf"(?:the bowler|{NAME['bowler']})"
            for m in re.finditer(rf"wicket (?:for|to|goes to) {who}|{who} (?:then |also |finally |just )?(?:strikes|has|gets|got|claims|takes|took|picks up|removes|dismisses|bags|earns|grabs|manages to (?:get|dismiss|remove))\b", text):
                self.add("wicket", m.group(), f"a {s.wicket_type} is not the bowler's wicket")

        self.take(r"caught (?:behind|and bowled|at|in|by|on)", lambda m: kind("caught and bowled" if "bowled" in m.group() else "caught")(m) or
                  (self.add("wicket", m.group(), "who took the catch, and where, is not in the record") if re.search(r"behind|by|\bin\b", m.group()) else None))
        self.take(r"run out by(?! (?:a|an|the|some|half) )", self.never("fielding", "who ran the batter out is not in the record"))
        self.take(r"run[- ]outs?", kind("run out"))
        self.take(r"caught|catch(?:es)?|holes? out", kind("caught"))
        self.take(r"at the (?:non-striker's|striker's|bowler's|batter's|other|keeper's) end|zpartner's end", lambda m: self.add("wicket", m.group(), "which end the run-out was at is not in the record") if wicket else None)
        def clean(m: re.Match) -> None:
            kind("bowled")(m)
            if self.r.contact.says("bat"):
                self.add("wicket", m.group(), "the record says the bat touched it")

        self.take(r"clean(?:ed)? (?:bowled|up)", clean)
        self.take(r"castled|timber", kind("bowled"))
        self.take(r"bowled(?! by)", lambda m: None if not wicket and re.search(r"(?:ball|delivery|over) (?:is |was )?$", self.t[: m.start()]) else kind("bowled")(m))
        self.take(r"bowled(?= by)", kind("bowled"))
        self.take(r"stumped|stumping", kind("stumped"))
        self.take(r"lbw|leg before(?: wicket)?|trapped(?: in front)?|plumb", kind("lbw"))
        self.take(r"(?:squeez|ek|dig|smuggl|work)\w* out(?= )", lambda m: None)
        self.take(rf"{OUT_WORD}|has (?:his|her|a|the) (?:man|wicket)|(?:a |the |that is a |that's a )?wicket(?! to wicket)|heads? back|(?:the )?pavilion|taken(?= [.!]|[.!])|(?<=and )taken(?! by)|(?<=zbowler )strikes",
                  lambda m: self.said.add("wicket") if wicket or re.search(r"(?:it|them|that) $", self.t[: m.start()]) and m.group() == "out" else self.add("wicket", m.group(), "no wicket fell"))

    def _runs(self) -> None:
        s = self.s
        total, bat = s.total, s.runs_bat
        boundary = s.boundary is True or (s.boundary is None and s.outcome in ("4", "6"))
        ok = {total} | ({bat} if bat else set()) | ({s.runs_with_wicket} if s.outcome == "wicket" else set())
        if s.outcome in ("wide", "no-ball") and total == 1:
            ok.add(1)

        def count(m: re.Match) -> None:
            g = m.group()
            n = next((NUM.get(w, int(w) if w.isdigit() else None) for w in re.findall(r"\w+", g) if w in NUM or w.isdigit()), None)
            if n is None:
                n = 1 if re.search(r"single|\brun\b(?!s)", g) and not re.search(r"\b(?:no|not|without|zero|dot)", g) else 2 if re.search(r"couple|double|brace", g) else 0
            self.said.add("runs")
            if n not in ok:
                self.add("runs", g, f"the record says {total}")
            if n in (4, 6) and "in all" not in g and not re.search(r"run|bye", g) and not boundary and not s.overthrows:
                self.add("runs", g, "not a boundary")

        def fence(m: re.Match) -> None:
            self.said.add("runs")
            if re.search(r"\b(?:no|not a|never a|without a|not the)\s$", self.t[: m.start()]):
                if boundary:
                    self.add("runs", m.group(), "it was a boundary")
            elif not boundary:
                self.add("runs", m.group(), "it was not a boundary")
            elif re.search(r"maximum|over the", m.group()) and s.outcome != "6":
                self.add("runs", m.group(), "it was not a six")

        self.take(r"(?:keep(?:s|ing)?|kept)? ?(?:the )?(?:scoreboard|score)(?: board)? (?:ticking|moving)(?: over)?|rotat\w+ the strike", lambda m: self.add("runs", m.group(), "no run was scored") if total == 0 else None)
        if s.wicket_type == "run out" and s.runs_with_wicket:
            self.take(r"(?:attempting|going for|trying for|looking for|chasing) (?:a|the) (?:second|third|fourth)(?: run)?", lambda m: None if {"second": 1, "third": 2, "fourth": 3}[re.search(r"second|third|fourth", m.group()).group()] == s.runs_with_wicket else self.add("runs", m.group(), "the wrong run"))
        # "a single, then another, and finally a third", "a single, then two more": the runs of one ball counted one by one
        for m in re.finditer(rf"\b((?:an? )?(?:quick |easy )?single)\b[^.!?]*?((?:and )?then (?:another|a second|({N}) more)(?: runs?| single)?)((?:,? (?:and )?(?:then |finally )?(?:another|a third)(?: runs?)?)?)", self.t):
            if 1 + (NUM.get(m.group(3)) or int(m.group(3)) if m.group(3) else 1) + bool(m.group(4)) == total and not s.extras:
                self.said.add("runs")
                for g in (1, 2, 4):
                    self.t = self.t[: m.start(g)] + "\x00" * (m.end(g) - m.start(g)) + self.t[m.end(g):]
        self.take(r"between the wickets", lambda m: None)
        self.take(r"over the (?:ropes?|boundary|fence)|maximum|boundar(?:y|ies)|(?:the )?(?:fence|ropes?)", fence)
        self.take(r"(?:no|without a|not a|zero) (?:runs?|score)|dots?(?: balls?)?|scoreless|nothing (?:from|off) (?:it|that)", count)
        self.take(rf"(?:{N}|another|a|the) (?:completed |quick |easy |single |more |extra )*runs?(?! out)|(?:quick |easy |comfortable |single )?(?:single|double|couple(?: of runs)?|brace)|(?:for|run|runs|running|take|takes|get|gets|back for|come back for|scores?|adds?|makes?|just|only|all|of|the) (?:the |all |a )?{N}(?= *(?:[.!,;\x00]|and|$|more|in all|with|off|from|through|to|past|over))|{N}(?: runs?)?(?: in all)?(?= *(?:[!.,;]|and|$|off|from|to|through|\x00))",
                  lambda m: None if re.search(r"(?:this|that|short|next|good|full|quick|another|the) $", self.t[: m.start()]) and m.group() in ("one", "one.") else count(m))
        self.take(rf"{N} runs?", count)

    def _roles(self) -> None:
        t, bat, bowl = self.full, NAME["batter"], NAME["bowler"]
        strokes = "|".join(SHOT.values())
        m = re.search(rf"\b(?:{bowl}|{NAME['ns']}|{NAME['bowl']}) (?:then |just |simply |absolutely |really |goes for the |tries to |takes a )?(?:{strokes}|{FORCE_VERB}|swings hard|connects|hits (?:it|that|the ball)|single|leaves|defends)\b(?! {bat})", t)
        if m:
            self.add("names", m.group(), "that player was not batting on this ball")
        m = re.search(rf"\bwicket (?:for|to) (?:the )?{NAME['bat']}|\b(?:runs?|four|six|boundary) (?:for|to) (?:the )?{NAME['bowl']}", t)
        if m:
            self.add("names", m.group(), "the wrong team")
        m = re.search(r"\b(?:he|him|his|she|her|hers)\b", t)
        if m and self.s.pronoun != {"him": "he", "his": "he", "her": "she", "hers": "she"}.get(m.group(), m.group()):
            self.add("names", m.group(), "he or she is not in the record")
        m = re.search(rf"\b(?:{bat}|{NAME['ns']}|{NAME['bat']}) (?:then |just )?(?:bowls|delivers|bowled a|sends down|runs in|steams in|strikes(?! (?:it|the|that)))\b|\b{bat} to {bowl}\b|\boff {bat}\b|\bfrom {bat}'s bowling", t)
        if m and not (m.group().startswith("off") and self.s.batter == self.s.bowler):
            self.add("names", m.group(), "that player was not bowling")

    def _required(self) -> None:
        """The outcome itself must be said."""
        s = self.s
        said = self.said
        if s.outcome == "wicket":
            if "wicket" not in said:
                self.add("wicket", "", "the wicket is not mentioned")
            if s.dismissed and s.dismissed != s.batter and not re.search(rf"{NAME['ns']}|non-striker|partner|{NAME['amb']}", self.full):
                self.add("wicket", "", "who was out is not mentioned")
            return
        for kind, label in (("wides", "wide"), ("noballs", "no-ball"), ("byes", "byes"), ("legbyes", "leg byes")):
            if s.extra(kind) and kind not in said:
                self.add("extras", "", f"the {label} is not mentioned")
        if s.extras is None and s.outcome in ("wide", "no-ball") and not s.inferred and not said & {"wides", "noballs"}:
            self.add("extras", "", f"the {s.outcome} is not mentioned")
        if "runs" not in said and s.outcome != "dot" and not (s.extras or s.outcome in ("wide", "no-ball")):
            self.add("runs", "", "the runs are not mentioned")
        if s.extras and s.total > 1 and not re.search(rf"\b(?:{s.total}|{[k for k, v in NUM.items() if v == s.total][0] if s.total <= 7 else s.total})\b", self.full):
            self.add("runs", "", f"the {s.total} runs are not mentioned")
        if s.boundary is False and s.outcome in ("4", "5", "6", "7") and not re.search(r"overthrow|not a boundary|no boundary|all run|\brunning (?:of|by|between)\b|\brun(?:s|ning)? (?:hard|four|five|six|seven)\b", self.full):
            self.add("runs", "", "how the runs came is not mentioned")

    def _leftover(self) -> None:
        for a, b in self.hedges:
            self.t = self.t[:a] + "\x00" * (b - a) + self.t[b:]
        for w in re.findall(r"[a-z0-9][\w'/-]*", self.t):
            base = re.sub(r"'s$", "", w)
            if w.startswith("z") and base in NAME.values() or w in NEUTRAL or base in NEUTRAL:
                continue
            self.add("unknown word", w, "not a word the checker knows")


def s_type(w: Optional[str]) -> tuple[str, ...]:
    return ("caught", "caught and bowled") if w == "caught and bowled" else (w,) if w else ()


def problems(r: BallRecord, text: str, closed: bool = True, colour: str = "strict") -> list[Problem]:
    """Everything the line says that the record does not support. Empty: the line may be spoken.
    colour="strict" refuses force and timing words ("smashes", "times it beautifully"): nothing measures them.
    colour="boundaries" lets them through on a four or six off the bat that is not recorded as an edge, and nowhere else.
    closed=False leaves out the unknown-word rule (reported for comparison only)."""
    if colour not in COLOURS:
        raise ValueError(f"colour must be one of {COLOURS}, not {colour!r}")
    if not (text or "").strip():
        return [Problem("runs", "", "empty line")]
    found = _Reader(r, text.strip(), colour).run()
    return [p for p in found if closed or p.kind != "unknown word"]
