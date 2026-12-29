"""Read a TV scoreboard: OCR of user-marked boxes, then parse score, overs, batters, bowler and speed.

The commentary model needs a ball event, not pixels. Broadcast scoreboards carry most of the event: the team
score, the over count, who is on strike, who is bowling, and often the speed of the last ball. Changes between
readings tell what happened on a ball (see tracker.py).

Boxes are normalised [x, y, w, h] in 0..1 of the frame, marked once per broadcaster layout in the UI:
  score   (required)  e.g. "SL 7/138", "ENG 239-8"
  overs   (required)  e.g. "OVERS 18.1"; some broadcasters show "SPEED 118.4 km/h" in the same box for a while
  batters (optional)  e.g. "GUNARATHNE* 47 (36)  KULASEKARA 12 (7)", the striker marked with * or listed first; on one
                      row or two (a box less than 8 times as wide as it is high is read as two rows)
  bowler  (optional)  e.g. "HENRIQUES 0/16"
The parsers are pure functions (unit-tested without Tesseract); `read_frame` needs OpenCV and pytesseract.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from commentary.studio.digits import read_score

log = logging.getLogger("studio.scoreboard")

REQUIRED = ("score", "overs")
OPTIONAL = ("batters", "bowler")
FIELDS = REQUIRED + OPTIONAL

TEAMS = {
    "AUS": "Australia", "SL": "Sri Lanka", "IND": "India", "ENG": "England", "NZ": "New Zealand", "PAK": "Pakistan",
    "SA": "South Africa", "RSA": "South Africa", "WI": "West Indies", "BAN": "Bangladesh", "AFG": "Afghanistan",
    "ZIM": "Zimbabwe", "IRE": "Ireland", "NED": "Netherlands", "SCO": "Scotland", "UAE": "United Arab Emirates",
    "NEP": "Nepal", "OMA": "Oman", "USA": "United States of America", "NAM": "Namibia", "CAN": "Canada",
    # IPL franchises
    "CSK": "Chennai Super Kings", "MI": "Mumbai Indians", "RCB": "Royal Challengers Bengaluru", "KKR": "Kolkata Knight Riders",
    "SRH": "Sunrisers Hyderabad", "DC": "Delhi Capitals", "RR": "Rajasthan Royals", "PBKS": "Punjab Kings",
    "LSG": "Lucknow Super Giants", "GT": "Gujarat Titans",
}

# words that appear on scoreboards but are never player names
NOT_NAMES = {
    "OVERS", "OVER", "OV", "SPEED", "KMH", "KPH", "RUN", "RUNS", "RATE", "NEED", "MORE", "WIN", "FROM", "BALLS", "BALL",
    "REQ", "CRR", "RRR", "TARGET", "THIS", "LAST", "WICKET", "PARTNERSHIP", "PSHIP", "TO", "OF", "THE", "AND", "LIVE",
    "FREE", "EXTRAS", "PROJECTED", "SCORE", "DRS", "REVIEW", "INNINGS", "INN", "MPH", "TEAM",
}

_DIGITISH = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1", "!": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8"})
SCORE_RE = re.compile(r"(\d{1,3})\s*[/\-–]\s*(\d{1,3})")
OVERS_WORD_RE = re.compile(r"\b(?:OVERS?|OVR|OV)\b\s*[:.]?\s*(\d{1,2})(?:\s*[.,]\s*(\d))?", re.I)
OVERS_NUM_RE = re.compile(r"(?<![\d.])(\d{1,2})[.,](\d)(?![\d.])")
SPEED_RE = re.compile(r"(\d{2,3}(?:[.,]\d)?)\s*(?:km\s*/?\s*h|kph|kmh|km)\b|\bSPEED\b\D{0,3}(\d{2,3}(?:[.,]\d)?)", re.I)
# one batter with runs and balls faced: "WILLIAMSON* 4 (14)", "Root 3(4)". OCR reads the 0 as O or Q, a bracket as a comma
CARD_RE = re.compile(r"([A-Za-z][A-Za-z'’\-]+(?:[ \t]+[A-Za-z][A-Za-z'’\-]+)*)[^0-9A-Za-z\n]*([0-9OQ]{1,3})[ \t]*[*%]*[ \t]*[(\[{,][ \t(]*([0-9OQ]{1,3})[ \t]*[)\]}]")
NAME_RE = re.compile(r"([A-Za-z][A-Za-z'’\-]{2,}(?:\s+[A-Z][A-Za-z'’\-]{2,})?)\s*([*+#•✱])?")


@dataclass
class Reading:
    """What one frame's scoreboard says. None means "not read on this frame", not zero."""

    t: float
    runs: int | None = None
    wickets: int | None = None
    balls: int | None = None  # legal balls bowled in the innings: 18.1 overs -> 109
    team: str | None = None
    speed: float | None = None
    striker: str | None = None
    non_striker: str | None = None
    bowler: str | None = None
    marked: bool = False  # the striker was read from a mark on the board, not taken as the first name
    card: tuple[tuple[str, int, int], ...] = ()  # (batter, runs, balls faced), as the board shows them
    raw: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in ("t", "runs", "wickets", "balls", "team", "speed", "striker", "non_striker", "bowler")}
        d["overs"] = balls_to_overs(self.balls) if self.balls is not None else None
        d["raw"] = self.raw
        return d


def balls_to_overs(balls: int) -> str:
    return f"{balls // 6}.{balls % 6}"


def team_name(abbr: str | None) -> str | None:
    if not abbr:
        return None
    return TEAMS.get(abbr.upper(), abbr.upper())


def parse_score(text: str, fmt: str = "auto", prev_wickets_first: bool | None = None) -> tuple[int, int, str | None, bool] | None:
    """-> (runs, wickets, team abbreviation, wickets_first) or None.

    "SL 7/138" (Australian style, wickets first) and "ENG 239-8" both parse. With fmt="auto" the side that can be
    a wicket count (<= 10) is the wickets; if both can (early innings, "5/7"), the previous orientation decides.
    """
    t = text.strip()
    m_team = re.match(r"\s*([A-Z]{2,4})\b", t)
    team = m_team.group(1) if m_team else None
    nums = t[m_team.end():] if m_team else t
    m = SCORE_RE.search(nums.translate(_DIGITISH))
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if fmt == "wkts/runs":
        wf = True
    elif fmt == "runs/wkts":
        wf = False
    elif a <= 10 < b:
        wf = True
    elif b <= 10 < a:
        wf = False
    elif a <= 10 and b <= 10:
        wf = bool(prev_wickets_first)
    else:
        return None
    runs, wkts = (b, a) if wf else (a, b)
    if wkts > 10 or runs > 999:
        return None
    return runs, wkts, team, wf


def parse_overs(text: str, total_balls: int | None = None) -> int | None:
    """'OVERS 18.1' -> 109 legal balls; 'OVERS 18' -> 108. The ball digit must be 0-5.

    Measured OCR noise on a real scoreboard: "overs 618.2", "Shés, 19.1", "‘overs ~=-:18.1". So the last "NN.N" in
    the text wins, and a box that currently shows a speed ("SPEED 118.4 km/h") gives no over count at all.

    Sky's 2022 bar: "P 5.1 /20 Run Rate 8.60" (anything from "Run" or "Target" on is not the over count), "P 2 /20"
    at the end of an over (the "/" read as ‘ ° : *), and late in a chase "Need 74 from 33 balls", which gives the
    over count only when the match length is known (`total_balls`, 120 for a T20).
    """
    if parse_speed(text, loose=True) is not None or re.search(r"\bkm|\bkph|\bsp[e3]+d", text, re.I):
        return None
    text = re.sub(r"\b(?:run|target)\b.*$", "", text, flags=re.I | re.S)
    # the box may cut "balls" short: "Need 74 from 33k", "Need 72 from 31b", "Need 66 from 30 kt" (measured)
    need = re.search(r"\bneed\w*\W{0,3}\d{1,3}\s*(?:runs?\s*)?(?:from|off)\s*(\d{1,3})(?!\d)", text, re.I)
    if need:
        left = int(need.group(1))
        return total_balls - left if total_balls is not None and left <= total_balls else None
    nums = re.findall(r"(?<!\d)(\d{1,2})[.,](\d)(?!\d)", text)  # "124.5" is a misread speed, never 24.5 overs
    bare = re.fullmatch(r"\W*(\d{1,2})\W*", text)  # a box with just the over count: "49" at the start of an over
    # "2 /20": a whole number of overs out of the match's 20 or 50. OCR often loses the point (measured on Sky 2022:
    # "44/20" for 4.4, "81/20" for 8.1, "51 /20" for 5.1). More overs than the match has can only be a lost point;
    # a two-digit count ending in 1-5 that fits ("12 /20": 1.2 or 12 overs?) gives no reading
    of_total = re.search(r"(?<![\d.,])(\d{1,3})\s*[^\w\s.,]{1,2}\s*(20|50)(?!\d)", text)
    if bare and bare.group(1) in ("20", "50") and re.search(r"[/‘’'“”°:*]\s*\d", text):
        return None  # "“20": only the "/20" of "5.5 /20" was read
    if nums:
        whole, frac = nums[-1]
    elif bare:
        whole, frac = bare.group(1), "0"
    elif of_total:
        w, most = of_total.group(1), int(of_total.group(2))
        if int(w) > most:
            if len(w) < 2 or w[-1] not in "12345" or int(w[:-1]) >= most:
                return None
            whole, frac = w[:-1], w[-1]  # "81/20" -> 8.1, "143/20" -> 14.3
        elif len(w) == 2 and w[1] in "12345":
            return None
        else:
            whole, frac = w, "0"
    else:
        m = re.search(r"\b(?:OVERS?|OVR|OV)\b\D{0,6}?(\d{1,2})(?!\d)", text, re.I)
        if not m:
            return None
        whole, frac = m.group(1), "0"
    o, b = int(whole), int(frac)
    if b > 6:  # some boards show the sixth ball as "18.6" rather than "19.0"; both are 114 legal balls
        return None
    return o * 6 + b


SPEED_LOOSE_RE = re.compile(r"(?<![\d.])(1[0-6]\d[.,]\d)(?!\d)")


# England 2013 flashes "79.3 MPH" in the overs box; the small unit is read as "mex", "mn", "won", "warn", "um" ...
MPH_RE = re.compile(r"\W*([4-9]\d)[.,](\d)\s*[mwnu][a-z]{1,4}\W*", re.I)


def parse_speed(text: str, loose: bool = False) -> float | None:
    """'SPEED 118.4 km/h' -> 118.4. loose=True also takes a bare 100-169.9 decimal: OCR mangles the word
    ("seee 124.5 kui") but no over count or score looks like that."""
    m = SPEED_RE.search(text)
    if m:
        v = float((m.group(1) or m.group(2)).replace(",", "."))
        return v if 50 <= v <= 170 else None
    if m := MPH_RE.fullmatch(text):
        return round(float(f"{m.group(1)}.{m.group(2)}") * 1.609, 1)
    if loose and (m := SPEED_LOOSE_RE.search(text)):
        return float(m.group(1).replace(",", "."))
    return None


def _names(text: str) -> list[tuple[str, bool]]:
    out = []
    for m in NAME_RE.finditer(text):
        words = [w for w in m.group(1).split() if w.upper().strip("'’-") not in NOT_NAMES]
        if not words:
            continue
        name = " ".join(words)
        letters = re.sub(r"[^A-Za-z]", "", name)
        if len(letters) < 3 or sum(c.isupper() for c in letters) < len(letters) * 0.6:
            continue  # scoreboards print names in capitals; mixed-case words are usually OCR noise
        out.append((pretty_name(name), bool(m.group(2))))
    return out


def pretty_name(name: str) -> str:
    """GUNARATHNE -> Gunarathne, DE KOCK -> De Kock, O'BRIEN -> O'Brien."""
    return " ".join("-".join(p[:1].upper() + p[1:].lower() if len(p) > 1 else p.upper() for p in w.split("-")) for w in name.split()).replace("'b", "'B").replace("’b", "’B")


INFO_PANEL = re.compile(r"\b(?:LAST\s+WICKET|THIS\s+OVER|PARTNERSHIP|P'?SHIP|FALL\s+OF|NEE[DO0]|TARGET|REVIEW|DRS|THIS\s+STAGE|\w*RUNS|INTERNATIONAL|BEAT|WIN|WON)\b", re.I)
MARKED_SCORE = re.compile(r"([A-Za-z][A-Za-z'’\-]{2,})\s+[0-9OQ]{1,3}\s*[*%]")  # "BOPARA 29* (16)": the mark after the runs (often read as %)


def parse_batters(text: str) -> tuple[str | None, str | None]:
    """-> (striker, non-striker). The name marked * (or + #) is on strike; with no mark, the first one listed.

    Scoreboards swap this box for info panels ("LAST WICKET KULASEKARA 12 (8)", "THIS OVER 0 6 6 6"); those
    name the wrong people, so they give no reading.
    """
    if INFO_PANEL.search(text):
        return None, None
    names = _names(text)
    if not names:
        return None, None
    starred = [n for n, s in names if s]
    if not starred:  # a mark after the runs tells who is on strike, unless both have one (then it only means not out)
        after = [m.group(1).lower() for m in MARKED_SCORE.finditer(text)]
        starred = [n for n, _ in names if n.split()[-1].lower() in after] if len(after) == 1 else []
    striker = starred[0] if starred else names[0][0]
    others = [n for n, _ in names if n != striker]
    return striker, (others[0] if others else None)


ROW_RE = re.compile(r"^\W*([A-Za-z][A-Za-z .'’-]*?[A-Za-z])[*“”\"'.\s]+([\dOQ]{1,3}(?:\s+[\dOQ]{1,3})?|\d{4})\W*$")


def _columns(text: str) -> list[tuple[str, int, int]]:
    """Two rows with runs and balls in plain columns: "CHAPMAN 19 17\\nMITCHELL 7 10" (West Indies 2026). Narrow gaps close up now
    and then ("MITCHELL 914" is 9 off 14): such a row is split where only one split makes sense, and only beside a row that shows
    both numbers."""
    rows = [m for line in text.splitlines() if (m := ROW_RE.match(line.strip()))]
    if len(rows) != 2 or len([x for x in text.splitlines() if x.strip()]) != 2:
        return []
    fix = str.maketrans("OQ", "00")
    num = [m.group(2).translate(fix).split() for m in rows]
    if all(len(n) == 1 for n in num):
        return []
    out = []
    for m, n in zip(rows, num):
        if len(n) == 1:
            s = n[0]
            ways = [(int(s[:k]), int(s[k:])) for k in range(1, len(s)) if s[k] != "0" and (k == 1 or s[0] != "0")]
            ways = [(a, b) for a, b in ways if a <= 6 * b + 6 and b <= 200]
            if len(ways) != 1:
                return []
            out.append((m.group(1), *ways[0]))
        else:
            out.append((m.group(1), int(n[0]), int(n[1])))
    return out


INLINE_RE = re.compile(r"([A-Z][A-Z'’\-]{2,})[^0-9A-Za-z\n]{1,4}(\d{1,3})[ \t]+(\d{1,3})(?![\d.])")


def _inline(text: str) -> list[tuple[str, int, int]]:
    """Two batters side by side with runs and balls and no brackets: "MORGAN 62 67 BUTTLER 42 38" (West Indies 2019)."""
    rows = [(m.group(1), int(m.group(2)), int(m.group(3))) for m in INLINE_RE.finditer(text)]
    return rows if len(rows) == 2 else []


def parse_card(text: str) -> tuple[tuple[str, int, int], ...]:
    """The batters' own scores: "ALLEN* 7 (6)\\nCONWAY 0 (3)" -> (("Allen", 7, 6), ("Conway", 0, 3)). At most two; a
    panel that names other people gives none."""
    if INFO_PANEL.search(text):
        return ()
    out = []
    found = [(m.group(1), *(int(g.translate(str.maketrans("OQ", "00"))) for g in m.group(2, 3))) for m in CARD_RE.finditer(text)]
    for who, runs, balls in found or _columns(text) or _inline(text):
        words = [w for w in who.split() if w.upper().strip("'’-") not in NOT_NAMES]
        if words and len(re.sub(r"[^A-Za-z]", "", "".join(words))) >= 3 and runs <= 6 * balls + 6 and runs < 500:
            name = " ".join(words)
            out.append((pretty_name(name) if name.isupper() else name, runs, balls))
    return tuple(out) if len(out) <= 2 and len({n for n, _, _ in out}) == len(out) else ()


def parse_bowler(text: str) -> str | None:
    if INFO_PANEL.search(text):
        return None
    names = _names(text)
    return names[0][0] if names else None


# --- OCR (needs OpenCV + Tesseract; imported lazily so the parsers stay testable anywhere)


def crop(frame, box) -> Any:
    h, w = frame.shape[:2]
    x, y, bw, bh = box
    x0, y0 = max(0, int(x * w)), max(0, int(y * h))
    x1, y1 = min(w, int((x + bw) * w)), min(h, int((y + bh) * h))
    return frame[y0:y1, x0:x1]


def two_rows(frame, box) -> bool:
    """A batters box with one name above the other (measured: Sky NZ 2022 3.9 times as wide as high, CG United 2022 5.6;
    one-row bars 11 and up)."""
    h, w = frame.shape[:2]
    return box[2] * w < 8 * box[3] * h


def ocr_box(frame, box, psm: int = 7, digits: bool = False, rows: bool = False) -> str:
    """OCR one box. digits=True reads only 0-9 / - (the score box, marked around the numbers alone).

    Measured on the AUS v SL 2017 clip, 59 frames 2 s apart: a box that also held the team name and the green
    border misread 13 of them ("SL [7/1138", "SL [7/60"); the digits-only box with the whitelist, upscaled to
    96 px, read all 54 scoreboard frames right. Now 48 px with the strokes thinned a little: the same 54 frames (one that
    was read 7/47 is now the true 7/147), and on two 2022 boards in heavy type 134 of 144 frames against 129, with no
    score misread ("8-0" came back empty and "48-1" as 438-1 before).
    """
    import cv2
    import numpy as np
    import pytesseract

    c = crop(frame, box)
    if c.size == 0:
        return ""
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    if digits and (known := read_score(g)):  # a font whose digits are known by shape
        return known
    target = 150.0 if rows else 48.0 if digits else 72.0  # Tesseract reads best with text ~30+ px tall
    psm = 6 if rows else psm  # a block of text, not one line
    scale = target / max(1, g.shape[0]) if digits else max(2.0, target / max(1, g.shape[0]))
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (b < 128).mean() > 0.5:  # light text on a dark bar: make it dark on light
        b = 255 - b
    if digits:
        b = cv2.dilate(b, np.ones((3, 3), np.uint8))  # dark digits on light: this thins them
    b = cv2.copyMakeBorder(b, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    cfg = f"--psm {psm} --oem 1" + (" -c tessedit_char_whitelist=0123456789/-" if digits else "")
    try:
        return pytesseract.image_to_string(b, config=cfg).strip()
    except pytesseract.TesseractError as e:  # Tesseract itself crashes on a rare picture (signal 8, twice in 5 hours of
        log.debug("Tesseract failed on one box: %s", e)  # video): not read on this frame, and the clip goes on
        return ""


_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=len(FIELDS), thread_name_prefix="ocr")
    return _POOL


class OcrCache:
    """Skip Tesseract when a box looks the same as last time (scoreboards sit still for most of a ball).

    A box is "the same" when its 64x16 grey thumbnail moved by less than `tol` grey levels on average and no
    thumbnail pixel moved by more than `peak` (one changed digit, 6 -> 8, is a small area but a big local change).
    """

    def __init__(self, tol: float = 2.5, peak: float = 40.0):
        self.tol = tol
        self.peak = peak
        self._last: dict[str, tuple[Any, str]] = {}
        self.hits = 0
        self.misses = 0

    def read(self, name: str, frame, box, digits: bool = False, rows: bool = False) -> str:
        import cv2
        import numpy as np

        c = crop(frame, box)
        if c.size == 0:
            return ""
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
        thumb = cv2.resize(g, (128, 32) if rows else (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        prev = self._last.get(name)
        if prev is not None and prev[0].shape == thumb.shape:
            d = np.abs(prev[0] - thumb)
            if float(d.mean()) < self.tol and float(d.max()) < self.peak:
                self.hits += 1
                return prev[1]
        self.misses += 1
        text = ocr_box(frame, box, digits=digits, rows=rows)
        self._last[name] = (thumb, text)
        return text


def read_frame(frame, regions: dict[str, list[float]], t: float, *, names: bool = True, fmt: str = "auto",
               wickets_first: bool | None = None, cache: OcrCache | None = None, total_balls: int | None = None) -> Reading:
    """OCR the marked boxes on one BGR frame. `names=False` skips the batter/bowler boxes (they change rarely).
    `total_balls` (120 for a T20) lets "Need 74 from 33 balls" stand for the over count."""
    r = Reading(t=t)
    todo = [f for f in FIELDS if f in regions and regions[f] and (names or f in REQUIRED)]

    def one(f: str) -> tuple[str, str]:
        digits, rows = f == "score", f == "batters" and two_rows(frame, regions[f])
        return f, (cache.read(f, frame, regions[f], digits, rows) if cache else ocr_box(frame, regions[f], digits=digits, rows=rows))

    # each Tesseract call is its own process, so the boxes OCR in parallel (4 boxes: ~4x less wall time)
    r.raw.update(_pool().map(one, todo) if len(todo) > 1 else map(one, todo))
    return parse_reading(r, fmt=fmt, wickets_first=wickets_first, total_balls=total_balls)


def parse_reading(r: Reading, *, fmt: str = "auto", wickets_first: bool | None = None,
                  total_balls: int | None = None) -> Reading:
    """Fill a Reading's fields from its OCR text (`r.raw`). Separate from the OCR so saved text can be read again
    with better rules, without OCR-ing the video again."""
    if "score" in r.raw:
        s = parse_score(r.raw["score"], fmt, wickets_first)
        if s:
            r.runs, r.wickets, r.team, _ = s
    if "overs" in r.raw:
        r.balls = parse_overs(r.raw["overs"], total_balls)
        r.speed = parse_speed(r.raw["overs"], loose=True)
    if r.speed is None:
        for f in ("score", "batters", "bowler"):
            if f in r.raw and (sp := parse_speed(r.raw[f])):
                r.speed = sp
                break
    if "batters" in r.raw:
        r.striker, r.non_striker = parse_batters(r.raw["batters"])
        r.marked = r.striker is not None and any(star for _, star in _names(r.raw["batters"]))
        r.card = parse_card(r.raw["batters"])
    if "bowler" in r.raw:
        r.bowler = parse_bowler(r.raw["bowler"])
    return r


def score_orientation(text: str, fmt: str = "auto", prev: bool | None = None) -> bool | None:
    s = parse_score(text, fmt, prev)
    return s[3] if s else prev
