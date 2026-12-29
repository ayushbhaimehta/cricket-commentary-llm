"""Find the scoreboard of a clip, so nobody has to draw boxes.

Two ways, tried on the same pictures spread over the clip:
  1. every saved layout (presets.py and the ones that worked before on this machine) is read with the normal reader;
  2. the lower part of the picture is read as a whole, and the numbers that behave like an innings are the scoreboard.

What tells a score from every other pair of numbers on a broadcast is that it only goes up: over a clip runs, wickets and
overs never fall, except when a new innings starts. A bowler's figures ("2-35 (5.2)") look the same on one picture, but
fall back whenever the bowler changes and never have more overs than the innings. `chain` counts how many readings fit.
A layout is only handed over when the normal reader, given its boxes, reads such an innings; otherwise there is no answer
and the boxes are drawn by hand as before.
"""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from commentary.studio.scoreboard import INFO_PANEL, NOT_NAMES, TEAMS, Reading, ocr_box, parse_card, parse_reading, two_rows

log = logging.getLogger("studio.layout")

PICTURES = 32  # looked at per clip
ENOUGH = 4  # readings that must fit one innings before a layout is believed
NEW_INNINGS = 2.5  # what a fall of the score costs, in readings: a real new innings brings more than that
LOOK = ((0.60, 1.0), (0.0, 0.30))  # the lower part of the picture, then the top


@dataclass
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    @property
    def right(self) -> float:
        return self.x + self.w


@dataclass
class Found:
    regions: dict[str, list[float]]
    fmt: str
    fits: int  # readings that fit one innings
    seen: int  # pictures on which a score was read at all
    key: str | None = None  # the saved layout, if it is one
    label: str = ""
    at: float | None = None  # a moment when the scoreboard shows
    says: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"regions": self.regions, "fmt": self.fmt, "fits": self.fits, "seen": self.seen, "key": self.key,
                "label": self.label, "at": self.at, "says": self.says}


# --- does it behave like an innings?


def innings(rows: Sequence[tuple[int, int, int]]) -> tuple[float, list[int]]:
    """The most readings (runs, wickets, legal balls), in the order of the clip, that can belong to an innings that only goes
    up, and which ones they are. A fall costs NEW_INNINGS."""
    best: list[tuple[float, int | None]] = []
    for j, b in enumerate(rows):
        top: tuple[float, int | None] = (1.0, None)
        for i in range(j):
            a = rows[i]
            up = all(x <= y for x, y in zip(a, b)) and b[0] - a[0] <= 7 * (b[2] - a[2]) + 12
            got = best[i][0] + (1 if up else 1 - NEW_INNINGS)
            if got > top[0]:
                top = (got, i)
        best.append(top)
    if not best:
        return 0.0, []
    at: int | None = max(range(len(best)), key=lambda k: best[k][0])
    fits, members = best[at][0], []
    while at is not None:
        members.append(at)
        at = best[at][1]
    return fits, members[::-1]


def chain(rows: Sequence[tuple[int, int, int]]) -> float:
    return innings(rows)[0]


def possible(runs: int, wickets: int, balls: int) -> bool:
    return 0 <= wickets <= 10 and runs <= 6 * balls + 40 and balls <= 6 * 200 and (balls > 0 or runs <= 10)


# --- words on the picture


WAYS = ((0,), (1, 2))  # which of the three ways below; the second round only where the first finds nothing


def words(frame, y0: float, y1: float, ways: Sequence[int] = (0, 1, 2)) -> list[Word]:
    """Every word in a band of the picture, with its place (normalised). Read three ways, because no single one sees light
    writing on a coloured block, dark writing on white and thin writing alike; the same word may come back more than once."""
    import cv2
    import pytesseract

    h, w = frame.shape[:2]
    top = int(y0 * h)
    g = cv2.cvtColor(frame[top:int(y1 * h)], cv2.COLOR_BGR2GRAY)
    s = 2400 / w
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    out = []
    for way in ways:
        img = 255 - cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))) if way == 1 else g
        more = " -c thresholding_method=2" if way == 2 else ""
        try:
            d = pytesseract.image_to_data(img, config="--psm 11 --oem 1" + more, output_type=pytesseract.Output.DICT)
        except pytesseract.TesseractError as e:
            log.debug("Tesseract failed on one picture: %s", e)
            continue
        out += [Word(t.strip(), d["left"][i] / s / w, (top + d["top"][i] / s) / h, d["width"][i] / s / w, d["height"][i] / s / h)
                for i, t in enumerate(d["text"]) if t.strip()]
    return out


SCORE = re.compile(r"(?<![\d.])(\d{1,3})[-–—/](\d{1,3})(?![\d.])")
OVERS = re.compile(r"(?<![\d.,])(\d{1,3})[.](\d)(?![\d])")
WHOLE = re.compile(r"\W*(\d{1,3})(?:/\d{2})?\W*")
LABEL = re.compile(r"\W*(?:OVERS?|OVR|OV)\W*", re.I)


def _score(t: str) -> tuple[int, int] | None:
    m = SCORE.search(t)
    return (int(m.group(1)), int(m.group(2))) if m and min(int(m.group(1)), int(m.group(2))) <= 10 else None


def _overs(t: str) -> int | None:
    m = OVERS.search(t)
    return int(m.group(1)) * 6 + int(m.group(2)) if m and int(m.group(2)) <= 6 else None


@dataclass
class Spot:
    """The same place on several pictures."""

    hits: dict[int, tuple[Word, Any]] = field(default_factory=dict)

    @property
    def cy(self) -> float:
        return statistics.median(w.cy for w, _ in self.hits.values())

    @property
    def h(self) -> float:
        return statistics.median(w.h for w, _ in self.hits.values())

    @property
    def left(self) -> float:
        return min(w.x for w, _ in self.hits.values())

    @property
    def right(self) -> float:
        return max(w.right for w, _ in self.hits.values())


def spots(found: Iterable[tuple[int, Word, Any]]) -> list[Spot]:
    """Words gathered by place: same height on the screen, and overlapping from left to right."""
    out: list[Spot] = []
    for i, w, v in sorted(found, key=lambda f: -f[1].w):
        near = [s for s in out if i not in s.hits and abs(s.cy - w.cy) < 0.012 and w.x < s.right + 0.004 and w.right > s.left - 0.004]
        if near:
            max(near, key=lambda s: len(s.hits)).hits[i] = (w, v)
        else:
            out.append(Spot({i: (w, v)}))
    return out


def _turn(pairs: Iterable[tuple[int, int]]) -> str:
    """Which way round the board writes the score."""
    n = Counter("runs/wkts" if b <= 10 < a else "wkts/runs" if a <= 10 < b else "" for a, b in pairs)
    return "wkts/runs" if n["wkts/runs"] > n["runs/wkts"] else "runs/wkts"


SIDES = {w for k, v in TEAMS.items() for w in (k, *v.upper().split())} | {"WIN", "WINDIES"}
PANEL = {"BOUNDARIES", "FOURS", "SIXES", "CURRENT", "SINCE", "SESSION", "TOTAL", "STATS", "MATCH", "SERIES", "TEST", "FIRST", "SECOND",
         "THIRD", "TRAIL", "LEAD", "BALANCE", "REMAINING", "REQUIRED", "WICKETS", "STRIKE", "AVERAGE", "CAREER", "COMMENTATORS"}


def _side(t: str) -> bool:
    """A team, not a player: "AUS", "ENGLAND", "INDv"."""
    t = t.strip("*•.,:;|/_ ")
    return len(t) > 1 and t.upper() == t.replace("v", "V") and all(p in SIDES or not p for p in re.split(r"[vV]", t, maxsplit=1))


def _is_name(t: str, any_case: bool = False) -> bool:
    t = t.strip("*•.,:;’'‘\"“”|/_ ")
    if not re.fullmatch(r"[A-Z][A-Za-z'’\-]{3,}" if any_case else r"[A-Z][A-Z'’\-]{2,}", t):
        return False
    if all(p in SIDES for p in re.split(r"[vV]", t, maxsplit=1)):  # "INDvPAK" in one piece
        return False
    return t.upper().strip("'’-") not in NOT_NAMES | SIDES | PANEL and not INFO_PANEL.search(t)


def _of_a_player(page: Sequence[Word], w: Word) -> bool:
    """Figures with a player's name before them on the same line, or right above them, are a bowler's, not the team's."""
    before = [q for q in page if abs(q.cy - w.cy) < 0.014 and -0.004 < w.x - q.right < 0.32 and len(re.sub(r"\W", "", q.text)) > 1]
    if before and _is_name(max(before, key=lambda q: q.right).text, any_case=True):
        return True
    return any(0.014 < w.cy - q.cy < 0.05 and q.x < w.right and q.right > w.x and q.h > 0.4 * w.h and _is_name(q.text, any_case=True) for q in page)


def _part(w: Word, m: re.Match) -> Word:
    """The matched piece of a word that came with something stuck to it ("IND3-212")."""
    n = max(1, len(w.text))
    return Word(m.group(0), w.x + w.w * m.start() / n, w.y, w.w * (m.end() - m.start()) / n, w.h)


def candidates(pages: Sequence[list[Word]]) -> list[tuple[float, Spot, Spot, str]]:
    """Pairs of places that could be score and overs, best first. The two need not have been read on the same pictures:
    the normal reader decides afterwards."""
    sc, ov, theirs = [], [], []
    for i, page in enumerate(pages):
        labels = [w for w in page if LABEL.fullmatch(w.text)]
        for w in page:
            if (s := _score(w.text)) is not None:
                (theirs if _of_a_player(page, w) else sc).append((i, _part(w, SCORE.search(w.text)), s))
            if (o := _overs(w.text)) is not None:
                ov.append((i, w, o))
            elif (m := WHOLE.fullmatch(w.text)) and any(abs(q.cy - w.cy) < 0.012 and 0 <= w.x - q.right < 0.06 for q in labels):
                ov.append((i, w, int(m.group(1)) * 6))
    players = spots(theirs)
    own = [s for s in spots(sc) if len(s.hits) > sum(len(p.hits) for p in players if abs(p.cy - s.cy) < 0.012 and p.left < s.right and p.right > s.left)]
    overs = [o for o in spots(ov) if not any(abs(p.cy - o.cy) < 0.02 and -0.01 < o.left - p.right < 0.03 and len(p.hits) >= 0.3 * len(o.hits) for p in players)]
    out = []
    for s in own:
        turn = _turn(v for _, v in s.hits.values())
        rows = [(v[1], v[0], 0) if turn == "wkts/runs" else (v[0], v[1], 0) for _, (_, v) in sorted(s.hits.items())]
        a = _climb([r for r in rows if r[1] <= 10])
        if a < 2:
            continue
        for o in overs:
            if abs(s.cy - o.cy) > 0.11:
                continue
            climb = [(b, 0, 0) for _, (_, b) in sorted(o.hits.items())]
            b = _climb(climb)
            if b >= 2:
                # of two that fit equally, the innings has more overs than any bowler and is written larger
                near = max(0.0, max(s.left, o.left) - min(s.right, o.right))
                out.append((a + b + 0.02 * min(50, statistics.median(x[0] for x in climb) / 6) + 20 * s.h - 2 * near, s, o, turn))
    return sorted(out, key=lambda c: -c[0])


def _climb(rows: Sequence[tuple[int, int, int]]) -> float:
    """`chain` for one number on its own, whose pace is not known."""
    best: list[float] = []
    for j, b in enumerate(rows):
        best.append(max([1.0] + [best[i] + (1 if all(x <= y for x, y in zip(rows[i], b)) else 1 - NEW_INNINGS) for i in range(j)]))
    return max(best, default=0.0)


# --- the boxes


def _walls(pages: Sequence[list[Word]], at: Spot, own: set[int]) -> tuple[float, float]:
    """How far a box may grow sideways before it meets other writing."""
    left, right = [], []
    for i in own:
        me = at.hits[i][0]
        for w in pages[i]:
            if w is me or abs(w.cy - at.cy) > 0.6 * max(at.h, w.h) or not re.search(r"\w", w.text):
                continue
            if w.right <= me.x + 0.002:
                left.append(w.right)
            elif w.x >= me.right - 0.002:
                right.append(w.x)
    left.sort(reverse=True)
    right.sort()
    few = max(0, len(own) // 5)  # a stray misread word is no wall
    return (left[min(few, len(left) - 1)] if left else 0.0), (right[min(few, len(right) - 1)] if right else 1.0)


def _box(at: Spot, pages: Sequence[list[Word]], grow: float, pad: float = 0.28) -> list[float]:
    """The place as a box, `grow` letters wider on each side where there is room, and `pad` of its height higher and lower."""
    letter = statistics.median(w.w / max(1, len(w.text)) for w, _ in at.hits.values())
    lo, hi = _walls(pages, at, set(at.hits))
    fair = [w for w, _ in at.hits.values() if w.w <= 1.4 * letter * len(w.text)] or [w for w, _ in at.hits.values()]
    x0, x1 = min(w.x for w in fair), max(w.right for w in fair)  # the pictures cover the clip, so the longest score is among them
    a = max(0.0, max(x0 - grow * letter, min(lo + 0.003, x0 - 0.002)))
    b = min(1.0, min(x1 + grow * letter, max(hi - 0.003, x1 + 0.002)))
    tall = sorted(w.h for w, _ in at.hits.values())[int(0.35 * (len(at.hits) - 1))]  # some words come with a piece of the border
    y0, y1 = max(0.0, at.cy - tall * (0.5 + pad)), min(1.0, at.cy + tall * (0.5 + pad))
    return [round(a, 4), round(y0, 4), round(b - a, 4), round(y1 - y0, 4)]


Read = Callable[[int, list[float], str], str]  # picture, box, field -> text


def readings(read: Read, on: Iterable[int], times: Sequence[float], regions: dict[str, list[float]], fmt: str, pool: ThreadPoolExecutor) -> list[Reading]:
    """The normal reader on these pictures."""
    jobs = [(i, f) for i in on for f in regions]
    out = {i: Reading(t=times[i]) for i, _ in jobs}
    for (i, f), t in zip(jobs, pool.map(lambda j: read(j[0], regions[j[1]], j[1]), jobs)):
        out[i].raw[f] = t
    return [parse_reading(r, fmt=fmt) for r in out.values()]


def judge(rs: Sequence[Reading]) -> tuple[float, int]:
    """-> (readings that fit one innings, pictures with a score). A score that never moves is no evidence."""
    rows = [(r.runs, r.wickets, r.balls) for r in rs if r.runs is not None and r.wickets is not None and r.balls is not None]
    ok = [x for x in rows if possible(*x)]
    return (chain(ok) if len(set(ok)) > 1 else 0.0), len(rows)


def believable(fits: float, seen: int) -> bool:
    return fits >= ENOUGH and fits >= 0.55 * seen


# --- names


NUMBER = re.compile(r"\W{0,2}\d{1,3}\W{0,2}(?:\(?\d{1,3}\)?\W?)?")
FIGURES = re.compile(r"\W?\d{1,2}[-–/]\d{1,3}\W?")


def _once(page: Iterable[Word]) -> list[Word]:
    """One of each word that was read in several ways."""
    out: list[Word] = []
    for w in page:
        if not any(abs(q.cy - w.cy) < 0.008 and min(q.right, w.right) - max(q.x, w.x) > 0.5 * min(q.w, w.w) for q in out):
            out.append(w)
    return out


def name_boxes(pages: Sequence[list[Word]], score: Spot, on: Sequence[int], overs: float = 1.0) -> dict[str, list[list[float]]]:
    """Places for the batters (two names, each with runs beside it or below) and the bowler (a name with figures), as boxes
    still to be tried with the normal reader. `on`: the pictures that show the scoreboard."""
    bats, bowls = [], []
    for i in on:
        page = _once(w for w in pages[i] if abs(w.cy - score.cy) < 0.075)
        for w in page:
            if not _is_name(w.text, any_case=True):
                continue
            row = sorted((q for q in page if abs(q.cy - w.cy) < 0.012 and q.x > w.x), key=lambda q: q.x)
            row = [q for q in row if re.search(r"\w", q.text)][:3]
            under = [q for q in page if 0.012 < q.cy - w.cy < 0.055 and q.x < w.right + 0.02 and q.right > w.x - 0.02]
            nxt = row[1] if len(row) > 1 and _is_name(row[0].text, any_case=True) and row[0].x - w.right < 0.012 else row[0] if row else None
            team = lambda q: abs(q.cy - score.cy) < 0.012 and q.x < score.right and q.right > score.left  # noqa: E731
            if any(FIGURES.fullmatch(q.text) and not team(q) for q in ([nxt] if nxt else []) + under):
                bowls.append((i, w, w.text))
            elif nxt is not None and NUMBER.fullmatch(nxt.text) or any(NUMBER.fullmatch(q.text) for q in under):
                bats.append((i, w, w.text))
    need = max(2, round(0.2 * len(on)))
    out: dict[str, list[list[float]]] = {"batters": [], "bowler": []}
    left = lambda s: statistics.median(w.x for w, _ in s.hits.values())  # noqa: E731
    edges = lambda s: _name_end(pages, s)  # noqa: E731
    who = [s for s in spots(bats) if len(s.hits) >= need]
    ball = sorted((s for s in spots(bowls) if len(s.hits) >= max(2, round(0.2 * len(on)))), key=lambda s: -len(s.hits))
    stop = [min(w.x for w, _ in s.hits.values()) for s in ball] + [score.left, overs]
    his = lambda x, y, s: abs(s.cy - y) < 0.012 and s.left - 0.004 < x < s.right + 0.004  # noqa: E731 - where the bowler is written
    who = [a for a in who if not any(his(left(a) + 0.004, a.cy, s) for s in ball)]
    top_of, low_of = lambda a, b: min(a.cy, b.cy) - 0.02, lambda a, b: max(a.cy, b.cy) + 0.02  # noqa: E731
    for a in who:
        for b in who:
            if a is b:
                continue
            tall = max(a.h, b.h)
            if abs(left(a) - left(b)) < 0.02 and 0.015 < b.cy - a.cy < 0.06:  # one above the other
                y0, y1 = a.cy, b.cy
            elif abs(a.cy - b.cy) < 0.012 and 0.04 < left(b) - left(a) < 0.40:  # side by side
                y0 = y1 = (a.cy + b.cy) / 2
                if any(FIGURES.search(w.text) for w in (q for i in list(a.hits)[:1] for q in pages[i]) if left(a) < w.x < left(b) and abs(w.cy - a.cy) < 0.012):
                    continue
            else:
                continue
            x0 = min(left(a), left(b)) - 0.022
            wall = min([s for s in stop if s > max(left(a), left(b)) + 0.03], default=1.0)
            x1 = min(wall - 0.004, max(edges(a), edges(b)) + 0.006)
            if x1 - x0 > 0.06:
                x0 = max(0.0, x0)
                teams = [w.x for i in set(a.hits) & set(b.hits) for w in pages[i] if _side(w.text) and max(a.right, b.right) < w.x < x1 and top_of(a, b) < w.cy < low_of(a, b)]
                x1 = min([x1, *(x - 0.004 for x in teams)])
                for up, down in ((0.72, 0.72), (0.95, 0.95), (0.95, 2.85)):  # tight first; the last one: runs written under the names
                    top, end = max(0.0, y0 - up * tall), min(1.0, y1 + down * tall)
                    if any(x0 < s.left < x1 and top < s.cy < end for s in ball):
                        continue
                    out["batters"].append([round(x0, 4), round(top, 4), round(x1 - x0, 4), round(end - top, 4)])
    for s in ball[:3]:
        x0, x1 = min(w.x for w, _ in s.hits.values()) - 0.004, _name_end(pages, s) + 0.006
        for half in (0.72, 0.95):
            out["bowler"].append([round(max(0, x0), 4), round(s.cy - half * s.h, 4), round(min(1, x1) - max(0, x0), 4), round(2 * half * s.h, 4)])
    return out


def _name_end(pages: Sequence[list[Word]], s: Spot) -> float:
    """Where the numbers beside a name end: the last number before a wide gap or the next name."""
    ends = []
    for i, (w, _) in s.hits.items():
        end = w.right
        for q in sorted((q for q in _once(pages[i]) if abs(q.cy - w.cy) < 0.012 and q.x >= w.right - 0.002), key=lambda q: q.x):
            if _side(q.text) or q.x - end > (0.22 if end == w.right else 0.05) or (_is_name(q.text, any_case=True) and end > w.right):
                break
            end = q.right
            if re.search(r"\)", q.text):
                break
        ends.append(end)
    ends.sort()
    return ends[int(0.8 * (len(ends) - 1))]


def _pick_names(read: Read, fmt: str, tries: dict[str, list[list[float]]], on: Sequence[int], times: Sequence[float],
                pool: ThreadPoolExecutor) -> dict[str, list[float]]:
    """The name boxes the normal reader can use. Boards often put other news in these places, so the names need to show on a
    good part of the pictures, not on all: the batters with their own runs and balls, and few different names in all."""
    out = {}
    look = list(on)[:: max(1, -(-len(on) // 20))]
    for f, boxes in tries.items():
        best = None
        for box in boxes[:8]:
            rs = [parse_reading(Reading(t=times[i], raw={f: t}), fmt=fmt) for i, t in zip(look, pool.map(lambda i: read(i, box, f), look))]
            if f == "batters":
                cards = [parse_card(r.raw[f]) for r in rs]
                full = [n for c in cards if len(c) == 2 for n, _, _ in c if not any(_side(x.upper()) for x in n.split())]
                both = [n for r in rs if r.striker and r.non_striker for n in (r.striker, r.non_striker) if not any(_side(x.upper()) for x in n.split())]
                who = full if len(full) >= 2 * max(3, 0.15 * len(rs)) else both  # small figures are not always readable; names may be
                value = len(full) / 2 + 0.3 * len(both) / 2
                good = len(who) / 2 >= max(3, (0.15 if who is full else 0.3) * len(rs))
            else:
                who = [r.bowler for r in rs if r.bowler and not any(_side(x.upper()) for x in r.bowler.split())]
                need, value = max(3, 0.25 * len(rs)), float(len(who))
                good = len(who) >= need
            common = sum(k for _, k in Counter(who).most_common(5 if f == "batters" else 4))
            if good and common >= 0.7 * len(who) and (best is None or value > best[0] + 1.0):
                best = (value, box)
        if best:
            out[f] = best[1]
    return out


# --- all of it


def find(frames: Sequence[Any], times: Sequence[float], saved: dict[str, dict] | None = None, workers: int = 6) -> Found | None:
    """The scoreboard on these pictures of one clip, or None. `saved`: key -> {"label", "fmt", "regions"}."""
    done: dict[tuple, str] = {}

    def read(i: int, box: list[float], name: str) -> str:
        k = (i, tuple(box), name)
        if k not in done:
            done[k] = ocr_box(frames[i], box, digits=name == "score", rows=name == "batters" and two_rows(frames[i], box))
        return done[k]

    n, best = len(frames), None
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="layout") as pool:
        for key, p in (saved or {}).items():
            must = {f: p["regions"][f] for f in ("score", "overs")}
            few = readings(read, range(0, n, 3), times, must, p.get("fmt", "auto"), pool)  # a quick look: most do not fit at all
            if sum(r.runs is not None and r.balls is not None for r in few) < 2:
                continue
            rs = readings(read, range(n), times, must, p.get("fmt", "auto"), pool)
            fits, seen = judge(rs)
            if believable(fits, seen) and (best is None or fits > best.fits):
                best = _found(dict(p["regions"]), p.get("fmt", "auto"), fits, seen, rs, key, p.get("label", key))
        if best is not None and best.fits >= 0.8 * best.seen and best.fits >= 0.4 * n:
            return best  # a saved layout that fits this well needs no search
        for band in LOOK:
            pages: list[list[Word]] = [[] for _ in frames]
            for ways in WAYS:
                for page, more in zip(pages, pool.map(lambda fr: words(fr, *band, ways), frames)):
                    page += more
                new = _search(read, lambda i, band=band: words(frames[i], *band), pages, n, times, pool)
                if new is not None and (best is None or new.fits > 1.25 * best.fits):
                    best = new
                if best is not None and best.fits >= 0.3 * n:
                    return best
            if best is not None:
                return best
    return best


def _found(regions, fmt, fits, seen, rs, key=None, label="") -> Found:
    ok = [r for r in rs if r.runs is not None and r.balls is not None and possible(r.runs, r.wickets or 0, r.balls)]
    fit = innings([(r.runs, r.wickets or 0, r.balls) for r in ok])[1]
    mid = ok[fit[len(fit) // 2]] if fit else None
    return Found(regions, fmt, int(fits), seen, key, label, mid.t if mid else None,
                 {"runs": mid.runs, "wickets": mid.wickets, "overs": mid.as_dict()["overs"]} if mid else {})


def _search(read: Read, look: Callable[[int], list[Word]], pages: Sequence[list[Word]], n: int, times: Sequence[float],
            pool: ThreadPoolExecutor) -> Found | None:
    best: tuple[float, dict, str, Spot, Spot] | None = None
    tried: dict[int, int] = defaultdict(int)
    for _, s, o, turn in candidates(pages):
        if tried[id(s)] >= 2 or sum(tried.values()) >= 6:
            continue
        tried[id(s)] += 1
        regions = {"score": _box(s, pages, 0.6), "overs": _box(o, pages, 0.6)}
        fits, seen = judge(readings(read, range(n), times, regions, turn, pool))
        if fits >= 3 and (best is None or fits > best[0] + 0.5):
            best = (fits, regions, turn, s, o)
            if fits >= 0.35 * n and fits >= 0.8 * seen:
                break
    if best is None:
        return None
    _, regions, turn, s, o = best
    here = sorted(set(s.hits) | set(o.hits))
    here = here[:: max(1, -(-len(here) // 16))]
    worth = lambda r: (lambda f, k: 1.5 * f - 0.5 * k)(*judge(readings(read, here, times, r, turn, pool)))  # noqa: E731
    most = worth(regions)
    for name, at in (("score", s), ("overs", o)):  # the size that lets the normal reader see most
        for grow, pad in ((0.6, 0.12), (0.6, 0.45), (0.3, 0.28), (1.3, 0.28), (1.3, 0.12)):
            if most >= 0.99 * len(here):
                break
            other = {**regions, name: _box(at, pages, grow, pad)}
            got = worth(other)
            if got > most + 0.9:
                most, regions = got, other
    rs = readings(read, range(n), times, regions, turn, pool)
    fits, seen = judge(rs)
    for name in ("score", "overs"):  # as low as it can be: a box that reaches into the moving picture is read anew on every frame
        x, y, w, h = regions[name]
        hits = sorted(q.h for q, _ in (s if name == "score" else o).hits.values())
        letters = hits[int(0.25 * (len(hits) - 1))]  # how tall the writing is; words with a piece of the border come out taller
        for less in (0.55, 0.65, 0.75, 0.85):
            if h * less < 1.35 * letters:  # never into the digits, however well these few pictures read
                continue
            other = {**regions, name: [x, round(y + h * (1 - less) / 2, 4), w, round(h * less, 4)]}
            if worth(other) >= most:
                tight = readings(read, range(n), times, other, turn, pool)
                if judge(tight)[0] >= fits:  # nothing lost on any picture
                    regions, rs = other, tight
                    fits, seen = judge(rs)
                    break
    if not believable(fits, seen):
        return None
    on = [i for i, r in enumerate(rs) if r.runs is not None and r.balls is not None]
    some = on[:: max(1, -(-len(on) // 14))]
    names: list[list[Word]] = [[] for _ in range(n)]
    for i, page in zip(some, pool.map(look, some)):
        names[i] = page
    regions |= _pick_names(read, turn, name_boxes(names, s, some, o.left), on, times, pool)
    return _found(regions, turn, fits, seen, rs)


def pictures(video: str | Path, n: int = PICTURES) -> tuple[list[Any], list[float]]:
    """`n` pictures spread evenly over a clip, and their times."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 25.0
        out, times = [], []
        for i in range(n):
            at = int(total * (i + 0.5) / n)
            cap.set(cv2.CAP_PROP_POS_FRAMES, at)
            ok, frame = cap.read()
            if ok:
                out.append(frame)
                times.append(round(at / fps, 2))
        return out, times
    finally:
        cap.release()
