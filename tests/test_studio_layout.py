"""Finding the scoreboard of a clip, without Tesseract: the pictures are lists of what is written where."""

import json

import pytest

from commentary.studio import layout as L
from commentary.studio import presets
from commentary.studio.scoreboard import parse_card

# (runs, wickets, legal balls, bowler, his figures) on successive pictures
PLAY = [(137, 6, 114, "PANDYA", "0-18 (2)"), (137, 6, 114, "PANDYA", "0-18 (2)"), (138, 6, 115, "PANDYA", "0-19 (2.1)"), (142, 6, 116, "PANDYA", "0-23 (2.2)"),
        (142, 6, 116, "PANDYA", "0-23 (2.2)"), (146, 6, 117, "PANDYA", "0-27 (2.3)"), (146, 7, 118, "PANDYA", "1-27 (2.4)"), (147, 7, 120, "NEHRA", "2-30 (3)"),
        (150, 7, 121, "NEHRA", "2-33 (3.1)"), (151, 7, 122, "NEHRA", "2-34 (3.2)"), (151, 7, 123, "NEHRA", "2-34 (3.3)"), (155, 7, 124, "NEHRA", "2-38 (3.4)")]


def board(runs, wickets, balls, bowler, figures, wickets_first=False):
    """text, x, y, width, height"""
    score = f"{wickets}/{runs}" if wickets_first else f"{runs}-{wickets}"
    fig, ov = figures.split()
    return [("BAN", 0.10, 0.90, 0.03, 0.03), (score, 0.14, 0.90, 0.05, 0.03), ("OVERS", 0.21, 0.905, 0.04, 0.02), (f"{balls // 6}.{balls % 6}", 0.26, 0.905, 0.03, 0.02),
            ("MAHMUDULLAH", 0.35, 0.90, 0.09, 0.02), ("18", 0.45, 0.90, 0.02, 0.02), ("(21)", 0.475, 0.90, 0.02, 0.02),
            ("RAHIM", 0.52, 0.90, 0.05, 0.02), ("11", 0.58, 0.90, 0.02, 0.02), ("(6)", 0.605, 0.90, 0.02, 0.02),
            (bowler, 0.70, 0.90, 0.07, 0.02), (fig, 0.80, 0.90, 0.04, 0.02), (ov, 0.85, 0.90, 0.03, 0.02)]


@pytest.fixture
def screen(monkeypatch):
    """Frames are lists of writing; the reader returns what lies inside the box."""
    class Frame(list):
        shape = (1080, 1920, 3)

    def ocr(frame, box, digits=False, rows=False):
        x, y, w, h = box
        inside = [t for t, tx, ty, tw, th in frame if x - 0.004 <= tx and tx + tw <= x + w + 0.004 and y - 0.004 <= ty and ty + th <= y + h + 0.004]
        text = " ".join(inside)
        return "".join(c for c in text if c in "0123456789/-") if digits else text

    monkeypatch.setattr(L, "ocr_box", ocr)
    monkeypatch.setattr(L, "words", lambda frame, y0, y1, ways=(0,): [L.Word(*w) for w in frame if y0 <= w[2] < y1])
    return lambda pictures: [Frame(p) for p in pictures]


def test_a_new_board_is_found_with_its_names(screen):
    f = L.find(screen([board(*p) for p in PLAY]), [float(i) for i in range(len(PLAY))])
    assert f and f.key is None and f.fmt == "runs/wkts" and f.fits == len(PLAY)
    x, _, w, _ = f.regions["score"]
    assert 0.12 < x <= 0.141 and 0.189 <= x + w < 0.215  # the digits only: neither the team nor "OVERS"
    assert f.says == {"runs": 146, "wickets": 7, "overs": "19.4"}
    assert {"batters", "bowler"} <= f.regions.keys()


def test_wickets_first_is_told_apart(screen):
    f = L.find(screen([board(*p, wickets_first=True) for p in PLAY]), [float(i) for i in range(len(PLAY))])
    assert f and f.fmt == "wkts/runs" and f.says["runs"] == 146


def test_the_bowlers_figures_are_never_the_score(screen):
    """The team score cannot be read at all; the bowler's figures rise just as nicely, and must not be taken for it."""
    pictures = [[w for w in board(*p) if not w[0].startswith(f"{p[0]}-")] for p in PLAY]
    assert L.find(screen(pictures), [float(i) for i in range(len(PLAY))]) is None


def test_numbers_that_do_not_rise_are_no_innings(screen):
    clock = [[("24-7", 0.1, 0.9, 0.05, 0.03), ("10.5", 0.2, 0.9, 0.04, 0.03)] for _ in range(12)]
    assert L.find(screen(clock), [float(i) for i in range(12)]) is None
    assert L.find(screen([[] for _ in range(12)]), [float(i) for i in range(12)]) is None


def test_a_saved_layout_is_used_before_a_search(screen, monkeypatch):
    frames = screen([board(*p) for p in PLAY])
    saved = {"wrong": {"label": "Wrong", "fmt": "runs/wkts", "regions": {"score": [0.5, 0.5, 0.1, 0.05], "overs": [0.6, 0.5, 0.1, 0.05]}},
             "right": {"label": "Right", "fmt": "runs/wkts", "regions": {"score": [0.135, 0.895, 0.06, 0.04], "overs": [0.255, 0.9, 0.04, 0.03], "bowler": [0.69, 0.89, 0.2, 0.04]}}}
    monkeypatch.setattr(L, "words", lambda *a, **k: pytest.fail("searched although a saved layout fits"))
    f = L.find(frames, [float(i) for i in range(len(PLAY))], saved)
    assert f.key == "right" and f.label == "Right" and "bowler" in f.regions


def test_chain_allows_a_new_innings_but_not_a_changing_bowler():
    up = [(10 * i, i // 3, 12 * i + 6) for i in range(8)]
    assert L.chain(up) == 8
    assert L.chain(up + up) == 16 - L.NEW_INNINGS
    assert L.chain([(30, 2, 30), (12, 0, 12), (31, 2, 31), (12, 0, 13), (35, 2, 32)]) == 3


def test_team_and_player_words():
    assert L._is_name("CUMMINS") and L._is_name("Crawley", any_case=True) and L._is_name("BUTTLER*")
    for t in ("ENGLAND", "INDvPAK", "OVERS", "BOUNDARIES", "Lead", "WIN", "128"):
        assert not L._is_name(t, any_case=True), t


def test_two_batters_side_by_side_without_brackets():
    assert parse_card("MORGAN 62 67 BUTTLER 42 38") == (("Morgan", 62, 67), ("Buttler", 42, 38))
    assert parse_card("BUTTLER* 9 10 MORGAN 54 76") == (("Buttler", 9, 10), ("Morgan", 54, 76))
    assert parse_card("MORGAN 62 67 BUTTLER") == ()
    assert parse_card("PROJECTED SCORE 327") == ()


def test_layouts_that_worked_are_kept_once(tmp_path):
    boxes = {"score": [0.4, 0.8, 0.05, 0.04], "overs": [0.5, 0.8, 0.05, 0.04]}
    key = presets.remember(tmp_path, boxes, "runs/wkts", "My match.mp4")
    assert presets.mine(tmp_path)[key]["label"] == "From My match"
    nudged = {"score": [0.401, 0.801, 0.05, 0.04], "overs": [0.5, 0.8, 0.052, 0.04], "bowler": [0.7, 0.8, 0.1, 0.04]}
    assert presets.remember(tmp_path, nudged, "runs/wkts", "Next.mp4") == key
    kept = json.loads((tmp_path / "layouts.json").read_text())
    assert list(kept) == [key] and "bowler" in kept[key]["regions"] and kept[key]["label"] == "From My match"
    assert presets.remember(tmp_path, boxes, "runs/wkts", "Again.mp4") == key and "bowler" in presets.mine(tmp_path)[key]["regions"]
    p = presets.PRESETS["wt20-2016"]
    assert presets.remember(tmp_path, p["regions"], p["fmt"], "x.mp4") is None
    assert presets.remember(tmp_path, boxes, "auto", "x.mp4") is None


def test_a_team_code_beside_a_name_is_not_part_of_it(screen):
    """ "STARC ... AUS" and "SHAN ... IND v PAK": the box ends before the team."""
    def with_teams(p):
        rows = [w for w in board(*p)]
        return [*rows, ("AUS", 0.90, 0.90, 0.03, 0.02), ("IND", 0.65, 0.90, 0.02, 0.02)]

    f = L.find(screen([with_teams(p) for p in PLAY]), [float(i) for i in range(len(PLAY))])
    x, _, w, _ = f.regions["bowler"]
    assert x + w < 0.90
    x, _, w, _ = f.regions["batters"]
    assert x + w < 0.65
    for t in ("AUS", "ENGLAND", "INDv", "PAK"):
        assert L._side(t), t
    for t in ("STARC", "Ali", "SAM", "VINCE"):
        assert not L._side(t), t


def test_a_box_is_made_tight_but_never_cuts_the_digits(screen):
    f = L.find(screen([board(*p) for p in PLAY]), [float(i) for i in range(len(PLAY))])
    _, y, _, h = f.regions["score"]
    assert y <= 0.90 and y + h >= 0.93 and h >= 1.35 * 0.03 - 0.001
