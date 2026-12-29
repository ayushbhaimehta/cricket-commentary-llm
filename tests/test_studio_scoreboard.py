"""Scoreboard text parsers. The noisy strings are real Tesseract output from the two broadcast clips."""

import pytest

from commentary.studio.scoreboard import (
    balls_to_overs,
    parse_batters,
    parse_bowler,
    parse_overs,
    parse_score,
    parse_speed,
    pretty_name,
)


@pytest.mark.parametrize(
    "text,fmt,want",
    [
        ("7/138", "wkts/runs", (138, 7)),
        ("227-8", "runs/wkts", (227, 8)),
        ("7/138", "auto", (138, 7)),  # only 7 can be a wicket count
        ("227-8", "auto", (227, 8)),
        ("SL 7/138", "auto", (138, 7)),
        ("ENG 239 - 8", "auto", (239, 8)),
    ],
)
def test_parse_score(text, fmt, want):
    runs, wkts, _, _ = parse_score(text, fmt)
    assert (runs, wkts) == want


def test_parse_score_team_and_ambiguous_early_innings():
    assert parse_score("SL 7/138")[2] == "SL"
    # both sides could be a wicket count: the previous orientation decides
    assert parse_score("5/7", "auto", prev_wickets_first=True)[:2] == (7, 5)
    assert parse_score("5/7", "auto", prev_wickets_first=False)[:2] == (5, 7)
    assert parse_score("THIS OVER 0 6 6 6") is None
    assert parse_score("") is None


@pytest.mark.parametrize(
    "text,balls",
    [
        ("OVERS 18.1", 109),
        ("overs 18.2", 110),
        ("Shés, 19.1", 115),  # OCR mangled the word, the number is fine
        ("‘overs ~=-:18.1", 109),
        ("49.1", 295),  # ICC 2019 box: just the number
        ("49", 294),  # start of an over
        ("OVERS 19", 114),
        ("OVERS 18.6", 114),  # some boards show the sixth ball, not 19.0
        ("overs 618.2", None),  # a stray digit: no reading beats a wrong one
        ("seee 124.5 kui", None),  # the speed graphic in the overs box, word mangled
        ("SPEED 118.4 km/h", None),
        ("OVERS /gf", None),
        ("18.7", None),
    ],
)
def test_parse_overs(text, balls):
    assert parse_overs(text) == balls


@pytest.mark.parametrize(
    "text,balls",
    [  # OCR of Sky's 2022 bar (ENG v IND T20I), the overs box running on into the run rate or target
        ("P 3.2 :20", 20),
        ("P 5.1 ‘20 Run Ré", 31),
        ("14.3 /20 ©", 87),
        ("8.1 *20 ©", 49),
        ("8.1 /20 Target 2", 49),
        ("P 5 -20 Run Rz", 30),  # end of an over: no ".0"
        ("P 5 ‘20 Run Rz", 30),
        ("19 /20", 114),
        ("10 /20", 60),
        ("P 44/20 RunRz", 28),  # 4.4 with its point lost: 44 overs is more than the match has
        ("P 51 /20 Run Ri", 31),
        ("81�20! Target", 49),
        ("143/20 Target", 87),
        ("27 /20", None),  # 2.7 is no over count
        ("201/20", None),  # 20.1 is past the end of the innings
        ("P 12 /20", None),  # 1.2 or 12 overs? no reading beats a wrong one
        ("“20 Run Ri", None),  # only the "/20" was read
        ("Need 74 from 33 balls", None),  # the match length isn't known
    ],
)
def test_parse_overs_sky_2022(text, balls):
    assert parse_overs(text) == balls


def test_need_from_balls_counts_back_from_the_match_length():
    assert parse_overs("Need 74 from 33 balls", total_balls=120) == 87
    assert parse_overs("Need 21 from 6 balls", total_balls=120) == 114
    assert parse_overs("Need 74", total_balls=120) is None  # cut off before the balls
    # the box cuts "balls" short (OCR of the full match)
    assert parse_overs("Need 78 from 34k", total_balls=120) == 86
    assert parse_overs("Need 72 from 31b", total_balls=120) == 89
    assert parse_overs("Need 66 from 30 kt", total_balls=120) == 90
    assert parse_overs("Need 5 from 130 balls", total_balls=120) is None
    assert parse_overs("P 5.1 /20", total_balls=120) == 31


def test_parse_speed():
    assert parse_speed("| sPeED 118.4 kw") == 118.4
    assert parse_speed("SPEED 85.2 km/h") == 85.2
    assert parse_speed("seee 124.5 kui") is None
    assert parse_speed("seee 124.5 kui", loose=True) == 124.5
    assert parse_speed("|spee0 116.0 éwn", loose=True) == 116.0
    assert parse_speed("overs 18.1", loose=True) is None


def test_names():
    assert parse_batters("GUNARATHNE* 47 (37) KULASEKARA 12 (7)") == ("Gunarathne", "Kulasekara")
    assert parse_batters("KULASEKARA 12 (7) GUNARATHNE* 47 (37)") == ("Gunarathne", "Kulasekara")
    assert parse_batters("MALINGA* 0 (0) GUNARATHNE 80 (4s)")[0] == "Malinga"
    # info panels that replace the batters box name the wrong people
    assert parse_batters("LAST WICKET KULASEKARA 12 (8)") == (None, None)
    assert parse_batters("THIS OVER 0 6 6 6") == (None, None)
    for unit in ("MPH", "mex", "mn", "won", "warn", "um"):  # England 2013 shows the speed in the overs box
        assert parse_overs(f"80.2 {unit}") is None and parse_speed(f"80.2 {unit}") == 129.0
    assert parse_overs("80.2 OVERS") == 482 and parse_overs("80.2") == 482 and parse_speed("80.2 OVERS") is None  # a Test match
    assert parse_batters("STOKES 8 (4) BOPARA 29* (16)") == ("Bopara", "Stokes")  # England 2013: the mark follows the runs
    assert parse_batters("STOKES 7* (2) BOPARA 29 (16)") == ("Stokes", "Bopara")
    assert parse_batters("STOKES 8* (4) BOPARA 29* (16)")[0] == "Stokes"  # both not out: nothing about the strike
    assert parse_batters("AT THIS STAGE NEW ZEALAND WERE 1") == (None, None)
    assert parse_batters("BANGLADESH\nNEED") == (None, None) and parse_bowler("JRE RUNS va RAIIS") is None
    assert parse_batters("INDIA BEAT BAN\nBY 1 RUN") == (None, None)
    assert parse_bowler("HENRIQUES 0/16") == "Henriques"
    assert parse_bowler("TYE 3/32") == "Tye"
    assert pretty_name("DE KOCK") == "De Kock" and pretty_name("O'BRIEN") == "O'Brien"


def test_balls_to_overs():
    assert balls_to_overs(109) == "18.1" and balls_to_overs(114) == "19.0"


def test_narrow_digits_are_read_by_shape_and_nothing_else_is():
    """Tesseract loses the thin 1 on the 2026 West Indies board: 116-2 came back as 16-2, and the ball was not seen."""
    from pathlib import Path

    import numpy as np

    pytest.importorskip("cv2")
    from commentary.studio.digits import read_score

    with np.load(Path(__file__).parent / "data/score_boxes_2026.npz") as z:
        assert [read_score(g) for g in z["board"]] == list(z["score"])
        assert [read_score(g) for g in z["other"]] == [None, None]  # grass and a sign, no board
        assert read_score(np.zeros((48, 152), np.uint8)) is None
        assert read_score(z["board"][0][:, :60]) is None  # cut off: no dash, no score
