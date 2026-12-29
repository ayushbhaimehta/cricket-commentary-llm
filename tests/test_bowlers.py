"""Accuracy of the pace/spin heuristic against bowlers whose style is common knowledge.

TUNING was used to pick the two thresholds; HOLDOUT was written afterwards and never used for tuning.
Needs the raw Cricsheet archives (skipped otherwise).
"""

from pathlib import Path

import pytest

from commentary.data import bowlers

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "cricsheet"

TUNING = {
    "B Lee": "pace", "Harbhajan Singh": "spin", "MM Ali": "spin", "JJ Bumrah": "pace", "R Ashwin": "spin",
    "Rashid Khan": "spin", "DW Steyn": "pace", "SP Narine": "spin", "Avesh Khan": "pace", "B Kumar": "pace",
    "DL Chahar": "pace", "YS Chahal": "spin", "Kuldeep Yadav": "spin", "RA Jadeja": "spin", "A Zampa": "spin",
    "MA Starc": "pace", "JM Anderson": "pace", "SCJ Broad": "pace", "TA Boult": "pace", "PJ Cummins": "pace",
    "Shaheen Shah Afridi": "pace", "Shadab Khan": "spin", "AU Rashid": "spin", "Imran Tahir": "spin",
    "Mohammed Shami": "pace", "Mohammed Siraj": "pace", "A Nortje": "pace", "K Rabada": "pace", "SK Warne": "spin",
    "DL Vettori": "spin", "Saqlain Mushtaq": "spin", "SL Malinga": "pace", "Z Khan": "pace", "A Kumble": "spin",
    "PP Chawla": "spin", "AR Patel": "spin", "MJ Santner": "spin", "LH Ferguson": "pace", "JR Hazlewood": "pace",
    "Mustafizur Rahman": "pace", "Shakib Al Hasan": "spin", "Mehedi Hasan Miraz": "spin", "DJ Bravo": "pace",
    "Arshdeep Singh": "pace", "UT Yadav": "pace", "I Sharma": "pace", "Washington Sundar": "spin", "KA Maharaj": "spin",
    "T Shamsi": "spin", "Mujeeb Ur Rahman": "spin", "PWH de Silva": "spin", "NM Lyon": "spin", "GP Swann": "spin",
    "Sandeep Sharma": "pace", "HV Patel": "pace", "MA Wood": "pace", "CR Woakes": "pace", "JC Archer": "pace",
}

HOLDOUT = {
    "Haris Rauf": "pace", "Naseem Shah": "pace", "T Natarajan": "pace", "MM Sharma": "pace", "JD Unadkat": "pace",
    "MG Johnson": "pace", "L Ngidi": "pace", "TG Southee": "pace", "MJ Henry": "pace", "Wahab Riaz": "pace",
    "Mohammad Amir": "pace", "Umar Gul": "pace", "Taskin Ahmed": "pace", "CJ Jordan": "pace", "KW Richardson": "pace",
    "JP Behrendorff": "pace", "NT Ellis": "pace", "Sohail Tanvir": "pace", "AS Joseph": "pace", "Mohammad Nabi": "spin",
    "Mohammad Nawaz": "spin", "Imad Wasim": "spin", "Saeed Ajmal": "spin", "Shahid Afridi": "spin", "AC Agar": "spin",
    "Sikandar Raza": "spin", "IS Sodhi": "spin", "M Theekshana": "spin", "R Tewatia": "spin", "A Mishra": "spin",
    "KV Sharma": "spin", "RD Chahar": "spin", "S Gopal": "spin", "Taijul Islam": "spin", "Nasum Ahmed": "spin",
    "Ravi Bishnoi": "spin", "CV Varun": "spin", "B Muzarabani": "pace", "PJ Sangwan": "pace", "Mohammad Hasnain": "pace",
}


@pytest.fixture(scope="module")
def kinds():
    if not (RAW / "t20s_json").exists():
        pytest.skip("raw Cricsheet data not downloaded")
    return bowlers.infer(RAW)


def _accuracy(kinds, labels):
    present = {n: k for n, k in labels.items() if n in kinds}
    correct = sum(kinds[n] == k for n, k in present.items())
    return correct, len(present)


def test_tuning_accuracy(kinds):
    correct, n = _accuracy(kinds, TUNING)
    assert n >= 50 and correct / n >= 0.95


def test_holdout_accuracy(kinds):
    correct, n = _accuracy(kinds, HOLDOUT)
    wrong = {name: kinds[name] for name in HOLDOUT if name in kinds and kinds[name] != HOLDOUT[name]}
    print(f"holdout {correct}/{n} wrong={wrong}")
    assert n >= 25 and correct / n >= 0.85
