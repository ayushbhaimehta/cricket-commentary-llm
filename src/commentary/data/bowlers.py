"""Infer pace vs spin per bowler from usage patterns in Cricsheet (weak supervision).

Cricsheet has no bowling-style field and scraping player profiles is off the table, so we infer it:
* stumpings happen almost only off spinners (keeper standing up) -> strong spin signal;
* pace bowlers bowl a disproportionate share of powerplay and death overs, spinners the middle overs.

`phase_ratio` = (share of a bowler's balls in powerplay+death overs) / (that share for an "average"
bowler in the same formats). ratio >= threshold -> pace. Accuracy is checked against a small list of
well-known bowlers in tests/test_bowlers.py and reported in README.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

# (powerplay overs, death overs) as 0-based over indices, per format
PHASES = {
    "T20": (range(0, 6), range(15, 20)),
    "ODI": (range(0, 10), range(40, 50)),
}
MIN_BALLS = 120
THRESHOLD = 0.8  # phase ratio below this -> spin
STUMPING_RATE = 0.8  # stumpings per 1000 balls at or above this -> spin


def collect(folders: list[tuple[Path, str]]) -> dict[str, dict]:
    stats: dict[str, dict] = defaultdict(lambda: {"balls": 0, "phase": 0, "expected": 0.0, "stumpings": 0})
    for folder, fmt in folders:
        pp, death = PHASES[fmt]
        n_overs = 20 if fmt == "T20" else 50
        base_share = (len(pp) + len(death)) / n_overs
        for path in folder.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            for inn in data.get("innings", []):
                if inn.get("super_over"):
                    continue
                for over in inn.get("overs", []):
                    o = int(over["over"])
                    in_phase = o in pp or o in death
                    for d in over.get("deliveries", []):
                        s = stats[d["bowler"]]
                        s["balls"] += 1
                        s["phase"] += in_phase
                        s["expected"] += base_share
                        s["stumpings"] += sum(1 for w in d.get("wickets", []) if w.get("kind") == "stumped")
    return dict(stats)


def classify(s: dict) -> str | None:
    if s["balls"] < MIN_BALLS:
        return None
    if 1000 * s["stumpings"] / s["balls"] >= STUMPING_RATE:
        return "spin"
    ratio = s["phase"] / max(1e-9, s["expected"])
    return "pace" if ratio >= THRESHOLD else "spin"


def infer(raw_dir: Path, out_path: Path | None = None) -> dict[str, str]:
    folders = [(raw_dir / "t20s_json", "T20"), (raw_dir / "ipl_json", "T20"), (raw_dir / "odis_json", "ODI")]
    stats = collect([f for f in folders if f[0].exists()])
    kinds = {name: k for name, s in stats.items() if (k := classify(s))}
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"kinds": kinds, "stats": {n: {**s, "ratio": round(s["phase"] / max(1e-9, s["expected"]), 3)} for n, s in stats.items() if s["balls"] >= MIN_BALLS}}, indent=0, sort_keys=True),
            encoding="utf-8",
        )
    return kinds
