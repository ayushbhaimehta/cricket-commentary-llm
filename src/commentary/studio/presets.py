"""Scoreboard layouts measured on real broadcasts (normalised [x, y, w, h] boxes, see scoreboard.py).

The score box covers the digits only (not the team name or the box border): it is read with a digits-only OCR
pass. A capture that is cropped or letterboxed differently needs its own boxes: layout.py finds them, or they are drawn in the UI.
Layouts that worked on a clip are kept in layouts.json in the Studio's data folder and offered beside these.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

log = logging.getLogger("studio.presets")

PRESETS: dict[str, dict] = {
    "channel9-2017": {
        "label": "Channel 9 / Cricket Australia, 2016-17 (bottom bar)",
        "fmt": "wkts/runs",
        "regions": {
            "score": [0.194, 0.882, 0.075, 0.037],
            "overs": [0.755, 0.876, 0.121, 0.050],
            "batters": [0.277, 0.876, 0.325, 0.050],
            "bowler": [0.606, 0.876, 0.146, 0.050],
        },
    },
    "sky-2022": {
        # measured on ENG v IND, 3rd T20I 2022 (1920x1080). Names are printed in mixed case, which the name reader
        # takes for OCR noise, so there is no batters box; the bowler box is read for its speed graphic ("120 kph").
        # The overs box runs on into "Run Rate"/"Target" (cut off by parse_overs) to take in "Need 74 from 33 balls".
        "label": "Sky Sports, England 2022 (bottom bar)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.134, 0.926, 0.065, 0.039],
            "overs": [0.204, 0.926, 0.160, 0.039],
            "bowler": [0.797, 0.926, 0.146, 0.039],
        },
    },
    "nz-2022": {
        # measured on NZ v IND, 1st ODI, Auckland 2022 (1920x1080). The batters are on two rows with their own scores,
        # which tell who faced each ball (matchwriter.py)
        "label": "New Zealand home matches 2022 (black and pink bar)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.128, 0.864, 0.088, 0.042],
            "overs": [0.129, 0.907, 0.063, 0.030],
            "batters": [0.222, 0.858, 0.187, 0.084],
            "bowler": [0.682, 0.858, 0.190, 0.038],
        },
    },
    "wi-2022": {
        # measured on WI v IND, 1st ODI, Trinidad 2022 (1280x720)
        "label": "West Indies home matches 2022 (two coloured bars)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.355, 0.905, 0.068, 0.040],
            "overs": [0.353, 0.880, 0.034, 0.026],
            "batters": [0.153, 0.884, 0.197, 0.062],
            "bowler": [0.655, 0.884, 0.205, 0.032],
        },
    },
    "wi-2026": {
        # measured on WI v NZ, 1st ODI, Guyana and WI v SL, 2nd Test, Antigua 2026 (1920x1080)
        "label": "West Indies home matches 2026 (score in the middle)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.4716, 0.8750, 0.0792, 0.0430],
            "overs": [0.4692, 0.9170, 0.0864, 0.0310],
            "batters": [0.1400, 0.8745, 0.2970, 0.0700],
            "bowler": [0.5755, 0.8745, 0.1400, 0.0340],
        },
    },
    "eng-2013": {
        # measured on ENG v NZ, 1st T20I, The Oval 2013 (1280x720). The speed ("79.3 MPH") shows in the overs box for a while
        "label": "England home matches 2013 (blue and white bars)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.3, 0.8694, 0.0797, 0.0472],
            "overs": [0.3828, 0.8694, 0.0813, 0.0472],
            "batters": [0.2125, 0.9194, 0.3281, 0.0417],
            "bowler": [0.6906, 0.9194, 0.2, 0.0417],
        },
    },
    "wt20-2016": {
        # measured on IND v BAN, World T20, Bengaluru 2016 (1280x720). The names give way to "need 11 more runs" late in a chase
        "label": "World T20 2016 (bottom bar)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.2797, 0.8667, 0.0641, 0.0444],
            "overs": [0.3461, 0.8667, 0.0492, 0.0444],
            "batters": [0.4328, 0.8639, 0.1812, 0.0944],
            "bowler": [0.625, 0.8667, 0.1797, 0.0444],
        },
    },
    "icc-2019": {
        "label": "ICC Cricket World Cup 2019 (bottom bar)",
        "fmt": "runs/wkts",
        "regions": {
            "score": [0.267, 0.872, 0.055, 0.038],
            "overs": [0.357, 0.872, 0.037, 0.038],
        },
    },
}


def _same(a: list[float], b: list[float]) -> float:
    """How much two boxes share, 0 to 1."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0.0, w) * max(0.0, h)
    return both / (a[2] * a[3] + b[2] * b[3] - both)


def alike(a: dict, b: dict) -> bool:
    """The same scoreboard, give or take how the boxes were drawn."""
    return a["fmt"] == b["fmt"] and all(_same(a["regions"][f], b["regions"][f]) > 0.45 for f in ("score", "overs"))


def mine(data: Path) -> dict[str, dict]:
    """The layouts that worked on clips before."""
    try:
        return json.loads((data / "layouts.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember(data: Path, regions: dict[str, list[float]], fmt: str, clip: str) -> str | None:
    """Keep a layout that found balls. One that is already known is not kept twice; boxes drawn better replace the earlier ones."""
    if fmt == "auto" or not {"score", "overs"} <= regions.keys():
        return None
    new, own = {"label": f"From {Path(clip).stem[:60]}", "fmt": fmt, "regions": regions}, mine(data)
    if any(alike(new, p) for p in PRESETS.values()):
        return None
    key = next((k for k, p in own.items() if alike(new, p)), None)
    if key is not None and len(own[key]["regions"]) > len(regions):
        return key
    if key is not None:
        new["label"] = own[key]["label"]
    key = key or f"mine-{uuid.uuid4().hex[:8]}"
    own[key] = new
    tmp = data / "layouts.json.tmp"
    tmp.write_text(json.dumps(own, indent=1), encoding="utf-8")
    tmp.replace(data / "layouts.json")
    log.info("layout %s kept", key)
    return key
