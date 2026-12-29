"""Parse Cricsheet ball-by-ball JSON (format 1.3.0) into contract events.

Cricsheet data is licensed under the Open Data Commons Attribution License (ODC-BY 1.0):
https://cricsheet.org/licensing/ . Attribution is in README.md and data/processed/README.md.

Mapping decisions (documented in README "Data"):
* outcome precedence: wicket > wide > no-ball > runs off the bat.
* byes / leg-byes / penalty runs are dropped: the contract cannot express them, and a commentary
  line for "1" that is actually a leg-bye would teach the model a wrong fact.
* 5 or 7+ runs off the bat (overthrows) and "non_boundary" 4s are dropped (no contract outcome).
* "retired hurt" / "retired not out" are not dismissals and are dropped.
* super overs are skipped.
* contract v1.1 (`v11=True`, used only by `augment_v11`): non-boundary 4s/6s and 5/7 runs off the bat are
  kept (boundary=False), and wicket balls record who was out and the runs completed. The default
  (`v11=False`) is unchanged, so `build_dataset` still reproduces the v1 events exactly.
* `score` is the batting side's total BEFORE the delivery; `over` is "<completed overs>.<ball>",
  where ball counts legal deliveries, so a wide keeps the same number as the next legal ball.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

NON_DISMISSALS = {"retired hurt", "retired not out"}
RUNS_TO_OUTCOME = {0: "dot", 1: "1", 2: "2", 3: "3", 4: "4", 6: "6"}


@dataclass
class RawDelivery:
    """A delivery plus the context needed to build an event. `meta` is never shown to the model."""

    uid: str
    match_id: str
    batting_team: str
    bowling_team: str
    over: str
    score: str
    batter: str
    bowler: str
    outcome: str
    wicket_type: Optional[str]
    meta: dict[str, Any] = field(default_factory=dict)
    # contract v1.1 (only filled when parsing with v11=True)
    dismissed: Optional[str] = None
    runs: Optional[int] = None
    boundary: Optional[bool] = None


def classify(delivery: dict[str, Any]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (outcome, wicket_type, drop_reason). Exactly one of outcome/drop_reason is set."""
    runs = delivery.get("runs", {})
    extras = delivery.get("extras", {}) or {}
    wickets = [w for w in delivery.get("wickets", []) if w.get("kind") not in NON_DISMISSALS]

    if wickets:
        return "wicket", wickets[0].get("kind"), None
    if delivery.get("wickets"):
        return None, None, "non_dismissal"
    if extras.get("wides"):
        return "wide", None, None
    if extras.get("noballs"):
        return "no-ball", None, None
    if extras.get("byes") or extras.get("legbyes"):
        return None, None, "byes_legbyes"
    if extras.get("penalty"):
        return None, None, "penalty"
    if runs.get("non_boundary"):
        return None, None, "non_boundary"
    batter_runs = int(runs.get("batter", 0))
    if batter_runs not in RUNS_TO_OUTCOME:
        return None, None, "unusual_runs"
    return RUNS_TO_OUTCOME[batter_runs], None, None


def classify_v11(delivery: dict[str, Any]) -> tuple[Optional[str], Optional[str], Optional[str], dict[str, Any]]:
    """Contract v1.1 classification: (outcome, wicket_type, drop_reason, v11_fields)."""
    runs = delivery.get("runs", {})
    extras = delivery.get("extras", {}) or {}
    batter_runs = int(runs.get("batter", 0))
    wickets = [w for w in delivery.get("wickets", []) if w.get("kind") not in NON_DISMISSALS]
    clean = not (extras.get("wides") or extras.get("noballs") or extras.get("byes") or extras.get("legbyes") or extras.get("penalty"))
    if wickets:
        outcome, wtype, reason = classify(delivery)
        return outcome, wtype, reason, {"dismissed": wickets[0].get("player_out"), "runs": batter_runs if clean else None}
    if clean and runs.get("non_boundary") and batter_runs in (4, 6):
        return str(batter_runs), None, None, {"boundary": False}
    if clean and batter_runs in (5, 7):
        return str(batter_runs), None, None, {"boundary": False}
    outcome, wtype, reason = classify(delivery)
    return outcome, wtype, reason, {}


def iter_match(path: Path, competition: str, v11: bool = False) -> Iterator[tuple[Optional[RawDelivery], Optional[str]]]:
    """Yield (RawDelivery, None) for usable deliveries and (None, reason) for dropped ones."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    info = data.get("info", {})
    teams = info.get("teams", [])
    if len(teams) != 2:
        return
    match_id = path.stem
    balls_per_over = int(info.get("balls_per_over", 6))
    base_meta = {
        "competition": competition,
        "match_type": info.get("match_type"),
        "gender": info.get("gender"),
        "season": str(info.get("season")),
        "date": (info.get("dates") or [None])[0],
    }

    for inn_idx, innings in enumerate(data.get("innings", [])):
        if innings.get("super_over"):
            continue
        batting = innings["team"]
        bowling = teams[1] if teams[0] == batting else teams[0]
        total, wkts = 0, 0
        for over in innings.get("overs", []):
            over_no = int(over["over"])
            legal = 0
            for d_idx, d in enumerate(over.get("deliveries", [])):
                extras = d.get("extras", {}) or {}
                is_legal = not (extras.get("wides") or extras.get("noballs"))
                ball_no = min(legal + 1, balls_per_over)
                actual = d.get("actual_delivery")
                over_str = actual if actual else f"{over_no}.{ball_no}"
                score = f"{total}/{wkts}"

                if v11:
                    outcome, wtype, reason, extra = classify_v11(d)
                else:
                    (outcome, wtype, reason), extra = classify(d), {}
                if outcome is not None:
                    yield RawDelivery(
                        uid=f"{match_id}-{inn_idx}-{over_no}-{d_idx}",
                        match_id=match_id,
                        batting_team=batting,
                        bowling_team=bowling,
                        over=over_str,
                        score=score,
                        batter=d["batter"],
                        bowler=d["bowler"],
                        outcome=outcome,
                        wicket_type=wtype,
                        meta={**base_meta, "innings": inn_idx, "runs_total": d["runs"]["total"]},
                        **extra,
                    ), None
                else:
                    yield None, reason

                total += int(d["runs"]["total"])
                wkts += sum(1 for w in d.get("wickets", []) if w.get("kind") not in NON_DISMISSALS)
                if is_legal:
                    legal += 1


def iter_archive(folder: Path, competition: str, v11: bool = False) -> Iterator[tuple[Optional[RawDelivery], Optional[str]]]:
    for path in sorted(folder.glob("*.json")):
        yield from iter_match(path, competition, v11)
