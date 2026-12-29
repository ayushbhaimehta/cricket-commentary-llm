"""Build the event dataset: sample Cricsheet deliveries, synthesize tracking fields, dedup, split.

Usage:
    python -m commentary.data.build_dataset --raw data/raw/cricsheet --out data/processed --n 12000

Design choices (see README "Data"):
* Split by MATCH (hash of match id), not by delivery, so no match contributes to both train and
  test. Deliveries in one match share teams/players/score progressions; a per-delivery split would
  leak them and inflate test scores.
* Stratified by outcome with fixed quotas. The natural distribution is ~40% dots/singles and only
  ~0.4% no-balls; uniform sampling would leave the model with a few dozen examples of rare outcomes.
  The same quotas apply to the test set so every outcome gets a meaningful number of test cases.
* Weighted reservoir sampling (Efraimidis-Spirakis A-Res) over a single streaming pass, so memory
  stays bounded regardless of archive size, and competitions are re-weighted (IPL up, ODI down)
  to match the T20-heavy footage the vision app processes.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from . import bowlers
from .cricsheet import iter_archive
from .synth import bowler_type as bowlers_fallback
from .synth import synthesize

ARCHIVES = [("t20s_json", "T20I", 1.0), ("ipl_json", "IPL", 3.3), ("odis_json", "ODI", 0.55)]

OUTCOME_QUOTA = {
    "dot": 0.20,
    "1": 0.17,
    "2": 0.08,
    "3": 0.03,
    "4": 0.15,
    "6": 0.10,
    "wicket": 0.15,
    "wide": 0.07,
    "no-ball": 0.05,
}
SPLITS = {"train": (0, 90), "val": (90, 95), "test": (95, 100)}


def split_of(match_id: str) -> str:
    bucket = int(hashlib.sha256(match_id.encode()).hexdigest(), 16) % 100
    for name, (lo, hi) in SPLITS.items():
        if lo <= bucket < hi:
            return name
    raise AssertionError(bucket)


def canonical(event: dict) -> str:
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


def build(raw_dir: Path, out_dir: Path, n_total: int, seed: int) -> dict:
    rng = random.Random(seed)
    quotas = {
        (split, outcome): max(1, round(n_total * (hi - lo) / 100 * frac))
        for split, (lo, hi) in SPLITS.items()
        for outcome, frac in OUTCOME_QUOTA.items()
    }
    heaps: dict[tuple[str, str], list] = defaultdict(list)
    seen, dropped = Counter(), Counter()
    counter = 0

    for folder, comp, weight in ARCHIVES:
        path = raw_dir / folder
        if not path.exists():
            raise SystemExit(f"missing {path}; download it from https://cricsheet.org/downloads/{folder}.zip")
        for raw, reason in tqdm(iter_archive(path, comp), desc=comp, unit=" balls", mininterval=2):
            if raw is None:
                dropped[reason] += 1
                continue
            seen[(comp, raw.outcome)] += 1
            key = (split_of(raw.match_id), raw.outcome)
            k = quotas[key]
            score = rng.random() ** (1.0 / weight)  # A-Res key: keep the k largest
            counter += 1
            heap = heaps[key]
            if len(heap) < k:
                heapq.heappush(heap, (score, counter, raw))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, counter, raw))

    out_dir.mkdir(parents=True, exist_ok=True)
    kinds = bowlers.infer(raw_dir, out_dir / "bowler_types.json")
    stats: dict = {"seed": seed, "n_target": n_total, "dropped": dict(dropped), "seen": {f"{c}|{o}": v for (c, o), v in seen.items()}}
    dup_events = 0
    canon_seen: set[str] = set()
    for split in SPLITS:
        rows = []
        for outcome in OUTCOME_QUOTA:
            for _, _, raw in heaps[(split, outcome)]:
                event = synthesize(raw, kinds)
                c = canonical(event)
                if c in canon_seen:
                    dup_events += 1
                    continue
                canon_seen.add(c)
                meta = {**raw.meta, "bowler_type": kinds.get(raw.bowler, "hash:" + bowlers_fallback(raw.bowler))}
                rows.append({"id": raw.uid, "match_id": raw.match_id, "split": split, "meta": meta, "event": event})
        rows.sort(key=lambda r: r["id"])
        random.Random(seed).shuffle(rows)
        with open(out_dir / f"events_{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[split] = {
            "n": len(rows),
            "matches": len({r["match_id"] for r in rows}),
            "by_outcome": dict(Counter(r["event"]["delivery"]["outcome"] for r in rows)),
            "by_competition": dict(Counter(r["meta"]["competition"] for r in rows)),
            "field_presence": {
                f: round(sum(r["event"]["delivery"][f] is not None for r in rows) / max(1, len(rows)), 3)
                for f in ("speed_kmh", "line", "length", "shot")
            },
            "names_present": round(sum(r["event"]["match_context"]["batter"] is not None for r in rows) / max(1, len(rows)), 3),
        }
    stats["duplicate_events_dropped"] = dup_events
    train_m = {json.loads(l)["match_id"] for l in open(out_dir / "events_train.jsonl", encoding="utf-8")}
    test_m = {json.loads(l)["match_id"] for l in open(out_dir / "events_test.jsonl", encoding="utf-8")}
    stats["train_test_match_overlap"] = len(train_m & test_m)
    (out_dir / "events_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw/cricsheet"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--n", type=int, default=12000, help="total events across all splits")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    stats = build(args.raw, args.out, args.n, args.seed)
    print(json.dumps({k: stats[k] for k in ("train", "val", "test", "duplicate_events_dropped", "train_test_match_overlap", "dropped")}, indent=2))


if __name__ == "__main__":
    main()
