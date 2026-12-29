"""Contract v1.1 dataset: the v1 events plus the cases v1 could not express.

    python -m commentary.data.augment_v11            # data/processed -> data/processed_v11

Why augment instead of rebuilding: `build_dataset` samples in one streaming pass, so adding new
outcomes to its pool would reshuffle every split. Augmenting keeps val/test byte-identical, so the
iteration-1 and iteration-2 models are compared on exactly the same 600 test events.

What changes (docs/ITERATION2.md):
* train, enriched: every v1 wicket row gets `dismissed` (only when it was the non-striker; "non-striker"
  when the event's names were nulled) and `runs` (only when runs were completed). Rows whose prompt
  changes lose their v1 teacher line and are regenerated.
* train, added: every non-boundary 4/6 and 5/7-run ball from train matches, plus run-outs of the
  non-striker or after completed runs, up to RUN_OUT_TARGET run-outs in train.
* hard (new test slice, test matches only): the same kinds of balls, plus the v1 test run-outs enriched.
* val, test: copied unchanged.
Overthrow / all-run balls get their synthetic speed / line / length / shot from the "2" tables (a push
or a drive into the field), not the boundary tables.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path

from tqdm import tqdm

from ..prompt import NON_STRIKER, render_event
from .build_dataset import ARCHIVES, split_of
from .cricsheet import RawDelivery, iter_archive
from .synth import bowler_type as bowlers_fallback
from .synth import synthesize

RUN_OUT_TARGET = 600  # run-outs in train after augmentation (v1 had 160)
HARD_RUN_OUTS = 150
SEED = 13


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def v11_fields(event: dict, raw: RawDelivery) -> dict:
    """The v1.1 delivery fields for an event, given its Cricsheet delivery."""
    d, batter = event["delivery"], event["match_context"]["batter"]
    out: dict = {}
    if d["outcome"] == "wicket":
        if raw.dismissed and raw.dismissed != raw.batter:
            out["dismissed"] = raw.dismissed if batter else NON_STRIKER  # names nulled -> name unknown too
        if raw.runs:
            out["runs"] = raw.runs
    elif raw.boundary is False:
        out["boundary"] = False
    return out


def new_event(raw: RawDelivery, kinds: dict) -> dict:
    synth_raw = replace(raw, outcome="2") if raw.boundary is False else raw
    event = synthesize(synth_raw, kinds)
    event["delivery"]["outcome"] = raw.outcome
    event["delivery"].update(v11_fields(event, raw))
    return event


def row(raw: RawDelivery, split: str, kinds: dict, event: dict | None = None) -> dict:
    meta = {**raw.meta, "bowler_type": kinds.get(raw.bowler, "hash:" + bowlers_fallback(raw.bowler)), "v11": True}
    return {"id": raw.uid, "match_id": raw.match_id, "split": split, "meta": meta, "event": event or new_event(raw, kinds)}


def is_hard(raw: RawDelivery) -> bool:
    if raw.boundary is False:
        return True
    return raw.outcome == "wicket" and raw.wicket_type == "run out" and ((raw.dismissed and raw.dismissed != raw.batter) or bool(raw.runs))


def build(src: Path, raw_dir: Path, out: Path, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    v1 = {s: load_jsonl(src / f"events_{s}.jsonl") for s in ("train", "val", "test")}
    v1_ids = {r["id"] for rows in v1.values() for r in rows}
    wicket_ids = {r["id"] for s in ("train", "test") for r in v1[s] if r["event"]["delivery"]["outcome"] == "wicket"}
    kinds = json.loads((src / "bowler_types.json").read_text(encoding="utf-8")) if (src / "bowler_types.json").exists() else {}
    kinds = kinds.get("kinds", kinds) if isinstance(kinds, dict) else {}

    by_uid: dict[str, RawDelivery] = {}
    candidates: dict[str, dict[str, list[RawDelivery]]] = {s: {"non_boundary": [], "run_out": []} for s in ("train", "test")}
    for folder, comp, _ in ARCHIVES:
        for raw, _reason in tqdm(iter_archive(raw_dir / folder, comp, v11=True), desc=comp, unit=" balls", mininterval=5):
            if raw is None:
                continue
            if raw.uid in wicket_ids:
                by_uid[raw.uid] = raw
            split = split_of(raw.match_id)
            if raw.uid in v1_ids or split == "val" or not is_hard(raw):
                continue
            candidates[split]["non_boundary" if raw.boundary is False else "run_out"].append(raw)

    stats: dict = {"seed": seed, "candidates": {s: {k: len(v) for k, v in c.items()} for s, c in candidates.items()}}

    # train: enrich v1 wicket rows, then add new hard cases
    train, changed = [], []
    for r in v1["train"]:
        raw = by_uid.get(r["id"])
        if raw is not None:
            before = render_event(r["event"])
            r = {**r, "event": {**r["event"], "delivery": {**r["event"]["delivery"], **v11_fields(r["event"], raw)}}}
            if render_event(r["event"]) != before:
                changed.append(r["id"])
        train.append(r)
    v1_run_outs = sum(r["event"]["delivery"].get("wicket_type") == "run out" for r in v1["train"])
    ro = candidates["train"]["run_out"]
    non_striker = [x for x in ro if x.dismissed != x.batter]
    with_runs = [x for x in ro if x.dismissed == x.batter]
    rng.shuffle(non_striker)
    rng.shuffle(with_runs)
    need = max(0, RUN_OUT_TARGET - v1_run_outs)
    picked = non_striker[: need // 2 + need % 2] + with_runs[: need // 2]
    added = [row(x, "train", kinds) for x in candidates["train"]["non_boundary"] + picked]
    train += added
    rng.shuffle(train)

    # hard slice: test matches only
    test_ro = candidates["test"]["run_out"]
    rng.shuffle(test_ro)
    hard = [row(x, "hard", kinds) for x in candidates["test"]["non_boundary"] + test_ro[:HARD_RUN_OUTS]]
    for r in v1["test"]:  # the v1 test run-outs, now with who was out / runs completed
        raw = by_uid.get(r["id"])
        if raw is not None and is_hard(raw):
            ev = {**r["event"], "delivery": {**r["event"]["delivery"], **v11_fields(r["event"], raw)}}
            hard.append({**r, "split": "hard", "meta": {**r["meta"], "v11": True, "from_v1_test": True}, "event": ev})

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "events_train.jsonl", train)
    write_jsonl(out / "events_hard.jsonl", hard)
    for s in ("val", "test"):
        shutil.copy(src / f"events_{s}.jsonl", out / f"events_{s}.jsonl")
    for f in ("bowler_types.json",):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    # v1 teacher lines carry over, except for rows whose prompt changed (they are regenerated)
    drop = set(changed)
    for s in ("train", "val", "test"):
        p = src / f"teacher_raw_{s}.jsonl"
        if p.exists():
            write_jsonl(out / f"teacher_raw_{s}.jsonl", [t for t in load_jsonl(p) if not (s == "train" and t["id"] in drop)])

    def kinds_of(rows: list[dict]) -> dict:
        c = Counter()
        for r in rows:
            d = r["event"]["delivery"]
            if d.get("boundary") is False or d["outcome"] in ("5", "7"):
                c[f"non_boundary_{d['outcome']}"] += 1
            if d.get("wicket_type") == "run out":
                c["run_out"] += 1
                c["run_out_non_striker"] += bool(d.get("dismissed"))
                c["run_out_with_runs"] += bool(d.get("runs"))
        return dict(c)

    stats.update(
        {
            "train": {"n": len(train), "v1_rows": len(v1["train"]), "enriched_prompt_changed": len(changed), "added": len(added), **kinds_of(train)},
            "hard": {"n": len(hard), "from_v1_test": sum(bool(r["meta"].get("from_v1_test")) for r in hard), **kinds_of(hard)},
            "val": {"n": len(v1["val"]), "unchanged": True},
            "test": {"n": len(v1["test"]), "unchanged": True},
            "train_hard_match_overlap": len({r["match_id"] for r in train} & {r["match_id"] for r in hard}),
        }
    )
    (out / "events_v11_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/processed"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw/cricsheet"))
    ap.add_argument("--out", type=Path, default=Path("data/processed_v11"))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    print(json.dumps(build(a.src, a.raw, a.out, a.seed), indent=2))


if __name__ == "__main__":
    main()
