r"""Build a fresh delivery review CSV from broadcast matches. Run from the repository root.

    python scripts/prepare_strokes.py
    python scripts/prepare_strokes.py --match T20I data/broadcast/eng_ind_t20_ds text/commentary.tsv \
        --match ODI data/broadcast/topley_odi written_deliveries.jsonl --out review.csv

Each dataset folder contains balls.jsonl and one numeric Cricsheet JSON file. TEXT is relative
to the match folder or absolute. Optional historical files only annotate the review rows.
Review fields are always blank on creation. Choose a new --out to preserve previous reviews.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from commentary.data.broadcast import cricsheet_deliveries
from commentary.data.shot_labels import labels
from commentary.data.vision_sft import join_text, read_text

ROOT = Path(__file__).resolve().parents[1] / "data/broadcast"
MATCHES = [
    ("T20I", ROOT / "eng_ind_t20_ds", "text/commentary.tsv"),
    ("ODI", ROOT / "topley_odi", "written_deliveries.jsonl"),
]
REVIEW = ("verified_time_s", "verified_shot", "verified_contact", "verified_line", "verified_length",
          "verified_variation", "verified_direction", "verified_air", "reviewer_notes")


def json_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def written_text(path, deliveries):
    if path.suffix.lower() == ".tsv":
        joined, problems = join_text(deliveries, read_text(path))
        if problems:
            raise ValueError(f"{path}: {len(problems)} alignment problems, first: {problems[0]}")
        return {key: row["text"] for key, row in joined.items()}
    by_id = {}
    for row in json_rows(path):
        uid = row["id"]
        if uid in by_id:
            raise ValueError(f"{path}: duplicate written ID {uid}")
        by_id[uid] = (row.get("reference") or row.get("text") or "").strip()
    return by_id


def adapter_splits(folder):
    """Multiple targets for the same delivery are fine within a single historical split."""
    splits = {}
    for split in ("train", "test"):
        path = folder / f"{split}.jsonl"
        if path.is_file():
            for row in json_rows(path):
                uid = row.get("delivery_id") or row["id"]
                if splits.setdefault(uid, split) != split:
                    raise ValueError(f"{folder}: {uid} in both train and test")
    complete = all((folder / f"{split}.jsonl").is_file() for split in ("train", "test"))
    return splits, "unused" if complete else "unknown"


def candidates(path, records, text):
    # An illegal delivery and its retry can have identical over.ball. Keep the per-attempt ID.
    seen = set()
    for row in json_rows(path):
        ref = row.get("cricsheet")
        if not ref or ref.get("drop") or row.get("timing") != "camera" or not row.get("delivery"):
            continue
        uid = ref["uid"]
        if row.get("id", uid) != uid or uid not in records:
            raise ValueError(f"{path}: inconsistent record ID {uid}")
        if uid in seen:
            raise ValueError(f"{path}: duplicate delivery ID {uid}")
        seen.add(uid)
        if not records[uid]["drop"] and text.get(uid):
            yield uid, row


def seconds(row, key):
    value = row["t_video"].get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{row['cricsheet']['uid']}: invalid {key} time {value}")
    return value


def match_rows(fmt, folder, source, frozen, splits, missing_split):
    files = [p for p in folder.glob("*.json") if p.stem.isdigit()]
    if len(files) != 1:
        raise ValueError(f"{folder}: expected one numeric Cricsheet JSON file, found {len(files)}")
    deliveries = cricsheet_deliveries(files[0])["deliveries"]
    records = {d["uid"]: d for d in deliveries}
    if len(records) != len(deliveries):
        raise ValueError(f"{files[0]}: duplicate record ID")
    text = written_text(folder / source, deliveries)
    before = folder / "before_finder_v2/balls.jsonl"
    previous = {uid: seconds(r, "shot") for uid, r in candidates(before, records, text)} if before.is_file() else {}
    for uid, row in candidates(folder / "balls.jsonl", records, text):
        d = records[uid]
        shot, board = seconds(row, "shot"), seconds(row, "scoreboard")
        gap = round(board - shot, 2)
        delta = round(shot - previous[uid], 2) if uid in previous else None
        weak = labels(text[uid], d["outcome"], d.get("wicket_type"))
        flags = []
        if not -0.5 <= gap <= 14:
            flags.append("check_board_gap")
        if delta is not None and abs(delta) > 0.5:
            flags.append("timing_changed")
        if row.get("outcome_scoreboard") != d["outcome"]:
            flags.append("check_result")
        if weak["shot"] in ("sweep", "scoop"):
            flags.append("rare_stroke")
        if frozen is not None and uid not in frozen:
            flags.append("new_candidate")
        if not weak["shot"]:
            flags.append("unknown_stroke")
        yield dict(delivery_id=uid, format=fmt, innings=d["innings"] + 1, batting=d["batting"],
                   over_ball=d["over"], batter=d["batter"], bowler=d["bowler"], shot_seconds=shot,
                   board_seconds=board, board_gap_s=gap, old_shot_seconds=previous.get(uid), change_s=delta,
                   board_outcome=row.get("outcome_scoreboard"), record_outcome=d["outcome"],
                   adapter_split=splits.get(uid, missing_split), flags=" | ".join(flags),
                   **{"weak_" + k: v for k, v in weak.items()}, review_status="unreviewed",
                   **dict.fromkeys(REVIEW, ""))


def build(matches, out, manifest, split_dir):
    frozen = {r["id"] for r in json_rows(manifest)} if manifest.is_file() else None
    splits, missing_split = adapter_splits(split_dir)
    rows = []
    seen = set()
    for fmt, folder, source in matches:
        start = len(rows)
        for row in match_rows(fmt, Path(folder), source, frozen, splits, missing_split):
            uid = row["delivery_id"]
            if uid in seen:
                raise ValueError(f"duplicate delivery ID {uid} across matches")
            seen.add(uid)
            rows.append(row)
        if len(rows) == start:
            raise ValueError(f"{folder}: no camera deliveries aligned to record and written commentary")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(flag for r in rows for flag in r["flags"].split(" | ") if flag)
    print(f"{out}: {len(rows)} unique deliveries. Flags: {dict(counts)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", nargs=3, action="append", metavar=("FORMAT", "DS_DIR", "TEXT"),
                        help="Repeat for each match. Replaces the two default matches.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "shot_bench.manifest.jsonl")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "topley_odi/vision_sft")
    parser.add_argument("--out", type=Path, default=ROOT / "stroke_v1/deliveries.csv")
    args = parser.parse_args(argv)
    try:
        build(args.match or MATCHES, args.out, args.manifest, args.split_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
