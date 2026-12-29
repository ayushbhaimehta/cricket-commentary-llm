"""Fine-tuning data for the vision commentator: each ball's frames, the facts, and a human commentary line.

    python -m commentary.data.vision_sft DS_DIR VIDEO TEXT_TSV --out OUT [--test-innings 1] [--kaggle-id USER/SLUG]

DS_DIR is a folder made by commentary.data.broadcast with --cricsheet (balls.jsonl and the record's JSON); VIDEO is
the same broadcast. TEXT_TSV is ball-by-ball text commentary, one delivery per row, in order within each innings:

    innings | over.ball | outcome_code | bowler | batter | event | play_description
    India batting | 4.3 | 1w | Topley | Suryakumar | 1 wide | appeal for a catch behind, ...

- **Join:** each text row is matched to the record's delivery in the same place in the innings, and kept only if the
  over label, the runs and the bowler and batter agree.
- **Frames:** only balls whose delivery the finder timed on the bowler's-end camera are used, and their frames are
  picked and cropped by the Studio's own FramePlan, so the model is trained on what it is shown at run time.
- **Target:** the text commentary, cut to the sentences the frames and facts can support: none with numbers
  (speeds, milestones), reviews, replays, umpires or over summaries. Names the prompt doesn't give become "the
  fielder", "the batter", "the bowler" or "his partner", so the model never learns to name someone it wasn't told.
- **Facts:** some prompts leave out the names, the speed or the dismissal type, as live scoreboards often do, so the
  model learns to manage without them.
- **Split:** by innings (default: the second innings is the test set), never ball by ball.
"""

from __future__ import annotations

import argparse
import json
import re
import zlib
from pathlib import Path
from typing import Any

from commentary.vision_line import MAX_WORDS, SYSTEM, tidy, user_text

NICKNAMES = {"SKY": "SA Yadav", "Sky": "SA Yadav", "Surya": "SA Yadav", "DK": "KD Karthik", "Livi": "LS Livingstone",
             "Jaddu": "RA Jadeja", "Jadeaj": "RA Jadeja", "JAdeja": "RA Jadeja", "Josh Butler": "JC Buttler"}
DROP = re.compile(
    r"\d|kph|km/h|\breview|\breplay|\bDRS\b|ball[- ]tracker|umpire|\bT sign\b|partnership|\bfifty\b|\bhundred\b|"
    r"\bcentury\b|\bRRR\b|required|\btarget\b|\btotal\b|figures|free hit|expletive|reader|"
    r"\b(?:this|the|that|an|elongated|next|last) over\b|\bin the over\b|\bover so far\b", re.I)
CODE = re.compile(r"^(\d*)(w|lb|b|nb|W)?$")


def read_text(path: str | Path) -> list[dict[str, str]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) == 7 and p[0].strip().endswith(" batting"):
            rows.append({"team": p[0].strip()[: -len(" batting")], "over": p[1].strip(), "code": p[2].strip(),
                         "bowler": p[3].strip(), "batter": p[4].strip(), "event": p[5].strip(), "text": p[6].strip()})
    return rows


def code_runs(code: str) -> int | None:
    m = CODE.match(code)
    return None if m is None else int(m.group(1) or 0)


def same_player(text_name: str, record_name: str) -> bool:
    """"Harshal" and "HV Patel", "Rohit Sharma" and "RG Sharma", "Moeen Ali" and "MM Ali"."""
    t, r = text_name.lower().split(), record_name.lower().split()
    if not t or not r:
        return False
    if t[-1] == r[-1] or text_name.lower() == record_name.lower():
        return True
    return len(t) == 1 and r[0].isalpha() and len(r[0]) <= 3 and t[0][0] == r[0][0]


def join_text(deliveries: list[dict[str, Any]], rows: list[dict[str, str]]) -> tuple[dict[str, dict], list[str]]:
    """{record uid: text row}, and what didn't agree. Rows and deliveries are paired in order within each innings."""
    out: dict[str, dict] = {}
    problems: list[str] = []
    teams = list(dict.fromkeys(d["batting"] for d in deliveries))
    for team in teams:
        ds = [d for d in deliveries if d["batting"] == team]
        ts = [r for r in rows if r["team"] == team]
        if len(ds) != len(ts):
            problems.append(f"{team}: {len(ds)} deliveries in the record, {len(ts)} text rows")
        for d, r in zip(ds, ts):
            runs = d["after"][0] - d["before"][0]
            why = [w for w, bad in (("over", d["over"] != r["over"]), ("runs", code_runs(r["code"]) != runs),
                                    ("bowler", not same_player(r["bowler"], d["bowler"])),
                                    ("batter", not same_player(r["batter"], d["batter"]))) if bad]
            if why:
                problems.append(f"{team} {d['over']}: {', '.join(why)} differ ({r['over']} {r['code']} {r['bowler']} "
                                f"to {r['batter']})")
            else:
                out[d["uid"]] = r
    return out, problems


def aliases(record_name: str, extra: set[str]) -> set[str]:
    parts = record_name.split()
    out = {record_name, parts[-1]} | extra
    if len(parts) > 1 and not (parts[0].isupper() and len(parts[0]) <= 3):
        out.add(parts[0])  # "Ravi Bishnoi": "Ravi" too; "SA Yadav": not "SA"
    out |= {nick for nick, who in NICKNAMES.items() if who == record_name}
    return {a for a in out if len(a) >= 2}


def clean_target(text: str, roles: dict[str, set[str]], umpires: list[str] = ()) -> str | None:
    """The sentences of `text` a model could say from the frames and the facts, with names it isn't given replaced.
    roles: {"<what to write>": aliases}, e.g. {"Kohli": {"Kohli", "V Kohli"}, "the fielder": {"Roy", "JJ Roy"}}."""
    drop = DROP if not umpires else re.compile(DROP.pattern + "|" + "|".join(re.escape(u) for u in umpires), re.I)
    subs = sorted(((a, say) for say, names in roles.items() for a in names), key=lambda x: -len(x[0]))
    out: list[str] = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if not s or drop.search(s):
            continue
        for alias, say in subs:
            s = re.sub(rf"(?<![\w']){re.escape(alias)}('s)?(?![\w])",
                       lambda m, say=say: say + (m.group(1) or ""), s)
        if len(" ".join(out + [s]).split()) > MAX_WORDS:
            if not out:
                out.append(tidy(s))
            break
        out.append(s)
    line = re.sub(r"\s+", " ", " ".join(out)).strip()
    if len(line.split()) < 3:
        return None
    return line[0].upper() + line[1:]


def keep(uid: str, what: str, share: float) -> bool:
    """Deterministic coin per ball and field: True for about `share` of balls."""
    return (zlib.crc32(f"{uid}:{what}".encode()) % 1000) < share * 1000


def example(row: dict[str, Any], text: dict[str, str], players: dict[str, set[str]], umpires: list[str],
            teams: dict[str, str]) -> dict[str, Any] | None:
    """The prompt's event and the cleaned target for one ball; None if no sentence of the text can be used."""
    uid = row["cricsheet"]["uid"]
    event = json.loads(json.dumps(row["event"]))
    mc, d = event["match_context"], event["delivery"]
    batter_rec, bowler_rec = mc["batter"], mc["bowler"]
    names = keep(uid, "names", 0.75)
    mc["batter"], mc["bowler"] = (text["batter"], text["bowler"]) if names else (None, None)
    if d.get("speed_kmh") and not keep(uid, "speed", 0.7):
        d["speed_kmh"] = None
    if d["outcome"] == "wicket" and d.get("wicket_type") and not keep(uid, "how_out", 0.5):
        d["wicket_type"] = None
    batting = teams[batter_rec]
    roles: dict[str, set[str]] = {}
    for p, al in players.items():
        if p == batter_rec:
            roles.setdefault(text["batter"] if names else "the batter", set()).update(al | {text["batter"]})
        elif p == bowler_rec:
            roles.setdefault(text["bowler"] if names else "the bowler", set()).update(al | {text["bowler"]})
        else:
            roles.setdefault("his partner" if teams[p] == batting else "the fielder", set()).update(al)
    target = clean_target(text["text"], roles, umpires)
    if target is None:
        return None
    return {"event": event, "target": target}


def build(ds_dir: str, video: str, text_tsv: str, out: str, test_innings: int = 1, log=print) -> dict[str, Any]:
    from commentary.data.broadcast import cricsheet_deliveries
    from commentary.studio.views import Delivery, FramePlan, grab_from_video

    ds, outd = Path(ds_dir), Path(out)
    (outd / "frames").mkdir(parents=True, exist_ok=True)
    record = next(p for p in ds.glob("*.json") if p.stem.isdigit())
    cs = cricsheet_deliveries(record)
    info = json.loads(record.read_text(encoding="utf-8")).get("info", {})
    umpires = [u.split()[-1] for u in info.get("officials", {}).get("umpires", [])]
    teams = {p: t for t, ps in info.get("players", {}).items() for p in ps}
    rows_text = read_text(text_tsv)
    joined, problems = join_text(cs["deliveries"], rows_text)
    used_names: dict[str, set[str]] = {}
    by_uid = {d["uid"]: d for d in cs["deliveries"]}
    for uid, r in joined.items():
        used_names.setdefault(by_uid[uid]["batter"], set()).add(r["batter"])
        used_names.setdefault(by_uid[uid]["bowler"], set()).add(r["bowler"])
    players = {p: aliases(p, used_names.get(p, set())) for p in teams}

    balls = [json.loads(x) for x in (ds / "balls.jsonl").read_text(encoding="utf-8").splitlines()]
    plan = FramePlan()
    n_shot, n_after = plan.n_shot(), len(plan.after)
    counts = {"balls": len(balls), "text_rows": len(rows_text), "text_joined": len(joined),
              "no_camera_delivery": 0, "not_in_record": 0, "record_drop": 0, "no_text": 0, "no_usable_sentence": 0,
              "no_frames": 0}
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for row in balls:
        rec = row.get("cricsheet")
        if rec is None:
            counts["not_in_record"] += 1
            continue
        if rec["drop"]:
            counts["record_drop"] += 1
            continue
        if row["timing"] != "camera" or not row.get("delivery"):
            counts["no_camera_delivery"] += 1
            continue
        text = joined.get(rec["uid"])
        if text is None:
            counts["no_text"] += 1
            continue
        ex = example(row, text, players, umpires, teams)
        if ex is None:
            counts["no_usable_sentence"] += 1
            continue
        dd = row["delivery"]
        d = Delivery(dd["id"], dd["t_start"], dd["t_end"], dd["t_shot"], dd["zoom"], 0)
        frames = grab_from_video(video, plan.times(d, row["outcome"], row["t_video"]["scoreboard"]))
        if len(frames) < n_shot + n_after:
            counts["no_frames"] += 1
            continue
        images = []
        for k, (_, jpg) in enumerate(frames):
            name = f"frames/{rec['uid']}_{k}.jpg"
            (outd / name).write_bytes(jpg)
            images.append(name)
        n_extra = len(frames) - n_shot - n_after
        split = "test" if rec["innings"] == test_innings else "train"
        splits[split].append({
            "id": rec["uid"], "innings": rec["innings"], "over": row["over"], "outcome": row["outcome"],
            "images": images, "n_shot": n_shot, "n_after": n_after, "system": SYSTEM,
            "user": user_text(ex["event"], n_shot, n_after, n_extra), "target": ex["target"], "event": ex["event"],
            "reference": text["text"], "audio_call": row.get("call") or "", "frames_t": [round(t, 2) for t, _ in frames],
        })
    for name, items in splits.items():
        with open(outd / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {**counts, "train": len(splits["train"]), "test": len(splits["test"]), "test_innings": test_innings,
             "join_problems": problems,
             "by_outcome": {s: dict(sorted(_count(x["outcome"] for x in v).items())) for s, v in splits.items()}}
    (outd / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(f"vision sft: {stats['train']} train, {stats['test']} test -> {outd}")
    return stats


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds_dir")
    ap.add_argument("video")
    ap.add_argument("text_tsv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-innings", type=int, default=1, help="innings index (0 or 1) held out for testing")
    ap.add_argument("--kaggle-id", default=None, help="also write dataset-metadata.json for a private Kaggle dataset")
    a = ap.parse_args()
    s = build(a.ds_dir, a.video, a.text_tsv, a.out, a.test_innings)
    if a.kaggle_id:
        meta = {"title": a.kaggle_id.split("/")[-1], "id": a.kaggle_id, "licenses": [{"name": "other"}]}
        (Path(a.out) / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "join_problems"}, indent=1))


if __name__ == "__main__":
    main()
