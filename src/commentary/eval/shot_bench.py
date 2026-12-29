"""Can a vision model see the shot? A benchmark on real broadcast deliveries, labelled from text commentary.

    # 1. frames and requests in DIR (the private Kaggle dataset), labels and text in DIR.manifest.jsonl (stays here)
    python -m commentary.eval.shot_bench build --match t20 VIDEO DS_DIR TEXT [--match odi ...] --out DIR
    # 2. run DIR/requests.jsonl on a GPU: notebooks/kaggle/05_shot_benchmark.py
    # 3. score
    python -m commentary.eval.shot_bench score DIR.manifest.jsonl results.jsonl --out reports/vision/shot_bench.json

- **Balls:** every ball the finder timed on the bowler's-end camera, that the Cricsheet record confirms and the text
  commentary describes. DS_DIR is a `commentary.data.broadcast --cricsheet` folder; TEXT is the text commentary,
  a .tsv as `commentary.data.vision_sft` reads it, or a .jsonl of {id: record uid, reference: text}.
- **Labels:** `commentary.data.shot_labels` on the text: length, stroke, contact, in the air, side. A field the text
  doesn't settle isn't scored.
- **Frame plans:** "A" is the Studio's (3 frames around the deepest zoom, middle crop); "B" four tighter crops of
  the batter from just before to just after the stroke (contact is typically 0.1-0.4 s after the deepest zoom).
  Both add the same two frames after the camera cut.
- **Variants:** "vision" hides the outcome, so the answer is what the frames show; "facts" gives the scoreboard's
  outcome and the wicket frames, as the Studio does once the scoreboard has changed.
- **What a line would say** (`line_shot`): the answer and the text's labels both go through the Studio's mapping to
  the commentary model's shot names (`vision.to_delivery`, with the ball's outcome). A named shot is the right kind
  when the stroke and the contact agree ("cover drive" for an "on drive" is the right kind; "missed drive" for a
  "cover drive", or "pull" for a "cut", is not). This is what `VISION_FIELDS=shot` would put in the lines.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from commentary.data.shot_labels import labels as text_labels
from commentary.studio.views import BATTER_CROP, FramePlan
from commentary.studio.vision import FIELDS, parse, request_body, to_delivery

PLANS = {"A": FramePlan(), "B": FramePlan(shot=(-0.1, 0.1, 0.3, 0.5), shot_box=BATTER_CROP)}

# Every name vision.shot_name can give, as the (stroke, contact) a line claims; "played and missed" names no stroke.
KIND: dict[str, tuple[str | None, str]] = {
    **{n: ("drive", "hit") for n in ("drive", "cover drive", "straight drive", "on drive", "lofted drive")},
    "edged drive": ("drive", "edged"), "missed drive": ("drive", "missed"),
    **{n: ("cut", "hit") for n in ("cut", "late cut", "upper cut")},
    "pull": ("pull", "hit"), "mistimed pull": ("pull", "edged"), "top-edged hook": ("pull", "edged"),
    "sweep": ("sweep", "hit"), "slog sweep": ("sweep", "hit"), "missed sweep": ("sweep", "missed"),
    "flick": ("flick", "hit"), "glance": ("flick", "hit"), "missed flick": ("flick", "missed"),
    **{n: ("defend", "hit") for n in ("defensive push", "nudge to leg", "push into the off side")},
    "slog": ("slog", "hit"), "scoop": ("scoop", "hit"), "left alone": ("leave", "left"),
    "played and missed": (None, "missed"),
}


def same_kind(said: str, truth: str) -> bool:
    (fs, cs), (ft, ct) = KIND[said], KIND[truth]
    return cs == ct and (fs == ft or fs is None or ft is None)


# The questions, the allowed answers and their parsing are the Studio's own (commentary.studio.vision), so this
# measures exactly what the Studio sends. max_tokens 120 as in the first Kaggle run (the answer is ~70 tokens).
MAX_TOKENS = 120


# ---------------------------------------------------------------- build (needs OpenCV: run in the dataset container)

def _text_rows(ds: Path, text: Path, deliveries: list[dict[str, Any]]) -> dict[str, str]:
    if text.suffix == ".tsv":
        from commentary.data.vision_sft import join_text, read_text

        joined, _ = join_text(deliveries, read_text(text))
        return {uid: r["text"] for uid, r in joined.items()}
    rows = [json.loads(x) for x in text.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["id"]: r.get("reference") or r.get("text") or "" for r in rows}


def build(matches: list[tuple[str, str, str, str]], out: str, log=print) -> dict[str, Any]:
    import cv2

    from commentary.data.broadcast import cricsheet_deliveries
    from commentary.studio.views import Delivery, crop_jpeg

    outd = Path(out)
    (outd / "frames").mkdir(parents=True, exist_ok=True)
    manifest, requests, counts = [], [], Counter()
    for name, video, ds_dir, text in matches:
        ds = Path(ds_dir)
        record = next(p for p in ds.glob("*.json") if p.stem.isdigit())
        deliveries = cricsheet_deliveries(record)["deliveries"]
        by_uid = {d["uid"]: d for d in deliveries}
        texts = _text_rows(ds, Path(text), deliveries)
        balls = [json.loads(x) for x in (ds / "balls.jsonl").read_text(encoding="utf-8").splitlines()]
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        for row in balls:
            rec = row.get("cricsheet")
            if not rec or rec.get("drop") or row.get("timing") != "camera" or not row.get("delivery"):
                counts[f"{name}: no camera delivery or not in the record"] += 1
                continue
            uid, d = rec["uid"], row["delivery"]
            if not texts.get(uid):
                counts[f"{name}: no text"] += 1
                continue
            r = by_uid[uid]
            lab = text_labels(texts[uid], r["outcome"], r.get("wicket_type"))
            delivery = Delivery(d["id"], d["t_start"], d["t_end"], d["t_shot"], d["zoom"], 0)
            plans = {}
            for pname, plan in PLANS.items():
                wanted = plan.times(delivery, r["outcome"], row["t_video"]["scoreboard"])
                names = []
                for k, (t, box) in enumerate(wanted):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
                    ok, img = cap.read()
                    if not ok:
                        break
                    fn = f"frames/{uid}_{pname}{k}.jpg"
                    (outd / fn).write_bytes(crop_jpeg(img, box))
                    names.append(fn)
                n_shot, n_after = len(plan.shot), len(plan.after)
                if len(names) < n_shot + n_after:
                    break
                plans[pname] = {"shot": names[:n_shot], "after": names[n_shot:n_shot + n_after],
                                "extra": names[n_shot + n_after:]}
            if len(plans) < len(PLANS):
                counts[f"{name}: frames unreadable"] += 1
                continue
            counts[f"{name}: balls"] += 1
            item = {"id": uid, "match": name, "over": r["over"], "outcome": r["outcome"],
                    "wicket_type": r.get("wicket_type"), "text": texts[uid], "labels": lab, "plans": plans}
            manifest.append(item)
            for pname, p in plans.items():
                variants = {"vision": (p["shot"] + p["after"], 0, None, None),
                            "facts": (p["shot"] + p["after"] + p["extra"], len(p["extra"]), r["outcome"], r.get("wicket_type"))}
                for vname, (imgs, n_extra, outcome, wt) in variants.items():
                    body = request_body(["file:" + f for f in imgs], len(p["shot"]), len(p["after"]), n_extra, outcome, wt,
                                        max_tokens=MAX_TOKENS)
                    requests.append({"id": uid, "plan": pname, "variant": vname, "body": body})
        cap.release()
    # The manifest holds the commentary text and the labels: kept beside the folder, not in what gets uploaded.
    outd.with_suffix(".manifest.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest), encoding="utf-8")
    (outd / "requests.jsonl").write_text("".join(json.dumps(q) + "\n" for q in requests), encoding="utf-8")
    stats = {"balls": len(manifest), "requests": len(requests), "counts": dict(counts)}
    (outd / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(json.dumps(stats, indent=1))
    return stats


# ---------------------------------------------------------------- score

SCORED = ("shot", "contact", "in_air", "side", "length")


def score(manifest: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    """Per (model, plan, variant): for each field, how many balls the text labels, how many the model answered
    (not unclear), and how many it got right; plus the share a constant answer (the commonest label) would get."""
    lab = {m["id"]: m["labels"] for m in manifest}
    match = {m["id"]: m.get("match") for m in manifest}
    outcome = {m["id"]: m.get("outcome") for m in manifest}
    truth = {i: to_delivery({**g, "side_from_picture": None}, outcome[i]).get("shot") for i, g in lab.items()}
    runs: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r.get("id") in lab:
            runs[(r["model"], r["plan"], r["variant"], "all")].append(r)
            if len(set(match.values())) > 1:
                runs[(r["model"], r["plan"], r["variant"], match[r["id"]])].append(r)
    out: dict[str, Any] = {}
    for (model, plan, variant, which), rs in sorted(runs.items()):
        res: dict[str, Any] = {"balls": len(rs), "unreadable": 0}
        tally = {f: Counter() for f in SCORED + ("side_from_picture",)}
        confusion: Counter = Counter()
        line: Counter = Counter()
        wrong: Counter = Counter()
        lat = [r["latency_ms"] for r in rs if r.get("latency_ms") is not None and not r.get("error")]
        for r in rs:
            ans = parse(r.get("content") or "")
            if ans is None:
                res["unreadable"] += 1
                ans = {}
            gold = lab[r["id"]]
            for f in tally:
                g = gold["side" if f == "side_from_picture" else f]
                if g is None:
                    continue
                a = ans.get(f)
                tally[f]["labelled"] += 1
                tally[f]["answered"] += a is not None
                tally[f]["right"] += a == g
            if gold["shot"] is not None:
                confusion[(gold["shot"], ans.get("shot") or "unclear")] += 1
            said, true = to_delivery(ans, outcome[r["id"]]).get("shot") if ans else None, truth[r["id"]]
            line["named"] += said is not None
            line["judged"] += said is not None and true is not None
            if said is not None and true is not None:
                line["exact"] += said == true
                line["same_kind"] += same_kind(said, true)
                if not same_kind(said, true):
                    wrong[f"{true} -> {said}"] += 1
        for f, t in tally.items():
            g = Counter(lab[r["id"]]["side" if f == "side_from_picture" else f] for r in rs)
            g.pop(None, None)
            res[f] = {"labelled": t["labelled"], "answered": t["answered"], "right": t["right"],
                      "accuracy": round(t["right"] / t["labelled"], 3) if t["labelled"] else None,
                      "precision": round(t["right"] / t["answered"], 3) if t["answered"] else None,
                      "constant_baseline": round(g.most_common(1)[0][1] / t["labelled"], 3) if t["labelled"] else None}
        res["shot_confusion"] = {f"{g} -> {p}": n for (g, p), n in confusion.most_common()}
        kinds = Counter(KIND[truth[r["id"]]] for r in rs if truth[r["id"]] is not None)
        res["line_shot"] = {
            "balls": len(rs), "named": line["named"], "judged": line["judged"], "same_kind": line["same_kind"],
            "exact": line["exact"],
            "same_kind_rate": round(line["same_kind"] / line["judged"], 3) if line["judged"] else None,
            "exact_rate": round(line["exact"] / line["judged"], 3) if line["judged"] else None,
            # naming every ball with the commonest kind among those the text settles
            "constant_baseline": round(kinds.most_common(1)[0][1] / sum(kinds.values()), 3) if kinds else None,
            "wrong_kind": dict(wrong.most_common(12)),
        }
        if lat:
            lat.sort()
            res["latency_ms"] = {"median": round(statistics.median(lat)), "p90": lat[int(0.9 * (len(lat) - 1))]}
        out[f"{model} | plan {plan} | {variant}" + ("" if which == "all" else f" | {which} only")] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--match", nargs=4, action="append", metavar=("NAME", "VIDEO", "DS_DIR", "TEXT"), required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--kaggle-id", default=None, help="also write dataset-metadata.json for a private Kaggle dataset")
    s = sub.add_parser("score")
    s.add_argument("manifest")
    s.add_argument("results", nargs="+")
    s.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "build":
        build([tuple(m) for m in a.match], a.out)
        if a.kaggle_id:
            meta = {"title": a.kaggle_id.split("/")[-1], "id": a.kaggle_id, "licenses": [{"name": "other"}]}
            (Path(a.out) / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    else:
        manifest = [json.loads(x) for x in Path(a.manifest).read_text(encoding="utf-8").splitlines() if x.strip()]
        results = [json.loads(x) for p in a.results for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
        rep = score(manifest, results)
        text = json.dumps(rep, indent=1)
        if a.out:
            Path(a.out).write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
