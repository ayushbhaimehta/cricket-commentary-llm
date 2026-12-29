"""Local-only extraction of temporally ordered batter crops from full broadcasts."""
import argparse
import csv
import json
import math
import re
import time
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/broadcast/stroke_v1"
OFFSETS = tuple(round((i - 7.5) / 10, 2) for i in range(16))
VERSION = "centre-v1"


def times(t, fps, count):
    ids = [round((t + off) * fps) for off in OFFSETS]
    if not math.isfinite(fps) or fps < 10 or ids[0] < 0 or ids[-1] >= count or len(set(ids)) != 16:
        raise ValueError("incomplete window or insufficient frame rate")
    return ids


def batter(frame):
    h, w = frame.shape[:2]
    # Consistent square central view. Remove score graphics and preserve stance and follow-through.
    side = min(w, int(h * .80))
    y, x = int(.015*h), (w-side)//2
    return cv2.resize(frame[y:y+side, x:x+side], (288,288), interpolation=cv2.INTER_AREA)


def clip(cap, ids, fps):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, ids[0]):
        raise RuntimeError("seek failed")
    frames, stamps = [], []
    wanted = set(ids)
    for j in range(ids[0], ids[-1]+1):
        if not cap.grab():
            raise RuntimeError(f"decode failed at {j}")
        if j in wanted:
            ok, img = cap.retrieve()
            if not ok:
                raise RuntimeError(f"frame missing at {j}")
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(pts) or abs(pts - j/fps) > 0.09 or (stamps and pts <= stamps[-1]):
                raise RuntimeError(f"wrong frame time {pts}, expected {j/fps}")
            frames.append(batter(img))
            stamps.append(pts)
    return frames, stamps


def extract(folder, match, video, rows):
    video = video.resolve(strict=True)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,4])
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video.name}")
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source = dict(name=video.name, size=video.stat().st_size, mtime_ns=video.stat().st_mtime_ns,
                  fps=fps, frames=count, version=VERSION)
    print(match, source, flush=True)
    failed = []
    start = time.monotonic()
    if not rows:
        raise ValueError(f"no candidates for {match}")
    for n,row in enumerate(rows,1):
        uid = row["delivery_id"]
        if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+-[0-9]+",uid):
            raise ValueError(uid)
        t = float(row["verified_time_s"] or row["shot_seconds"])
        out = folder/"frames"/uid
        meta = out/"window.json"
        paths = [out/f"{k:02d}.jpg" for k in range(16)]
        try:
            ids = times(t,fps,count)
            spec = dict(delivery_id=uid, source=source, shot=t, indices=ids)
            if meta.exists():
                cached = json.loads(meta.read_text())
                if all(cached.get(k)==v for k,v in spec.items()) and all(p.is_file() and p.stat().st_size for p in paths):
                    continue
            images, stamps = clip(cap,ids,fps)
            out.mkdir(exist_ok=True,parents=True)
            if meta.exists():
                meta.unlink()
            for path,image in zip(paths,images,strict=True):
                if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY,91]):
                    raise RuntimeError(f"write failed {path}")
            tmp = out/"window.tmp"
            tmp.write_text(json.dumps(dict(spec,pts=stamps)),encoding="utf8")
            tmp.replace(meta)
        except (ValueError,RuntimeError,cv2.error) as exc:
            failed.append([uid,str(exc)])
            if len(failed)<5:print(failed[-1],flush=True)
        if n==1 or n%25==0:
            print(f"{match} {n}/{len(rows)} elapsed={time.monotonic()-start:.1f}s",flush=True)
    cap.release()
    print(match,"finished",len(rows),"failed",len(failed),flush=True)
    (folder/f"failed-{match}.json").write_text(json.dumps(failed,indent=2))
    return len(failed)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DEFAULT)
    ap.add_argument("--source",nargs=2,action="append",required=True,metavar=("MATCH_ID","VIDEO"))
    a=ap.parse_args()
    cv2.setNumThreads(1)
    with (a.data/"deliveries.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len({r["delivery_id"] for r in rows})
    errors=0
    for key,path in a.source:
        selected=[r for r in rows if r["delivery_id"].split("-")[0]==key]
        errors+=extract(a.data,key,Path(path),selected)
    if errors:
        raise SystemExit(f"Found {errors} invalid windows. Inspect failed-*.json before training.")


if __name__=="__main__":
    main()
