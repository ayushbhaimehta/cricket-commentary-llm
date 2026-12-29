"""Play a broadcast file into the Studio's live socket at real speed, as a shared screen would, and time each line.

The Studio page sends the server a JPEG of the shared screen every 250 ms with its time; this sends the same from a
video file, so live mode can be measured without anyone sharing a screen. For every ball the scoreboard calls it
records when the new score was on screen (the frame sent at the ball's t_change), when the line arrived, and so the
delay a viewer sees; and whether the vision model had read the delivery before the board changed ("ahead").

    python scripts/live_replay.py CLIP.mp4 --preset channel9-2017 --batting Australia --bowling "Sri Lanka" \
        --url ws://studio:8090/ws/live --out reports/live/aus_2017.json

Needs opencv and websockets (the Studio image has both): see RUNBOOK §7c for the docker command.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import struct
import time
from pathlib import Path
from typing import Any

import cv2
import websockets

from commentary.studio.presets import PRESETS


def frames(path: str, start: float, end: float | None, every: float, max_w: int, quality: int):
    """(video time, JPEG) every `every` seconds of video from `start`, decoding every frame in order as a player does."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i = 0
    if start > 0:
        i = round(start * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    due = i / fps
    try:
        while cap.grab():
            t = i / fps
            i += 1
            if end is not None and t > end:
                return
            if t + 0.5 / fps < due:
                continue
            ok, img = cap.retrieve()
            if not ok:
                continue
            h, w = img.shape[:2]
            if w > max_w:
                img = cv2.resize(img, (max_w, round(h * max_w / w)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                yield round(t, 3), jpg.tobytes()
            due += every
    finally:
        cap.release()


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    if q == 0.5:
        return round(statistics.median(xs), 3)
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2)


async def replay(a: argparse.Namespace) -> dict[str, Any]:
    preset = PRESETS[a.preset] if a.preset else None
    regions = preset["regions"] if preset else json.loads(Path(a.regions).read_text(encoding="utf-8"))
    fmt = a.fmt or (preset["fmt"] if preset else "auto")
    sent: dict[float, float] = {}  # video time -> wall time it was sent
    got: list[dict[str, Any]] = []
    called, lined = set(), set()
    sending = [True]
    done = asyncio.Event()  # every ball called has its line, and the video has ended
    gen = frames(a.video, a.start, a.end, a.every, a.max_width, a.quality)

    async with websockets.connect(a.url, max_size=None, ping_interval=None) as ws:
        async def listen() -> None:
            async for raw in ws:
                m = json.loads(raw)
                m["_wall"] = time.monotonic()
                got.append(m)
                kind = m.get("type")
                if kind == "ball":
                    called.add(m.get("id"))
                    print(f"  ball  {m.get('over')}: {m.get('outcome')} (board at {m.get('t_change')})", flush=True)
                elif kind == "line":
                    lined.add(m.get("id"))
                    print(f"  line  {m.get('over')}: {m.get('text')}", flush=True)
                elif kind == "error":
                    print(f"  error {m.get('message')}", flush=True)
                if not sending[0] and called <= lined:
                    done.set()

        listener = asyncio.create_task(listen())
        await ws.send(json.dumps({"type": "setup", "regions": regions, "fmt": fmt, "batting_team": a.batting,
                                  "bowling_team": a.bowling, "fps": 4.0, "auto": True, "reset_manual": True,
                                  "start_score": a.start_score, "start_overs": a.start_overs, "writer": a.writer}))
        wall0 = None
        while True:
            item = await asyncio.to_thread(next, gen, None)
            if item is None:
                break
            t, jpg = item
            if wall0 is None:
                wall0 = time.monotonic() - (t - a.start) / a.speed
            wait = wall0 + (t - a.start) / a.speed - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            await ws.send(struct.pack("<d", t) + jpg)
            sent[t] = time.monotonic()
        sending[0] = False
        print(f"sent {len(sent)} frames; waiting up to {a.tail:.0f} s for the last lines", flush=True)
        await asyncio.sleep(1.0)  # the last readings, which may still call a ball
        if called <= lined:
            done.set()
        try:
            await asyncio.wait_for(done.wait(), timeout=a.tail)
        except asyncio.TimeoutError:
            pass
        listener.cancel()

    times = sorted(sent)

    def wall_at(t: float) -> float | None:
        """When the frame showing video time t was sent (the first frame at or after it)."""
        for x in times:
            if x >= t - 1e-3:
                return sent[x]
        return None

    balls: dict[Any, dict[str, Any]] = {}
    readings = [m for m in got if m.get("type") == "reading"]
    for m in got:
        kind, i = m.get("type"), m.get("id")
        if kind == "ball":
            board = wall_at(m["t_change"])
            balls[i] = {"id": i, "kind": m.get("kind"), "over": m.get("over"), "outcome": m.get("outcome"),
                        "t_change": m.get("t_change"), "called_after_s": round(m["_wall"] - board, 2) if board else None,
                        "_board": board}
        elif kind == "vision" and i in balls:
            balls[i]["vision"] = {k: m.get(k) for k in ("ok", "ahead", "latency_ms", "fields", "error")}
            balls[i]["vision"]["late"] = bool(m.get("late"))
            balls[i]["used"] = m.get("used")
        elif kind == "line" and i in balls:
            b = balls[i]
            b["line"] = m.get("text")
            b["line_after_s"] = round(m["_wall"] - b["_board"], 2) if b["_board"] else None
            b["text_model_ms"] = m.get("latency_ms")
            b["rephrased"] = bool(m.get("rephrased"))
    rows = [{k: v for k, v in b.items() if k != "_board"} for b in balls.values()]
    after = [b["line_after_s"] for b in rows if b.get("line_after_s") is not None]
    vision = [b["vision"] for b in rows if b.get("vision")]
    return {
        "video": Path(a.video).name, "start": a.start, "end": a.end, "speed": a.speed, "frames_sent": len(sent),
        "summary": {
            "balls": len(rows), "lines": len(after),
            "line_after_board_s": {"median": pct(after, 0.5), "p90": pct(after, 0.9), "max": max(after, default=None)},
            "vision_answers": sum(1 for v in vision if v.get("ok")),
            "vision_read_before_board": sum(1 for v in vision if v.get("ok") and v.get("ahead")),
            "vision_used_in_line": sum(1 for b in rows if b.get("used")),
            "rephrased": sum(1 for b in rows if b.get("rephrased")),
            "ocr_ms_median": statistics.median([m["ocr_ms"] for m in readings]) if readings else None,
            "frames_dropped_by_server": readings[-1].get("dropped") if readings else None,
        },
        "balls": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    lay = ap.add_mutually_exclusive_group(required=True)
    lay.add_argument("--preset", choices=sorted(PRESETS))
    lay.add_argument("--regions", help="JSON file with the scoreboard boxes ({score, overs, ...})")
    ap.add_argument("--fmt", default=None, help="score format, wkts/runs or runs/wkts (default: the preset's)")
    ap.add_argument("--batting", default="")
    ap.add_argument("--bowling", default="")
    ap.add_argument("--writer", choices=("match", "model"), default="model", help="who writes the lines (docs/MATCH_WRITER.md)")
    ap.add_argument("--start-score", default="0/0")
    ap.add_argument("--start-overs", default="0.0")
    ap.add_argument("--url", default="ws://localhost:8090/ws/live")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the video to start")
    ap.add_argument("--end", type=float, default=None, help="seconds into the video to stop")
    ap.add_argument("--speed", type=float, default=1.0, help="1 = real time, as a viewer watches")
    ap.add_argument("--every", type=float, default=0.25, help="seconds of video between frames sent (the page: 0.25)")
    ap.add_argument("--max-width", type=int, default=1920)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--tail", type=float, default=25.0, help="seconds to wait for lines after the last frame")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report = asyncio.run(replay(a))
    print(json.dumps(report["summary"], indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
