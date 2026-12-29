"""Commentate a match clip ball by ball through the live API, then caption the clip.

    python scripts/caption_clip.py --video <clip.mp4> --events examples/cwc2019_final_over.json --out-dir <dir> [--render]

For every ball in the events file it calls POST /v1/commentary (the production path: prompt, model,
fact-check guardrail) and records the line, the server-side latency and the client round trip. Outputs:
  <out-dir>/commentary.json   lines + latencies + the exact events sent
  <out-dir>/<clip>.srt        subtitles: each line appears when the ball's outcome is settled plus the
                              measured round trip, i.e. when a live system could first show it
  <out-dir>/<clip>.captioned.mp4   (--render) the clip with the lines burned in. Needs opencv-python and
                              Pillow (e.g. the cricket-vision venv); no ffmpeg, so this file has no audio:
                              play the original clip with the .srt next to it to keep the sound.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

SHOW_S = 7.0


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def commentate(api: str, balls: list[dict]) -> list[dict]:
    out = []
    with httpx.Client(timeout=60) as c:
        health = c.get(f"{api}/health").json()
        for b in balls:
            t0 = time.perf_counter()
            r = c.post(f"{api}/v1/commentary", json=b["event"])
            rt = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            body = r.json()
            out.append({**b, "text": body["text"], "latency_ms": body["latency_ms"], "model": body["model"], "roundtrip_ms": round(rt), "guardrail": r.headers.get("X-Guardrail")})
            print(f"{b['event']['match_context']['over']}  [{body['latency_ms']} ms, guardrail={r.headers.get('X-Guardrail')}]  {body['text']}")
    return [{"health": health}] + out


def write_srt(path: Path, rows: list[dict], fps: float) -> None:
    lines = []
    for i, r in enumerate(rows, 1):
        start = r["frame_settled"] / fps + r["roundtrip_ms"] / 1000
        lines += [str(i), f"{srt_time(start)} --> {srt_time(start + SHOW_S)}", f"{r['event']['match_context']['over']}  {r['text']}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def render(video: Path, out: Path, rows: list[dict]) -> None:
    import textwrap

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", max(18, h // 30))
    small = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", max(14, h // 42))
    spans = []
    for r in rows:
        start = r["frame_settled"] / fps + r["roundtrip_ms"] / 1000
        spans.append((start, start + SHOW_S, r))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        active = next((s for s in spans if s[0] <= t < s[1]), None)
        if active:
            r = active[2]
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(overlay)
            wrapped = textwrap.wrap(r["text"], width=70)
            box_h = 22 + 34 * len(wrapped) + 26
            d.rectangle([0, 0, w, box_h], fill=(10, 10, 10, 190))
            tag = f"{r['event']['match_context']['over']}  |  fine-tuned Qwen3-4B on CPU  |  {r['latency_ms'] / 1000:.1f} s"
            d.text((24, 10), tag, font=small, fill=(255, 196, 0, 255))
            for k, line in enumerate(wrapped):
                d.text((24, 36 + 34 * k), line, font=font, fill=(255, 255, 255, 255))
            frame = cv2.cvtColor(np.array(Image.alpha_composite(img, overlay).convert("RGB")), cv2.COLOR_RGB2BGR)
        writer.write(frame)
        i += 1
    writer.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=25.0, help="clip frame rate (frame_settled is in frames)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="render from an existing commentary.json instead of calling the API again")
    a = ap.parse_args()

    spec = json.loads(a.events.read_text(encoding="utf-8"))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    result = a.out_dir / "commentary.json"
    if a.reuse:
        rows = json.loads(result.read_text(encoding="utf-8"))["balls"]
    else:
        health, *rows = commentate(a.api, spec["balls"])
        result.write_text(json.dumps({"source": spec.get("source"), "api_health": health["health"], "balls": rows}, indent=2), encoding="utf-8")
        write_srt(a.out_dir / f"{a.video.stem}.srt", rows, a.fps)
        print(f"wrote {result} and {a.video.stem}.srt")
    if a.render:
        out = a.out_dir / f"{a.video.stem}.captioned.mp4"
        render(a.video, out, rows)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
