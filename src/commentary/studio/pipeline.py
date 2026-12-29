"""Video plumbing for the Studio: probe and sample a clip, turn commentary lines into captions, burn them in."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Iterator


def probe(video: str | Path) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("not a video OpenCV can read")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    meta = {"fps": round(fps, 3), "frames": frames, "duration": round(frames / fps, 2) if frames else None,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return meta


def video_fps(video: str | Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        return cap.get(cv2.CAP_PROP_FPS) or 25.0
    finally:
        cap.release()


class VideoReadError(RuntimeError):
    """The video stopped being readable well before its last frame."""


def iter_frames(video: str | Path, fps: float = 4.0, retries: int = 3,
                wait_s: float = 1.0) -> Iterator[tuple[float, Any, int, int]]:
    """Yield (t seconds, BGR frame, frame index, frame count) about `fps` times per second of video.

    Frames in between are grabbed but not decoded to images, which is much faster than seeking. A read that fails
    well before the last frame (a network share can drop one) reopens the file at that frame, up to `retries` times
    in a row, waiting `wait_s`, then twice and four times that. If it still fails: VideoReadError, so a video read
    halfway is never taken for a whole one. (On a 3 h broadcast read over the Docker file share, the read once
    simply ended at 108 min.)
    """
    import time

    import cv2

    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / fps))
    slack = max(5 * src_fps, 0.005 * total)  # some containers only estimate their frame count
    i = tries = 0
    try:
        while True:
            ok, frame = cap.grab(), None
            if ok and i % step == 0:
                ok, frame = cap.retrieve()
            if not ok:
                if total - i <= slack:
                    break  # the end (or no frame count to check against)
                if tries == retries:
                    raise VideoReadError(f"{Path(video).name}: stopped reading at {i / src_fps / 60:.1f} of "
                                         f"{total / src_fps / 60:.1f} min, {retries} times")
                time.sleep(wait_s * 2 ** tries)
                tries += 1
                cap.release()
                cap = cv2.VideoCapture(str(video))
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                continue
            tries = 0
            if frame is not None:
                yield i / src_fps, frame, i, total
            i += 1
    finally:
        cap.release()


def caption_cues(lines: list[dict[str, Any]], duration: float | None = None, hold: float = 7.0) -> list[dict[str, Any]]:
    """lines: {"start": seconds, "text": ...}. Each cue lasts until the next one starts, at most `hold` seconds."""
    lines = sorted((ln for ln in lines if ln.get("text")), key=lambda ln: ln["start"])
    cues = []
    for i, ln in enumerate(lines):
        end = ln["start"] + hold
        if i + 1 < len(lines):
            end = min(end, lines[i + 1]["start"])
        if duration:
            end = min(end, duration)
        if end - ln["start"] >= 0.3:
            cues.append({"start": ln["start"], "end": end, "text": ln["text"]})
    return cues


def _ts(t: float, sep: str) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_vtt(cues: list[dict[str, Any]]) -> str:
    out = ["WEBVTT", ""]
    for i, c in enumerate(cues, 1):
        out += [str(i), f"{_ts(c['start'], '.')} --> {_ts(c['end'], '.')} line:8% position:50% align:center", c["text"], ""]
    return "\n".join(out)


def to_srt(cues: list[dict[str, Any]]) -> str:
    out = []
    for i, c in enumerate(cues, 1):
        out += [str(i), f"{_ts(c['start'], ',')} --> {_ts(c['end'], ',')}", c["text"], ""]
    return "\n".join(out)


def burn_captions(video: Path, srt: Path, out: Path) -> None:
    """Re-encode `video` with the captions drawn at the top (TV scoreboards sit at the bottom), audio copied."""
    style = ("FontName=DejaVu Sans,FontSize=15,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
             # Alignment uses the legacy SSA numbering here (force_style on an SRT): 6 = top centre
             "BackColour=&H99000000,BorderStyle=4,Outline=1,Shadow=0,Alignment=6,MarginV=14,MarginL=24,MarginR=24")
    # run inside the clip's folder so the subtitles filter gets a plain relative name (no escaping of ':' or quotes)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video.name, "-vf", f"subtitles={srt.name}:force_style='{style}'",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "copy",
           "-movflags", "+faststart", out.name]
    subprocess.run(cmd, cwd=video.parent, check=True, capture_output=True, text=True, timeout=3600)
