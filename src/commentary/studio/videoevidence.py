"""The Studio's side of scripts/video_evidence.py: ask what the video shows of each ball, and pick up the answer.

The two programs share only the data folder, so the Studio can stay in its container while the video models run beside it.
See that script for the files."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from commentary.studio.matchwriter import Ball, resolve
from commentary.studio.tracker import State, TrackedBall

FRESH_S = 30.0  # a heartbeat older than this means the helper is not running
FINAL = ("done", "failed")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(path)


def pack(events: Sequence[TrackedBall]) -> list[dict[str, Any]]:
    return [asdict(e) for e in events]


def unpack(rows: Sequence[dict[str, Any]]) -> list[TrackedBall]:
    card = lambda c: {n: tuple(v) for n, v in c.items()} if c else None  # noqa: E731
    return [TrackedBall(**{**r, "before": State(**r["before"]), "after": State(**r["after"]),
                           "card_before": card(r.get("card_before")), "card_after": card(r.get("card_after"))}) for r in rows]


def ball_list(balls: Sequence[Ball]) -> list[dict[str, Any]]:
    """What the helper needs: when the board changed, and what it changed by. No names."""
    return [{"id": b.ev.id, "t_change": round(b.ev.t_change, 3), "runs": b.ev.after.runs - b.ev.before.runs, "wicket": b.ev.outcome == "wicket",
             "runs_bat": b.runs_bat, "unbatted": b.unbatted} for b in balls if b.ev.kind != "resync"]


class VideoEvidence:
    def __init__(self, data: Path):
        self.beat = data / "video-evidence.json"

    def running(self) -> bool:
        return time.time() - ((_read(self.beat) or {}).get("at") or 0) < FRESH_S

    def health(self) -> dict[str, Any]:
        b = _read(self.beat) or {}
        on = self.running()
        return {"status": "on" if on else "off", "busy": b.get("busy") if on else None}

    def ask(self, folder: Path, video: Path, events: Sequence[TrackedBall]) -> str:
        """Leaves the request and returns its id. The same balls asked for again (a team name was changed) keep the answer,
        unless the helper that is running now has a newer judge than the one that gave it."""
        d = folder / "evidence"
        d.mkdir(exist_ok=True)
        balls = ball_list(resolve(events))
        key = hashlib.sha256(json.dumps([video.name, balls]).encode()).hexdigest()[:16]
        _write(d / "events.json", pack(events))
        old, facts = _read(d / "request.json") or {}, _read(d / "facts.json") or {}
        judge = (_read(self.beat) or {}).get("judge") if self.running() else None
        if old.get("key") == key and facts.get("request") == old.get("request") and judge in (None, facts.get("judge")):
            return old["request"]
        request = uuid.uuid4().hex
        _write(d / "request.json", {"request": request, "key": key, "video": video.name, "balls": balls, "at": time.time()})
        return request

    def events(self, folder: Path) -> list[TrackedBall]:
        return unpack(_read(folder / "evidence/events.json") or [])

    def facts(self, folder: Path, request: str) -> dict[int, dict[str, Any]] | None:
        f = _read(folder / "evidence/facts.json") or {}
        return {int(k): v for k, v in f["balls"].items()} if f.get("request") == request else None

    def state(self, folder: Path, request: str) -> dict[str, Any]:
        s = _read(folder / "evidence/status.json") or {}
        if s.get("request") == request and (s.get("state") in FINAL or self.running()):
            return {k: s.get(k) for k in ("state", "done", "total", "message", "elapsed_s")}
        if self.running():
            return {"state": "queued", "message": "waiting for another clip to finish"}
        return {"state": "off", "message": "the video helper is not running"}
