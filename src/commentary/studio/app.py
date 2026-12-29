"""Commentary Studio: a local web app with two ways to get commentary from the fine-tuned model.

Upload a clip: the server samples the video (4 frames a second), reads the TV scoreboard, finds each ball
(tracker.py), sends it to the commentary API and returns the lines as captions on the video, as WebVTT/SRT,
or as an MP4 with the captions burnt in (audio kept).

Two writers (the page's "Written by" menu). The match writer (matchwriter.py) uses no language model: the score, the earlier
balls and, for uploads, what the video and sound models saw of each ball. Those run beside the Studio
(scripts/video_evidence.py), so an upload first gets lines from the score, and they are rewritten when the video is done.
The other writer is the fine-tuned model, one ball at a time, as before.

Live: the browser shares a screen, window or tab (or plays a local file in real time) and streams frames over a
WebSocket. Each ball is sent to the model as soon as the scoreboard settles, and the line is pushed back. The
user can also call balls with buttons (no scoreboard needed).

Vision (optional): the delivery finder (views.py) spots each ball on the bowler's-end camera through zoom and
cuts; its frames go to a vision model (vision.py) that fills `shot`, `length` and, on a wicket, `wicket_type`.
Live, they go as soon as the camera has followed the ball, before the scoreboard changes, so the line waits only
for the commentary model. The scoreboard still decides what happened. With no vision server up, lines are written
from the scoreboard alone, as before.

    COMMENTARY_API  commentary API base URL (default http://127.0.0.1:8000)
    STUDIO_DATA     where uploads and their outputs go (default ./data/studio)
    VISION_API      llama.cpp server with --mmproj, e.g. http://vision:8083 (unset: no vision)
    VISION_BUDGET_S live mode: longest a line waits for the vision model before going without it (default 8)
    VISION_FIELDS   which answers may go into the lines: "shot,length,wicket_type", "length", ... Default none: what
                    the model saw is shown next to each line but not given to the commentary model. Turn a field on
                    only for a model that measured well on it (reports/vision), since a wrong shot or dismissal
                    makes a confidently wrong line.

Line and length (optional, shown only): the sibling cricket-vision project fits the ball's flight on the same
camera (linelength.py). Its answers are shown next to the lines and never given to the commentary model.

    LINE_CALIBS     comma-separated cricket-vision calibration files, one per camera end (unset: off). Needs
                    cricvision importable (compose mounts the sibling repo) and, live, a feed of ~25 frames a second
    BATTER_HAND     R or L, for the line (default R)
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import shutil
import struct
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from commentary.schema import OUTCOMES
from commentary.studio import pipeline
from commentary.studio.evidence import factual_line, unsupported_fields
from commentary.studio.linelength import FrameRing, LineLength
from commentary.studio.matchwriter import LiveScribe, write_all
from commentary.studio import layout, presets as layouts
from commentary.studio.presets import PRESETS
from commentary.studio.scoreboard import FIELDS, OcrCache, balls_to_overs, read_frame
from commentary.studio.tracker import BallTracker, State, TrackedBall, ball_label
from commentary.studio.videoevidence import FINAL, VideoEvidence
from commentary.studio.views import Delivery, DeliveryFinder, FramePlan, grab_from_video
from commentary.studio.vision import ShotReader, to_delivery

log = logging.getLogger("studio")
STATIC = Path(__file__).parent / "static"
ID_RE = re.compile(r"^[0-9a-f]{32}$")
VIDEO_EXT = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".ts"}
CLOCK_S = 0.24  # live: a steady clock of frames, the same as upload mode's (every 6th frame at 25 fps)
BETWEEN_MAX = 8  # live: at most this many clock frames (~2 s) read between two scoreboard readings that disagree


class Setup(BaseModel):
    """Which boxes to read and who is playing. Boxes are normalised [x, y, w, h]."""

    regions: dict[str, list[float]] = Field(default_factory=dict)
    fmt: str = Field(default="auto", pattern=r"^(auto|wkts/runs|runs/wkts)$")
    batting_team: str = ""
    bowling_team: str = ""
    fps: float = Field(default=4.0, ge=0.5, le=10.0)
    # who writes the lines: "match" (matchwriter.py) or "model" (the fine-tuned model through the commentary API)
    writer: str = Field(default="model", pattern=r"^(match|model)$")
    pronoun: str = Field(default="", pattern=r"^(he|she)?$")  # for "He moves to 34"; empty: names only. Never guessed
    # manual context when no scoreboard is read: score before the next ball, overs bowled
    start_score: str = Field(default="0/0", pattern=r"^\d{1,4}/\d{1,2}$")
    start_overs: str = Field(default="0.0", pattern=r"^\d{1,3}(\.[0-5])?$")

    def clean_regions(self) -> dict[str, list[float]]:
        out = {}
        for k, v in self.regions.items():
            if k in FIELDS and v and len(v) == 4 and all(0 <= x <= 1 for x in v) and v[2] > 0.005 and v[3] > 0.005:
                out[k] = [float(x) for x in v]
        return out


def _teams(setup: Setup) -> tuple[str, str]:
    return setup.batting_team.strip() or "Batting team", setup.bowling_team.strip() or "Bowling team"


# --- the commentary API


class Variety:
    """Keeps a broadcast from saying the same sentence three sixes in a row.

    The model decodes greedily (temperature 0, as evaluated), so near-identical events get identical lines. A ball
    like a recent one (same outcome, batter, bowler) is asked for at temperature 0.9; a line still too close to a
    recent one (difflib ratio >= 0.75) is asked for once more, hotter. Every line still passes the API's fact check.
    """

    def __init__(self, n: int = 8):
        self.lines: deque[str] = deque(maxlen=n)
        self.keys: deque[tuple] = deque(maxlen=n)

    @staticmethod
    def key(event: dict[str, Any]) -> tuple:
        mc, d = event["match_context"], event["delivery"]
        return d.get("outcome"), mc.get("batter"), mc.get("bowler")

    def temperature_for(self, event: dict[str, Any]) -> float | None:
        return 0.9 if self.key(event) in self.keys else None

    def closeness(self, text: str) -> float:
        t = text.lower()
        return max((difflib.SequenceMatcher(None, t, r.lower()).ratio() for r in self.lines), default=0.0)

    def remember(self, event: dict[str, Any], text: str | None) -> None:
        self.keys.append(self.key(event))
        if text:
            self.lines.append(text)


class Commentator:
    def __init__(self, base_url: str, parallel: int = 2):
        self.base_url = base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=5.0))
        self.sem = asyncio.Semaphore(parallel)

    async def _post(self, event: dict[str, Any], temperature: float | None) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            params = {"temperature": temperature} if temperature is not None else None
            r = await self.client.post(f"{self.base_url}/v1/commentary", json=event, params=params)
            r.raise_for_status()
            d = r.json()
            return {"text": d["text"], "latency_ms": d["latency_ms"], "model": d["model"], "guardrail": r.headers.get("X-Guardrail")}
        except (httpx.HTTPError, KeyError, ValueError) as e:
            detail = e.response.text[:300] if isinstance(e, httpx.HTTPStatusError) else repr(e)
            log.warning("commentary API error: %s", detail)
            return {"text": None, "error": detail, "latency_ms": int((time.perf_counter() - t0) * 1000)}

    async def line(self, event: dict[str, Any], variety: Variety | None = None) -> dict[str, Any]:
        async with self.sem:
            t0 = time.perf_counter()
            temp = variety.temperature_for(event) if variety else None
            res = await self._post(event, temp)
            res["temperature"] = temp or 0.0
            # Check before the optional variety retry. A missing observation cannot be fixed by resampling.
            missing = unsupported_fields(event, res.get("text"))
            if missing:
                res.update(text=factual_line(event), model="studio-evidence-fallback", guardrail="fallback",
                           unsupported_fields=missing, api_model=res.get("model"), api_guardrail=res.get("guardrail"))
            elif variety and res.get("text") and variety.closeness(res["text"]) >= 0.75:
                alt = await self._post(event, 1.1 if temp else 0.9)
                if (alt.get("text") and not unsupported_fields(event, alt["text"])
                        and variety.closeness(alt["text"]) < variety.closeness(res["text"])):
                    alt["temperature"] = 1.1 if temp else 0.9
                    alt["latency_ms"] = res["latency_ms"] + alt["latency_ms"]
                    res = {**alt, "rephrased": True}
                else:
                    res["latency_ms"] += alt.get("latency_ms", 0)
            if variety:
                variety.remember(event, res.get("text"))
            res["roundtrip_ms"] = int((time.perf_counter() - t0) * 1000)
            return res

    async def health(self) -> dict[str, Any]:
        try:
            r = await self.client.get(f"{self.base_url}/health", timeout=5.0)
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            return {"status": "unreachable", "error": repr(e)}

    async def aclose(self) -> None:
        await self.client.aclose()


class Vision:
    """The optional shot reader. Checks the server is up (cached 15 s) so a stopped vision container just means
    lines without vision, never a stalled ball."""

    FIELDS = ("shot", "length", "wicket_type")

    def __init__(self, base_url: str | None, budget_s: float = 8.0, plan: FramePlan | None = None,
                 use: str | tuple[str, ...] = ()):
        self.reader = ShotReader(base_url, timeout=120.0) if base_url else None
        names = use.split(",") if isinstance(use, str) else use
        self.use = tuple(f for f in (n.strip() for n in names) if f in self.FIELDS)
        self.plan = plan or FramePlan()
        self.budget = budget_s
        self._up: tuple[float, bool] = (0.0, False)
        self._busy: asyncio.Task | None = None

    async def available(self) -> bool:
        if self.reader is None:
            return False
        now = time.monotonic()
        if now - self._up[0] > 15.0:
            self._up = (now, (await self.reader.health())["status"] == "ok")
        return self._up[1]

    async def health(self) -> dict[str, Any]:
        if self.reader is None:
            return {"status": "off"}
        h = await self.reader.health()
        self._up = (time.monotonic(), h["status"] == "ok")
        return {**h, "fields": list(self.use)}

    async def read_frames(self, frames: list[tuple[float, bytes]], outcome: str | None) -> dict[str, Any]:
        assert self.reader is not None
        res = await self.reader.read([j for _, j in frames], self.plan.n_shot(), len(self.plan.after), outcome)
        res["frames_t"] = [round(t, 2) for t, _ in frames]
        return res

    async def read(self, frames: list[tuple[float, bytes]], ev: TrackedBall) -> dict[str, Any]:
        """With the scoreboard's outcome (upload mode, and live when nothing was read before the board changed)."""
        return await self.read_frames(frames, ev.outcome or "dot")

    def busy(self) -> bool:
        return self._busy is not None and not self._busy.done()

    async def read_ahead(self, frames: list[tuple[float, bytes]]) -> dict[str, Any] | None:
        """Live: read a delivery before the scoreboard calls it (no outcome yet). Skipped when the server is busy."""
        if self.busy():
            return None
        task = asyncio.create_task(self.read_frames(frames, None))
        self._busy = task
        return await task

    async def read_live(self, frames: list[tuple[float, bytes]], ev: TrackedBall, timeout: float,
                        on_late: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """One request at a time. The server answers in order, so a ball queued behind a slow one is late as well,
        and so is every ball after it. A ball that comes while the last is still being read goes without vision.
        An answer that comes after the budget still goes to on_late, to be shown, though its line has gone."""
        frames_t = [round(t, 2) for t, _ in frames]
        if self.busy():
            return {"ok": False, "error": "still reading the previous ball", "fields": {}, "latency_ms": None, "frames_t": frames_t}
        task = asyncio.create_task(self.read(frames, ev))
        self._busy = task
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        except asyncio.TimeoutError:
            if on_late is not None:
                task.add_done_callback(lambda t: on_late(t.result()) if not t.cancelled() and t.exception() is None else None)
            return {"ok": False, "error": f"no answer within {self.budget:g} s", "fields": {}, "latency_ms": None, "frames_t": frames_t}

    @staticmethod
    def apply(event: dict[str, Any], res: dict[str, Any] | None, allowed: tuple[str, ...] = FIELDS) -> dict[str, str] | None:
        """Fill what the scoreboard can't know, for the allowed fields; never overwrite a field that is already set.
        Returns what went in (None: nothing)."""
        used = {}
        for k, v in ((res or {}).get("fields") or {}).items():
            # Vision's outcome prompt interprets 4/6 as boundaries. A correction can
            # instead mean all-run or overthrow runs. Discard that conditioned shot.
            if k == "shot" and event["delivery"].get("boundary") is False:
                continue
            if res and res.get("ok") is False:
                continue
            if v and k in allowed and not event["delivery"].get(k):
                event["delivery"][k] = used[k] = v
        return used or None

    @staticmethod
    def public(res: dict[str, Any] | None) -> dict[str, Any] | None:
        if not res:
            return None
        return {k: res.get(k) for k in ("ok", "error", "answer", "fields", "latency_ms", "frames_t", "ahead")}

    async def aclose(self) -> None:
        if self.reader is not None:
            await self.reader.aclose()


class Pairing:
    """Matches each called ball to the delivery the finder saw, in order, each delivery used once.
    A correction keeps the delivery its ball was first given."""

    def __init__(self, finder: DeliveryFinder):
        self.finder = finder
        self.by_ball: dict[int, Delivery | None] = {}
        self.last_end = float("-inf")
        self._lock = threading.Lock()  # live: the frame reader thread and button calls both pair

    def __call__(self, ev: TrackedBall) -> Delivery | None:
        if ev.kind == "resync":
            return None
        with self._lock:
            if ev.id not in self.by_ball:
                d = self.finder.for_ball(ev.t_change, after=self.last_end)
                if d is not None:
                    self.last_end = d.t_end
                self.by_ball[ev.id] = d
            return self.by_ball[ev.id]


# --- uploads


@dataclass
class Job:
    id: str
    dir: Path
    video: Path
    name: str
    meta: dict[str, Any]
    state: str = "uploaded"  # uploaded | processing | done | error
    progress: float = 0.0
    error: str | None = None
    setup: dict[str, Any] | None = None
    balls: dict[int, dict[str, Any]] = field(default_factory=dict)
    lines: list[dict[str, Any]] = field(default_factory=list)
    readings: int = 0
    ocr_ms: float = 0.0
    export: str = "none"  # none | running | done | error
    started: float = 0.0
    finished: float = 0.0
    evidence: dict[str, Any] | None = None  # match writer: how far the video detail is, {"request", "state", "done", "total", ...}

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "meta": self.meta, "state": self.state, "progress": round(self.progress, 3),
            "error": self.error, "setup": self.setup, "export": self.export,
            "balls": sorted(self.balls.values(), key=lambda b: b["t"]),
            "lines": self.lines, "evidence": self.evidence, "readings": self.readings,
            "ocr_ms_per_frame": round(self.ocr_ms / self.readings, 1) if self.readings else None,
            "elapsed_s": round((self.finished or time.time()) - self.started, 1) if self.started else None,
        }

    def cues(self) -> list[dict[str, Any]]:
        # each line appears when the scoreboard settled on that ball (live, add the model's ~2 s on top)
        return pipeline.caption_cues([{"start": ln["t_video"], "text": ln["text"]} for ln in self.lines], self.meta.get("duration"))


def _ball_record(ev: TrackedBall, event: dict[str, Any]) -> dict[str, Any]:
    d = ev.as_dict()
    d["event"] = event
    return d


async def process_job(job: Job, setup: Setup, commentator: Commentator, vision: Vision | None = None,
                      linelength: LineLength | None = None) -> None:
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[tuple[TrackedBall, Delivery | None] | None] = asyncio.Queue()
    see = vision is not None and await vision.available()
    measure = linelength is not None and linelength.on
    regions, (bat, bowl) = setup.clean_regions(), _teams(setup)
    job.state, job.progress, job.error, job.started, job.finished = "processing", 0.0, None, time.time(), 0.0
    job.balls, job.lines, job.readings, job.ocr_ms = {}, [], 0, 0.0
    job.setup = setup.model_dump()

    def work() -> None:
        tracker, cache = BallTracker(), OcrCache()
        finder = DeliveryFinder(buffer=False) if see or measure else None  # frames are read back from the file
        pair = Pairing(finder) if finder else None
        try:
            for t, frame, i, total in pipeline.iter_frames(job.video, setup.fps):
                t0 = time.perf_counter()
                r = read_frame(frame, regions, t, fmt=setup.fmt, cache=cache)
                job.ocr_ms += (time.perf_counter() - t0) * 1000
                job.readings += 1
                if finder is not None:
                    finder.update(t, frame)
                for ev in tracker.update(r):
                    loop.call_soon_threadsafe(q.put_nowait, (ev, pair(ev) if pair else None))
                if total:
                    job.progress = min(0.999, i / total)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, None)

    # lines are written one at a time, in ball order, so Variety sees the previous lines
    todo: asyncio.Queue[tuple[TrackedBall, dict[str, Any], Delivery | None] | None] = asyncio.Queue()
    variety = Variety()

    async def writer() -> None:
        while (item := await todo.get()) is not None:
            ev, event, d = item
            vis = None
            if measure and d is not None:
                measuring.put_nowait((ev, d))
            if see and d is not None:
                frames = await asyncio.to_thread(grab_from_video, str(job.video), vision.plan.times(d, ev.outcome, ev.t_change))
                if frames:
                    vis = await vision.read(frames, ev)
                    job.balls[ev.id]["vision"] = {**Vision.public(vis), "delivery": d.as_dict()}
            used = Vision.apply(event, vis, vision.use) if vis else None
            res = await commentator.line(event, variety)
            job.lines.append({"ball_id": ev.id, "kind": ev.kind, "t_video": round(ev.t, 2), "over": ev.over, "outcome": ev.outcome,
                              **res, "vision": used, "seen": (vis or {}).get("fields") or None})

    # line and length run beside the lines (a few seconds a ball), so they don't hold the lines up
    measuring: asyncio.Queue[tuple[TrackedBall, Delivery] | None] = asyncio.Queue()

    async def measurer() -> None:
        while (item := await measuring.get()) is not None:
            ev, d = item
            job.balls[ev.id]["measured"] = {**await asyncio.to_thread(linelength.from_file, str(job.video), d), "delivery": d.as_dict()}

    write_task = asyncio.create_task(writer())
    measure_task = asyncio.create_task(measurer())
    fut = loop.run_in_executor(None, work)
    try:
        while (got := await q.get()) is not None:
            ev, d = got
            if ev.kind == "resync":
                continue
            event = ev.to_event(bat, bowl)
            job.balls[ev.id] = _ball_record(ev, event)
            todo.put_nowait((ev, event, d))
        await fut
        todo.put_nowait(None)
        await write_task
        measuring.put_nowait(None)
        await measure_task
        job.lines.sort(key=lambda ln: ln["t_video"])
        cues = job.cues()
        (job.dir / "captions.vtt").write_text(pipeline.to_vtt(cues), encoding="utf-8")
        (job.dir / "captions.srt").write_text(pipeline.to_srt(cues), encoding="utf-8")
        (job.dir / "commentary.json").write_text(json.dumps(job.public(), indent=1), encoding="utf-8")
        job.state, job.progress = "done", 1.0
    except Exception as e:  # noqa: BLE001 - shown to the user in the UI
        log.exception("job %s failed", job.id)
        job.state, job.error = "error", f"{type(e).__name__}: {e}"
        write_task.cancel()
        measure_task.cancel()
    finally:
        job.finished = time.time()


def _save(job: Job) -> None:
    cues = job.cues()
    (job.dir / "captions.vtt").write_text(pipeline.to_vtt(cues), encoding="utf-8")
    (job.dir / "captions.srt").write_text(pipeline.to_srt(cues), encoding="utf-8")
    (job.dir / "commentary.json").write_text(json.dumps(job.public(), indent=1), encoding="utf-8")


def _match_lines(events: list[TrackedBall], setup: Setup, facts: dict[int, dict[str, Any]] | None) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    teams = (setup.batting_team.strip() or None, setup.bowling_team.strip() or None)
    done = write_all(events, teams, facts, pronoun=setup.pronoun or None)
    ms = round((time.perf_counter() - t0) * 1000 / max(1, len(done)))
    return [{"ball_id": b.ev.id, "kind": b.ev.kind, "t_video": round(b.ev.t, 2), "over": b.ev.over, "outcome": b.ev.outcome,
             "text": x["text"], "model": "match-writer", "latency_ms": ms, "guardrail": "pass" if x["checked"] else "fallback",
             "vision": None, "seen": None, "facts": x["seen_facts"]} for b, x in done]


async def process_match_job(job: Job, setup: Setup, evidence: VideoEvidence) -> None:
    """Upload mode with the match writer: read the whole scoreboard, write every line, then ask for the video detail."""
    loop = asyncio.get_running_loop()
    regions, (bat, bowl) = setup.clean_regions(), _teams(setup)
    job.state, job.progress, job.error, job.started, job.finished = "processing", 0.0, None, time.time(), 0.0
    job.balls, job.lines, job.readings, job.ocr_ms, job.evidence = {}, [], 0, 0.0, None
    job.setup = setup.model_dump()
    events: list[TrackedBall] = []

    def show(ev: TrackedBall) -> None:
        if ev.kind != "resync":
            job.balls[ev.id] = _ball_record(ev, ev.to_event(bat, bowl))

    def work() -> None:
        tracker, cache = BallTracker(), OcrCache()
        for t, frame, i, total in pipeline.iter_frames(job.video, setup.fps):
            t0 = time.perf_counter()
            r = read_frame(frame, regions, t, fmt=setup.fmt, cache=cache)
            job.ocr_ms += (time.perf_counter() - t0) * 1000
            job.readings += 1
            for ev in tracker.update(r):
                events.append(ev)
                loop.call_soon_threadsafe(show, ev)
            if total:
                job.progress = min(0.999, i / total)

    try:
        await loop.run_in_executor(None, work)
        job.lines = await asyncio.to_thread(_match_lines, events, setup, None)
        if job.lines:
            request = await asyncio.to_thread(evidence.ask, job.dir, job.video, events)
            job.evidence = {"request": request, **evidence.state(job.dir, request)}
        await asyncio.to_thread(_save, job)
        job.state, job.progress = "done", 1.0
        if job.evidence:
            _background(follow_evidence(job, evidence))
    except Exception as e:  # noqa: BLE001 - shown to the user in the UI
        log.exception("job %s failed", job.id)
        job.state, job.error = "error", f"{type(e).__name__}: {e}"
    finally:
        job.finished = time.time()


async def follow_evidence(job: Job, evidence: VideoEvidence, every: float = 2.0) -> None:
    """Wait for the video detail of this request, then write the lines again with it. Survives a restart of either program."""
    request = (job.evidence or {}).get("request")
    while request and (job.evidence or {}).get("request") == request and job.state == "done":
        now = evidence.state(job.dir, request)
        facts = evidence.facts(job.dir, request)
        if facts is not None:
            try:
                lines = await asyncio.to_thread(_match_lines, evidence.events(job.dir), Setup(**(job.setup or {})), facts)
            except Exception as e:  # noqa: BLE001 - the lines from the score stay
                log.exception("writing job %s with its video detail failed", job.id)
                job.evidence = {"request": request, "state": "failed", "message": f"{type(e).__name__}: {e}"}
            else:
                if (job.evidence or {}).get("request") != request or job.state != "done":
                    return
                job.lines = lines
                job.evidence = {"request": request, "state": "done", "done": len(facts), "total": len(lines),
                                "message": "", "named": sum(bool(ln["facts"]) for ln in lines)}
                old = job.dir / "captioned.mp4"
                if old.exists() and job.export != "running":  # its captions are the earlier ones
                    old.replace(job.dir / "captioned-before-video.mp4")
                    job.export = "none"
            await asyncio.to_thread(_save, job)
            return
        job.evidence = {"request": request, **now}
        if now["state"] in FINAL:
            await asyncio.to_thread(_save, job)
            return
        await asyncio.sleep(every)


# --- live


@dataclass
class ManualBoard:
    """Score and overs kept by the server when no scoreboard is read (buttons only)."""

    runs: int = 0
    wickets: int = 0
    balls: int = 0

    def apply(self, outcome: str, runs: int | None) -> None:
        if outcome in ("wide", "no-ball"):
            self.runs += 1 + (runs or 0)
            return
        self.balls += 1
        if outcome == "wicket":
            self.wickets = min(10, self.wickets + 1)
            self.runs += runs or 0
        elif outcome != "dot":
            self.runs += int(outcome)


class LiveSession:
    def __init__(self, ws: WebSocket, commentator: Commentator, vision: Vision | None = None,
                 linelength: LineLength | None = None):
        self.ws = ws
        self.commentator = commentator
        self.vision = vision if vision is not None else Vision(None)
        self.linelength = linelength if linelength is not None and linelength.on else None
        self.ring = FrameRing() if self.linelength else None  # every frame, for line and length
        self.finder = DeliveryFinder() if self.vision.reader is not None or self.linelength else None
        self.pair = Pairing(self.finder) if self.finder else None
        # a steady CLOCK_S clock of frames, as upload mode reads, however slow the OCR is: the finder sees all of
        # them, the scoreboard the ones between two readings that disagree
        self.clock_frames: deque[tuple[float, bytes]] = deque(maxlen=64)
        self.clock_next: float | None = None
        self.last_board: tuple[float, tuple[Any, ...]] | None = None  # (t, (runs, wickets, balls)) of the last reading
        self.loop: asyncio.AbstractEventLoop | None = None
        self.setup = Setup()
        self.regions: dict[str, list[float]] = {}
        self.tracker = BallTracker()
        self.cache = OcrCache()
        self.manual_board = ManualBoard()
        self.auto = True
        self.latest: tuple[float, bytes] | None = None
        self.wake = asyncio.Event()
        self.send_lock = asyncio.Lock()
        self.frames = 0
        self.dropped = 0
        self.tasks: set[asyncio.Task] = set()
        self.variety = Variety()
        self.scribe = LiveScribe()
        self.write_lock = asyncio.Lock()  # the match writer remembers earlier balls, so one line at a time
        # delivery id -> its frames read as soon as the camera had followed the ball, before the board called it
        self.ahead: dict[int, asyncio.Task] = {}

    async def send(self, msg: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.ws.send_text(json.dumps(msg))

    def apply_setup(self, d: dict[str, Any]) -> None:
        new = Setup(**{k: v for k, v in d.items() if k in Setup.model_fields})
        layout_changed = new.clean_regions() != self.regions or new.fmt != self.setup.fmt
        if layout_changed or (new.batting_team, new.bowling_team, new.pronoun) != (self.setup.batting_team, self.setup.bowling_team, self.setup.pronoun):
            self.scribe = LiveScribe((new.batting_team.strip() or None, new.bowling_team.strip() or None), new.pronoun or None)
        self.setup, self.regions = new, new.clean_regions()
        self.auto = bool(d.get("auto", True))
        if layout_changed:
            self.tracker, self.cache = BallTracker(), OcrCache()
            self._reset_vision()
        r, w = (int(x) for x in new.start_score.split("/"))
        o, _, b = new.start_overs.partition(".")
        if d.get("reset_manual", True):
            self.manual_board = ManualBoard(r, w, int(o) * 6 + int(b or 0))

    async def receiver(self) -> None:
        while True:
            msg = await self.ws.receive()
            if msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if msg.get("bytes") is not None:
                data = msg["bytes"]
                if len(data) < 9:
                    continue
                (t,) = struct.unpack("<d", data[:8])
                if self.ring is not None and self.regions:
                    self.ring.add(t, data[8:])
                if self.regions:
                    self._sample_clock(t, data[8:])
                if self.latest is not None:
                    self.dropped += 1  # OCR still busy with an older frame: keep only the newest
                self.latest = (t, data[8:])
                self.wake.set()
            elif msg.get("text"):
                d = json.loads(msg["text"])
                kind = d.get("type")
                if kind == "setup":
                    self.apply_setup(d)
                    await self.send({"type": "setup_ok", "regions": self.regions, "auto": self.auto})
                elif kind == "manual":
                    await self.manual(d)
                elif kind == "reset":
                    self.tracker, self.cache = BallTracker(), OcrCache()
                    self._reset_vision()
                    await self.send({"type": "reset_ok"})

    async def worker(self) -> None:
        loop = self.loop = asyncio.get_running_loop()
        while True:
            await self.wake.wait()
            self.wake.clear()
            if self.latest is None:
                continue
            t, jpg = self.latest
            self.latest = None
            if not self.regions:
                continue
            t0 = time.perf_counter()
            reading, events, between = await loop.run_in_executor(None, self._read, t, jpg, self._due(t))
            self.frames += 1
            if reading is None:
                continue
            ctx = self.tracker.context()
            await self.send({"type": "reading", "t": t, "ocr_ms": int((time.perf_counter() - t0) * 1000), "frames": self.frames,
                             "dropped": self.dropped, "between": between,
                             "reading": {k: v for k, v in reading.items() if k != "raw"}, "raw": reading["raw"], "board": ctx})
            if self.auto:
                for ev, d in events:
                    if ev.kind != "resync":
                        self.spawn(self.ball(ev, source="scoreboard", delivery=d))
                    else:
                        await self.send({"type": "resync", "t": ev.t, "before": ev.as_dict()["before"], "after": ev.as_dict()["after"]})

    def _reset_vision(self) -> None:
        self.clock_frames.clear()
        self.clock_next = None
        self.last_board = None
        if self.finder is not None:
            self.finder = DeliveryFinder()
            self.pair = Pairing(self.finder)

    def _sample_clock(self, t: float, jpg: bytes) -> None:
        """Keep one frame per CLOCK_S of feed time. Before this the finder saw only the frames the OCR got to:
        about 2 a second when the OCR slowed, too few to time a delivery (the first ball's shot came out at 4.5 s
        instead of 1.4 s)."""
        if self.clock_next is None or t < self.clock_next - 1.0 or t > self.clock_next + 1.0:  # start, a seek or a stall
            self.clock_next = t
        if t >= self.clock_next - 0.02:
            self.clock_frames.append((t, jpg))
            self.clock_next += CLOCK_S

    def _due(self, t: float) -> list[tuple[float, bytes]]:
        """The clock frames up to feed time t, in order, so a ball is paired with what the finder saw before it."""
        due = []
        while self.clock_frames and self.clock_frames[0][0] <= t:
            due.append(self.clock_frames.popleft())
        return due

    def _read(self, t: float, jpg: bytes, clock: list[tuple[float, bytes]] = ()):
        """OCR the newest frame (and, when it disagrees with the last reading, the clock frames between them); the
        tracker gets the readings in time order. Returns (this reading, [(ball, delivery)], clock frames read)."""
        import cv2
        import numpy as np

        def decode(b: bytes):
            return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)

        frames = []
        for ft, fjpg in clock:
            img = None
            if self.finder is not None:
                img = decode(fjpg)
                seen = self.finder.update(ft, img) if img is not None else None  # ~10 ms: colour layout + a small JPEG
                if seen is not None and self.loop is not None:  # this runs in a worker thread
                    self.loop.call_soon_threadsafe(self.spawn, self.send({"type": "delivery", **seen.as_dict()}))
                    if self.vision.reader is not None:
                        self.loop.call_soon_threadsafe(self._read_ahead, seen)
                    if self.linelength is not None:
                        self.loop.call_soon_threadsafe(self.spawn, self.measure(seen))
            frames.append((ft, fjpg, img))
        frame = decode(jpg)
        if frame is None:
            return None, [], 0
        # names change between balls, not within one: read them on every other frame
        r = read_frame(frame, self.regions, t, fmt=self.setup.fmt, cache=self.cache, names=self.frames % 2 == 0)
        board = (r.runs, r.wickets, r.balls)
        readings = []
        last = self.last_board
        if last is not None and None not in last[1] and last[1] != board:
            # a whole board, then something else: read the gap as upload mode would have. The last ball of an
            # innings shows 20.0 for under half a second before the bar goes, and two readings must agree; with
            # line and length and the commentary model busy the gap reached 1.7 s, and the ball was never called.
            # (Not after a half-read board: noise where the bar was would cost reads and find nothing.) Oldest first,
            # stopping at the board as it is now: the reads are the slow part, and one cycle of many stretched the
            # next gap to 4.6 s when the OCR was 12x slower, which lost more balls than it found
            for ft, fjpg, img in [f for f in frames if last[0] < f[0] < t][-BETWEEN_MAX:]:
                img = img if img is not None else decode(fjpg)
                if img is None:
                    continue
                x = read_frame(img, self.regions, ft, fmt=self.setup.fmt, cache=self.cache, names=False)
                readings.append(x)
                if (x.runs, x.wickets, x.balls) == board:
                    break
        self.last_board = (t, board)
        events = [ev for x in [*readings, r] for ev in self.tracker.update(x)]
        return r.as_dict(), [(ev, self.pair(ev) if self.pair else None) for ev in events], len(readings)

    def spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def _read_ahead(self, d: Delivery) -> None:
        self.ahead[d.id] = asyncio.create_task(self.ahead_of_board(d))
        for old in sorted(self.ahead)[:-3]:  # a ball the board never called
            self.ahead.pop(old)

    async def ahead_of_board(self, d: Delivery) -> dict[str, Any] | None:
        """The delivery's frames to the vision model as soon as the camera has followed the ball (the board changes
        about 5-6 s after the shot on the 2022 broadcasts), so when the board calls the ball only the line is left."""
        if self.finder is None or not await self.vision.available():
            return None
        wanted = self.vision.plan.times(d, None, None)
        last = max(t for t, _ in wanted)
        t0 = time.monotonic()
        while (lt := self.finder.latest_t()) is not None and lt < last - 0.15 and time.monotonic() - t0 < 6.0:
            await asyncio.sleep(0.1)
        frames = await asyncio.to_thread(self.finder.grab, wanted)
        return await self.vision.read_ahead(frames) if frames else None

    async def see(self, ev: TrackedBall, d: Delivery) -> dict[str, Any] | None:
        """Frames of this delivery to the vision model, within the time budget. None: no answer in time.
        The answer read before the board changed is used when there is one; a wicket is read again with the outcome
        and the frames from just before the board changed, to ask how the batter was out."""
        if self.finder is None or not await self.vision.available():
            return None
        t0 = time.monotonic()
        early = None
        ahead = self.ahead.pop(d.id, None)
        if ahead is not None:
            try:
                early = await asyncio.wait_for(asyncio.shield(ahead), timeout=self.vision.budget)
            except asyncio.TimeoutError:
                # still reading this delivery: asking again would only queue behind it. Its answer is shown when
                # it comes (a slow CPU model, ~10-30 s a read, met this on every ball of a 2017 replay)
                ahead.add_done_callback(lambda task: self._show_late(task, ev, d))
                return {"ok": False, "error": f"no answer within {self.vision.budget:g} s", "fields": {},
                        "latency_ms": None, "ahead": True}
            if early and early.get("ok"):
                early = {**early, "fields": to_delivery(early["answer"], ev.outcome), "ahead": True}
                if ev.outcome != "wicket":
                    return early
            else:
                early = None
        res = await self._see_with_outcome(ev, d, t0)
        return early if early is not None and (res is None or not res["ok"]) else res

    def _show_late(self, task: asyncio.Task, ev: TrackedBall, d: Delivery) -> None:
        """An answer read before the board that came after the line had gone: shown, tagged late."""
        if task.cancelled() or task.exception() is not None:
            return
        res = task.result()
        if res and res.get("ok"):
            res = {**res, "fields": to_delivery(res["answer"], ev.outcome), "ahead": True}
            self.spawn(self._send_quietly({"type": "vision", "id": ev.id, "over": ev.over, "late": True,
                                           "delivery": d.as_dict(), **Vision.public(res)}))

    async def _see_with_outcome(self, ev: TrackedBall, d: Delivery, t0: float) -> dict[str, Any] | None:
        wanted = self.vision.plan.times(d, ev.outcome, ev.t_change)
        last = max(t for t, _ in wanted)
        # the follow-on frames may still be arriving when a quick scoreboard calls the ball
        while (lt := self.finder.latest_t()) is not None and lt < last - 0.15 and time.monotonic() - t0 < min(3.0, self.vision.budget / 2):
            await asyncio.sleep(0.1)
        frames = await asyncio.to_thread(self.finder.grab, wanted)
        if not frames:
            return None
        left = self.vision.budget - (time.monotonic() - t0)

        def late(res: dict[str, Any]) -> None:
            self.spawn(self._send_quietly({"type": "vision", "id": ev.id, "over": ev.over, "late": True,
                                           "delivery": d.as_dict(), **Vision.public(res)}))

        res = await self.vision.read_live(frames, ev, max(0.5, left), on_late=late)
        if not res["ok"] and res["latency_ms"] is None:
            log.info("no vision for %s: %s; line sent without it", ev.over, res["error"])
        return res

    async def measure(self, d: Delivery) -> None:
        """Line and length of a delivery the finder has just closed, sent when ready (shown only)."""
        assert self.linelength is not None and self.ring is not None
        res = await self.linelength.live(d, self.ring)
        if res is None:
            res = {"ok": False, "error": "skipped: a newer ball came while it waited to be measured"}
        await self._send_quietly({"type": "measured", "delivery": d.as_dict(), **res})

    async def _send_quietly(self, msg: dict[str, Any]) -> None:
        try:
            await self.send(msg)
        except Exception:  # noqa: BLE001 - the page may have gone
            pass

    async def ball(self, ev: TrackedBall, source: str, delivery: Delivery | None = None) -> None:
        bat, bowl = _teams(self.setup)
        event = ev.to_event(bat, bowl)
        d = ev.as_dict()
        if delivery is None and source == "button" and self.pair is not None:
            delivery = self.pair(ev)
        await self.send({"type": "ball", "source": source, **d, "event": event,
                         "delivery_id": delivery.id if delivery is not None else None})
        if self.setup.writer == "match":
            async with self.write_lock:
                t0 = time.perf_counter()
                res = await asyncio.to_thread(self.scribe.line, list(self.tracker.events), ev)
            ms = int((time.perf_counter() - t0) * 1000)
            await self.send({"type": "line", "id": ev.id, "kind": ev.kind, "over": ev.over, "outcome": ev.outcome, "t_change": ev.t_change,
                             "t_emit": ev.t, "text": res["text"], "model": "match-writer", "latency_ms": ms,
                             "guardrail": "pass" if res["checked"] else "fallback", "vision": None, "seen": None, "facts": res["seen_facts"]})
            return
        vis = await self.see(ev, delivery) if delivery is not None else None
        used = Vision.apply(event, vis, self.vision.use) if vis else None
        if vis is not None:
            await self.send({"type": "vision", "id": ev.id, "over": ev.over, "delivery": delivery.as_dict(), "used": used,
                             **Vision.public(vis)})
        res = await self.commentator.line(event, self.variety)
        await self.send({"type": "line", "id": ev.id, "kind": ev.kind, "over": ev.over, "outcome": ev.outcome,
                         "t_change": ev.t_change, "t_emit": ev.t, **res, "vision": used, "seen": (vis or {}).get("fields") or None})

    async def manual(self, d: dict[str, Any]) -> None:
        outcome = d.get("outcome")
        if outcome not in OUTCOMES:
            await self.send({"type": "error", "message": f"unknown outcome {outcome!r}"})
            return
        runs = d.get("runs")
        runs = int(runs) if isinstance(runs, (int, float)) and 0 <= runs <= 7 else None
        t = float(d.get("t", 0.0))
        if self.tracker.current() is None:
            # no scoreboard: the server keeps score from the buttons
            b = self.manual_board
            st = State(b.runs, b.wickets, b.balls)
            ev = TrackedBall(id=10_000 + len(self.tracker.events) + 1, kind="ball", t=t, t_change=t, before=st, after=st,
                             outcome=outcome, legal=outcome not in ("wide", "no-ball"), runs=runs, over=ball_label(b.balls),
                             striker=d.get("batter") or None, bowler=d.get("bowler") or None)
            self.tracker.events.append(ev)
            b.apply(outcome, runs)
            await self.send({"type": "manual_board", "score": f"{b.runs}/{b.wickets}", "overs": balls_to_overs(b.balls)})
        else:
            ev = self.tracker.manual(outcome, t, runs)
            if d.get("batter"):
                ev.striker = d["batter"]
            if d.get("bowler"):
                ev.bowler = d["bowler"]
        self.spawn(self.ball(ev, source="button"))


# --- app


def create_app() -> FastAPI:
    data = Path(os.environ.get("STUDIO_DATA", "data/studio")).resolve()
    (data / "uploads").mkdir(parents=True, exist_ok=True)
    jobs: dict[str, Job] = _restore_jobs(data / "uploads")
    evidence = VideoEvidence(data)
    finding = asyncio.Semaphore(1)  # one clip at a time: the search uses most of the processor for a few seconds

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.commentator = Commentator(os.environ.get("COMMENTARY_API", "http://127.0.0.1:8000"))
        app.state.vision = Vision(os.environ.get("VISION_API") or None, float(os.environ.get("VISION_BUDGET_S", "8")),
                                  use=os.environ.get("VISION_FIELDS", ""))
        app.state.linelength = LineLength(os.environ.get("LINE_CALIBS", ""), os.environ.get("BATTER_HAND", "R"))
        for job in jobs.values():  # video detail that was still on its way when the Studio stopped
            if job.evidence and job.evidence.get("state") not in FINAL:
                _background(follow_evidence(job, evidence))
        yield
        await app.state.commentator.aclose()
        await app.state.vision.aclose()

    app = FastAPI(title="Commentary Studio", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def job_or_404(job_id: str) -> Job:
        if not ID_RE.match(job_id) or job_id not in jobs:
            raise HTTPException(404, "no such upload")
        return jobs[job_id]

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"studio": "ok", "api": await app.state.commentator.health(), "vision": await app.state.vision.health(),
                "linelength": app.state.linelength.health(), "video_evidence": evidence.health()}

    @app.get("/api/presets")
    async def presets() -> dict[str, Any]:
        return {**PRESETS, **layouts.mine(data)}

    @app.post("/api/read")
    async def read_image(image: UploadFile = File(...), setup: str = Form(...)) -> dict[str, Any]:
        """OCR one frame with the marked boxes ("Test read" in the UI)."""
        import cv2
        import numpy as np

        s = Setup(**json.loads(setup))
        frame = cv2.imdecode(np.frombuffer(await image.read(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "not an image")
        t0 = time.perf_counter()
        r = await asyncio.to_thread(read_frame, frame, s.clean_regions(), 0.0, fmt=s.fmt)
        return {"reading": r.as_dict(), "ocr_ms": int((time.perf_counter() - t0) * 1000), "size": [frame.shape[1], frame.shape[0]]}

    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...)) -> dict[str, Any]:
        ext = Path(file.filename or "clip.mp4").suffix.lower()
        if ext not in VIDEO_EXT:
            raise HTTPException(400, f"expected a video file ({', '.join(sorted(VIDEO_EXT))})")
        job_id = uuid.uuid4().hex
        d = data / "uploads" / job_id
        d.mkdir(parents=True)
        dest = d / f"video{ext}"
        with dest.open("wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        try:
            meta = await asyncio.to_thread(pipeline.probe, dest)
        except ValueError as e:
            shutil.rmtree(d, ignore_errors=True)
            raise HTTPException(400, str(e)) from e
        jobs[job_id] = Job(job_id, d, dest, Path(file.filename or "clip").name[:200], meta)
        (d / "job.json").write_text(json.dumps({"name": jobs[job_id].name, "meta": meta, "video": dest.name}), encoding="utf-8")
        return jobs[job_id].public()

    @app.get("/api/uploads")
    async def list_uploads() -> list[dict[str, Any]]:
        return [{"id": j.id, "name": j.name, "state": j.state} for j in jobs.values()]

    @app.get("/api/uploads/{job_id}")
    async def job_status(job_id: str) -> dict[str, Any]:
        return job_or_404(job_id).public()

    @app.post("/api/uploads/{job_id}/layout")
    async def find_layout(job_id: str) -> dict[str, Any]:
        """Look for the scoreboard of a clip: the saved layouts first, then the whole picture (layout.py)."""
        job = job_or_404(job_id)
        t0 = time.perf_counter()

        def look() -> layout.Found | None:
            frames, times = layout.pictures(job.video)
            return layout.find(frames, times, {**PRESETS, **layouts.mine(data)}, workers=8) if frames else None

        async with finding:
            got = await asyncio.to_thread(look)
        took = round(time.perf_counter() - t0, 1)
        log.info("layout of %s: %s in %.1f s", job_id, got and (got.key or "new"), took)
        return {"found": got.as_dict() if got else None, "seconds": took}

    @app.post("/api/uploads/{job_id}/process")
    async def process(job_id: str, setup: Setup) -> dict[str, Any]:
        job = job_or_404(job_id)
        if job.state == "processing":
            raise HTTPException(409, "already processing")
        if not {"score", "overs"} <= setup.clean_regions().keys():
            raise HTTPException(400, "mark at least the score and overs boxes")
        job.state = "processing"
        if setup.writer == "match":
            work = process_match_job(job, setup, evidence)
        else:
            job.evidence = None
            work = process_job(job, setup, app.state.commentator, app.state.vision, app.state.linelength)

        async def run() -> None:
            await work
            if job.state == "done" and len(job.balls) >= 3:  # these boxes work: offer them for the next clip
                await asyncio.to_thread(layouts.remember, data, setup.clean_regions(), setup.fmt, job.name)

        _background(run())
        return job.public()

    @app.get("/api/uploads/{job_id}/video")
    async def video(job_id: str) -> FileResponse:
        job = job_or_404(job_id)
        return FileResponse(job.video)

    @app.get("/api/uploads/{job_id}/captions.{fmt}")
    async def captions(job_id: str, fmt: str) -> PlainTextResponse:
        job = job_or_404(job_id)
        if fmt not in ("vtt", "srt"):
            raise HTTPException(404)
        cues = job.cues()
        body = pipeline.to_vtt(cues) if fmt == "vtt" else pipeline.to_srt(cues)
        media = "text/vtt" if fmt == "vtt" else "application/x-subrip"
        stem = Path(job.name).stem
        return PlainTextResponse(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{_safe(stem)}.{fmt}"'})

    @app.post("/api/uploads/{job_id}/export")
    async def export(job_id: str) -> dict[str, Any]:
        job = job_or_404(job_id)
        if job.state != "done":
            raise HTTPException(409, "generate the commentary first")
        if job.export == "running":
            return {"export": job.export}
        srt = job.dir / "captions.srt"
        srt.write_text(pipeline.to_srt(job.cues()), encoding="utf-8")
        job.export = "running"

        async def run() -> None:
            try:
                await asyncio.to_thread(pipeline.burn_captions, job.video, srt, job.dir / "captioned.mp4")
                job.export = "done"
            except Exception as e:  # noqa: BLE001
                log.error("export failed: %s", getattr(e, "stderr", e))
                job.export = "error"

        _background(run())
        return {"export": job.export}

    @app.get("/api/uploads/{job_id}/captioned.mp4")
    async def captioned(job_id: str) -> FileResponse:
        job = job_or_404(job_id)
        out = job.dir / "captioned.mp4"
        if not out.exists():
            raise HTTPException(404, "not exported yet")
        return FileResponse(out, media_type="video/mp4", filename=f"{_safe(Path(job.name).stem)}-commentary.mp4")

    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        await ws.accept()
        s = LiveSession(ws, app.state.commentator, app.state.vision, app.state.linelength)
        recv, work = asyncio.create_task(s.receiver()), asyncio.create_task(s.worker())
        try:
            done, _ = await asyncio.wait({recv, work}, return_when=asyncio.FIRST_EXCEPTION)
            for task in done:
                if task.exception() and not isinstance(task.exception(), WebSocketDisconnect):
                    log.error("live session ended: %r", task.exception())
        finally:
            for task in (recv, work, *s.tasks):
                task.cancel()

    @app.exception_handler(ValueError)
    async def bad_value(_, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    return app


def _restore_jobs(root: Path) -> dict[str, Job]:
    """Uploads survive a restart: each folder keeps job.json (name, meta) and, once done, commentary.json."""
    jobs: dict[str, Job] = {}
    for d in sorted(root.iterdir()) if root.exists() else []:
        try:
            if not ID_RE.match(d.name) or not (d / "job.json").exists():
                continue
            info = json.loads((d / "job.json").read_text(encoding="utf-8"))
            video = d / info["video"]
            if not video.exists():
                continue
            job = Job(d.name, d, video, info["name"], info["meta"])
            done = d / "commentary.json"
            if done.exists():
                pub = json.loads(done.read_text(encoding="utf-8"))
                job.state, job.progress, job.setup = "done", 1.0, pub.get("setup")
                job.balls = {b["id"]: b for b in pub.get("balls", [])}
                job.lines, job.readings, job.evidence = pub.get("lines", []), pub.get("readings", 0), pub.get("evidence")
                job.export = "done" if (d / "captioned.mp4").exists() else "none"
            jobs[d.name] = job
        except (OSError, ValueError, KeyError) as e:
            log.warning("skipping upload folder %s: %r", d.name, e)
    return jobs


_BACKGROUND: set[asyncio.Task] = set()


def _background(coro) -> None:
    """Fire and forget, but keep a reference so the task isn't garbage-collected mid-run."""
    task = asyncio.create_task(coro)
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", name)[:120] or "clip"


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host=os.environ.get("STUDIO_HOST", "0.0.0.0"), port=int(os.environ.get("STUDIO_PORT", "8090")))


if __name__ == "__main__":
    main()
