"""Watches the Studio's uploads and works out what the video and sound show of each ball. Offline.

    C:\\dev\\cricket-vision\\.venv\\Scripts\\python.exe scripts\\video_evidence.py

The Studio (often in Docker) cannot run the video models, so the two talk through files in the upload's folder:

    data/studio/uploads/<id>/evidence/request.json   the Studio's ball list: when the scoreboard changed, and by how much
    data/studio/uploads/<id>/evidence/status.json    progress, written here
    data/studio/uploads/<id>/evidence/facts.json     the result: per ball, contact, shot, length, side and line, each with a
                                                     measured chance and "say" (at least 90%) or "cautious" (75%), and every
                                                     stroke it could have been, likeliest first.
                                                     Also what the batter tried to do and whether it went as meant
    data/studio/video-evidence.json                  a heartbeat, so the Studio can tell whether this program is running

For each request: 1 find the stroke of every ball (commentary.videofacts.timing), looking
again more widely for the ones that are not clear; 2 run Pilot 18's runner on those moments
(about 5 s a ball on this PC), then the two fine-tuned video networks (about 2.5 s a ball); 3 measure in metres where each ball
pitched, from the painted creases; 4 let the judge weigh video, sound and score. The models and the judge stay in the research
folder (PILOT18_HOME) and are not changed. Nothing is sent anywhere. Working pictures (about 14 MB a ball) are deleted when a
request is done.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def research_home() -> Path:
    if os.environ.get("PILOT18_HOME"):
        return Path(os.environ["PILOT18_HOME"])
    pilot = ROOT / "data/broadcast/pilot_18"
    setting = pilot / "research-path.txt"
    return Path(setting.read_text(encoding="utf-8").strip()) if setting.is_file() else pilot


RESEARCH = research_home()
sys.path.append(str(RESEARCH.parent / "batch/deps"))  # PyAV, which reads the video, is kept there
BOOK = ROOT / "data/broadcast/batch_02/pilot_08/models/book-1336046.npz"
JUDGE = ROOT / "data/broadcast/pilot_18/intent/judge12"
NETS = ROOT / "data/broadcast/pilot_18/intent/final"
CACHE = ROOT / "data/broadcast/pilot_18/runner/studio-cache"  # the runner only writes inside pilot_18/runner
MIN_BALLS = 1  # on clips of 1, 2, 3, 4, 6 and 12 balls the judge is as accurate as on a whole match (measured on 762 balls of two matches it never saw)
MIN_FREE_GB = 2.0  # the video models peak at 1.5 GB
JOB_ID = re.compile(r"^[0-9a-f]{32}$")


class Stop(Exception):
    """A reason to give up on a request, shown to the user as it is."""


def write(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    for _ in range(20):  # the Studio may be reading the old file (Windows refuses to replace an open one)
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.1)
    tmp.replace(path)


def read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def free_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 2**30


class Request:
    def __init__(self, folder: Path, req: dict):
        self.folder, self.req, self.dir = folder, req, folder / "evidence"
        self.t0 = time.time()

    def status(self, state: str, done: int = 0, total: int = 0, message: str = "") -> None:
        write(self.dir / "status.json", dict(request=self.req["request"], state=state, done=done, total=total, message=message,
                                             elapsed_s=round(time.time() - self.t0), at=time.time()))
        print(time.strftime("%H:%M:%S"), self.folder.name[:8], state, f"{done}/{total}" if total else "", message, flush=True)

    def superseded(self) -> bool:
        now = read(self.dir / "request.json")
        return not now or now.get("request") != self.req["request"]

    def run(self) -> None:
        video = self.folder / Path(self.req["video"]).name
        balls = self.req["balls"]
        if not video.is_file():
            raise Stop("the uploaded video is gone")
        work = self.dir / "work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        times = self.times(video, balls)
        if len(times) < MIN_BALLS:
            if (tried := read(work / "again/run/run.json")) and re.fullmatch(r"[0-9a-f]{16}", tried.get("fingerprint", "")):
                shutil.rmtree(CACHE / tried["fingerprint"], ignore_errors=True)
            shutil.rmtree(work, ignore_errors=True)
            raise Stop(f"none of the {len(balls)} balls could be found in the picture, so there is only the score to go by")
        by_id = {str(b["id"]): b for b in balls}
        with open(work / "balls.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "seconds"])
            w.writerows([i, f"{t:.3f}"] for i, t in times.items())
        write(work / "scores.json", {i: self.score(by_id[i]) for i in times})
        write(work / "ends.json", self.ends())
        self.watch(video, work, len(times))
        self.status("judging", len(times), len(times))
        fp = json.loads((work / "run/run.json").read_text("utf-8"))["fingerprint"]
        cache = CACHE / fp
        self.weigh(work, len(times))
        facts = {i: f for i, f in json.loads((work / "seen/facts.json").read_text("utf-8")).items() if f}
        if self.superseded():
            return
        write(self.dir / "facts.json", dict(request=self.req["request"], balls=facts, times=times, judge=JUDGE.name))
        shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
        self.status("done", len(facts), len(balls), f"{len(facts)} of {len(balls)} balls seen")

    def ends(self) -> dict[str, dict]:
        """Over, bowler and speed as the board showed them. Only for the measuring step: overs tell which end the camera is at,
        and a spinner's good length is nearer the batter than a fast bowler's. The video models are not told who is playing."""
        rows = read(self.dir / "events.json") or []
        return {str(e["id"]): {"over": e.get("over"), "bowler": e.get("bowler"), "kph": e.get("speed")} for e in rows if "id" in e}

    @staticmethod
    def score(b: dict) -> list[int]:
        """What the board says of a ball: runs off the bat, wicket, extras not off the bat (it does not say which)."""
        bat = b["runs_bat"] if b["runs_bat"] is not None else b["runs"]
        return [max(0, min(6, bat)), int(bool(b["wicket"])), int(bool(b["unbatted"])), 0]

    def weigh(self, work: Path, n: int) -> None:
        """Sound, measurements and the video networks one after the other (memory), then the judge."""
        base = [sys.executable, str(RESEARCH / "intent/new5.py"), str(work / "run"), str(work / "scores.json"), str(work / "seen"), str(JUDGE)]
        nets = [f.stem.removeprefix("final-") for f in sorted(NETS.glob("final-*.pt"))]
        for k, steps in enumerate((["measure"], ["sound", "old"], *[[x] for x in nets], ["metres"], ["facts"])):
            def line(text: str, k=k) -> None:
                m = re.match(r"\w+ (\d+) of (\d+)", text)
                if m and 2 <= k < 2 + len(nets):
                    self.status("watching", round(n * (0.7 + 0.3 * (k - 2 + int(m[1]) / int(m[2])) / len(nets))), n)
            self.call([*base, *steps], "the judge", line, more={"RUNNER_CACHE": str(CACHE)})

    def times(self, video: Path, balls: list[dict]) -> dict[str, float]:
        import numpy as np

        from commentary.videofacts import timing

        if not BOOK.is_file():
            raise Stop(f"the stroke book is missing: {BOOK}")
        change = [timing.Change(str(b["id"]), b["t_change"], b["runs"], b["wicket"]) for b in balls]
        self.status("timing", 0, len(change), "finding each ball in the picture")
        last = [0.0]

        def progress(n: int, of: int) -> None:
            if time.time() - last[0] > 5:
                last[0] = time.time()
                if self.superseded():
                    raise Superseded()
                self.status("timing", round(len(change) * n / of), len(change), "finding each ball in the picture")
        with np.load(BOOK, allow_pickle=False) as z:
            found = timing.scan(video, change, z["book"], progress)
        times = timing.assign(change, found)
        try:
            times.update(self.look_again(video, change, times, found, book=BOOK))
        except Stop as e:  # the balls found so far still count
            print("  second look:", e, flush=True)
        return {i: t for i, t in times.items() if t > 0.8}

    def look_again(self, video: Path, change: list, times: dict[str, float], found: list, book: Path) -> dict[str, float]:
        """The balls without one clear match: try every likely moment since the scoreboard change before with the video step
        itself, and keep the one where it follows a bowled ball to the batter (timing.settle)."""
        import numpy as np

        from commentary.videofacts import timing

        gaps = timing.gaps(change, times)
        if not gaps:
            return {}
        self.status("timing", len(times), len(change), f"looking again for {len(gaps)} balls")
        with np.load(book, allow_pickle=False) as z:
            wide = timing.scan(video, change, z["book"], parts=sorted(gaps.values()))
        tries = timing.tries(change, times, [*found, *wide])
        rows = [(f"{i}~{k}", t) for i, ts in tries.items() for k, t in enumerate(ts)]
        if not rows:
            return {}
        folder = self.dir / "work/again"
        folder.mkdir(parents=True)
        with open(folder / "balls.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "seconds"])
            w.writerows([i, f"{t:.3f}"] for i, t in rows)
        self.runner(video, folder, len(rows), f"looking again for {len(gaps)} balls")
        seen = {r["id"]: r for r in map(json.loads, (folder / "run/balls.jsonl").read_text("utf-8").splitlines())}
        out = {i: timing.settle(ts, [seen.get(f"{i}~{k}") for k in range(len(ts))]) for i, ts in tries.items()}
        return {i: t for i, t in out.items() if t is not None}

    def watch(self, video: Path, work: Path, n: int) -> None:
        self.runner(video, work, n)

    def runner(self, video: Path, work: Path, n: int, looking: str = "") -> None:
        """The runner, with its progress passed on. Two passes over the balls: finding the ball and batter, then the shot.
        looking: this is the second look for balls not found yet, not the balls themselves."""
        def tell(done: int) -> None:
            self.status("timing" if looking else "watching", done, n, looking)
        while free_gb() < MIN_FREE_GB:
            self.status("waiting", 0, n, f"waiting for memory: {free_gb():.1f} GB free, {MIN_FREE_GB:g} needed")
            time.sleep(20)
            if self.superseded():
                raise Superseded()
        CACHE.mkdir(parents=True, exist_ok=True)

        def line(text: str) -> None:
            m = re.match(r"(first pass|crops) (\d+)/(\d+)", text)
            if m:
                share = int(m[2]) / int(m[3])
                tell(round(n * (0.45 * share if m[1] == "first pass" else 0.45 + 0.05 * share)))
        began = time.time()
        shown = [0]

        def networks() -> None:
            """The two video networks, a third of the time, print nothing: count the balls they have finished."""
            dirs = [d for d in CACHE.iterdir() if d.is_dir() and d.stat().st_mtime > began - 5] if CACHE.is_dir() else []
            k = sum(1 for d in dirs for net in ("r3d", "s3d") for f in (d / "video17" / net).glob("*.npz") if f.stat().st_mtime > began)
            if k > shown[0]:
                shown[0] = k
                tell(min(n - 1, round(n * (0.5 + 0.1 * k / n))))
        tell(0)
        self.call([sys.executable, str(RESEARCH / "runner/run18.py"), str(video), str(work / "balls.csv"), "--out", str(work / "run"),
                   "--cache", str(CACHE)], "the video step", line, ok=(0, 1), tick=networks)

    def call(self, cmd: list[str], what: str, line=None, ok=(0,), tick=None, more: dict[str, str] | None = None) -> None:
        env = {**os.environ, "YOLO_OFFLINE": "true", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONPATH": research_path(),
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", **(more or {})}
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", env=env, cwd=RESEARCH)
        tail: list[str] = []
        done = threading.Event()

        def pump() -> None:
            for text in p.stdout:
                tail.append(text.rstrip())
                del tail[:-15]
                if line:
                    line(text)
            done.set()
        threading.Thread(target=pump, daemon=True).start()
        try:
            while not done.wait(3):
                if self.superseded():
                    raise Superseded()
                if tick:
                    tick()
        except BaseException:
            p.kill()
            p.wait()
            raise
        if p.wait() not in ok:
            print("\n".join(tail), flush=True)
            raise Stop(f"{what} stopped with code {p.returncode}: {tail[-1][:200] if tail else 'no message'}")


class Superseded(Exception):
    """The user asked for this clip again with other settings."""


def research_path() -> str:
    """The research folder's own import path, as its env.sh sets it."""
    work = RESEARCH.parent
    names = ("pilot18", "pilot17", "pilot09", "batch/deps", None, "pilot08", "pilot07", "text16", "detector16")
    return os.pathsep.join(str(RESEARCH if n == "pilot18" else work / n if n else ROOT / "src") for n in names)


def pending(uploads: Path) -> list[Path]:
    out = []
    for d in uploads.iterdir() if uploads.is_dir() else []:
        if not JOB_ID.match(d.name) or not (req := read(d / "evidence/request.json")):
            continue
        st = read(d / "evidence/status.json") or {}
        if st.get("request") != req.get("request") or st.get("state") not in ("done", "failed"):
            out.append((req.get("at", 0), d))
    return [d for _, d in sorted(out)]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--studio-data", type=Path, default=ROOT / "data/studio")
    a.add_argument("--once", action="store_true", help="do what is waiting, then stop")
    a = a.parse_args()
    a.studio_data = a.studio_data.resolve()
    for p in (RESEARCH / "runner/run18.py", RESEARCH / "intent/new5.py", JUDGE / "judge5.json", BOOK):
        if not p.is_file():
            sys.exit(f"Not found: {p}")
    beat, state = a.studio_data / "video-evidence.json", dict(busy=None, judge=JUDGE.name)
    other = read(beat) or {}
    if time.time() - other.get("at", 0) < 12 and other.get("pid") != os.getpid():  # two would work on the same clip
        sys.exit(f"Video evidence is already running (process {other.get('pid')}). Use that one, or stop it and try again in 15 seconds.")

    def pulse() -> None:
        while True:
            try:
                write(beat, dict(at=time.time(), pid=os.getpid(), **state))
            except OSError:
                pass
            time.sleep(5)
    a.studio_data.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=pulse, daemon=True).start()
    print("Video evidence is running. Leave this window open while you use the Studio; Ctrl+C stops it.", flush=True)
    while True:
        for folder in pending(a.studio_data / "uploads"):
            req = read(folder / "evidence/request.json")
            if not req:
                continue
            state["busy"], job = folder.name, Request(folder, req)
            try:
                job.run()
            except Superseded:
                print("  asked again with other settings: starting over", flush=True)
            except Stop as e:
                job.status("failed", message=str(e))
            except Exception as e:  # noqa: BLE001 - shown to the user, and the next clip still gets its turn
                import traceback

                traceback.print_exc()
                job.status("failed", message=f"{type(e).__name__}: {e}"[:300])
            state["busy"] = None
        if a.once:
            break
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
