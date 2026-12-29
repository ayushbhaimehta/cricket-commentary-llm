"""How often would a semantic cache in front of the commentary model return a line that is wrong for this ball?

    python scripts/semantic_cache_test.py --embedder fake --out <scratch folder>      # proves the pipeline, no download
    python scripts/semantic_cache_test.py --embedder hf:BAAI/bge-small-en-v1.5        # the real run, local files only
    python scripts/semantic_cache_test.py --embedder hf:<folder> --model-name BAAI/bge-small-en-v1.5@<commit>

Replays Apigee's SemanticCacheLookup / SemanticCachePopulate on the project's own prompts: embed the prompt, take the
nearest cached prompt, and reuse its line if the similarity is at least the threshold. A miss stores the ball's own line; a
hit stores nothing, because the model was not called. No text model runs here.

Two sets, never mixed:
  test_set  the 600 held-out test balls in file order, with the lines the fine-tuned v2 model wrote for them.
  matches   whole matches from the test split, ball by ball, one cache per match. No model lines exist for whole matches,
            so each ball's own line is the project's template line, which is right for the ball it was made for.

A reused line is wrong if the project's fact checker (runs, boundary, wicket) rejects it for the new ball, or if it names
another batter or bowler. The fact checker does not look at names, so the second count is made here. A line that passes both
can still give the earlier ball's speed, line, length or shot; that is counted apart, because those fields are synthetic.

Embedding stops after --seconds and keeps what it has (hashes and vectors only, no text), so run the command again until it
says it is done.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Callable, Iterable, Protocol

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commentary.data.build_dataset import split_of  # noqa: E402
from commentary.data.cricsheet import iter_match  # noqa: E402
from commentary.data.synth import synthesize  # noqa: E402
from commentary.eval.factcheck import check  # noqa: E402
from commentary.eval.report import wilson  # noqa: E402
from commentary.prompt import STUDENT_SYSTEM, render_event  # noqa: E402
from commentary.template import template_line  # noqa: E402

OUT = ROOT / "reports" / "semantic_cache"
EVENTS = ROOT / "data" / "processed" / "events_test.jsonl"
PREDS = ROOT / "reports" / "preds" / "ft-v2-q4-cpu.jsonl"
RAW = ROOT / "data" / "raw" / "cricsheet"
KINDS = ROOT / "data" / "processed" / "bowler_types.json"

GRID = [round(0.8 + i / 1000, 3) for i in range(200)]  # 0.800 to 0.999
SHOWN = [0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999]  # with intervals in results.json
SECONDS_PER_BALL = 35  # the project's own figure for a live feed is one ball every 30 to 40 seconds
TTLS = {"60 s (Apigee default)": 60, "5 min": 300, "1 h": 3600}

# What UserPromptSource could point at. Apigee's default is the text of the last message in Gemini's request shape; for our
# OpenAI-shaped request the same thing is $.messages[-1].content, the user message alone.
VARIANTS: dict[str, Callable[[dict], str]] = {
    "user": render_event,
    "system+user": lambda event: STUDENT_SYSTEM + "\n" + render_event(event),
}


# --- embedders ------------------------------------------------------------------------------------------------------


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """One unit-length row per text, so that a dot product is the cosine similarity."""


class FakeEmbedder:
    """Hashed words and word pairs. Needs no model; its similarities mean nothing beyond 'shares many words'."""

    name = "fake"

    def __init__(self, dims: int = 512):
        self.dims = dims

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in zip(out, texts):
            words = re.findall(r"[\w./]+", text.lower())
            for token in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
                row[zlib.crc32(token.encode()) % self.dims] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class HFEmbedder:
    """A Hugging Face encoder on the CPU. Reads local files only unless the download is allowed on purpose."""

    def __init__(self, model: str, pooling: str = "cls", batch: int = 16, threads: int = 2, allow_download: bool = False,
                 label: str | None = None):
        import torch
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoModel, AutoTokenizer

        model, _, wanted = model.partition("@")  # name@commit pins the version
        where = {"revision": wanted or None, "local_files_only": not allow_download}
        torch.set_num_threads(threads)
        self.torch, self.batch, self.pooling = torch, batch, pooling
        self.tokenizer = AutoTokenizer.from_pretrained(model, **where)
        # use_kernels: transformers 5 otherwise wants the kernels package, which fetches layer code from the hub
        self.model = AutoModel.from_pretrained(model, **where, use_kernels=False).eval()
        if Path(model).exists():  # a folder on this machine says nothing to a reader, so its path is never recorded
            self.name, _, commit = (label or Path(model).name).partition("@")
            self.revision = commit or None
            return
        self.name = model
        cached = try_to_load_from_cache(model, "config.json", revision=wanted or None)
        self.revision = Path(cached).parent.name if isinstance(cached, str) else None  # the snapshot folder is the commit

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), self.batch):
            enc = self.tokenizer(texts[i : i + self.batch], padding=True, truncation=True, max_length=512, return_tensors="pt")
            with self.torch.inference_mode():
                hidden = self.model(**enc).last_hidden_state
            if self.pooling == "cls":
                vec = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1)
                vec = (hidden * mask).sum(1) / mask.sum(1)
            rows.append(self.torch.nn.functional.normalize(vec, dim=-1).float().numpy())
        return np.concatenate(rows)


def make_embedder(spec: str, pooling: str = "cls", allow_download: bool = False, label: str | None = None) -> Embedder:
    if spec == "fake":
        return FakeEmbedder()
    if spec.startswith("hf:"):
        return HFEmbedder(spec[3:], pooling=pooling, allow_download=allow_download, label=label)
    raise SystemExit(f"unknown embedder {spec!r}: use fake or hf:<model id[@commit] or folder>")


class VectorStore:
    """Vectors on disk by hash of the text, so that a long run can stop and go on. Holds no text."""

    def __init__(self, path: Path):
        self.path, self.vectors = path, {}
        if path.exists():
            with np.load(path) as f:
                self.vectors = dict(zip(f["keys"].tolist(), f["vectors"]))

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    def fill(self, texts: Iterable[str], embedder: Embedder, seconds: float, chunk: int = 64) -> int:
        """Embed what is missing until the time is up. Returns how many texts are still missing."""
        end = time.monotonic() + seconds
        todo = list({k: t for t in texts if (k := self.key(t)) not in self.vectors}.items())
        done = 0
        while done < len(todo) and time.monotonic() < end:
            part = todo[done : done + chunk]
            for (key, _), vec in zip(part, embedder.encode([t for _, t in part])):
                self.vectors[key] = vec
            done += len(part)
        if done:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, keys=np.array(list(self.vectors)), vectors=np.stack(list(self.vectors.values())))
        return len(todo) - done

    def matrix(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.vectors[self.key(t)] for t in texts])


# --- balls ----------------------------------------------------------------------------------------------------------


def load_test_set(limit: int | None = None) -> list[dict]:
    """The held-out balls in file order, each with the line the fine-tuned v2 model wrote for it."""
    read = lambda path: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]  # noqa: E731
    lines = {p["id"]: p["text"] for p in read(PREDS)}
    balls = [{"event": e["event"], "line": lines[e["id"]]} for e in read(EVENTS)]
    return balls[:limit]


def load_matches(count: int) -> dict[str, list[dict]]:
    """Whole matches of the test split in playing order. The hash order picks them, so nobody chose them."""
    paths = [p for folder in ("ipl_json", "t20s_json") for p in (RAW / folder).glob("*.json") if split_of(p.stem) == "test"]
    paths.sort(key=lambda p: hashlib.sha256(p.stem.encode()).hexdigest())
    kinds = json.loads(KINDS.read_text(encoding="utf-8"))["kinds"]
    matches = {}
    for path in paths:
        if len(matches) == count:
            break
        events = [synthesize(raw, kinds) for raw, _ in iter_match(path, path.parent.name) if raw]
        if len(events) >= 200:  # leaves out matches cut short by rain
            matches[path.stem] = [{"event": e, "line": template_line(e)} for e in events]
    return matches


# --- is a reused line wrong? ----------------------------------------------------------------------------------------


def _surname(name: str | None) -> str | None:
    return name.split()[-1].lower() if name and name.split() else None


def wrong_player(line: str, source: dict, event: dict) -> bool:
    """The line names the batter or bowler of the ball it was written for, and the new ball has somebody else.

    Compared by surname, as a listener would hear it. If the new ball's event does not give the name, nothing can be said
    and the line is not counted as wrong.
    """
    for role in ("batter", "bowler"):
        said, true = _surname(source["match_context"].get(role)), _surname(event["match_context"].get(role))
        if said and true and said != true and re.search(rf"\b{re.escape(said)}\b", line, re.I):
            return True
    return False


def wrong_detail(line: str, source: dict, event: dict, errors: list[str]) -> bool:
    """The line says a speed, length, line or shot of the ball it was written for, and the new ball has another one.

    A detail the new event does not give is not counted, as with names.
    """
    if "detail:speed_mismatch" in errors:
        return True
    for field in ("length", "line", "shot"):
        said, true = source["delivery"].get(field), event["delivery"].get(field)
        phrase = "good length" if said == "good" else said
        if said and true and said != true and re.search(rf"\b{re.escape(phrase)}\b", line, re.I):
            return True
    return False


def judge(source: dict, ball: dict) -> dict[str, bool]:
    """What is wrong with the source ball's line when it is shown for this ball."""
    result = check(ball["event"], source["line"])
    fact = not result.fact_ok
    player = wrong_player(source["line"], source["event"], ball["event"])
    detail = wrong_detail(source["line"], source["event"], ball["event"], result.errors)
    return {
        "fact": fact,
        "player": player,
        "any": fact or player,
        "player_only": player and not fact,  # our own fact check, behind the gateway, would let this one through
        "detail": detail,
        "detail_only": detail and not (fact or player),  # counted as right above, and still not true for this ball
    }


# --- the cache ------------------------------------------------------------------------------------------------------


def replay(sims: np.ndarray, threshold: float, max_age: int | None = None) -> list[int | None]:
    """For each ball in order: the index of the ball whose line is reused, or None for a miss. A miss is stored.

    max_age: how many balls an entry lives (Apigee's TTL counts from the moment of writing). None = never expires.
    """
    cached: list[int] = []
    used: list[int | None] = []
    for i in range(len(sims)):
        if max_age is not None:
            while cached and i - cached[0] > max_age:
                cached.pop(0)
        best = cached[int(np.argmax(sims[i, cached]))] if cached else None
        if best is not None and sims[i, best] >= threshold:
            used.append(best)
        else:
            used.append(None)
            cached.append(i)
    return used


def replay_exact(texts: list[str]) -> list[int | None]:
    """The same, for a cache that only answers a prompt it has seen letter for letter."""
    seen: dict[str, int] = {}
    used: list[int | None] = []
    for i, text in enumerate(texts):
        used.append(seen.get(text))
        seen.setdefault(text, i)
    return used


class Judge:
    """Remembers verdicts: the same pair of balls comes back at many thresholds."""

    def __init__(self, balls: list[dict]):
        self.balls, self.known = balls, {}

    def __call__(self, source: int, ball: int) -> dict[str, bool]:
        if (source, ball) not in self.known:
            self.known[source, ball] = judge(self.balls[source], self.balls[ball])
        return self.known[source, ball]


def tally(verdicts: list[dict[str, bool]], n: int) -> dict:
    """Counts and shares, with 95 percent Wilson intervals. Shares of wrong lines are shares of the hits."""

    def share(k: int, of: int) -> dict:
        return {"count": k, "share": round(k / of, 4) if of else None, "ci95": [round(v, 4) for v in wilson(k, of)] if of else None}

    hits = len(verdicts)
    wrong = {name: share(sum(v[name] for v in verdicts), hits) for name in ("fact", "player", "any", "player_only", "detail", "detail_only")}
    return {"balls": n, "hits": share(hits, n), "wrong": wrong}


class Group:
    """One cache's traffic: the whole test set, or one match."""

    def __init__(self, balls: list[dict]):
        self.balls, self.judge = balls, Judge(balls)
        self.sims: dict[str, np.ndarray] = {}

    def verdicts(self, used: list[int | None]) -> list[dict[str, bool]]:
        return [self.judge(j, i) for i, j in enumerate(used) if j is not None]


def sweep(groups: list[Group], variant: str, thresholds: list[float], max_age: int | None = None) -> dict[float, dict]:
    n = sum(len(g.balls) for g in groups)
    return {t: tally([v for g in groups for v in g.verdicts(replay(g.sims[variant], t, max_age))], n) for t in thresholds}


def lowest_safe(rows: dict[float, dict], limit: float = 0.01) -> dict | None:
    """The lowest threshold from which the share of wrong lines among the hits stays under the limit. None: there is none."""
    found = None
    for t in sorted(rows, reverse=True):
        row = rows[t]
        if not row["hits"]["count"]:
            continue  # no hits, so nothing to judge: this is not a safe setting, it is an empty cache
        if row["wrong"]["any"]["share"] >= limit:
            break
        found = {"threshold": t, **row}
    return found


def evaluate(groups: list[Group], live: bool) -> dict:
    n = sum(len(g.balls) for g in groups)
    own = [judge(b, b) for g in groups for b in g.balls]
    out: dict = {
        "balls": n,
        "caches": len(groups),
        "own_line_wrong": {"count": sum(v["any"] for v in own), "share": round(sum(v["any"] for v in own) / n, 4)},
        "exact_match_cache": tally([v for g in groups for v in g.verdicts(replay_exact([render_event(b["event"]) for b in g.balls]))], n),
        "variants": {},
    }
    for variant in VARIANTS:
        rows = sweep(groups, variant, GRID)
        entry = {
            "thresholds": {f"{t:.3f}": rows[t] for t in SHOWN},
            "lowest_threshold_under_1_percent_wrong": lowest_safe(rows),
            "grid_columns": ["threshold", "hits", "wrong"],
            "grid": [[t, row["hits"]["count"], row["wrong"]["any"]["count"]] for t, row in rows.items()],
        }
        if live:
            entry["with_expiry"] = {
                label: {f"{t:.3f}": row for t, row in sweep(groups, variant, [0.90, 0.95], max(1, ttl // SECONDS_PER_BALL)).items()}
                for label, ttl in TTLS.items()
            }
        out["variants"][variant] = entry
    return out


# --- chart ----------------------------------------------------------------------------------------------------------


def chart(results: dict, variant: str = "user") -> str:
    """Two panels: share of all balls answered from the cache, and share answered with a wrong line, by threshold.

    The card has its own surface and follows the reader's light or dark setting, so it stays readable on any page.
    """
    panels = [("test_set", "600 random test balls"), ("matches", "Whole matches, ball by ball")]
    panels = [(key, title) for key, title in panels if key in results["sets"]]
    width, height, top, bottom, left, gap, pw = 760, 380, 116, 50, 56, 44, 312
    ph = height - top - bottom
    lo, hi = GRID[0], 1.0
    e: list[str] = []
    a = e.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="t d">')
    a('<title id="t">Semantic cache: hits and wrong hits by similarity threshold</title>')
    said = []
    for key, title in panels:
        row = results["sets"][key]["variants"][variant]["thresholds"]["0.950"]
        said.append(f"{title}: at threshold 0.95, {row['hits']['share']:.0%} of balls are answered from the cache and "
                    f"{row['wrong']['any']['count'] / row['balls']:.0%} of balls get a wrong line.")
    a(f'<desc id="d">{" ".join(said)}</desc>')
    a("<style>"
      "text{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;font-size:12px;fill:#666666}"
      ".surface{fill:#ffffff;stroke:#e3e3e3}.ink{fill:#191919}.head{font-size:16px;font-weight:600;fill:#191919}"
      ".grid{stroke:#e7e7e7}.axis{stroke:#c2c2c2}.ref{stroke:#666666;stroke-width:1.5;stroke-dasharray:6 4}"
      ".hits{stroke:#257de0}.wrong{stroke:#f47230}.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
      ".dot-hits{fill:#257de0}.dot-wrong{fill:#f47230}.ring{stroke:#ffffff;stroke-width:2}"
      "@media (prefers-color-scheme:dark){text{fill:#9c9c9c}.surface{fill:#191919;stroke:#303030}.ink,.head{fill:#efefef}"
      ".grid{stroke:#303030}.axis{stroke:#474747}.ref{stroke:#9c9c9c}.hits{stroke:#338ced}.wrong{stroke:#e76624}"
      ".dot-hits{fill:#338ced}.dot-wrong{fill:#e76624}.ring{stroke:#191919}}"
      "</style>")
    a(f'<rect class="surface" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8"/>')
    a('<text class="head" x="24" y="30">At Google\'s thresholds, most lines a semantic cache reuses are wrong</text>' if _mostly_wrong(results, variant)
      else '<text class="head" x="24" y="30">Semantic cache: hits and wrong hits by similarity threshold</text>')
    a(f'<text x="24" y="49">Share of all balls, by similarity threshold. Embedder: {results["embedder"]["name"]}. Embedded text: {variant.replace("+", " + ")} message.</text>')
    a('<path class="line hits" d="M24,70H46"/><text class="ink" x="54" y="74">Answered from the cache</text>')
    a('<path class="line wrong" d="M224,70H246"/><text class="ink" x="254" y="74">Answered from the cache with a wrong line</text>')
    a('<path class="ref" d="M524,70H546"/><text class="ink" x="554" y="74">Google\'s 0.90 and 0.95</text>')
    for p, (key, title) in enumerate(panels):
        x0 = left + p * (pw + gap)
        x = lambda t: x0 + pw * (t - lo) / (hi - lo)  # noqa: E731, B023
        y = lambda v: top + ph * (1 - v)  # noqa: E731
        balls = results["sets"][key]["balls"]
        rows = {t: (hits / balls, wrong / balls) for t, hits, wrong in results["sets"][key]["variants"][variant]["grid"]}
        a(f'<text class="ink" x="{x0}" y="{top - 14}" font-weight="600">{title}</text>')
        for v in (0, 0.25, 0.5, 0.75, 1):
            a(f'<path class="{"axis" if v == 0 else "grid"}" d="M{x0},{y(v):.1f}H{x0 + pw}"/>')
            if p == 0:
                a(f'<text x="{x0 - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.0%}</text>')
        for t in (0.80, 0.85, 0.90, 0.95, 1.0):
            a(f'<text x="{x(t):.1f}" y="{top + ph + 18}" text-anchor="middle">{t:.2f}</text>')
        a(f'<text x="{x0 + pw / 2}" y="{height - 12}" text-anchor="middle">Similarity threshold</text>')
        for t in (0.90, 0.95):
            a(f'<path class="ref" d="M{x(t):.1f},{top}V{top + ph}"/>')
        for i, name in enumerate(("hits", "wrong")):
            d = " ".join(f"{'L' if n else 'M'}{x(t):.1f},{y(r[i]):.1f}" for n, (t, r) in enumerate(rows.items()))
            a(f'<path class="line {name}" d="{d}"/>')
            for t in (0.90, 0.95):
                a(f'<circle class="dot-{name} ring" cx="{x(t):.1f}" cy="{y(rows[t][i]):.1f}" r="5"/>')
        for t in (0.90, 0.95):
            hit, bad = rows[t]
            a(f'<text class="ink" x="{x(t) + 9:.1f}" y="{y(hit) - 8:.1f}">{hit:.0%}</text>')
            if (hit - bad) * ph > 16:  # else the two numbers would sit on each other; results.json has both
                a(f'<text class="ink" x="{x(t) - 9:.1f}" y="{y(bad) + 16:.1f}" text-anchor="end">{bad:.0%}</text>')
    a("</svg>")
    return "\n".join(e) + "\n"


def _mostly_wrong(results: dict, variant: str) -> bool:
    """The headline claims it only if it holds for every set at both of Google's thresholds."""
    rows = [s["variants"][variant]["thresholds"][t] for s in results["sets"].values() for t in ("0.900", "0.950")]
    return all(r["hits"]["count"] and r["wrong"]["any"]["share"] > 0.5 for r in rows)


# --- main -----------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", default="fake", help="fake, or hf:<model id[@commit] or folder>")
    ap.add_argument("--pooling", choices=["cls", "mean"], default="cls", help="how the model turns tokens into one vector (bge: cls)")
    ap.add_argument("--model-name", default=None, help="for a local folder: the public name[@commit] to record in the results")
    ap.add_argument("--allow-download", action="store_true", help="let transformers fetch the model; without it only local files are read")
    ap.add_argument("--matches", type=int, default=20, help="how many whole matches to replay")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test balls (for a quick look)")
    ap.add_argument("--seconds", type=float, default=40, help="time for embedding in this run")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.embedder == "fake" and args.out.resolve() == OUT.resolve():
        ap.error("the fake embedder only proves the pipeline: give --out a scratch folder, so its numbers never land in the report")

    test_set, matches = load_test_set(args.limit), load_matches(args.matches)
    sets = {"test_set": [Group(test_set)]}
    if matches:
        sets["matches"] = [Group(balls) for balls in matches.values()]

    embedder = make_embedder(args.embedder, args.pooling, args.allow_download, args.model_name)
    safe_name = re.sub(r"[^\w.-]+", "_", embedder.name)
    store = VectorStore(args.out / ".cache" / f"vectors-{safe_name}.npz")
    groups = [g for gs in sets.values() for g in gs]
    texts = {(id(g), v): [render(b["event"]) for b in g.balls] for g in groups for v, render in VARIANTS.items()}
    left = store.fill((t for ts in texts.values() for t in ts), embedder, args.seconds)
    if left:
        print(f"{left} prompts still to embed: run the same command again")
        return 3
    dims = 0
    for g in groups:
        for v in VARIANTS:
            m = store.matrix(texts[id(g), v])
            g.sims[v], dims = m @ m.T, m.shape[1]

    results = {
        "embedder": {"name": embedder.name, "revision": getattr(embedder, "revision", None), "dims": dims, "pooling": args.pooling if embedder.name != "fake" else None},
        "similarity": "dot product of unit vectors; a hit is similarity >= threshold",
        "lines": {"test_set": PREDS.relative_to(ROOT).as_posix(), "matches": "src/commentary/template.py"},
        "match_ids": list(matches),
        "seconds_per_ball": SECONDS_PER_BALL,
        "sets": {name: evaluate(gs, live=name == "matches") for name, gs in sets.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(_compact(results) + "\n", encoding="utf-8")
    (args.out / "chart.svg").write_text(chart(results), encoding="utf-8")
    show(results)
    return 0


def _compact(results: dict) -> str:
    """Indented JSON with short lists on one line, so that the 200-row grids stay readable."""
    text = json.dumps(results, indent=1)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", text)


def show(results: dict) -> None:
    for name, s in results["sets"].items():
        exact = s["exact_match_cache"]
        print(f"\n{name}: {s['balls']} balls, own line wrong {s['own_line_wrong']['count']}, "
              f"exact-match hits {exact['hits']['count']} (wrong {exact['wrong']['any']['count']})")
        for variant, entry in s["variants"].items():
            print(f"  embedded text: {variant}\n  threshold   hits           wrong of hits  fact fail  player  only player  only detail")
            for t in SHOWN:
                r = entry["thresholds"][f"{t:.3f}"]
                w = r["wrong"]
                pct = lambda s: "    -" if s["share"] is None else f"{s['share']:5.1%}"  # noqa: E731
                print(f"  {t:.3f}   {r['hits']['count']:5d} ({pct(r['hits'])})   {pct(w['any'])}         {pct(w['fact'])}      {pct(w['player'])}   {pct(w['player_only'])}        {pct(w['detail_only'])}")
            safe = entry["lowest_threshold_under_1_percent_wrong"]
            print("  under 1% wrong:", f"from {safe['threshold']:.3f}, {safe['hits']['count']} hits left" if safe else "at no threshold that still has hits")
            for label, rows in entry.get("with_expiry", {}).items():
                print(f"  expiry {label}:", ", ".join(f"{t}: {r['hits']['count']} hits, {r['wrong']['any']['count']} wrong" for t, r in rows.items()))


if __name__ == "__main__":
    raise SystemExit(main())
