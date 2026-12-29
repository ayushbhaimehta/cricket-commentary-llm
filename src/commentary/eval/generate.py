"""Generate test-set predictions from a model behind an OpenAI-compatible server and record latency.

    # local CPU (llama-server on :8081 serving a GGUF)
    python -m commentary.eval.generate --label ft-q4-cpu --base-url http://127.0.0.1:8081/v1

Sequential requests (one at a time, like a live feed: one ball every ~30-40 s), greedy decoding,
the exact production prompt. Writes reports/preds/<label>.jsonl and reports/bench/<label>.json.

    # contract-v1.1 hard slice (run-outs of the non-striker, overthrows) -> reports/hard/{preds,bench}/
    python -m commentary.eval.generate --label ft-v2-q4-cpu --events data/processed_v11/events_hard.jsonl --out-dir reports/hard
A second, optional pass sends N concurrent requests to measure throughput (drives cost / 1K).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from ..llm import OpenAICompatChat
from ..distill.teacher_prompt import TEACHER_SYSTEM, teacher_user
from ..prompt import build_messages, postprocess

DATA = Path("data/processed")


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            import subprocess

            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=10)
            return out.stdout.strip() or platform.processor()
    except Exception:
        pass
    return platform.processor()


def load_events(limit: int | None, path: Path = DATA / "events_test.jsonl") -> list[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def make_messages(kind: str):
    """student = the short production prompt; teacher = the ~730-token style guide used for distillation."""
    if kind == "teacher":
        return lambda e: [
            {"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": teacher_user(e["event"], e["id"], 0)},
        ]
    return lambda e: build_messages(e["event"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="e.g. base-q4-cpu, ft-q4-cpu")
    ap.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="local")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--events", type=Path, default=DATA / "events_test.jsonl", help="events file to predict on")
    ap.add_argument("--out-dir", type=Path, default=Path("reports"), help="writes <out-dir>/preds and <out-dir>/bench")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--concurrency", type=int, default=0, help="also run a concurrent throughput pass with N clients")
    ap.add_argument("--concurrency-n", type=int, default=100, help="requests in the concurrent pass")
    ap.add_argument("--hardware", default=None, help="free-text hardware description for the report")
    ap.add_argument("--prompt", choices=["student", "teacher"], default="student", help="which prompt to send (teacher = distillation style guide)")
    ap.add_argument("--model-file", default=None, help="GGUF file the server was started with (recorded in the bench file)")
    args = ap.parse_args()
    messages = make_messages(args.prompt)

    client = OpenAICompatChat(base_url=args.base_url, model=args.model, max_tokens=args.max_tokens, temperature=0.0, timeout=300)
    events = load_events(args.limit, args.events)
    out_dir = args.out_dir
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    (out_dir / "bench").mkdir(parents=True, exist_ok=True)

    for e in events[:3]:  # warm-up: page in weights, fill caches; not measured
        client.complete_messages(messages(e))

    preds = []
    for e in tqdm(events, desc=args.label):
        c = client.complete_messages(messages(e))
        t = c.extra.get("timings", {})
        preds.append(
            {
                "id": e["id"],
                "text": postprocess(c.text),
                "raw": c.text,
                "latency_ms": round(c.latency_ms, 1),
                "input_tokens": c.input_tokens,
                "output_tokens": c.output_tokens,
                "prompt_tps": t.get("prompt_per_second"),
                "decode_tps": t.get("predicted_per_second"),
                "prompt_tokens_evaluated": t.get("prompt_n"),
            }
        )
    with open(out_dir / "preds" / f"{args.label}.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    lat = [p["latency_ms"] for p in preds]
    e2e_tps = [p["output_tokens"] / (p["latency_ms"] / 1000) for p in preds if p["latency_ms"] > 0 and p["output_tokens"]]
    dec = [p["decode_tps"] for p in preds if p["decode_tps"]]
    pre = [p["prompt_tps"] for p in preds if p["prompt_tps"] and (p["prompt_tokens_evaluated"] or 0) > 8]
    bench = {
        "label": args.label,
        "engine": "llama.cpp llama-server (OpenAI-compatible HTTP)",
        "model_file": args.model_file,
        "prompt": args.prompt,
        "events": args.events.as_posix(),
        "hardware": args.hardware or f"{cpu_name()} ({os.cpu_count()} logical CPUs)",
        "n": len(preds),
        "sequential": {
            "latency_ms_p50": round(statistics.median(lat), 1),
            "latency_ms_p95": round(pct(lat, 95), 1),
            "latency_ms_mean": round(statistics.mean(lat), 1),
            "tokens_per_s_mean": round(statistics.mean(e2e_tps), 1) if e2e_tps else None,
            "decode_tokens_per_s_mean": round(statistics.mean(dec), 1) if dec else None,
            "prompt_tokens_per_s_mean": round(statistics.mean(pre), 1) if pre else None,
            "avg_output_tokens": round(statistics.mean(p["output_tokens"] for p in preds), 1),
            "avg_input_tokens": round(statistics.mean(p["input_tokens"] for p in preds), 1),
        },
    }

    if args.concurrency:
        sample = events[: args.concurrency_n]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.concurrency) as pool:
            res = list(pool.map(lambda e: client.complete_messages(messages(e)), sample))
        wall = time.perf_counter() - t0
        bench["concurrent"] = {
            "concurrency": args.concurrency,
            "n": len(sample),
            "wall_s": round(wall, 2),
            "requests_per_s": round(len(sample) / wall, 3),
            "output_tokens_per_s": round(sum(r.output_tokens for r in res) / wall, 1),
            "latency_ms_p50": round(statistics.median(r.latency_ms for r in res), 1),
        }

    (out_dir / "bench" / f"{args.label}.json").write_text(json.dumps(bench, indent=2))
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
