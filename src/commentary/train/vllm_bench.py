"""Serve a model with vLLM's OpenAI-compatible server on a GPU and benchmark it (self-contained).

    python vllm_bench.py --model /tmp/merged --label ft-fp16-vllm-t4 --test-file sft_test.jsonl --out-dir results

Two measurements over the held-out test prompts, both through HTTP like the production path:
  1. sequential  - one request at a time: per-request latency (p50/p95) and end-to-end tokens/s.
                   Also yields the test-set predictions (greedy decoding) used for quality metrics.
  2. concurrent  - N parallel clients: throughput (requests/s, output tokens/s). This is where vLLM's
                   continuous batching + PagedAttention pays off, and what drives cost per 1K requests.

T4 notes: no bfloat16 -> --dtype half. Some vLLM releases only support compute capability >= 8.0 on
their default engine; the launcher tries a few known-good fallbacks before giving up.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

LAUNCH_VARIANTS = [
    {"env": {}, "extra": []},
    {"env": {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}, "extra": []},
    {"env": {"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"}, "extra": ["--enforce-eager"]},
    {"env": {"VLLM_USE_V1": "0"}, "extra": ["--enforce-eager"]},
]


def start_server(model: str, label: str, port: int, max_len: int, gpu_mem: float, log_path: Path) -> subprocess.Popen:
    last_err = ""
    for i, variant in enumerate(LAUNCH_VARIANTS):
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", model, "--served-model-name", label, "--port", str(port),
            "--dtype", "half", "--max-model-len", str(max_len), "--gpu-memory-utilization", str(gpu_mem),
            *variant["extra"],
        ]
        env = {**os.environ, **variant["env"]}
        log = open(log_path, "w")
        print(f"[vllm] launch attempt {i + 1}: {' '.join(variant['extra'])} env={variant['env']}")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + 900
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    print("[vllm] server ready")
                    return proc
            except httpx.HTTPError:
                pass
            time.sleep(5)
        proc.kill()
        last_err = log_path.read_text(errors="ignore")[-3000:]
        print(f"[vllm] attempt {i + 1} failed; tail of log:\n{last_err[-1500:]}")
    raise RuntimeError("vLLM failed to start with all launch variants; see log")


def call(client: httpx.Client, label: str, messages: list, max_tokens: int) -> dict:
    t0 = time.perf_counter()
    r = client.post("/v1/chat/completions", json={"model": label, "messages": messages, "temperature": 0, "max_tokens": max_tokens})
    dt = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    d = r.json()
    u = d.get("usage", {})
    return {"text": d["choices"][0]["message"]["content"], "latency_ms": round(dt, 1), "output_tokens": u.get("completion_tokens", 0), "input_tokens": u.get("prompt_tokens", 0)}


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(args.test_file, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[: args.limit]

    proc = start_server(args.model, args.label, args.port, args.max_model_len, args.gpu_mem, out / f"vllm_{args.label}.log")
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=120) as client:
            for r in rows[:5]:  # warm-up (CUDA graphs, allocator) - not measured
                call(client, args.label, r["prompt"], args.max_tokens)

            preds = []
            for r in rows:
                res = call(client, args.label, r["prompt"], args.max_tokens)
                preds.append({"id": r["id"], **res})
            with open(out / f"preds_{args.label}.jsonl", "w", encoding="utf-8") as f:
                for p in preds:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

            t0 = time.perf_counter()
            with ThreadPoolExecutor(args.concurrency) as pool:
                conc = list(pool.map(lambda r: call(client, args.label, r["prompt"], args.max_tokens), rows))
            wall = time.perf_counter() - t0

        lat = [p["latency_ms"] for p in preds]
        tps = [p["output_tokens"] / (p["latency_ms"] / 1000) for p in preds if p["latency_ms"] > 0]
        import torch

        bench = {
            "label": args.label,
            "engine": "vllm",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "dtype": "float16",
            "n": len(rows),
            "sequential": {
                "latency_ms_p50": round(statistics.median(lat), 1),
                "latency_ms_p95": round(pct(lat, 95), 1),
                "latency_ms_mean": round(statistics.mean(lat), 1),
                "tokens_per_s_mean": round(statistics.mean(tps), 1),
                "avg_output_tokens": round(statistics.mean(p["output_tokens"] for p in preds), 1),
                "avg_input_tokens": round(statistics.mean(p["input_tokens"] for p in preds), 1),
            },
            "concurrent": {
                "concurrency": args.concurrency,
                "wall_s": round(wall, 2),
                "requests_per_s": round(len(rows) / wall, 2),
                "output_tokens_per_s": round(sum(c["output_tokens"] for c in conc) / wall, 1),
                "latency_ms_p50": round(statistics.median(c["latency_ms"] for c in conc), 1),
            },
            "vllm_version": _version("vllm"),
        }
        (out / f"bench_{args.label}.json").write_text(json.dumps(bench, indent=2))
        print(json.dumps(bench, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def _version(pkg: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return None


if __name__ == "__main__":
    main()
