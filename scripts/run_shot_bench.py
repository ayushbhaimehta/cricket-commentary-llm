"""Send the shot benchmark's requests to any OpenAI-compatible vision server and write results.jsonl.

Notebook 05 does this on Kaggle with llama.cpp; this does the same against a server you name: llama.cpp or vLLM on
a GPU you rent, or a hosted API. The output has notebook 05's format, so it is scored the same way:
`python -m commentary.eval.shot_bench score DIR.manifest.jsonl results.jsonl`.

    # a llama.cpp server (docker compose --profile vision, or the GPU compose file)
    python scripts/run_shot_bench.py data/broadcast/shot_bench --url http://localhost:8083 \
        --model-label qwen3-vl-30b-a3b-q4km --plans A,B --out outputs/shot_bench/results.jsonl
    # a hosted API: its model name, the key from an environment variable, and an OpenAI-style JSON schema
    python scripts/run_shot_bench.py data/broadcast/shot_bench --url https://HOST/api --api-model MODEL \
        --api-key-env API_KEY --openai-schema --model-label hosted-x --out results_hosted.jsonl

Sending the frames to a hosted API sends broadcast footage to a third party: only with the rights holder's say-so.
A run that stops can be started again with the same --out: finished requests are skipped.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def inline(body: dict, root: Path) -> dict:
    """Swap each "file:frames/x.jpg" for a data URL of that frame."""
    body = json.loads(json.dumps(body))
    for part in body["messages"][0]["content"]:
        url = part.get("image_url", {}).get("url", "")
        if url.startswith("file:"):
            data = (root / url[5:]).read_bytes()
            part["image_url"]["url"] = "data:image/jpeg;base64," + base64.b64encode(data).decode()
    return body


def openai_style(body: dict, model: str | None) -> dict:
    """llama.cpp's {"type": "json_object", "schema": ...} as OpenAI's json_schema; drop llama.cpp-only keys."""
    rf = body.get("response_format") or {}
    if rf.get("schema") is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "answer", "strict": True, "schema": rf["schema"]}}
    body.pop("chat_template_kwargs", None)
    if model:
        body["model"] = model
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", help="the folder from `shot_bench build` (requests.jsonl and frames/)")
    ap.add_argument("--url", required=True, help="server base URL; /v1/chat/completions is added")
    ap.add_argument("--model-label", required=True, help="the name the results and the scores carry")
    ap.add_argument("--plans", default="A,B")
    ap.add_argument("--variants", default="vision,facts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-model", default=None, help="the server's model name, for servers that need one")
    ap.add_argument("--api-key-env", default=None, help="environment variable holding a bearer key")
    ap.add_argument("--openai-schema", action="store_true", help="send the schema as OpenAI's json_schema")
    ap.add_argument("--parallel", type=int, default=1, help="requests in flight (latency is per request either way)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N requests (a smoke test)")
    a = ap.parse_args()

    root = Path(a.bench)
    plans, variants = set(a.plans.split(",")), set(a.variants.split(","))
    reqs = [json.loads(x) for x in (root / "requests.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    reqs = [r for r in reqs if r["plan"] in plans and r["variant"] in variants][: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for x in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(x)
            if r.get("status") == 200:
                done.add((r["model"], r["id"], r["plan"], r["variant"]))
    todo = [r for r in reqs if (a.model_label, r["id"], r["plan"], r["variant"]) not in done]
    print(f"{len(reqs)} requests, {len(reqs) - len(todo)} already done, {len(todo)} to send", flush=True)
    headers = {"Content-Type": "application/json"}
    if a.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[a.api_key_env]}"
    url = a.url.rstrip("/") + "/v1/chat/completions"
    client = httpx.Client(timeout=600.0, headers=headers)

    def one(r: dict) -> dict:
        body = inline(r["body"], root)
        if a.openai_schema or a.api_model:
            body = openai_style(body, a.api_model)
        t = time.perf_counter()
        status, out_json, err = None, {}, None
        try:
            resp = client.post(url, json=body)
            status = resp.status_code
            out_json = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if status != 200:
                err = resp.text[:300]
        except httpx.HTTPError as e:
            err = f"{type(e).__name__}: {e}"
        msg = ((out_json.get("choices") or [{}])[0].get("message") or {})
        return {"model": a.model_label, "id": r["id"], "plan": r["plan"], "variant": r["variant"], "status": status,
                "error": err, "content": msg.get("content"), "latency_ms": round((time.perf_counter() - t) * 1000),
                "usage": out_json.get("usage"), "timings": out_json.get("timings"), "gpu_mem": None}

    t0 = time.time()
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max(1, a.parallel)) as pool:
        for i, rec in enumerate(pool.map(one, todo)):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0 or rec["error"]:
                print(f"  {i + 1}/{len(todo)} {time.time() - t0:.0f} s  {rec['id']} {rec['plan']} {rec['variant']} "
                      f"{rec['latency_ms']} ms  {rec['error'] or (rec['content'] or '')[:80]}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
