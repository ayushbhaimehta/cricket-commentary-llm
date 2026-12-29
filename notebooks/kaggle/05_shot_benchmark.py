# %% [markdown]
# # Can a vision model see the shot? Open models on ~500 labelled broadcast deliveries
#
# Replays the requests made by `python -m commentary.eval.shot_bench build` (frames, prompt, JSON schema) against
# open vision-language models, served by the llama.cpp build the CPU stack uses (b12808), here with CUDA.
# Input: the private dataset (cropped frames and requests.jsonl only; no clips, no commentary text).
# Output: /kaggle/working/results.jsonl, one line per (model, ball, frame plan, variant), written as it goes so a
# timeout keeps what finished. Scored locally: `python -m commentary.eval.shot_bench score`.
# Needs GPU T4 x2 and internet; no secrets.

# %%
import base64
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
REQ_FILE = next(Path("/kaggle/input").rglob("requests.jsonl"))
IMAGES = {p.name: p for p in Path("/kaggle/input").rglob("*.jpg")}
REQS = [json.loads(x) for x in REQ_FILE.read_text().splitlines() if x.strip()]
print(len(REQS), "requests,", len(IMAGES), "frames, from", REQ_FILE.parent)
assert REQS and IMAGES, "attach the cricket-shot-bench dataset"
print("disk /tmp free GB", round(shutil.disk_usage("/tmp").free / 1e9, 1))
OUT = "/kaggle/working/results.jsonl"


def inline(body: dict) -> dict:
    """Swap each "file:frames/x.jpg" for a data URL of that frame."""
    body = json.loads(json.dumps(body))
    for part in body["messages"][0]["content"]:
        url = part.get("image_url", {}).get("url", "")
        if url.startswith("file:"):
            data = IMAGES[Path(url[5:]).name].read_bytes()
            part["image_url"]["url"] = "data:image/jpeg;base64," + base64.b64encode(data).decode()
    return body


def sh(cmd: str, log: str | None = None) -> None:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if log:
        open(log, "w").write(r.stdout + r.stderr)
    if r.returncode:
        print((r.stdout + r.stderr)[-3000:])
        raise RuntimeError(f"failed: {cmd}")


# %% llama-server with CUDA at the commit the CPU stack runs (b12808, ed2153e): the release's prebuilt
# Linux CUDA 12.8 build; if that can't see the GPUs, build from source with the driver library passed in.
LLAMA_TAG, LLAMA_COMMIT = "b12808", "ed2153e708de813c35559102aed43b3085179c27"
REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
t0 = time.time()
SERVER = None
try:
    sh(f"rm -rf /tmp/llama-bin && mkdir -p /tmp/llama-bin && cd /tmp/llama-bin && "
       f"curl -fsSL -o a.tgz {REL}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz && "
       f"curl -fsSL -o b.tgz {REL}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz && "
       "tar xzf a.tgz && tar xzf b.tgz && rm a.tgz b.tgz")
    exe = subprocess.run("find /tmp/llama-bin -name llama-server -type f", shell=True, capture_output=True, text=True).stdout.split()[0]
    libdirs = sorted({os.path.dirname(p) for p in subprocess.run("find /tmp/llama-bin -name '*.so*'", shell=True, capture_output=True, text=True).stdout.split()})
    os.environ["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    os.chmod(exe, 0o755)
    devs = subprocess.run([exe, "--list-devices"], capture_output=True, text=True)
    print(devs.stdout[-800:], devs.stderr[-800:])
    if "CUDA" in devs.stdout + devs.stderr and devs.returncode == 0:
        SERVER = exe
except Exception as e:  # noqa: BLE001
    print("prebuilt failed:", e)
if SERVER is None:
    print("building from source")
    drv = subprocess.run("ls /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/local/nvidia/lib64/libcuda.so* /usr/local/cuda/lib64/stubs/libcuda.so 2>/dev/null",
                         shell=True, capture_output=True, text=True).stdout.split()
    sh(f"rm -rf /tmp/llama.cpp && mkdir /tmp/llama.cpp && cd /tmp/llama.cpp && git init -q && "
       f"git remote add origin https://github.com/ggml-org/llama.cpp && git fetch -q --depth 1 origin {LLAMA_COMMIT} && git checkout -q FETCH_HEAD")
    sh("cd /tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release "
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF" + (f" -DCUDA_cuda_driver_LIBRARY={drv[0]}" if drv else ""),
       "/kaggle/working/cmake.log")
    sh(f"cd /tmp/llama.cpp && cmake --build build --target llama-server -j {os.cpu_count()}", "/kaggle/working/build.log")
    SERVER = "/tmp/llama.cpp/build/bin/llama-server"
print("llama-server ready in", round(time.time() - t0), "s:", SERVER)

# %% The models that read contact and in-air best in the 18-ball test (notebook 03), and the 8B, the size a
# Kaggle T4 can fine-tune. Each model runs the plans and variants listed; the first runs everything.
# Pinned revisions, all Apache-2.0.
RUNS = [
    (("qwen3-vl-30b-a3b-q4km", "Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF", "f54435e6cc31258f04b0969105c3f6badb197931",
      "Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf"), {"A", "B"}),
    (("gemma-4-26b-a4b-q4_0", "ggml-org/gemma-4-26B-A4B-it-GGUF", "1ca99aae748b4b01f609fa51eb23682ee5f00b85",
      "gemma-4-26B-A4B-it-Q4_0.gguf", "mmproj-gemma-4-26B-A4B-it-Q8_0.gguf"), {"B"}),
    (("qwen3-vl-8b-q4km", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96",
      "Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"), {"B"}),
]


def post(path: str, body: dict | None = None, timeout: float = 600.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:8083{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


def gpu_mem() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")


def run_model(spec, plans) -> None:
    from huggingface_hub import hf_hub_download

    label, repo, rev, gguf, mmproj = spec
    todo = [r for r in REQS if r["plan"] in plans]
    t0 = time.time()
    m = hf_hub_download(repo, gguf, revision=rev, local_dir="/tmp/models")
    p = hf_hub_download(repo, mmproj, revision=rev, local_dir="/tmp/models")
    print(label, "downloaded in", round(time.time() - t0), "s;", len(todo), "requests")
    log = open(f"/kaggle/working/server_{label}.log", "w")
    proc = subprocess.Popen([SERVER, "-m", m, "--mmproj", p, "-ngl", "999", "-c", "8192", "--parallel", "1",
                             "--host", "127.0.0.1", "--port", "8083", "--image-max-tokens", "256", "--reasoning", "off"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        t1 = time.time()
        while time.time() - t1 < 900:
            try:
                if post("/health", timeout=5)[0] == 200:
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                raise RuntimeError("server exited; see log")
            time.sleep(3)
        else:
            raise RuntimeError("server not healthy in 900 s")
        mem = gpu_mem()
        print(label, "loaded in", round(time.time() - t1), "s; GPU memory", mem)
        post("/v1/chat/completions", inline(todo[0]["body"]))  # warm-up, not recorded
        t_run = time.time()
        for i, r in enumerate(todo):
            body = inline(r["body"])
            t = time.perf_counter()
            try:
                status, out = post("/v1/chat/completions", body)
                err = None
            except Exception as e:  # noqa: BLE001
                status, out, err = None, {}, f"{type(e).__name__}: {e}"
            ms = round((time.perf_counter() - t) * 1000)
            msg = ((out.get("choices") or [{}])[0].get("message") or {})
            rec = {"model": label, "id": r["id"], "plan": r["plan"], "variant": r["variant"], "status": status,
                   "error": err, "content": msg.get("content"), "latency_ms": ms, "usage": out.get("usage"),
                   "timings": out.get("timings"), "gpu_mem": mem}
            open(OUT, "a").write(json.dumps(rec) + "\n")
            if i % 50 == 0:
                print(f"  {i:>5}/{len(todo)} {round(time.time() - t_run)} s  {r['id']} {r['plan']} {r['variant']} {ms} ms  {msg.get('content')}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        for f in (m, p):
            if os.path.exists(f):
                os.remove(f)


# %%
for spec, plans in RUNS:
    try:
        run_model(spec, plans)
    except Exception as e:  # noqa: BLE001
        print("FAILED", spec[0], type(e).__name__, e)
        open(OUT, "a").write(json.dumps({"model": spec[0], "failed": f"{type(e).__name__}: {e}"}) + "\n")
print(sum(1 for _ in open(OUT)), "results")
