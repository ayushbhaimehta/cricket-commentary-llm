# %% [markdown]
# # Vision shot reader on GPU: accuracy and latency of bigger models
#
# Replays the Studio's exact vision requests (frames, prompt, JSON schema) for the 18 labelled broadcast
# deliveries against several open vision-language models, served by the same llama.cpp commit the CPU stack
# uses (b12808), built here with CUDA. Input: the private dataset made by
# `python -m commentary.studio.vision_eval ... --export DIR` (cropped frames only, never whole clips).
# Output: /kaggle/working/results.jsonl, one line per (model, ball), scored locally against
# examples/vision_labels.json. Needs GPU T4 x2 and internet; no secrets.

# %%
import glob
import json
import os
import shutil
import subprocess
import time
import urllib.request

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
REQS = sorted(glob.glob("/kaggle/input/**/*__*.json", recursive=True))
print(len(REQS), "requests", REQS[:2])
assert len(REQS) == 18, "attach the cricket-delivery-frames dataset"
print("disk /tmp free GB", round(shutil.disk_usage("/tmp").free / 1e9, 1))
OUT = "/kaggle/working/results.jsonl"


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
    print(subprocess.run("which nvcc; nvcc --version | tail -2; ls -la /usr/local/cuda/lib64/stubs/libcuda.so /usr/lib/x86_64-linux-gnu/libcuda.so* /usr/local/nvidia/lib64/libcuda.so* 2>&1",
                         shell=True, capture_output=True, text=True).stdout)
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

# %% Models: small ones for GPU latency, big ones for the accuracy ceiling. Pinned revisions, all Apache-2.0.
MODELS = [
    ("gemma-4-e4b-q4_0", "ggml-org/gemma-4-E4B-it-GGUF", "9b05bd851cf2d590b88acaf74c7f49abbca58096",
     "gemma-4-E4B-it-Q4_0.gguf", "mmproj-gemma-4-E4B-it-Q8_0.gguf"),
    ("qwen3-vl-8b-q4km", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "f982a07559d4a2f6c8744d840bf6fccab30eea96",
     "Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"),
    ("gemma-4-26b-a4b-q4_0", "ggml-org/gemma-4-26B-A4B-it-GGUF", "1ca99aae748b4b01f609fa51eb23682ee5f00b85",
     "gemma-4-26B-A4B-it-Q4_0.gguf", "mmproj-gemma-4-26B-A4B-it-Q8_0.gguf"),
    ("qwen3-vl-30b-a3b-q4km", "Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF", "f54435e6cc31258f04b0969105c3f6badb197931",
     "Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf"),
    ("gemma-4-31b-q4_0", "ggml-org/gemma-4-31B-it-GGUF", "f39d380138390ea246513ff0f087352f3cfc3a1b",
     "gemma-4-31B-it-Q4_0.gguf", "mmproj-gemma-4-31B-it-Q8_0.gguf"),
    ("qwen3-vl-32b-q4km", "Qwen/Qwen3-VL-32B-Instruct-GGUF", "e3e1fe0c76de7ee58ea65db420c643adfe2e457c",
     "Qwen3VL-32B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-32B-Instruct-Q8_0.gguf"),
]


def post(path: str, body: dict | None = None, timeout: float = 600.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:8083{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


def gpu_mem() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().replace("\n", " | ")


def run_model(label, repo, rev, gguf, mmproj):
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    m = hf_hub_download(repo, gguf, revision=rev, local_dir="/tmp/models")
    p = hf_hub_download(repo, mmproj, revision=rev, local_dir="/tmp/models")
    print(label, "downloaded in", round(time.time() - t0), "s")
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
        first = json.load(open(REQS[0]))
        post("/v1/chat/completions", first["body"])  # warm-up, not recorded
        for path in REQS:
            r = json.load(open(path))
            t = time.perf_counter()
            try:
                status, body = post("/v1/chat/completions", r["body"])
                err = None
            except Exception as e:  # noqa: BLE001
                status, body, err = None, {}, f"{type(e).__name__}: {e}"
            ms = round((time.perf_counter() - t) * 1000)
            msg = ((body.get("choices") or [{}])[0].get("message") or {})
            rec = {"model": label, "clip": r["clip"], "over": r["over"], "outcome": r["outcome"], "status": status,
                   "error": err, "content": msg.get("content"), "latency_ms": ms, "usage": body.get("usage"),
                   "timings": body.get("timings"), "gpu_mem": mem}
            open(OUT, "a").write(json.dumps(rec) + "\n")
            print(f"  {r['over']:>5} {r['outcome']:>7} {ms:>6} ms  {msg.get('content')}")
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
for spec in MODELS:
    try:
        run_model(*spec)
    except Exception as e:  # noqa: BLE001
        print("FAILED", spec[0], type(e).__name__, e)
        open(OUT, "a").write(json.dumps({"model": spec[0], "failed": f"{type(e).__name__}: {e}"}) + "\n")
print(open(OUT).read()[-2000:])
