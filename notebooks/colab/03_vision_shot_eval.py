# %% [markdown]
# # Vision shot reader on a free Colab T4 (fallback for the Kaggle notebook 03)
#
# Same 18 requests (frames, prompt, JSON schema), the same models and the same llama.cpp commit (b12808) as
# notebooks/kaggle/03_vision_shot_eval.py, but on one 15 GB T4 with about 12 GB of system memory instead of two T4s.
# A model that doesn't fit the GPU is split by llama.cpp's `--fit`: for the mixture-of-experts models some experts
# sit in system memory, for the dense 31B/32B some layers do. Accuracy is unaffected; their latency here is not a
# serving number. Each result row records the split.
#
# Input: vision_eval_colab.zip uploaded to /content: the request files (cropped frames only, never whole clips),
# the labels, and the scorer. Output: /content/ve/results.jsonl and a score table at the end. No secrets needed.
# Re-running skips models that already have all their answers, so a dropped session can carry on.

# %%
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = "/content/ve" if os.path.isdir("/content") else os.path.dirname(os.path.abspath(__file__))
ZIP = "/content/vision_eval_colab.zip"
if not glob.glob(f"{ROOT}/requests/*__*.json") and os.path.exists(ZIP):
    zipfile.ZipFile(ZIP).extractall(ROOT)
REQS = sorted(glob.glob(f"{ROOT}/requests/*__*.json"))
print(len(REQS), "requests", [os.path.basename(p) for p in REQS[:2]])
assert len(REQS) == 18, f"upload vision_eval_colab.zip to /content first (found {len(REQS)} requests in {ROOT})"
OUT = f"{ROOT}/results.jsonl"
MODEL_DIR = f"{ROOT}/models"
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2", shell=True,
                     capture_output=True, text=True).stdout)
print("disk free GB", round(shutil.disk_usage(ROOT).free / 1e9, 1))


def sh(cmd: str, log: str | None = None) -> None:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if log:
        open(log, "w").write(r.stdout + r.stderr)
    if r.returncode:
        print((r.stdout + r.stderr)[-3000:])
        raise RuntimeError(f"failed: {cmd}")


# %% llama-server with CUDA at the commit the CPU stack runs (b12808, ed2153e): the release's prebuilt Linux CUDA
# 12.8 build; if that can't see the GPU, build from source for the T4 (sm_75).
LLAMA_TAG, LLAMA_COMMIT = "b12808", "ed2153e708de813c35559102aed43b3085179c27"
REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
SERVER = None
if os.environ.get("DRY_RUN"):
    print("dry run: stopping before llama.cpp")
    sys.exit(0)
t0 = time.time()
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
    print("building from source (about 20-30 min on Colab's 2 CPUs)")
    sh(f"rm -rf /tmp/llama.cpp && mkdir /tmp/llama.cpp && cd /tmp/llama.cpp && git init -q && "
       f"git remote add origin https://github.com/ggml-org/llama.cpp && git fetch -q --depth 1 origin {LLAMA_COMMIT} && git checkout -q FETCH_HEAD")
    sh("cd /tmp/llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release "
       "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF", f"{ROOT}/cmake.log")
    sh(f"cd /tmp/llama.cpp && cmake --build build --target llama-server -j {os.cpu_count()}", f"{ROOT}/build.log")
    SERVER = "/tmp/llama.cpp/build/bin/llama-server"
print("llama-server ready in", round(time.time() - t0), "s:", SERVER)

# %% Models: the Kaggle list, pinned revisions, all Apache-2.0. Smallest first, so the early answers come quickly.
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


def post(path: str, body: dict | None = None, timeout: float = 900.0):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:8083{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"{}")


def gpu_mem() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def placement(log_path: str) -> str:
    """Where --fit put the weights, from the server's load log: GB on the GPU and in system memory (the token
    embeddings always stay in system memory, so a model fully on the GPU still shows a little there)."""
    text = open(log_path, errors="replace").read()
    gb = {"GPU": 0.0, "RAM": 0.0}
    for kind, mib in re.findall(r"(CUDA\d+|CPU_Mapped|CPU) model buffer size =\s*([\d.]+) MiB", text):
        gb["GPU" if kind.startswith("CUDA") else "RAM"] += float(mib) / 1024
    layers = re.findall(r"offloaded (\d+/\d+) layers to GPU", text)[-1:]
    return f"weights GPU {gb['GPU']:.1f} GB, RAM {gb['RAM']:.1f} GB" + (f", {layers[0]} layers" if layers else "")


def done_models() -> set[str]:
    if not os.path.exists(OUT):
        return set()
    n: dict[str, int] = {}
    for line in open(OUT):
        r = json.loads(line)
        if not r.get("failed") and r.get("status") == 200:
            n[r["model"]] = n.get(r["model"], 0) + 1
    return {m for m, k in n.items() if k == len(REQS)}


def start_server(m: str, p: str, label: str, extra: list[str]) -> tuple[subprocess.Popen, str]:
    log_path = f"{ROOT}/server_{label}.log"
    proc = subprocess.Popen([SERVER, "-m", m, "--mmproj", p, "-c", "8192", "--parallel", "1", "--fit", "on",
                             "--fit-target", "2048", "--host", "127.0.0.1", "--port", "8083",
                             "--image-max-tokens", "256", "--reasoning", "off", *extra],
                            stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    t1 = time.time()
    while time.time() - t1 < 1200:
        try:
            if post("/health", timeout=5)[0] == 200:
                return proc, log_path
        except Exception:  # noqa: BLE001
            pass
        if proc.poll() is not None:
            break
        time.sleep(3)
    proc.kill()
    raise RuntimeError("server did not come up; tail of log: " + open(log_path, errors="replace").read()[-1500:])


def run_model(label, repo, rev, gguf, mmproj):
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    m = hf_hub_download(repo, gguf, revision=rev, local_dir=MODEL_DIR)
    p = hf_hub_download(repo, mmproj, revision=rev, local_dir=MODEL_DIR)
    print(label, "downloaded in", round(time.time() - t0), "s; disk free GB", round(shutil.disk_usage(ROOT).free / 1e9, 1))
    try:
        proc, log_path = start_server(m, p, label, [])
    except RuntimeError as e:
        print(label, "retrying with the image encoder in system memory:", str(e)[-300:])
        proc, log_path = start_server(m, p, label, ["--no-mmproj-offload"])
    try:
        mem, where = gpu_mem(), placement(log_path)
        print(label, "up; GPU memory", mem, ";", where)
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
                   "timings": body.get("timings"), "gpu_mem": mem, "placement": where, "platform": "colab-t4x1"}
            open(OUT, "a").write(json.dumps(rec) + "\n")
            print(f"  {r['over']:>5} {r['outcome']:>7} {ms:>6} ms  {msg.get('content')}", flush=True)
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
skip = done_models()
for spec in MODELS:
    if spec[0] in skip:
        print("already done:", spec[0])
        continue
    if os.path.exists(OUT):  # drop a half-finished model's rows before running it again
        keep = [line for line in open(OUT) if json.loads(line)["model"] != spec[0]]
        open(OUT, "w").writelines(keep)
    try:
        run_model(*spec)
    except Exception as e:  # noqa: BLE001
        print("FAILED", spec[0], type(e).__name__, str(e)[-500:])
        open(OUT, "a").write(json.dumps({"model": spec[0], "failed": f"{type(e).__name__}: {str(e)[-300:]}"}) + "\n")

# %% Score against the hand labels (same rules as the CPU runs).
s = subprocess.run([sys.executable, f"{ROOT}/score_vision_gpu.py", OUT, f"{ROOT}/vision_labels.json",
                    "--out", f"{ROOT}/score.json"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT})
print(s.stdout, s.stderr[-2000:])
