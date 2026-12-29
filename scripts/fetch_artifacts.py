"""Download what the notebooks produced: training metrics, vLLM results, and the GGUF models.

    python scripts/fetch_artifacts.py                 # uses HF_TOKEN and HF_USERNAME from .env
    python scripts/fetch_artifacts.py --iteration v2  # v2 repos -> reports/train_metrics_v2.json, models/*-v2-*.gguf

-> reports/train_metrics.json, reports/gpu/results/*, models/*.gguf
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commentary.llm import load_env  # noqa: E402

# Windows Smart App Control can block the hf_xet native extension ("Permission denied" on first use);
# plain HTTPS transfers work everywhere, so use them on Windows.
if sys.platform == "win32":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", default="v1", choices=["v1", "v2"])
    iteration = ap.parse_args().iteration
    suffix = "" if iteration == "v1" else f"-{iteration}"
    load_env()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    token, user = os.environ.get("HF_TOKEN"), os.environ.get("HF_USERNAME")
    if not token or not user:
        raise SystemExit("set HF_TOKEN and HF_USERNAME in .env")
    from huggingface_hub import hf_hub_download, snapshot_download

    adapter = f"{user}/qwen3-4b-cricket-commentary-lora{suffix}"
    p = hf_hub_download(adapter, "train_metrics.json", token=token)
    (ROOT / "reports").mkdir(exist_ok=True)
    metrics = f"train_metrics{suffix.replace('-', '_')}.json"
    shutil.copy(p, ROOT / "reports" / metrics)
    print(f"got reports/{metrics}")

    try:
        snapshot_download(f"{user}/cricket-commentary-sft{suffix}", repo_type="dataset", allow_patterns=["results/*"], local_dir=ROOT / "reports" / "gpu", token=token)
        print("got reports/gpu/results/")
    except Exception as e:  # the vLLM step may legitimately not have run
        print(f"no GPU results yet: {e}")

    snapshot_download(f"{user}/qwen3-4b-cricket-commentary-gguf{suffix}", allow_patterns=["*.gguf", "llama_cpp_commit.txt"], local_dir=ROOT / "models", token=token)
    print("got models/*.gguf")


if __name__ == "__main__":
    main()
