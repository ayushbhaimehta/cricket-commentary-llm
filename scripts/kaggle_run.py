"""Push, run and watch the Kaggle notebooks from the command line (no clicking in the Kaggle UI).

    python scripts/kaggle_run.py push 01 --no-run   # upload notebook 01 with GPU T4 x2 + Internet on, don't start it
    python scripts/kaggle_run.py status 01
    python scripts/kaggle_run.py logs 01            # the run's log so far
    python scripts/kaggle_run.py output 01          # download the finished run's files to outputs/kaggle/01/

Needs KAGGLE_API_TOKEN in .env (kaggle.com -> Settings -> API Tokens -> Generate New Token).

Start the run from the Kaggle editor (Save Version -> Save & Run All (Commit)), not with `push` without
--no-run: a run started through the API cannot read notebook secrets. Measured 2026-12-04: the API-started
run failed in cell 1 at UserSecretsClient().get_secret("HF_TOKEN") with HTTP 400, while the same notebook
started from the editor read the secret fine. The HF_TOKEN secret also has to be attached once per
notebook in the editor (Add-ons -> Secrets); the API cannot attach secrets.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from commentary.llm import load_env  # noqa: E402

NOTEBOOKS = {
    "01": ("01_train_qlora.ipynb", "cricket-commentary-qlora-train"),
    "02": ("02_eval_vllm_and_export_gguf.ipynb", "cricket-commentary-eval-export"),
}


def api():
    load_env()
    from kaggle.api.kaggle_api_extended import KaggleApi

    a = KaggleApi()
    a.authenticate()
    return a


def kernel_ref(a, key: str) -> str:
    return f"{a.get_config_value(a.CONFIG_NAME_USER)}/{NOTEBOOKS[key][1]}"


def push(a, key: str, no_run: bool) -> None:
    file, slug = NOTEBOOKS[key]
    folder = ROOT / "outputs" / "kaggle_push" / key
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy(ROOT / "notebooks" / "kaggle" / file, folder / file)
    meta = {
        "id": kernel_ref(a, key),
        "title": slug,
        "code_file": file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = a.kernels_push(str(folder), no_run=no_run)
    err = getattr(r, "error", None)
    if err:
        raise SystemExit(f"push failed: {err}")
    print(f"pushed {meta['id']} (version {getattr(r, 'version_number', '?')}, run={'no' if no_run else 'yes'})")
    print("editor:", f"https://www.kaggle.com/code/{meta['id']}/edit")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["push", "status", "logs", "output"])
    ap.add_argument("notebook", choices=sorted(NOTEBOOKS))
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Kaggle logs contain tqdm bars; the Windows console default is cp1252
    a = api()
    ref = kernel_ref(a, args.notebook)
    if args.action == "push":
        push(a, args.notebook, args.no_run)
    elif args.action == "status":
        r = a.kernels_status(ref)
        print(ref, getattr(r, "status", r), getattr(r, "failure_message", "") or "")
    elif args.action == "logs":
        print(a.kernels_logs(ref))
    else:
        out = ROOT / "outputs" / "kaggle" / args.notebook
        out.mkdir(parents=True, exist_ok=True)
        files, _ = a.kernels_output(ref, str(out), force=True)
        print(f"downloaded {len(files)} files to {out}")


if __name__ == "__main__":
    main()
