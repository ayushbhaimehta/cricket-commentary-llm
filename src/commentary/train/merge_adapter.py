"""Merge a LoRA adapter into its base model and save fp16 safetensors (self-contained).

    python merge_adapter.py --base Qwen/Qwen3-4B-Instruct-2507 --adapter <user>/qwen3-4b-cricket-commentary-lora --out /tmp/merged

Merging folds the low-rank update (W + B·A·alpha/r) into the dense weights once, so serving needs
no PEFT code and pays no per-token adapter overhead. The merged model is what vLLM serves and what
gets converted to GGUF for llama.cpp.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device_map = "auto" if torch.cuda.is_available() else None
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, device_map=device_map)
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter if _has_tokenizer(args.adapter) else args.base).save_pretrained(args.out)
    print(f"merged model saved to {args.out}")


def _has_tokenizer(repo: str) -> bool:
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(repo)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    import os

    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    main()
