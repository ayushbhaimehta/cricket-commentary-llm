"""QLoRA supervised fine-tuning of the commentary model (self-contained: runs inside Kaggle/Colab).

GPU (Kaggle T4 / Colab T4):
    python sft_qlora.py --hub-dataset <user>/cricket-commentary-sft --hub-model-id <user>/qwen3-4b-cricket-commentary-lora
CPU smoke test (tiny model, no 4-bit, a few steps):
    python -m commentary.train.sft_qlora --data-dir data/processed --base-model trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507 --no-4bit --max-steps 5

Why these choices (defend-in-interview notes):
* QLoRA = base weights frozen in 4-bit NF4 + small trainable LoRA adapters in 16-bit. A 4B model needs
  ~8 GB just for fp16 weights; NF4 brings that to ~2.5 GB so training fits a free 16 GB T4.
* LoRA on all linear layers (attention + MLP), r=16, alpha=32: ~0.8% of parameters trainable.
* completion_only_loss: loss on the commentary tokens only, not on the prompt.
* T4 has no bfloat16 -> fp16 mixed precision; bf16 is used automatically on GPUs that support it.
* hub_strategy="checkpoint": every save pushes `last-checkpoint/` to the Hub, so a Kaggle/Colab
  disconnect loses at most `save_steps` steps; re-running the script auto-resumes from it.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data-dir", default=None, help="local folder with sft_train.jsonl and sft_val.jsonl")
    ap.add_argument("--hub-dataset", default=None, help="HF dataset repo containing sft_train.jsonl / sft_val.jsonl")
    ap.add_argument("--output-dir", default="outputs/qwen3-4b-commentary-lora")
    ap.add_argument("--hub-model-id", default=None, help="push checkpoints + final adapter here (enables resume)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-eval-samples", type=int, default=300)
    ap.add_argument("--no-4bit", action="store_true", help="CPU smoke tests / GPUs without bitsandbytes")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def load_data(args):
    from datasets import load_dataset

    if args.hub_dataset:
        from huggingface_hub import hf_hub_download

        files = {s: hf_hub_download(args.hub_dataset, f"sft_{s}.jsonl", repo_type="dataset") for s in ("train", "val")}
    else:
        files = {s: str(Path(args.data_dir) / f"sft_{s}.jsonl") for s in ("train", "val")}
    ds = load_dataset("json", data_files=files)
    ds = ds.select_columns(["prompt", "completion"])
    train = ds["train"].shuffle(seed=args.seed)
    if args.max_train_samples:
        train = train.select(range(min(args.max_train_samples, len(train))))
    val = ds["val"]
    if args.max_eval_samples:
        val = val.select(range(min(args.max_eval_samples, len(val))))
    return train, val


def find_resume_checkpoint(args) -> str | None:
    """Download `last-checkpoint/` from the Hub if a previous (disconnected) run pushed one."""
    local = Path(args.output_dir) / "last-checkpoint"
    if local.exists():
        return str(local)
    if not args.hub_model_id:
        return None
    from huggingface_hub import HfApi, snapshot_download

    try:
        files = HfApi().list_repo_files(args.hub_model_id)
    except Exception:  # repo does not exist yet -> fresh run
        return None
    if not any(f.startswith("last-checkpoint/") for f in files):
        return None
    snapshot_download(args.hub_model_id, allow_patterns=["last-checkpoint/*"], local_dir=args.output_dir)
    print(f"resuming from {args.hub_model_id}/last-checkpoint")
    return str(local)


def _use_plain_fp32_matmul_in_trl_loss() -> None:
    """Work around TRL 1.19 on pre-Ampere GPUs (T4).

    TRL's chunked NLL loss accumulates logits gradients with torch.addmm(..., out_dtype=float32), gated only on
    torch >= 2.8. That fused fp16/bf16-in, fp32-out GEMM needs compute capability >= 8.0, so on a T4 the first
    backward pass raises "gemm input type ... is only supported for CUDA devices with compute capability 8.0 or
    higher". With the flag off, TRL takes its own fallback, `acc.addmm_(a.float(), b.float())`: the same fp32
    accumulation, with the inputs upcast first.
    """
    try:
        import trl.kernels.chunked_logprob as chunked
    except ImportError:  # other TRL versions: nothing to patch
        return
    if getattr(chunked, "_MM_OUT_DTYPE", False):
        chunked._MM_OUT_DTYPE = False
        print("pre-Ampere GPU: TRL chunked loss uses upcast fp32 matmul")


def _trainable_params_to_fp32(model) -> None:
    """fp16 mixed precision needs fp32 master weights for the trainable (LoRA) parameters.

    TRL 1.19 casts the adapter weights of a quantized model to bf16 unconditionally (QLoRA paper default),
    even when training in fp16. torch's GradScaler cannot unscale bf16 gradients ("_amp_foreach_non_finite_
    check_and_unscale_cuda not implemented for 'BFloat16'"), so on fp16 GPUs (T4) they go back to fp32 here,
    before trainer.train() builds the optimizer.
    """
    import torch

    cast = 0
    for _, param in model.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.float()
            cast += param.numel()
    if cast:
        print(f"fp16 training: {cast:,} trainable params cast to fp32")


def main() -> None:
    args = parse_args()
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    # Not torch.cuda.is_bf16_supported(): it returns True on a T4 (sm_75) because bf16 can be *emulated*,
    # and bf16 kernels then fail at the first backward pass. Native bf16 needs compute capability >= 8.0.
    ampere = cuda and torch.cuda.get_device_capability(0) >= (8, 0)
    bf16 = ampere
    fp16 = cuda and not bf16
    if cuda and not ampere:
        _use_plain_fp32_matmul_in_trl_loss()
    compute_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else torch.float32)
    use_4bit = cuda and not args.no_4bit
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    print(f"device={gpu} 4bit={use_4bit} dtype={compute_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict = {"dtype": compute_dtype}
    if use_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False  # incompatible with gradient checkpointing during training

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    train_ds, val_ds = load_data(args)
    print(f"train={len(train_ds)} val={len(val_ds)}")

    cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        weight_decay=0.0,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        gradient_checkpointing=True,
        bf16=bf16,
        fp16=fp16,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=args.seed,
        push_to_hub=bool(args.hub_model_id),
        hub_model_id=args.hub_model_id,
        hub_strategy="checkpoint",
        hub_private_repo=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    if fp16:
        _trainable_params_to_fp32(trainer.model)
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    resume = find_resume_checkpoint(args)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    train_seconds = time.time() - t0
    final_eval = trainer.evaluate()

    trainer.save_model(args.output_dir)  # best adapter (load_best_model_at_end) + tokenizer
    metrics = {
        "base_model": args.base_model,
        "device": gpu,
        "load_in_4bit": use_4bit,
        "dtype": str(compute_dtype),
        "train_examples": len(train_ds),
        "eval_examples": len(val_ds),
        "epochs": args.epochs,
        "global_steps": trainer.state.global_step,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_modules": "all-linear"},
        "trainable_params": trainable,
        "total_params": total,
        "train_runtime_s_this_session": round(train_seconds, 1),
        "train_loss": result.training_loss,
        "final_eval": final_eval,
        "best_eval_loss": trainer.state.best_metric,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "resumed_from_checkpoint": bool(resume),
        "log_history": trainer.state.log_history,
    }
    Path(args.output_dir, "train_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps({k: v for k, v in metrics.items() if k != "log_history"}, indent=2, default=str))
    if args.hub_model_id:
        trainer.push_to_hub(commit_message="final adapter")
        from huggingface_hub import upload_file

        upload_file(path_or_fileobj=str(Path(args.output_dir, "train_metrics.json")), path_in_repo="train_metrics.json", repo_id=args.hub_model_id)
        print(f"adapter pushed to https://huggingface.co/{args.hub_model_id}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Hub kernels download prebuilt CUDA kernels at load time; keep the run reproducible and T4-safe.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    main()
