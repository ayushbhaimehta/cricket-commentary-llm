"""Fine-tune the visual commentator and compare correct versus mismatched frames."""
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6",
                "peft==0.18.0", "accelerate>=1.4,<2", "bitsandbytes>=0.46,<0.50"], check=True)

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
ROOT = next(p.parent for p in Path("/kaggle/input").rglob("train.jsonl")
            if (p.parent / "test.jsonl").exists())
OUT = Path("/kaggle/working")
train, test = ([json.loads(line) for line in (ROOT / name).read_text().splitlines()]
               for name in ["train.jsonl", "test.jsonl"])
images = {p.name: p for p in ROOT.rglob("*.jpg")}
assert all(Path(f).name in images for row in train + test for f in row["images"])
assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
random.seed(42)
torch.manual_seed(42)
processor = AutoProcessor.from_pretrained(MODEL)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL, device_map={"": 0}, torch_dtype=torch.float16, attn_implementation="sdpa",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_compute_dtype=torch.float16))
model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                       target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)$"))
model.print_trainable_parameters()

def encode(row, files, training=False):
    pictures = []
    for file in files:
        with Image.open(images[Path(file).name]) as img:
            pictures.append(img.convert("RGB"))
    messages = [{"role": "system", "content": row["system"]},
                {"role": "user", "content": [{"type": "image"} for _ in pictures] +
                 [{"type": "text", "text": row["user"]}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prefix], images=pictures, return_tensors="pt")
    if training:
        suffix = processor.tokenizer(row["target"] + "<|im_end|>", add_special_tokens=False,
                                     return_tensors="pt").input_ids
        labels = torch.cat([torch.full_like(batch.input_ids, -100), suffix], dim=1)
        batch["input_ids"] = torch.cat([batch.input_ids, suffix], dim=1)
        batch["attention_mask"] = torch.ones_like(labels)
        batch["labels"] = labels
    return batch.to("cuda")

def evaluate(stage, mismatch=False):
    model.eval()
    with (OUT / (stage + ".jsonl")).open("w") as output, torch.inference_mode():
        for i, row in enumerate(test):
            files = row["images"]
            if mismatch:
                donor = next(other for other in test[i+1:]+test[:i] if other["outcome"] != row["outcome"])
                files = [donor["images"][min(j,len(donor["images"])-1)] for j in range(len(files))]
            start = time.perf_counter()
            batch = encode(row, files)
            tokens = model.generate(**batch, max_new_tokens=64, do_sample=False, use_cache=True)
            line = processor.decode(tokens[0, batch.input_ids.shape[1]:], skip_special_tokens=True)
            output.write(json.dumps(dict(id=row["id"], line=line, target=row["target"],
                              seconds=time.perf_counter()-start)) + "\n")
            output.flush()

model.train()
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=8e-5)
scaler = torch.amp.GradScaler("cuda")
for epoch in range(2):
    random.shuffle(train)
    for start in range(0, len(train), 4):
        group = train[start:start+4]
        optimizer.zero_grad(set_to_none=True)
        for row in group:
            loss = model(**encode(row, row["images"], training=True), use_cache=False).loss
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Nonfinite loss on {row['id']}")
            scaler.scale(loss / len(group)).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    model.save_pretrained(OUT / "vision-adapter")
    processor.save_pretrained(OUT / "vision-adapter")
    print("Saved epoch", epoch+1, flush=True)
evaluate("heldout")
evaluate("mismatched_frames", mismatch=True)
with model.disable_adapter():
    evaluate("base")
