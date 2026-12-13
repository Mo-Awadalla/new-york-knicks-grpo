"""Answer-only SFT warm start on supplied train.csv rows, then a greedy validation check.

Compliant with the project rules: the base weights stay frozen, only LoRA trains, the
targets are the supplied answers (`FINAL: <answer>`), and the 45 held-out IDs from the
continuation protocol are excluded. This reports the SFT-only result, which the rules
require separately whenever SFT is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import random
import time

import torch
import torch.nn.functional as F
from peft import get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.infer import MAX_ALLOWED_NEW_TOKENS, evaluate_rows, write_submission
from src.lora_configs import BASE_MODEL_ID, build_peft_config, count_trainable_params
from src.train_grpo import build_answer_only_batch, load_csv, set_seed, sha256_file

EXCLUDED_CONFIG = Path("artifacts/grounded_continuation_20261209_174634/config.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--control", type=Path, default=EXCLUDED_CONFIG.parent, help="Grounded continuation output directory")
    ap.add_argument("--epochs", type=int, default=1, choices=(1, 2, 3))
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora_preset", default="starter_qv_r8")
    ap.add_argument("--prompt_name", default="chat_3shot_split")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    protocol = json.loads((args.control / "config.json").read_text())
    excluded = sorted(set(protocol["panel_ids"]["continuation_holdout"]) | set(protocol["excluded_ids"]))
    held_out = set(excluded)
    train_rows = [r for r in load_csv("data/train.csv") if r["id"] not in held_out]
    val_rows = load_csv("data/validation.csv")
    test_rows = load_csv("data/test.csv")
    assert len(train_rows) == 1755 and len(val_rows) == 300 and len(test_rows) == 600

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16)
    base.to(device)
    for p in base.parameters():
        p.requires_grad_(False)
    model = get_peft_model(base, build_peft_config(args.lora_preset))
    # LoRA stays FP16 to match the frozen base on MPS (no CUDA autocast to bridge
    # FP32 adapter weights); the loss is computed from FP32 logits instead.
    model.to(device)
    trainable, total = count_trainable_params(model)

    set_seed(args.seed)
    rng = random.Random(args.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = (len(train_rows) + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps
    )

    model.train()
    step = 0
    losses = []
    for epoch in range(args.epochs):
        order = train_rows[:]
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            batch = order[i : i + args.batch_size]
            enc, labels, keep = build_answer_only_batch(tokenizer, batch, args.prompt_name, device)
            optimizer.zero_grad(set_to_none=True)
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                use_cache=False,
                logits_to_keep=keep,
            )
            loss = F.cross_entropy(out.logits[:, : keep - 1, :].float().transpose(1, 2), labels, ignore_index=-100)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(gn):
                raise RuntimeError(f"non-finite gradient at SFT step {step}")
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
            step += 1
            if step % 20 == 0 or step == total_steps:
                print(f"[sft] epoch {epoch + 1} step {step}/{total_steps} loss={losses[-1]:.4f} gn={float(gn):.3f} {time.monotonic() - start:.0f}s", flush=True)

    adapter_dir = args.out / "adapter_sft_only"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    model.eval()
    result = evaluate_rows(model, tokenizer, val_rows, args.prompt_name, max_new_tokens=MAX_ALLOWED_NEW_TOKENS, batch_size=32)
    (args.out / "sft_only_val.json").write_text(__import__("json").dumps(result, indent=2) + "\n")
    test = evaluate_rows(model, tokenizer, test_rows, args.prompt_name, max_new_tokens=MAX_ALLOWED_NEW_TOKENS, batch_size=32)
    write_submission(test["predictions"], str(args.out / "sft_only_submission.csv"), "data/sample_submission.csv")
    summary = dict(
        adapter=str(adapter_dir), base_model=BASE_MODEL_ID, lora_preset=args.lora_preset,
        trainable_parameters=trainable, total_parameters=total, device=str(device),
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed,
        train_rows=len(train_rows), excluded_ids=excluded, excluded_ids_count=len(excluded),
        train_csv_sha256=sha256_file("data/train.csv"), final_loss=round(sum(losses[-20:]) / 20, 5),
        sft_only_validation=result["summary"], test_parse_rate=test["summary"]["parse_rate"],
        test_submission=str(args.out / "sft_only_submission.csv"), seconds=round(time.monotonic() - start, 1),
    )
    (args.out / "summary.json").write_text(__import__("json").dumps(summary, indent=2) + "\n")
    print("SFT-only:", summary["sft_only_validation"]["correct"], "/", summary["sft_only_validation"]["n"], flush=True)
    print(__import__("json").dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
