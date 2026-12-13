"""Self-contained PyTorch GRPO (and optional answer-only SFT warm-start) trainer for Qwen2.5-0.5B-Instruct.

Rule compliance guarantees:
- Base model: Qwen/Qwen2.5-0.5B-Instruct ONLY, base weights frozen.
- LoRA trainable parameters strictly asserted <= 1,000,000.
- Trains ONLY on train.csv (1,800 rows). Validation is strictly read-only evaluation.
- Exact distribution parity: rollouts sample with pure temperature-scaled categorical
  (`top_k=0, top_p=1.0, repetition_penalty=1.0`) and log-probs divide logits by the exact
  same `temperature`.
- Dual-EOS consistency: Qwen's `[151645, 151643]` stop set is preserved identically across
  rollout generation, loss masking, and reward decoding.
- Native BF16 check (`including_emulation=False`) so NVIDIA T4 uses hardware FP16 base + FP32 LoRA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.infer import evaluate_rows, has_native_bf16, resolve_eos_token_ids, write_submission
from src.lora_configs import (
    BASE_MODEL_ID,
    LORA_PRESETS,
    MAX_TRAINABLE_PARAMS,
    build_peft_config,
    count_trainable_params,
    patch_peft_torchao_guard,
)
from src.parser import has_canonical_format, parse_final_answer, trace_is_consistent
from src.prompts import DEFAULT_PROMPT, PROMPT_TEMPLATES, build_messages


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_reward(
    completion: str,
    gold_answer: int,
    reward_mode: str = "starter",
    gen_tokens: int = 0,
    max_completion_tokens: int = 128,
) -> Tuple[float, bool, bool]:
    pred = parse_final_answer(completion)
    is_formatted = pred is not None
    is_correct = is_formatted and (pred == gold_answer)

    if reward_mode == "starter":
        if is_correct:
            return 1.0, True, True
        if is_formatted:
            return 0.1, False, True
        return 0.0, False, False
    elif reward_mode == "binary":
        return (1.0 if is_correct else 0.0), is_correct, is_formatted
    elif reward_mode == "format_strict":
        canon = has_canonical_format(completion)
        if is_correct:
            return (1.0 if canon else 0.9), True, is_formatted
        if canon:
            return 0.1, False, True
        return 0.0, False, False
    elif reward_mode == "trace_verified":
        if is_correct:
            return (1.0 if trace_is_consistent(completion, pred) else 0.5), True, True
        if is_formatted:
            return 0.1, False, True
        return 0.0, False, False
    elif reward_mode == "concise_bonus":
        canon = has_canonical_format(completion)
        if is_correct:
            concise = 0.05 * max(0.0, 1.0 - gen_tokens / float(max_completion_tokens))
            return (1.0 + concise if canon else 0.95), True, is_formatted
        if canon:
            return 0.1, False, True
        return 0.0, False, False
    else:
        raise ValueError(f"Unknown reward_mode={reward_mode!r}")


def build_completion_mask_and_decode(
    completion_ids: torch.Tensor,
    eos_ids: List[int],
    tokenizer,
) -> Tuple[torch.Tensor, List[str], List[int]]:
    """Include tokens up to and including the first sampled EOS token in the loss mask,
    and decode strictly the prefix before that first EOS token for reward evaluation.
    """
    device = completion_ids.device
    bsz, seq_len = completion_ids.shape
    if seq_len == 0:
        return torch.zeros((bsz, 0), dtype=torch.float32, device=device), [""] * bsz, [0] * bsz

    is_eos = torch.zeros_like(completion_ids, dtype=torch.bool)
    for eid in eos_ids:
        is_eos |= completion_ids == eid

    has_eos = is_eos.any(dim=1)
    first_eos = torch.where(
        has_eos,
        is_eos.int().argmax(dim=1),
        torch.full((bsz,), seq_len - 1, dtype=torch.long, device=device),
    )
    positions = torch.arange(seq_len, device=device).unsqueeze(0)
    mask = (positions <= first_eos.unsqueeze(1)).float()

    decoded: List[str] = []
    gen_lens: List[int] = []
    cpu_ids = completion_ids.tolist()
    cpu_has = has_eos.tolist()
    cpu_first = first_eos.tolist()
    for row_ids, stopped, stop_idx in zip(cpu_ids, cpu_has, cpu_first):
        if stopped:
            decoded.append(tokenizer.decode(row_ids[:stop_idx], skip_special_tokens=True))
            gen_lens.append(stop_idx + 1)
        else:
            decoded.append(tokenizer.decode(row_ids, skip_special_tokens=True))
            gen_lens.append(len(row_ids))
    return mask, decoded, gen_lens


def compute_completion_logps(
    model,
    full_ids: torch.Tensor,
    full_attn_mask: torch.Tensor,
    prompt_len: int,
    completion_ids: torch.Tensor,
    temperature: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute temperature-scaled per-token log-probabilities in FP32 matching pure categorical rollouts."""
    comp_len = completion_ids.shape[1]
    with torch.amp.autocast(device_type=full_ids.device.type, dtype=amp_dtype, enabled=use_amp):
        try:
            out = model(
                input_ids=full_ids,
                attention_mask=full_attn_mask,
                use_cache=False,
                logits_to_keep=comp_len + 1,
            )
        except TypeError:
            out = model(input_ids=full_ids, attention_mask=full_attn_mask, use_cache=False)
    if out.logits.shape[1] == comp_len + 1:
        comp_logits = out.logits[:, :-1, :].float()
    else:
        comp_logits = out.logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :].float()
    del out
    if temperature != 1.0:
        comp_logits = comp_logits / float(temperature)
    lse = torch.logsumexp(comp_logits, dim=-1)
    target_logits = comp_logits.gather(dim=-1, index=completion_ids.unsqueeze(-1)).squeeze(-1)
    return target_logits - lse


def safe_optimizer_step(
    trainable_params: List[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    max_grad_norm: float = 1.0,
) -> Tuple[Optional[float], bool]:
    """Safely unscale, clip, reject nonfinite gradients, step optimizer, and gate scheduler on actual step."""
    scaler.unscale_(optimizer)
    gn = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
    gn_val = float(gn.item())
    if not math.isfinite(gn_val):
        optimizer.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            # Let scaler adjust scale down on overflow without corrupting weights
            scaler.step(optimizer)
            scaler.update()
        return None, False

    if scaler.is_enabled():
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        stepped = scaler.get_scale() >= scale_before
    else:
        optimizer.step()
        stepped = True

    if stepped:
        scheduler.step()
    return gn_val, stepped


def build_stratified_order(
    rows: List[Dict[str, str]],
    rng: random.Random,
    hard_weight: float = 1.0,
) -> List[Dict[str, str]]:
    by_diff: Dict[str, List[Dict[str, str]]] = {"easy": [], "medium": [], "hard": []}
    for r in rows:
        by_diff[r["difficulty"]].append(r)
    for k in by_diff:
        rng.shuffle(by_diff[k])

    if hard_weight > 1.0:
        extra = int(round((hard_weight - 1.0) * len(by_diff["hard"])))
        if extra > 0:
            by_diff["hard"] = by_diff["hard"] + rng.choices(by_diff["hard"], k=extra)
            rng.shuffle(by_diff["hard"])

    tagged = []
    for diff, items in by_diff.items():
        n = len(items)
        for i, item in enumerate(items):
            key = (i + rng.random() * 0.5) / max(n, 1)
            tagged.append((key, item))
    tagged.sort(key=lambda x: x[0])
    return [x[1] for x in tagged]


def build_answer_only_batch(
    tokenizer,
    rows: List[Dict[str, str]],
    prompt_name: str,
    device: torch.device,
):
    """Left-pad prompt + `FINAL: answer` so the scored tokens are the final `keep` positions.

    Returns (encoder batch, labels of shape (batch, keep - 1), keep). Labels are -100
    outside the target suffix, so the loss covers only `FINAL: <answer><eos>` tokens.
    """
    eos_str = tokenizer.eos_token or ""
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(r["expression"], prompt_name=prompt_name),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    targets = [f"FINAL: {r['answer']}{eos_str}" for r in rows]
    target_lens = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in targets]
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            [p + t for p, t in zip(prompts, targets)], return_tensors="pt", padding=True
        ).to(device)
    finally:
        tokenizer.padding_side = old_side
    keep = max(target_lens) + 1
    if enc["input_ids"].shape[1] <= keep:
        raise ValueError(f"SFT sequence shorter than the scored suffix ({keep} tokens)")
    labels = enc["input_ids"][:, -(keep - 1) :].clone()
    first_scored = torch.tensor([[keep - 1 - n] for n in target_lens], device=labels.device)
    labels[torch.arange(keep - 1, device=labels.device).unsqueeze(0) < first_scored] = -100
    return enc, labels, keep


def run_answer_only_sft(
    model,
    tokenizer,
    train_rows: List[Dict[str, str]],
    val_rows: List[Dict[str, str]],
    args,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    out_dir: Path,
) -> Dict:
    """Optional answer-only SFT warm-start using ONLY train.csv (expression, FINAL: answer) pairs."""
    print(f"[sft] Starting answer-only SFT warm-start: epochs={args.sft_epochs}, lr={args.sft_lr}")
    rng = random.Random(args.seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.sft_lr, weight_decay=0.0)
    bsz = args.sft_batch_size
    total_steps = math.ceil(len(train_rows) / bsz) * args.sft_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_steps)),
        num_training_steps=max(1, total_steps),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    model.train()
    step = 0
    for _ in range(args.sft_epochs):
        order = build_stratified_order(train_rows, rng, hard_weight=1.0)
        for i in range(0, len(order), bsz):
            batch = order[i : i + bsz]
            enc_full, shift_labels, keep = build_answer_only_batch(
                tokenizer, batch, args.prompt_name, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    input_ids=enc_full["input_ids"],
                    attention_mask=enc_full["attention_mask"],
                    use_cache=False,
                    logits_to_keep=keep,
                )
            # Only the final `keep` positions are scored: materializing vocab-sized
            # logits for ~260 prompt tokens per row exhausts a 14.5 GB T4.
            shift_logits = out.logits[:, : keep - 1, :].float()
            loss = F.cross_entropy(
                shift_logits.transpose(1, 2),
                shift_labels,
                ignore_index=-100,
            )
            scaler.scale(loss).backward()
            gn_val, stepped = safe_optimizer_step(trainable, optimizer, scheduler, scaler, 1.0)
            step += 1
            if step % 25 == 0 or step == total_steps:
                print(f"[sft] step {step}/{total_steps} loss={loss.item():.4f} gn={gn_val} stepped={stepped}")

    sft_dir = out_dir / "adapter_sft_only"
    model.save_pretrained(sft_dir)
    tokenizer.save_pretrained(sft_dir)

    model.eval()
    val_res = evaluate_rows(
        model,
        tokenizer,
        val_rows,
        prompt_name=args.prompt_name,
        max_new_tokens=args.eval_max_new_tokens,
        batch_size=args.eval_batch_size,
    )
    print("[sft] SFT-only validation summary:", json.dumps(val_res["summary"], indent=2))
    with open(out_dir / "sft_only_val.json", "w", encoding="utf-8") as f:
        json.dump(val_res, f, indent=2)
    return val_res["summary"]


def maybe_plot_metrics(metrics_path: Path, plot_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    steps, rewards, accs, val_steps, val_accs = [], [], [], [], []
    with open(metrics_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "train":
                steps.append(rec["step"])
                rewards.append(rec["reward_mean"])
                accs.append(rec["train_acc"])
            elif rec.get("type") == "val":
                val_steps.append(rec["step"])
                val_accs.append(rec["accuracy"])

    if not steps:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(steps, rewards, alpha=0.35, label="step reward")
    if len(rewards) >= 10:
        win = min(20, len(rewards))
        ma = [sum(rewards[max(0, i - win + 1) : i + 1]) / min(i + 1, win) for i in range(len(rewards))]
        axes[0].plot(steps, ma, linewidth=2, label=f"MA({win})")
    axes[0].set_title("GRPO Training Reward")
    axes[0].set_xlabel("Rollout Step")
    axes[0].set_ylabel("Mean Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, accs, alpha=0.3, label="train rollout acc")
    if val_steps:
        axes[1].plot(val_steps, val_accs, marker="o", linewidth=2, label="val greedy acc")
    axes[1].set_title("Accuracy Progression")
    axes[1].set_xlabel("Rollout Step")
    axes[1].set_ylabel("Exact-Match Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA + GRPO training for nyu-dl-f26-project-2")
    ap.add_argument("--train_csv", default="data/train.csv")
    ap.add_argument("--val_csv", default="data/validation.csv")
    ap.add_argument("--test_csv", default="data/test.csv")
    ap.add_argument("--sample_submission", default="data/sample_submission.csv")
    ap.add_argument("--out_dir", default="artifacts/run_default")
    ap.add_argument("--lora_preset", default="all7_attn1_mlp2", choices=list(LORA_PRESETS))
    ap.add_argument("--prompt_name", default=DEFAULT_PROMPT, choices=list(PROMPT_TEMPLATES))
    ap.add_argument("--loss_type", default="dr_grpo", choices=["starter", "dr_grpo"])
    ap.add_argument("--reward_mode", default="starter", choices=["starter", "binary", "format_strict", "concise_bonus", "trace_verified"])
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--micro_batch_size", type=int, default=8, help="Completions per forward/backward microbatch")
    ap.add_argument("--num_iterations", type=int, default=2, help="GRPO policy updates per rollout batch")
    ap.add_argument("--max_completion_tokens", type=int, default=96)
    ap.add_argument("--eval_max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--kl_beta", type=float, default=0.01)
    ap.add_argument("--clip_low", type=float, default=0.2)
    ap.add_argument("--clip_high", type=float, default=0.28)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0, help="If >0, cap total GRPO optimizer updates")
    ap.add_argument("--hard_weight", type=float, default=1.0, help="Bounded hard-class multiplier (e.g. 1.0..1.5)")
    ap.add_argument("--eval_every", type=int, default=50, help="Evaluate every N rollout steps")
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--gen_batch_size", type=int, default=64, help="Max sequences per model.generate call")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude_ids", default="", help="Comma-separated train.csv IDs held out from SFT and GRPO")
    ap.add_argument("--sft_epochs", type=int, default=0)
    ap.add_argument("--sft_lr", type=float, default=2e-4)
    ap.add_argument("--sft_batch_size", type=int, default=16)
    ap.add_argument("--resume_adapter", default=None, help="Optional LoRA adapter path to warm-start from")
    ap.add_argument("--run_test_submission", action="store_true")
    args = ap.parse_args()

    if args.group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {args.group_size}")
    if args.prompts_per_step < 1 or args.micro_batch_size < 1 or args.num_iterations < 1:
        raise ValueError("prompts_per_step, micro_batch_size, num_iterations must be >= 1")
    if args.temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {args.temperature}")

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if has_native_bf16() else torch.float16
        use_amp = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
    else:
        amp_dtype = torch.float32
        use_amp = False
        gpu_name = "cpu"
        gpu_count = 0

    train_rows = load_csv(args.train_csv)
    val_rows = load_csv(args.val_csv)
    excluded_ids = sorted({x.strip() for x in args.exclude_ids.split(",") if x.strip()})
    if excluded_ids:
        unknown = sorted(set(excluded_ids) - {r["id"] for r in train_rows})
        if unknown:
            raise ValueError(f"--exclude_ids not present in {args.train_csv}: {unknown}")
        held_out = set(excluded_ids)
        train_rows = [r for r in train_rows if r["id"] not in held_out]
        print(f"[data] Excluded {len(excluded_ids)} IDs from SFT and GRPO; {len(train_rows)} rows remain")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=amp_dtype)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=amp_dtype)
    for p in base_model.parameters():
        p.requires_grad_(False)

    patch_peft_torchao_guard()
    from peft import PeftModel, get_peft_model

    if args.resume_adapter:
        model = PeftModel.from_pretrained(base_model, args.resume_adapter, is_trainable=True)
    else:
        peft_cfg = build_peft_config(args.lora_preset)
        model = get_peft_model(base_model, peft_cfg)

    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable_params, total_params = count_trainable_params(model)
    model.to(device)
    eos_ids = resolve_eos_token_ids(model, tokenizer)
    pad_id = tokenizer.pad_token_id

    manifest = {
        "base_model": BASE_MODEL_ID,
        "lora_preset": args.lora_preset,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "max_trainable_params": MAX_TRAINABLE_PARAMS,
        "train_csv_sha256": sha256_file(args.train_csv),
        "val_csv_sha256": sha256_file(args.val_csv),
        "train_rows": len(train_rows),
        "excluded_ids": excluded_ids,
        "val_rows": len(val_rows),
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "amp_dtype": str(amp_dtype),
        "eos_ids": eos_ids,
        "torch_version": torch.__version__,
        "args": vars(args),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[init] {gpu_name} (count={gpu_count}), amp={amp_dtype}, eos={eos_ids}, trainable={trainable_params:,}/{MAX_TRAINABLE_PARAMS:,}")

    sft_summary = None
    if args.sft_epochs > 0:
        sft_summary = run_answer_only_sft(
            model, tokenizer, train_rows, val_rows, args, device, use_amp, amp_dtype, out_dir
        )

    # Preserve existing post-GRPO best_val_acc only if out_dir already has a verified post-update checkpoint
    best_dir = out_dir / "adapter_best"
    best_val_json = out_dir / "best_val.json"
    best_val_acc = -1.0
    best_val_step = 0
    if best_val_json.exists() and best_dir.exists():
        try:
            prev_data = json.loads(best_val_json.read_text(encoding="utf-8"))
            if int(prev_data.get("step", 0)) > 0:
                best_val_acc = float(prev_data["summary"]["accuracy"])
                best_val_step = int(prev_data["step"])
        except Exception:
            best_val_acc = -1.0
            best_val_step = 0

    # Step 0 validation (baseline reference only — NEVER saved as adapter_best)
    model.eval()
    val0 = evaluate_rows(
        model,
        tokenizer,
        val_rows,
        prompt_name=args.prompt_name,
        max_new_tokens=args.eval_max_new_tokens,
        batch_size=args.eval_batch_size,
    )
    step0_acc = val0["summary"]["accuracy"]
    print(f"[val step=0] acc={step0_acc:.5f} (prior_best={best_val_acc:.5f}) by_diff={val0['summary']['by_difficulty']}")
    with open(metrics_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "val", "step": 0, **val0["summary"]}) + "\n")
    with open(out_dir / "step0_val.json", "w", encoding="utf-8") as f:
        json.dump(val0, f, indent=2)
    # Build GRPO rollout batches
    rng = random.Random(args.seed + 101)
    batches: List[List[Dict[str, str]]] = []
    for _ in range(args.epochs):
        order = build_stratified_order(train_rows, rng, hard_weight=args.hard_weight)
        for i in range(0, len(order), args.prompts_per_step):
            chunk = order[i : i + args.prompts_per_step]
            if len(chunk) == args.prompts_per_step:
                batches.append(chunk)

    max_opt_steps = args.max_steps if args.max_steps > 0 else len(batches) * args.num_iterations
    total_opt_steps = min(len(batches) * args.num_iterations, max_opt_steps)
    max_rollout_batches = math.ceil(total_opt_steps / args.num_iterations)
    batches = batches[:max_rollout_batches]

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_opt_steps)),
        num_training_steps=max(1, total_opt_steps),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    t_train_start = time.time()
    opt_steps_done = 0
    opt_steps_applied = 0
    for step_idx, prompt_batch in enumerate(batches, start=1):
        t_step = time.time()
        B = len(prompt_batch)
        G = args.group_size

        prompt_strs = [
            tokenizer.apply_chat_template(
                build_messages(r["expression"], prompt_name=args.prompt_name),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in prompt_batch
        ]
        rep_prompts = [p for p in prompt_strs for _ in range(G)]
        rep_golds = [int(r["answer"]) for r in prompt_batch for _ in range(G)]

        enc = tokenizer(rep_prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        # 1. Pure temperature-scaled categorical rollout generation (exact distribution match)
        model.eval()
        gen_chunks = []
        with torch.inference_mode():
            for start in range(0, B * G, args.gen_batch_size):
                end = min(start + args.gen_batch_size, B * G)
                out = model.generate(
                    input_ids=enc["input_ids"][start:end],
                    attention_mask=enc["attention_mask"][start:end],
                    max_new_tokens=args.max_completion_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=1.0,
                    top_k=0,
                    repetition_penalty=1.0,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                    use_cache=True,
                )
                gen_chunks.append(out[:, prompt_len:])

        max_c = max(c.shape[1] for c in gen_chunks)
        padded_comp = []
        for c in gen_chunks:
            if c.shape[1] < max_c:
                pad_t = torch.full(
                    (c.shape[0], max_c - c.shape[1]), pad_id, dtype=c.dtype, device=device
                )
                c = torch.cat([c, pad_t], dim=1)
            padded_comp.append(c)
        completion_ids = torch.cat(padded_comp, dim=0)
        del gen_chunks, padded_comp
        if device.type == "cuda":
            torch.cuda.empty_cache()

        comp_mask, decoded, gen_lens = build_completion_mask_and_decode(
            completion_ids, eos_ids, tokenizer
        )
        full_ids = torch.cat([enc["input_ids"], completion_ids], dim=1)
        full_attn_mask = torch.cat([enc["attention_mask"], comp_mask.long()], dim=1)
        # 2. Verifiable rewards & group-relative advantages
        rewards_list, correct_list, fmt_list = [], [], []
        for txt, gold, gl in zip(decoded, rep_golds, gen_lens):
            rw, ok, fmt = compute_reward(
                txt,
                gold,
                reward_mode=args.reward_mode,
                gen_tokens=gl,
                max_completion_tokens=args.max_completion_tokens,
            )
            rewards_list.append(rw)
            correct_list.append(int(ok))
            fmt_list.append(int(fmt))

        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device).view(B, G)
        r_mean = rewards.mean(dim=1, keepdim=True)
        r_std = rewards.std(dim=1, keepdim=True)
        zero_std_frac = float((r_std.squeeze(-1) < 1e-6).float().mean().item())

        if args.loss_type == "starter":
            adv = ((rewards - r_mean) / (r_std + 1e-4)).view(B * G)
        else:
            adv = (rewards - r_mean).view(B * G)

        # 3. Compute old_logps and optional ref_logps in eval mode (no dropout discrepancy)
        old_logps_chunks = []
        ref_logps_chunks = []
        with torch.no_grad():
            for start in range(0, B * G, args.micro_batch_size):
                end = min(start + args.micro_batch_size, B * G)
                old_lp = compute_completion_logps(
                    model,
                    full_ids[start:end],
                    full_attn_mask[start:end],
                    prompt_len,
                    completion_ids[start:end],
                    temperature=args.temperature,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                old_logps_chunks.append(old_lp)
                if args.kl_beta > 0.0:
                    with model.disable_adapter():
                        ref_lp = compute_completion_logps(
                            model,
                            full_ids[start:end],
                            full_attn_mask[start:end],
                            prompt_len,
                            completion_ids[start:end],
                            temperature=args.temperature,
                            use_amp=use_amp,
                            amp_dtype=amp_dtype,
                        )
                    ref_logps_chunks.append(ref_lp)

        old_logps = torch.cat(old_logps_chunks, dim=0)
        ref_logps = torch.cat(ref_logps_chunks, dim=0) if args.kl_beta > 0.0 else None

        # 4. GRPO policy updates — keep eval() so dropout stays off (autograd remains active)
        model.eval()
        total_loss_val = 0.0
        total_kl_val = 0.0
        grad_norm_val: Optional[float] = None
        skipped_updates = 0

        iters_this_batch = min(args.num_iterations, total_opt_steps - opt_steps_done)
        for _ in range(iters_this_batch):
            optimizer.zero_grad(set_to_none=True)
            step_loss_accum = 0.0
            kl_tok_sum = 0.0
            kl_tok_cnt = 0.0
            total_seqs = B * G

            for start in range(0, total_seqs, args.micro_batch_size):
                end = min(start + args.micro_batch_size, total_seqs)
                new_lp = compute_completion_logps(
                    model,
                    full_ids[start:end],
                    full_attn_mask[start:end],
                    prompt_len,
                    completion_ids[start:end],
                    temperature=args.temperature,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                mb_old_lp = old_logps[start:end]
                mb_mask = comp_mask[start:end]
                mb_adv = adv[start:end].unsqueeze(1)

                log_ratio = (new_lp - mb_old_lp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                pg1 = ratio * mb_adv
                pg2 = torch.clamp(ratio, 1.0 - args.clip_low, 1.0 + args.clip_high) * mb_adv
                pg_loss = -torch.minimum(pg1, pg2)

                if args.kl_beta > 0.0:
                    mb_ref_lp = ref_logps[start:end]
                    log_r_ref = (mb_ref_lp - new_lp).clamp(-20.0, 20.0)
                    kl_tok = torch.exp(log_r_ref) - log_r_ref - 1.0
                    per_tok_loss = pg_loss + args.kl_beta * kl_tok
                    kl_tok_sum += float((kl_tok * mb_mask).sum().item())
                    kl_tok_cnt += float(mb_mask.sum().item())
                else:
                    per_tok_loss = pg_loss

                if args.loss_type == "starter":
                    seq_lens = mb_mask.sum(dim=1).clamp_min(1.0)
                    seq_loss = (per_tok_loss * mb_mask).sum(dim=1) / seq_lens
                    mb_loss = seq_loss.sum() / total_seqs
                else:
                    mb_loss = (per_tok_loss * mb_mask).sum() / (total_seqs * args.max_completion_tokens)

                scaler.scale(mb_loss).backward()
                step_loss_accum += float(mb_loss.item())

            gn_val, stepped = safe_optimizer_step(trainable, optimizer, scheduler, scaler, 1.0)
            grad_norm_val = gn_val
            if stepped:
                opt_steps_applied += 1
            else:
                skipped_updates += 1
            opt_steps_done += 1
            total_loss_val = step_loss_accum
            total_kl_val = (kl_tok_sum / kl_tok_cnt) if kl_tok_cnt > 0.0 else 0.0

        dt = time.time() - t_step
        rec = {
            "type": "train",
            "step": step_idx,
            "opt_step": opt_steps_done,
            "total_steps": len(batches),
            "loss": round(total_loss_val, 5),
            "kl": round(total_kl_val, 5),
            "reward_mean": round(float(rewards.mean().item()), 4),
            "reward_std": round(float(r_std.mean().item()), 4),
            "zero_std_frac": round(zero_std_frac, 4),
            "train_acc": round(sum(correct_list) / len(correct_list), 4),
            "train_fmt": round(sum(fmt_list) / len(fmt_list), 4),
            "mean_gen_tokens": round(sum(gen_lens) / len(gen_lens), 2),
            "grad_norm": round(grad_norm_val, 4) if grad_norm_val is not None else None,
            "skipped_updates": skipped_updates,
            "lr": scheduler.get_last_lr()[0],
            "step_sec": round(dt, 2),
            "elapsed_sec": round(time.time() - t_train_start, 1),
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if step_idx % 10 == 0 or step_idx == 1 or step_idx == len(batches):
            print(
                f"[step {step_idx:4d}/{len(batches)} opt={opt_steps_done}] "
                f"rw={rec['reward_mean']:.3f} acc={rec['train_acc']:.3f} fmt={rec['train_fmt']:.3f} "
                f"zstd={rec['zero_std_frac']:.2f} kl={rec['kl']:.4f} tok={rec['mean_gen_tokens']:.1f} "
                f"loss={rec['loss']:.4f} ({rec['step_sec']:.1f}s)"
            )

        if step_idx % args.eval_every == 0 or step_idx == len(batches):
            model.eval()
            val_res = evaluate_rows(
                model,
                tokenizer,
                val_rows,
                prompt_name=args.prompt_name,
                max_new_tokens=args.eval_max_new_tokens,
                batch_size=args.eval_batch_size,
            )
            val_acc = val_res["summary"]["accuracy"]
            print(
                f"[VAL step={step_idx}] acc={val_acc:.5f} ({val_res['summary']['correct']}/{val_res['summary']['n']}) "
                f"by_diff={ {k: v['accuracy'] for k, v in val_res['summary']['by_difficulty'].items()} } "
                f"by_tpl={ {k: v['accuracy'] for k, v in val_res['summary']['by_template'].items()} }"
            )
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "val", "step": step_idx, **val_res["summary"]}) + "\n")

            latest_dir = out_dir / "adapter_latest"
            model.save_pretrained(latest_dir)
            tokenizer.save_pretrained(latest_dir)

            if opt_steps_applied > 0 and val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_val_step = step_idx
                val_res["step"] = step_idx
                val_res["grpo_updates_applied"] = opt_steps_applied
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                with open(best_val_json, "w", encoding="utf-8") as f:
                    json.dump(val_res, f, indent=2)
                print(f"[VAL step={step_idx}] NEW BEST post-GRPO val_acc={best_val_acc:.5f} saved to {best_dir}")

            maybe_plot_metrics(metrics_path, out_dir / "training_curves.png")

    total_time = round(time.time() - t_train_start, 1)
    summary_final = {
        "step0_val_acc": step0_acc,
        "best_val_acc": best_val_acc,
        "best_val_step": best_val_step,
        "grpo_updates_applied": opt_steps_applied,
        "sft_only_val_acc": sft_summary["accuracy"] if sft_summary else None,
        "trainable_params": trainable_params,
        "gpu_name": gpu_name,
        "training_time_sec": total_time,
        "prompt_name": args.prompt_name,
        "lora_preset": args.lora_preset,
        "loss_type": args.loss_type,
        "reward_mode": args.reward_mode,
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_final, f, indent=2)
    print("[done]", json.dumps(summary_final, indent=2))

    if args.run_test_submission:
        if best_val_step <= 0 or opt_steps_applied <= 0:
            raise RuntimeError("Refusing to generate submission: no post-GRPO-update checkpoint was saved.")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from src.infer import load_model_and_tokenizer

        best_model, best_tok, _, _ = load_model_and_tokenizer(
            base_model=BASE_MODEL_ID, adapter_path=str(best_dir)
        )
        test_rows = load_csv(args.test_csv)
        test_res = evaluate_rows(
            best_model,
            best_tok,
            test_rows,
            prompt_name=args.prompt_name,
            max_new_tokens=args.eval_max_new_tokens,
            batch_size=args.eval_batch_size,
        )
        sub_path = out_dir / "submission.csv"
        write_submission(
            test_res["predictions"],
            output_csv=str(sub_path),
            sample_submission_csv=args.sample_submission,
        )
        with open(out_dir / "test_eval_summary.json", "w", encoding="utf-8") as f:
            json.dump(test_res["summary"], f, indent=2)
        print(f"[test] Wrote {sub_path}; summary={json.dumps(test_res['summary'])}")


if __name__ == "__main__":
    main()
