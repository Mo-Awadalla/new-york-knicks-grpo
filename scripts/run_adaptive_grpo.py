"""Train-only adaptive Dr. GRPO; validation only decides whether to retain a round."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
import operator
from pathlib import Path
import random
import re
import time

import torch

from src.infer import evaluate_rows, load_model_and_tokenizer, resolve_eos_token_ids
from src.parser import parse_final_answer, template_of
from src.train_grpo import (
    build_completion_mask_and_decode,
    compute_completion_logps,
    load_csv,
    safe_optimizer_step,
    set_seed,
    sha256_file,
)
from src.prompts import build_messages

PROMPT = "chat_3shot_split"
TARGET = "N * N - N"
GROUP_SIZE = 8
TEMPERATURE = 0.8
TRAIN_CAP = 96
EVAL_CAP = 128
BATCH = 64
MICROBATCH = 2
LR = 7.5e-6
KL_BETA = 0.01
STEPS = 8
PROMPTS_PER_STEP = 2
GATE_SEED = 613
MAX_LENGTH_CHANGE = 0.10
INCUMBENT = Path("artifacts/exp2_ablations/artifacts/ablation_qv_r8_3shot")
ARITHMETIC = re.compile(r"[0-9()+*\s-]+")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.USub: operator.neg, ast.UAdd: operator.pos}


def integer_expression(text):
    if not ARITHMETIC.fullmatch(text):
        raise ValueError(text)

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.operand))
        raise ValueError(text)

    return visit(ast.parse(text, mode="eval").body)


def trace_is_consistent(completion, answer):
    """Check every written equation and final agreement, not causal faithfulness."""
    lines = [line.strip() for line in completion.splitlines() if line.strip()]
    if len(lines) < 2 or answer is None:
        return False
    try:
        for line in lines[:-1]:
            parts = line.split("=")
            if len(parts) < 2:
                return False
            expected = integer_expression(parts[0].strip())
            if any(integer_expression(part.strip()) != expected for part in parts[1:]):
                return False
    except (SyntaxError, ValueError):
        return False
    return expected == answer


def grade(completion, gold):
    answer = parse_final_answer(completion)
    correct = answer == gold
    consistent = trace_is_consistent(completion, answer)
    return correct, consistent, (1.0 if consistent else 0.5) if correct else 0.0


def scan_weight(correct):
    return 4 if 0 < correct < GROUP_SIZE else 1


def panels(train, validation):
    scan_buckets, gate_buckets = defaultdict(list), defaultdict(list)
    for row in train:
        scan_buckets[template_of(row["expression"])].append(row)
    for row in validation:
        gate_buckets[template_of(row["expression"])].append(row)
    rng = random.Random(29)
    scan = rng.sample(scan_buckets[TARGET], 39)
    for kind, rows in sorted(scan_buckets.items()):
        if kind != TARGET:
            scan.extend(rng.sample(rows, 5))
    gate = [row for _, rows in sorted(gate_buckets.items()) for row in rng.sample(rows, 4)]
    return scan, gate


def gate_failures(parent, candidate):
    before, after = parent["greedy"], candidate["greedy"]
    assert [p["id"] for p in before] == [p["id"] for p in after]
    checks = {
        "new_greedy_misses": [a["id"] for b, a in zip(before, after, strict=True) if b["correct"] and not a["correct"]],
        "new_greedy_truncations": [a["id"] for b, a in zip(before, after, strict=True) if not b["truncated"] and a["truncated"]],
    }
    failures = [name for name, ids in checks.items() if ids]
    for phase in ("greedy_summary", "sample_summary"):
        previous, current = parent[phase], candidate[phase]
        for key in ("correct", "consistent", "correct_consistent"):
            if current[key] < previous[key]:
                failures.append(f"{phase}.{key}_decreased")
        if current["truncated"] > previous["truncated"]:
            failures.append(f"{phase}.truncated_increased")
        if abs(current["mean_tokens"] - previous["mean_tokens"]) > previous["mean_tokens"] * MAX_LENGTH_CHANGE:
            failures.append(f"{phase}.length_drift")
    return failures, checks


def summarize(records):
    return {
        "n": len(records),
        "correct": sum(r["correct"] for r in records),
        "consistent": sum(r["consistent"] for r in records),
        "correct_consistent": sum(r["correct"] and r["consistent"] for r in records),
        "truncated": sum(r["truncated"] for r in records),
        "mean_tokens": sum(r["gen_tokens"] for r in records) / len(records),
    }


def render_rows(tokenizer, rows):
    return {r["id"]: tokenizer.apply_chat_template(build_messages(r["expression"], PROMPT), tokenize=False, add_generation_prompt=True) for r in rows}


def generate_group(model, tokenizer, device, rows, prompts, cap, *, score=None):
    eos = resolve_eos_token_ids(model, tokenizer)
    enc = tokenizer([prompts[r["id"]] for r in rows for _ in range(GROUP_SIZE)], return_tensors="pt", padding=True).to(device)
    prompt_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        output = model.generate(**enc, max_new_tokens=cap, do_sample=True, temperature=TEMPERATURE, top_p=1.0, top_k=0,
                                num_beams=1, repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos, use_cache=True)
        comp = output[:, prompt_len:].contiguous()
        mask, texts, lengths = build_completion_mask_and_decode(comp, eos, tokenizer)
        ended = torch.stack([comp.eq(token).any(dim=1) for token in eos]).any(dim=0).tolist()
    records = []
    for index, (text, length, stop) in enumerate(zip(texts, lengths, ended, strict=True)):
        row = rows[index // GROUP_SIZE]
        correct, consistent, reward = (
            grade(text, int(row["answer"])) if score is None else score(text, row)
        )
        records.append(dict(id=row["id"], correct=correct, consistent=consistent, reward=reward, gen_tokens=length, truncated=not stop, completion=text))
    return records, enc, comp, mask


def sample(model, tokenizer, device, rows, prompts, cap):
    return [record for start in range(0, len(rows), BATCH // GROUP_SIZE)
            for record in generate_group(model, tokenizer, device, rows[start:start + BATCH // GROUP_SIZE], prompts, cap)[0]]


def evaluate(model, tokenizer, device, validation, gate_rows, prompts):
    greedy = evaluate_rows(model, tokenizer, validation, PROMPT, max_new_tokens=EVAL_CAP, batch_size=BATCH)["predictions"]
    for r in greedy:
        r["consistent"] = trace_is_consistent(r["completion"], parse_final_answer(r["completion"]))
    set_seed(GATE_SEED)
    sampled = sample(model, tokenizer, device, gate_rows, prompts, EVAL_CAP)
    return dict(greedy=greedy, sampled=sampled, greedy_summary=summarize(greedy), sample_summary=summarize(sampled))


def grpo_step(model, tokenizer, device, rows, prompts, optimizer, scheduler, scaler, params, *, score=None, token_credit=None):
    records, enc, comp, mask = generate_group(model, tokenizer, device, rows, prompts, TRAIN_CAP, score=score)
    reward = torch.tensor([r["reward"] for r in records], dtype=torch.float32, device=device).view(-1, GROUP_SIZE)
    if token_credit is None:
        adv = (reward - reward.mean(dim=1, keepdim=True)).reshape(-1, 1)
        credit_stats = {}
    else:
        adv, credit_stats = token_credit(rows, records, comp, tokenizer)
        if adv.shape != comp.shape or not torch.isfinite(adv).all():
            raise ValueError("Invalid per-token advantages")
    ids = torch.cat((enc["input_ids"], comp), dim=1)
    attention = torch.cat((enc["attention_mask"], mask.long()), dim=1)
    optimizer.zero_grad(set_to_none=True)
    loss_total = kl_total = 0.0
    dtype = next(model.parameters()).dtype
    for i in range(0, len(records), MICROBATCH):
        mb = slice(i, i + MICROBATCH)
        args = (model, ids[mb], attention[mb], enc["input_ids"].shape[1], comp[mb], TEMPERATURE, False, dtype)
        with torch.no_grad(), model.disable_adapter():
            reference = compute_completion_logps(*args)
        lp = compute_completion_logps(*args)
        # Exactly one on-policy update per batch: ratio is 1 in the forward pass,
        # but its derivative is nonzero. Clipping would be inactive at ratio 1.
        ratio = (lp - lp.detach()).exp()
        log_ref_ratio = (reference - lp).clamp(-20, 20)
        kl = log_ref_ratio.expm1() - log_ref_ratio
        denominator = len(records) * TRAIN_CAP
        loss = ((-ratio * adv[mb] + KL_BETA * kl) * mask[mb]).sum() / denominator
        (loss * 64).backward()
        loss_total += float(loss.detach())
        kl_total += float((kl.detach() * mask[mb]).sum()) / denominator
    # Frozen FP16 weights share the inference model; accumulate LoRA grads in FP32.
    for p in params:
        if p.grad is not None:
            p.grad.div_(64)
    grad, applied = safe_optimizer_step(params, optimizer, scheduler, scaler)
    optimizer.zero_grad(set_to_none=True)
    return dict(ids=[r["id"] for r in rows], rewards=reward.tolist(), loss=loss_total, kl=kl_total, gradient_norm=grad, applied=applied, **credit_stats)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--parent", type=Path, default=INCUMBENT,
                    help="Adapter directory containing manifest.json, best_val.json and adapter_best")
    ap.add_argument("--rounds", type=int, choices=(4, 5), default=4)
    ap.add_argument("--baseline-run", type=Path, help="Reuse a compatible recorded baseline gate")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train_path, val_path = "data/train.csv", "data/validation.csv"
    manifest = json.loads((args.parent / "manifest.json").read_text())
    hashes = {path: sha256_file(path) for path in (train_path, val_path)}
    if hashes != {train_path: manifest["train_csv_sha256"], val_path: manifest["val_csv_sha256"]}:
        raise ValueError("The supplied splits must match the incumbent's dataset hashes")
    train, validation = load_csv(train_path), load_csv(val_path)
    scan_rows, gate_rows = panels(train, validation)
    adapter = str(args.parent / "adapter_best")
    policy, tokenizer, device, n = load_model_and_tokenizer(adapter_path=adapter)
    if device == "cpu":
        raise RuntimeError("A local accelerator is required for this bounded experiment")
    if n != manifest["trainable_params"]:
        raise ValueError("Unexpected incumbent adapter parameter count")
    prompts = render_rows(tokenizer, scan_rows + gate_rows)
    gate_config = dict(parent=adapter, dataset_sha256=hashes, sample_gate_ids=[r["id"] for r in gate_rows],
                       prompt=PROMPT, device=device, eval_dtype=str(next(policy.parameters()).dtype),
                       group=GROUP_SIZE, temperature=TEMPERATURE, eval_cap=EVAL_CAP,
                       sample_gate_seed=GATE_SEED, torch_version=str(torch.__version__))
    write_json(args.out / "config.json", dict(**gate_config, scan_ids=[r["id"] for r in scan_rows],
               rounds=args.rounds, lr=LR, kl_beta=KL_BETA, train_cap=TRAIN_CAP, steps_per_round=STEPS,
               prompts_per_step=PROMPTS_PER_STEP, warmup_steps=2, max_length_change=MAX_LENGTH_CHANGE,
               baseline_run=str(args.baseline_run) if args.baseline_run else None))
    start = time.monotonic()
    if args.baseline_run:
        previous = json.loads((args.baseline_run / "config.json").read_text())
        if any(previous.get(key) != value for key, value in gate_config.items()):
            raise ValueError("Recorded baseline gate is incompatible with this run")
        parent = json.loads((args.baseline_run / "baseline.json").read_text())
    else:
        parent = evaluate(policy, tokenizer, device, validation, gate_rows, prompts)
    saved = json.loads((args.parent / "best_val.json").read_text())["predictions"]
    assert [(p["id"], p["prediction"]) for p in parent["greedy"]] == [(p["id"], p["prediction"]) for p in saved]
    write_json(args.out / "baseline.json", parent)
    print("Baseline:", parent["greedy_summary"], parent["sample_summary"], flush=True)
    policy_params = {name: p for name, p in policy.named_parameters() if ".lora_A." in name or ".lora_B." in name}
    params = list(policy_params.values())
    assert sum(p.numel() for p in params) == n
    for p in params:
        p.requires_grad_(True)
    assert sum(p.numel() for p in policy.parameters() if p.requires_grad) == n
    retained = adapter
    rounds = []
    for number in range(1, args.rounds + 1):
        folder = args.out / f"round_{number:02d}"
        folder.mkdir()
        set_seed(1700 + number)
        scanned = sample(policy, tokenizer, device, scan_rows, prompts, TRAIN_CAP)
        correct = Counter(r["id"] for r in scanned if r["correct"])
        scan = [{"id": r["id"], "correct": correct[r["id"]], "weight": scan_weight(correct[r["id"]])} for r in scan_rows]
        write_json(folder / "scan.json", scan)
        mix = dict(Counter("mixed" if s["weight"] == 4 else "all_correct" if s["correct"] else "all_wrong" for s in scan))
        print(f"Round {number} scan:", mix, flush=True)
        if device == "mps":
            torch.mps.empty_cache()
        snapshot = {name: p.detach().cpu().clone() for name, p in policy_params.items()}
        rng = random.Random(8100 + number)
        weights = [r["weight"] for r in scan]
        optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / 2, 1.0))
        scaler = torch.amp.GradScaler(enabled=False)
        updates = []
        set_seed(2700 + number)
        with (folder / "updates.jsonl").open("x", buffering=1) as log:
            for step in range(1, STEPS + 1):
                rows = rng.choices(scan_rows, weights=weights, k=PROMPTS_PER_STEP)
                record = grpo_step(policy, tokenizer, device, rows, prompts, optimizer, scheduler, scaler, params)
                updates.append(record)
                log.write(json.dumps(record) + "\n")
                if step in (1, STEPS):
                    print(f"Round {number} update: {step}/{STEPS}, applied={record['applied']}", flush=True)
        if device == "mps":
            torch.mps.empty_cache()
        candidate = evaluate(policy, tokenizer, device, validation, gate_rows, prompts)
        write_json(folder / "validation.json", candidate)
        failures, checks = gate_failures(parent, candidate)
        applied = sum(r["applied"] for r in updates)
        with torch.no_grad():
            changed = any(not torch.equal(p.detach().cpu(), snapshot[name]) for name, p in policy_params.items())
            if not applied or not changed:
                failures.append("no_parameter_update")
            previous = retained
            if failures:
                for name, p in policy_params.items():
                    p.copy_(snapshot[name])
            else:
                saved_dir = folder / "adapter"
                policy.save_pretrained(saved_dir)
                tokenizer.save_pretrained(saved_dir)
                parent, retained = candidate, str(saved_dir)
        result = dict(round=number, input_adapter=previous, retained_adapter=retained, accepted=not failures,
                      failures=failures, checks=checks, scan=mix, applied_updates=applied,
                      **{k: candidate[k] for k in ("greedy_summary", "sample_summary")})
        rounds.append(result)
        write_json(args.out / "result.json", dict(rounds=rounds, retained_adapter=retained, seconds=round(time.monotonic() - start, 1)))
        print(f"Round {number} result:", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
