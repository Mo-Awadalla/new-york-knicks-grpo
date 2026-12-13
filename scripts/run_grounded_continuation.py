"""One train-only continuation with ordered arithmetic rewards and paired retention gates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import time

import torch

from scripts import run_adaptive_grpo as run

PARENT_RUN = Path("artifacts/adaptive_grpo_20261209_132510")
SCAN = Path("artifacts/adaptive_diagnostics.aw1crc/batch64/sweep.json")
PAIR = re.compile(r"(\d+) \* (\d+) - (\d+)")
EQUATION = re.compile(r"(-?\d+)\s*([+*\-])\s*(-?\d+)\s*=\s*(-?\d+)")
SPLIT_SEED = 19433
PANEL_SEEDS = {"continuation_train": 20111, "continuation_holdout": 20491, "validation": 21149}
TRAIN_SEED = 25971
MIN_HOLDOUT_GAIN = 8  # About two percentage points for ~40 rows × eight draws.
STEPS = 8


def excluded(a, b):
    return 57 in (a, b) or (50 <= a <= 59 and b % 10 == 7) or (50 <= b <= 59 and a % 10 == 7)


def partition(train, scan):
    by_id = {r["id"]: r for r in train}
    buckets = defaultdict(list)
    weights = {}
    excluded_ids = []
    for r in scan["worst_rows"]:
        row = by_id[r["id"]]
        if row["expression"] != r["expression"]:
            raise ValueError("Scan row differs from supplied training data")
        m = PAIR.fullmatch(row["expression"])
        score = r["correct"]
        if m is None or not 0 < score < run.GROUP_SIZE:
            continue
        a, b, _ = map(int, m.groups())
        if excluded(a, b):
            excluded_ids.append(r["id"])
            continue
        buckets[score].append(row)
        weights[row["id"]] = score * (run.GROUP_SIZE - score)
    rng = random.Random(SPLIT_SEED)
    ordered = []
    for score, group in sorted(buckets.items()):
        group.sort(key=lambda r: r["id"])
        rng.shuffle(group)
        ordered.extend(group)
    return sorted(ordered[::2], key=lambda r: r["id"]), sorted(ordered[1::2], key=lambda r: r["id"]), weights, excluded_ids


def expected_plan(factor, split, subtrahend):
    tens, ones = divmod(split, 10)
    left, right = factor * (tens * 10), factor * ones
    steps = [(factor, "*", tens * 10, left)]
    if ones:
        steps += [(factor, "*", ones, right), (left, "+", right, left + right)]
    steps.append((left + right, "-", subtrahend, left + right - subtrahend))
    return steps


def prefix_fraction(completion, expression):
    a, b, c = map(int, PAIR.fullmatch(expression).groups())
    lines = [s.strip() for s in completion.splitlines() if s.strip()]
    if lines and lines[-1].startswith("FINAL:"):
        lines.pop()
    plans = []
    for factor, split in ((a, b), (b, a)):
        steps = expected_plan(factor, split, c)
        plans.append(steps)
        if split % 10 == 0:
            product = factor * split
            plans.append([steps[0], (factor, "*", 0, 0), (product, "+", 0, product), steps[-1]])
    best = 0.0
    for steps in plans:
        matched = 0
        for line, (a0, op, b0, result) in zip(lines, steps):
            m = EQUATION.fullmatch(line)
            if m is None:
                break
            x, sign, y, z = m.groups()
            inputs = int(x), int(y)
            if sign != op or int(z) != result:
                break
            if inputs != (a0, b0) and (op == "-" or inputs != (b0, a0)):
                break
            matched += 1
        if matched == len(steps) < len(lines):
            # Extra text is not another verified step. Do not award a clean-trace maximum.
            matched -= 1
        best = max(best, matched / len(steps))
    return best


def score_completion(completion, row):
    answer = run.parse_final_answer(completion)
    correct = answer == int(row["answer"])
    progress = prefix_fraction(completion, row["expression"])
    return correct, correct and progress == 1.0, (correct + progress) / 2


def sample_panel(model, tokenizer, device, name, rows, prompts, out):
    records = []
    rows_per_batch = run.BATCH // run.GROUP_SIZE
    for offset in range(0, len(rows), rows_per_batch):
        batch = rows[offset:offset + rows_per_batch]
        run.set_seed(PANEL_SEEDS[name] + offset)
        step = run.generate_group(model, tokenizer, device, batch, prompts, run.TRAIN_CAP)[0]
        assert [r["id"] for r in step] == [r["id"] for r in batch for _ in range(run.GROUP_SIZE)]
        records.extend(step)
        if offset == 0 or (offset // rows_per_batch + 1) % 10 == 0 or len(rows) == offset + len(batch):
            print(f"{out.name} {name}: {offset + len(batch)}/{len(rows)} rows", flush=True)
    result = dict(summary=run.summarize(records), records=records)
    if name != "validation":
        result["summary"]["grounded_correct"] = sum(
            r["correct"] and prefix_fraction(r["completion"], row["expression"]) == 1.0
            for r, row in zip(records, (x for x in rows for _ in range(run.GROUP_SIZE)), strict=True)
        )
    run.write_json(out / f"{name}.json", result)
    return result["summary"]


def acceptance(parent, candidate, *, panel_names=PANEL_SEEDS):
    p, q = parent["greedy"], candidate["greedy"]
    assert [r["id"] for r in p] == [r["id"] for r in q]
    new_misses = [b["id"] for a, b in zip(p, q, strict=True) if a["correct"] and not b["correct"]]
    new_truncations = [b["id"] for a, b in zip(p, q, strict=True) if not a["truncated"] and b["truncated"]]
    failures = []
    if new_misses:
        failures.append("new_greedy_misses")
    if new_truncations:
        failures.append("new_greedy_truncations")
    for name in panel_names:
        before, after = parent[name], candidate[name]
        assert before["n"] == after["n"]
        minimum = {"continuation_train": 1, "continuation_holdout": MIN_HOLDOUT_GAIN, "validation": 0}[name]
        if after["correct"] - before["correct"] < minimum:
            failures.append(f"{name}.gain_below_{minimum}")
        for key in ("consistent", "correct_consistent", "grounded_correct"):
            if key in before and after[key] < before[key]:
                failures.append(f"{name}.{key}_decreased")
        if after["truncated"] > before["truncated"]:
            failures.append(f"{name}.truncations_increased")
        if abs(after["mean_tokens"] - before["mean_tokens"]) > before["mean_tokens"] * run.MAX_LENGTH_CHANGE:
            failures.append(f"{name}.length_drift")
    return failures, new_misses, new_truncations


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--parent", type=Path, default=run.INCUMBENT, help="Initial training directory with manifest.json")
    ap.add_argument("--run", type=Path, default=PARENT_RUN, help="Adaptive run with result.json and retained_replay.json")
    ap.add_argument("--scan", type=Path, default=SCAN, help="Training diagnostics sweep.json")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    train_path = "data/train.csv"
    val_path = "data/validation.csv"
    manifest = json.loads((args.parent / "manifest.json").read_text())
    assert run.sha256_file(train_path) == manifest["train_csv_sha256"]
    assert run.sha256_file(val_path) == manifest["val_csv_sha256"]
    train = run.load_csv(train_path)
    validation = sorted(run.load_csv(val_path), key=lambda r: (run.template_of(r["expression"]), r["id"]))
    scan = json.loads(args.scan.read_text())
    train_on, holdout, weights, excluded_ids = partition(train, scan)
    assert len(train_on) + len(holdout) + len(excluded_ids) == 89
    assert not ({r["expression"] for r in train_on} & {r["expression"] for r in holdout + validation})
    panel_rows = dict(continuation_train=train_on, continuation_holdout=holdout, validation=validation)
    run_result = json.loads((args.run / "result.json").read_text())
    parent_path = run_result["retained_adapter"]
    model, tok, device, n = run.load_model_and_tokenizer(adapter_path=parent_path)
    assert n == 540672 and device != "cpu"
    config = dict(parent=parent_path, scan=str(args.scan), scan_hash=run.sha256_file(str(args.scan)),
                  data_sha256={train_path: manifest["train_csv_sha256"], val_path: manifest["val_csv_sha256"]},
                  device=device, trainable_parameters=n, prompt=run.PROMPT, temperature=run.TEMPERATURE,
                  samples_per_row=run.GROUP_SIZE, train_sample_cap=run.TRAIN_CAP, greedy_cap=run.EVAL_CAP,
                  panel_seed_bases=PANEL_SEEDS, split_seed=SPLIT_SEED, train_seed=TRAIN_SEED, steps=STEPS,
                  prompts_per_step=run.PROMPTS_PER_STEP, lr=run.LR, kl_beta=run.KL_BETA,
                  min_holdout_gain=MIN_HOLDOUT_GAIN, max_length_change=run.MAX_LENGTH_CHANGE,
                  excluded_ids=excluded_ids, train_weights={r["id"]: weights[r["id"]] for r in train_on},
                  panel_ids={k: [r["id"] for r in rs] for k, rs in panel_rows.items()})
    run.write_json(out / "config.json", config)
    print(f"Split: {len(train_on)} update rows / {len(holdout)} holdout rows / {len(excluded_ids)} excluded", flush=True)
    prompts = run.render_rows(tok, train_on + holdout + validation)
    folders = {label: out / label for label in ("parent", "candidate")}
    for folder in folders.values():
        folder.mkdir()
    parent, candidate = {}, {}
    saved = json.loads((args.run / "retained_replay.json").read_text())["predictions"]
    assert {r["id"]: (r["expression"], r["gold"]) for r in saved} == {r["id"]: (r["expression"], int(r["answer"])) for r in validation}
    assert len(saved) == 300 and sum(r["correct"] for r in saved) == 299
    parent["greedy"] = saved
    run.write_json(folders["parent"] / "greedy.json", saved)
    for name, rows in panel_rows.items():
        parent[name] = sample_panel(model, tok, device, name, rows, prompts, folders["parent"])
    print("Parent panels:", {k: parent[k] for k in PANEL_SEEDS}, flush=True)
    params = [p for name, p in model.named_parameters() if ".lora_A." in name or ".lora_B." in name]
    assert sum(p.numel() for p in params) == n
    for p in params:
        p.requires_grad_(True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == n
    snapshot = [p.detach().cpu().clone() for p in params]
    if device == "mps":
        torch.mps.empty_cache()
    optimizer = torch.optim.AdamW(params, lr=run.LR, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min((step + 1) / 2, 1.0))
    scaler = torch.amp.GradScaler(enabled=False)
    rng = random.Random(TRAIN_SEED)
    run.set_seed(TRAIN_SEED)
    sampling_weights = [weights[r["id"]] for r in train_on]
    steps = []
    with (out / "updates.jsonl").open("x", buffering=1) as log:
        for i in range(STEPS):
            batch = rng.choices(train_on, weights=sampling_weights, k=run.PROMPTS_PER_STEP)
            result = run.grpo_step(model, tok, device, batch, prompts, optimizer, scheduler, scaler, params, score=score_completion)
            steps.append(result)
            log.write(json.dumps(result) + "\n")
            print(f"Update {i + 1}/{STEPS}: applied={result['applied']}", flush=True)
    if device == "mps":
        torch.mps.empty_cache()
    original_val_order = run.load_csv(val_path)
    candidate["greedy"] = run.evaluate_rows(model, tok, original_val_order, run.PROMPT, max_new_tokens=run.EVAL_CAP, batch_size=run.BATCH)["predictions"]
    run.write_json(folders["candidate"] / "greedy.json", candidate["greedy"])
    for name, rows in panel_rows.items():
        candidate[name] = sample_panel(model, tok, device, name, rows, prompts, folders["candidate"])
    failures, new_misses, new_truncations = acceptance(parent, candidate)
    updates = sum(r["applied"] for r in steps)
    signals = sum(len(set(group)) > 1 for r in steps if r["applied"] for group in r["rewards"])
    if not updates or not any(not torch.equal(p.detach().cpu(), before) for p, before in zip(params, snapshot, strict=True)):
        failures.append("no_parameter_update")
    if not signals:
        failures.append("no_group_relative_reward_signal")
    retained = parent_path
    if not failures:
        adapter = out / "adapter"
        model.save_pretrained(adapter)
        tok.save_pretrained(adapter)
        retained = str(adapter)
    summary = dict(accepted=not failures, retained=retained, failures=failures, new_greedy_misses=new_misses,
                   new_greedy_truncations=new_truncations, applied_updates=updates, nonconstant_reward_groups=signals,
                   parent_greedy=sum(r["correct"] for r in parent["greedy"]), candidate_greedy=sum(r["correct"] for r in candidate["greedy"]),
                   panels={k: {"parent": parent[k], "candidate": candidate[k]} for k in PANEL_SEEDS},
                   seconds=round(time.monotonic()-start, 2))
    run.write_json(out / "result.json", summary)
    print("Result:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
