"""Standalone, rule-compliant inference & evaluation script for NYU DL F26 Project 2.

Enforces all competition inference constraints:
- Base model: Qwen/Qwen2.5-0.5B-Instruct (frozen) + optional LoRA adapter (<= 1,000,000 trainable params)
- Single greedy completion per question (do_sample=False, num_beams=1, repetition_penalty=1.0)
- max_new_tokens <= 128
- Fixed prompt template (no row id or difficulty conditioning)
- Fixed final-line parser (`FINAL: <int>`)
- No multi-sample, reranking, ensembling, calculators, or solvers.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.lora_configs import BASE_MODEL_ID, MAX_TRAINABLE_PARAMS, patch_peft_torchao_guard
from src.parser import MISSING_ANSWER_SENTINEL, has_canonical_format, parse_final_answer, template_of
from src.prompts import DEFAULT_PROMPT, PROMPT_TEMPLATES, build_messages

MAX_ALLOWED_NEW_TOKENS = 128


def has_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 8


def resolve_eos_token_ids(model, tokenizer) -> List[int]:
    """Preserve all configured EOS token IDs (Qwen2.5 uses both 151645 and 151643)."""
    cfg_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos_ids: List[int] = []
    if isinstance(cfg_eos, int):
        eos_ids.append(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in cfg_eos)
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in eos_ids:
        eos_ids.insert(0, int(tokenizer.eos_token_id))
    return eos_ids


def _validate_lora_adapter(peft_model) -> int:
    """Strictly validate that the loaded PEFT checkpoint is pure LoRA (no modules_to_save/bias) <= 1M params."""
    if len(peft_model.peft_config) != 1:
        raise ValueError(f"Expected single LoRA adapter, got {list(peft_model.peft_config.keys())}")
    cfg = next(iter(peft_model.peft_config.values()))
    peft_type = str(getattr(cfg, "peft_type", "")).upper()
    if "LORA" not in peft_type:
        raise ValueError(f"Only LoRA adapters are permitted; got peft_type={peft_type!r}")
    if getattr(cfg, "bias", "none") != "none":
        raise ValueError(f"LoRA bias must be 'none'; got {cfg.bias!r}")
    if getattr(cfg, "modules_to_save", None):
        raise ValueError(f"modules_to_save is prohibited; got {cfg.modules_to_save!r}")

    # Count every adapter parameter (LoRA A/B, magnitude vectors if any, etc.)
    adapter_params = 0
    for name, param in peft_model.named_parameters():
        if "lora_" in name or "modules_to_save" in name:
            adapter_params += param.numel()
    if adapter_params > MAX_TRAINABLE_PARAMS:
        raise ValueError(
            f"Adapter parameter count {adapter_params:,} exceeds {MAX_TRAINABLE_PARAMS:,}"
        )
    return adapter_params


def load_model_and_tokenizer(
    base_model: str = BASE_MODEL_ID,
    adapter_path: Optional[str] = None,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
):
    if base_model != BASE_MODEL_ID:
        raise ValueError(f"Only {BASE_MODEL_ID} is permitted; got {base_model!r}")

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if dtype is None:
        if device == "cuda":
            dtype = torch.bfloat16 if has_native_bf16() else torch.float16
        elif device == "mps":
            dtype = torch.float16
        else:
            dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)

    for p in model.parameters():
        p.requires_grad_(False)

    adapter_param_count = 0
    if adapter_path is not None:
        patch_peft_torchao_guard()
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        adapter_param_count = _validate_lora_adapter(model)

    model.to(device)
    model.eval()
    return model, tokenizer, device, adapter_param_count


@torch.inference_mode()
def generate_greedy_batch(
    model,
    tokenizer,
    expressions: List[str],
    prompt_name: str,
    max_new_tokens: int = 128,
    batch_size: int = 32,
) -> tuple[List[str], List[int], List[bool]]:
    if max_new_tokens <= 0 or max_new_tokens > MAX_ALLOWED_NEW_TOKENS:
        raise ValueError(
            f"max_new_tokens must be in [1, {MAX_ALLOWED_NEW_TOKENS}], got {max_new_tokens}"
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    device = next(model.parameters()).device
    completions: List[str] = []
    gen_lengths: List[int] = []
    hit_eos_flags: List[bool] = []

    prompts = [
        tokenizer.apply_chat_template(
            build_messages(expr, prompt_name=prompt_name),
            tokenize=False,
            add_generation_prompt=True,
        )
        for expr in expressions
    ]

    eos_ids = resolve_eos_token_ids(model, tokenizer)
    eos_set = set(eos_ids)
    pad_id = tokenizer.pad_token_id

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
        gen_tokens = out[:, prompt_len:]
        for row in gen_tokens:
            ids = row.tolist()
            cut_idx = len(ids)
            stopped = False
            for idx, tok in enumerate(ids):
                if tok in eos_set:
                    cut_idx = idx
                    stopped = True
                    break
            gen_lengths.append(cut_idx + (1 if stopped else 0))
            hit_eos_flags.append(stopped)
            completions.append(tokenizer.decode(ids[:cut_idx], skip_special_tokens=True))

    return completions, gen_lengths, hit_eos_flags


def evaluate_rows(
    model,
    tokenizer,
    rows: List[Dict[str, str]],
    prompt_name: str,
    max_new_tokens: int = 128,
    batch_size: int = 32,
) -> Dict:
    if not rows:
        raise ValueError("Input CSV has zero rows")

    t0 = time.time()
    expressions = [r["expression"] for r in rows]
    completions, gen_lengths, hit_eos_flags = generate_greedy_batch(
        model,
        tokenizer,
        expressions,
        prompt_name=prompt_name,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    elapsed = time.time() - t0

    has_labels = "answer" in rows[0] and rows[0]["answer"] != ""
    predictions = []
    correct_total = 0
    parsed_total = 0
    canonical_total = 0
    truncated_total = 0
    by_diff = defaultdict(lambda: [0, 0])
    by_tpl = defaultdict(lambda: [0, 0])
    failures = []
    successes = []

    for row, comp, glen, stopped in zip(rows, completions, gen_lengths, hit_eos_flags):
        pred = parse_final_answer(comp)
        is_parsed = pred is not None
        is_canon = has_canonical_format(comp)
        is_trunc = not stopped
        parsed_total += int(is_parsed)
        canonical_total += int(is_canon)
        truncated_total += int(is_trunc)

        rec = {
            "id": row["id"],
            "expression": row["expression"],
            "difficulty": row.get("difficulty", ""),
            "template": template_of(row["expression"]),
            "prediction": pred if pred is not None else MISSING_ANSWER_SENTINEL,
            "parsed": is_parsed,
            "canonical_format": is_canon,
            "truncated": is_trunc,
            "gen_tokens": glen,
            "completion": comp,
        }
        if has_labels:
            gold = int(row["answer"])
            ok = is_parsed and pred == gold
            rec["gold"] = gold
            rec["correct"] = ok
            correct_total += int(ok)
            diff = row.get("difficulty", "unknown")
            tpl = rec["template"]
            by_diff[diff][0] += int(ok)
            by_diff[diff][1] += 1
            by_tpl[tpl][0] += int(ok)
            by_tpl[tpl][1] += 1
            if ok and len(successes) < 12:
                successes.append(rec)
            elif not ok and len(failures) < 30:
                failures.append(rec)
        predictions.append(rec)

    n = len(rows)
    summary = {
        "n": n,
        "prompt_name": prompt_name,
        "max_new_tokens": max_new_tokens,
        "elapsed_sec": round(elapsed, 2),
        "mean_gen_tokens": round(sum(gen_lengths) / n, 2),
        "max_gen_tokens": max(gen_lengths),
        "parse_rate": round(parsed_total / n, 5),
        "canonical_format_rate": round(canonical_total / n, 5),
        "truncation_rate": round(truncated_total / n, 5),
    }
    if has_labels:
        summary["accuracy"] = round(correct_total / n, 5)
        summary["correct"] = correct_total
        summary["by_difficulty"] = {
            k: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / v[1], 5)}
            for k, v in sorted(by_diff.items())
        }
        summary["by_template"] = {
            k: {"correct": v[0], "total": v[1], "accuracy": round(v[0] / v[1], 5)}
            for k, v in sorted(by_tpl.items())
        }
        summary["sample_successes"] = successes[:6]
        summary["sample_failures"] = failures[:15]

    return {"summary": summary, "predictions": predictions}


def write_submission(
    predictions: List[Dict],
    output_csv: str,
    sample_submission_csv: Optional[str] = None,
) -> None:
    if sample_submission_csv is not None:
        with open(sample_submission_csv, newline="", encoding="utf-8") as f:
            expected_ids = [r["id"] for r in csv.DictReader(f)]
        got_ids = [p["id"] for p in predictions]
        if got_ids != expected_ids:
            raise ValueError(
                f"Submission IDs mismatch sample_submission.csv "
                f"(len {len(got_ids)} vs {len(expected_ids)})"
            )

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "answer"])
        for p in predictions:
            writer.writerow([p["id"], int(p["prediction"])])


def main() -> None:
    ap = argparse.ArgumentParser(description="Rule-compliant greedy inference for nyu-dl-f26-project-2")
    ap.add_argument("--input_csv", required=True, help="Input CSV (validation.csv or test.csv)")
    ap.add_argument("--adapter_path", default=None, help="Path to saved PEFT LoRA adapter dir")
    ap.add_argument("--prompt_name", default=DEFAULT_PROMPT, choices=list(PROMPT_TEMPLATES))
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--output_submission", default=None, help="Path to write submission CSV")
    ap.add_argument("--sample_submission", default=None, help="Path to sample_submission.csv for ID verification")
    ap.add_argument("--output_json", default=None, help="Path to write detailed eval summary + predictions JSON")
    args = ap.parse_args()

    with open(args.input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    model, tokenizer, device, adapter_params = load_model_and_tokenizer(
        base_model=BASE_MODEL_ID,
        adapter_path=args.adapter_path,
    )
    print(f"[infer] device={device} adapter={args.adapter_path} adapter_params={adapter_params:,}")

    result = evaluate_rows(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        prompt_name=args.prompt_name,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    result["summary"]["adapter_path"] = args.adapter_path
    result["summary"]["adapter_params"] = adapter_params

    print(json.dumps(result["summary"], indent=2))

    if args.output_submission:
        write_submission(
            result["predictions"],
            output_csv=args.output_submission,
            sample_submission_csv=args.sample_submission,
        )
        print(f"[infer] Wrote submission to {args.output_submission} ({len(result['predictions'])} rows)")

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
