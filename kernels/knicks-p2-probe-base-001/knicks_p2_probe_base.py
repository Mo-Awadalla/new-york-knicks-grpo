"""Kaggle T4 x2 Probe + Frozen Base Qwen2.5-0.5B-Instruct Benchmark across 4 fixed prompts."""

from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_FINAL_LINE_RE = re.compile(r"^FINAL:\s*(-?\d+)$")


def parse_final_answer(text: str):
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    m = _FINAL_LINE_RE.fullmatch(lines[-1])
    return int(m.group(1)) if m else None


def template_of(expr: str) -> str:
    return re.sub(r"\d+", "N", expr.strip())


PROMPT_TEMPLATES = {
    "plain": (
        "You are a precise arithmetic solver. Show brief step-by-step work and end "
        "with a separate final line in the exact format: FINAL: <integer>"
    ),
    "decomp": (
        "Compute the integer arithmetic expression exactly. Follow order of operations "
        "(parentheses first, then multiplication, then addition/subtraction). "
        "For 2-digit multiplication a * b, split b into tens and ones: a * (10*t) + a * u, "
        "then add carefully. Show concise steps and end with a separate final line "
        "`FINAL: <integer>` with no text after it."
    ),
    "fewshot_v1": (
        "Solve the arithmetic expression step by step and end with `FINAL: <integer>` "
        "on the last line with no text after it.\n\n"
        "Example:\n"
        "Expression: (43 - 17) * 6\n"
        "43 - 17 = 26\n"
        "26 * 6 = 156\n"
        "FINAL: 156"
    ),
    "fewshot_decomp": (
        "Solve the integer arithmetic expression concisely and accurately. "
        "Evaluate parentheses first, then multiplication (splitting 2-digit products into tens and ones), "
        "then addition or subtraction. End with a separate final line `FINAL: <integer>`.\n\n"
        "Example 1:\n"
        "Expression: (43 - 17) * 6\n"
        "43 - 17 = 26\n"
        "20 * 6 = 120\n"
        "6 * 6 = 36\n"
        "120 + 36 = 156\n"
        "FINAL: 156\n\n"
        "Example 2:\n"
        "Expression: 34 * 27 - 19\n"
        "34 * 20 = 680\n"
        "34 * 7 = 238\n"
        "680 + 238 = 918\n"
        "918 - 19 = 899\n"
        "FINAL: 899"
    ),
}


def find_data_dir() -> Path:
    hits = glob.glob("/kaggle/input/**/validation.csv", recursive=True)
    if hits:
        return Path(hits[0]).parent
    if Path("data/validation.csv").exists():
        return Path("data")
    raise FileNotFoundError("Could not locate validation.csv")


def eval_prompts_on_gpu(gpu_idx: int, prompt_names: list[str], val_rows: list[dict], model_dir: str):
    device = f"cuda:{gpu_idx}"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).to(device)
    model.eval()
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    results = {}
    for pname in prompt_names:
        t0 = time.time()
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": PROMPT_TEMPLATES[pname]},
                    {"role": "user", "content": f"Expression: {r['expression']}"},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in val_rows
        ]
        comps = []
        glens = []
        bsz = 64
        with torch.inference_mode():
            for i in range(0, len(prompts), bsz):
                enc = tokenizer(prompts[i : i + bsz], return_tensors="pt", padding=True).to(device)
                plen = enc["input_ids"].shape[1]
                out = model.generate(
                    **enc,
                    max_new_tokens=128,
                    do_sample=False,
                    num_beams=1,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_id,
                    eos_token_id=[151645, 151643],
                    use_cache=True,
                )
                gen = out[:, plen:]
                for row in gen:
                    ids = row.tolist()
                    length = len(ids)
                    for idx, tok in enumerate(ids):
                        if tok == eos_id or tok == pad_id:
                            length = idx + 1
                            break
                    glens.append(length)
                comps.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))

        dt = time.time() - t0
        ok = 0
        parsed = 0
        by_diff = defaultdict(lambda: [0, 0])
        by_tpl = defaultdict(lambda: [0, 0])
        failures = []
        for r, c, gl in zip(val_rows, comps, glens):
            p = parse_final_answer(c)
            g = int(r["answer"])
            is_ok = (p is not None) and (p == g)
            ok += int(is_ok)
            parsed += int(p is not None)
            by_diff[r["difficulty"]][0] += int(is_ok)
            by_diff[r["difficulty"]][1] += 1
            tpl = template_of(r["expression"])
            by_tpl[tpl][0] += int(is_ok)
            by_tpl[tpl][1] += 1
            if not is_ok and len(failures) < 10:
                failures.append(
                    {
                        "expr": r["expression"],
                        "diff": r["difficulty"],
                        "gold": g,
                        "pred": p,
                        "tok": gl,
                        "out": c,
                    }
                )
        results[pname] = {
            "accuracy": round(ok / len(val_rows), 5),
            "correct": ok,
            "total": len(val_rows),
            "parse_rate": round(parsed / len(val_rows), 5),
            "mean_tokens": round(sum(glens) / len(glens), 2),
            "max_tokens": max(glens),
            "elapsed_sec": round(dt, 2),
            "by_difficulty": {k: round(v[0] / v[1], 4) for k, v in sorted(by_diff.items())},
            "by_template": {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.3f})" for k, v in sorted(by_tpl.items())},
            "sample_failures": failures,
        }
        print(f"[GPU {gpu_idx}] {pname}: acc={results[pname]['accuracy']} ({ok}/300) parse={results[pname]['parse_rate']} tok={results[pname]['mean_tokens']} ({dt:.1f}s)")
    return results


def main():
    print("=== ENV PROBE ===")
    import transformers
    import peft
    import accelerate

    print("python:", sys.version.split()[0])
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} VRAM={props.total_memory/1e9:.2f}GB cc={props.major}.{props.minor}")
    print("transformers:", transformers.__version__, "peft:", peft.__version__, "accelerate:", accelerate.__version__)
    try:
        import trl
        print("trl:", trl.__version__)
    except Exception as e:
        print("trl: not installed:", e)

    data_dir = find_data_dir()
    print("data_dir:", data_dir)
    with open(data_dir / "validation.csv", newline="", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    print("val_rows:", len(val_rows))

    # Pre-download once cleanly before spawning GPU threads
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    _ = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16)
    print(f"Downloaded/loaded {BASE_MODEL_ID} in {time.time()-t0:.1f}s | pad={tok.pad_token_id} eos={tok.eos_token_id}")

    # Verify exact PEFT trainable parameter counts + FP16 GradScaler backward smoke test
    import peft.import_utils as _piu
    import peft.tuners.lora.torchao as _ptao
    _piu.is_torchao_available = lambda: False
    _ptao.is_torchao_available = lambda: False
    from peft import LoraConfig, get_peft_model

    presets = {
        "starter_qv_r8": dict(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
        "all7_attn1_mlp2": dict(
            r=1,
            lora_alpha=2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            rank_pattern={"gate_proj": 2, "up_proj": 2, "down_proj": 2},
            alpha_pattern={"gate_proj": 4, "up_proj": 4, "down_proj": 4},
        ),
        "all7_attn4_mlp1": dict(
            r=1,
            lora_alpha=2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            rank_pattern={"q_proj": 4, "k_proj": 4, "v_proj": 4, "o_proj": 4},
            alpha_pattern={"q_proj": 8, "k_proj": 8, "v_proj": 8, "o_proj": 8},
        ),
        "qkvo_r7": dict(r=7, lora_alpha=14, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
        "all7_r1": dict(
            r=1,
            lora_alpha=2,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    }
    param_check = {}
    for name, cfg in presets.items():
        m = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16)
        for p in m.parameters():
            p.requires_grad_(False)
        pm = get_peft_model(m, LoraConfig(bias="none", task_type="CAUSAL_LM", **cfg))
        tr = sum(p.numel() for p in pm.parameters() if p.requires_grad)
        param_check[name] = tr
        print(f"  LoRA {name}: {tr:,} trainable params (<=1M: {tr <= 1_000_000})")
        del pm, m

    # Run frozen base eval across all 4 prompts (parallel on 2 GPUs if available)
    if torch.cuda.device_count() >= 2:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(eval_prompts_on_gpu, 0, ["plain", "decomp"], val_rows, BASE_MODEL_ID)
            f1 = ex.submit(eval_prompts_on_gpu, 1, ["fewshot_v1", "fewshot_decomp"], val_rows, BASE_MODEL_ID)
            all_res = {**f0.result(), **f1.result()}
    else:
        all_res = eval_prompts_on_gpu(0, list(PROMPT_TEMPLATES.keys()), val_rows, BASE_MODEL_ID)

    # Throughput benchmark: B=8 prompts x G=8 = 64 rollouts, 96 max_new_tokens on GPU 0
    device = "cuda:0"
    tok.padding_side = "left"
    m = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.float16).to(device)
    sample_prompts = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": PROMPT_TEMPLATES["fewshot_decomp"]},
                {"role": "user", "content": f"Expression: {r['expression']}"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in val_rows[:8]
        for _ in range(8)
    ]
    enc = tok(sample_prompts, return_tensors="pt", padding=True).to(device)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = m.generate(
            **enc,
            max_new_tokens=96,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
    torch.cuda.synchronize()
    dt = time.time() - t0
    gen_toks = (out.shape[1] - enc["input_ids"].shape[1]) * out.shape[0]
    tps = gen_toks / dt
    print(f"=== THROUGHPUT (B=8, G=8, 64 seqs on 1x T4) === {dt:.2f}s | {gen_toks} tok slots | {tps:.1f} tok/s")

    # Smoke test FP16 base + FP32 LoRA + GradScaler backward
    for p in m.parameters():
        p.requires_grad_(False)
    pm = get_peft_model(m, LoraConfig(bias="none", task_type="CAUSAL_LM", **presets["all7_attn1_mlp2"]))
    for p in pm.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=5e-5)
    scaler = torch.amp.GradScaler("cuda")
    pm.train()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logits = pm(input_ids=out[:8], use_cache=False).logits
    loss = logits.float().mean()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_([p for p in pm.parameters() if p.requires_grad], 1.0)
    scaler.step(opt)
    scaler.update()
    print(f"=== FP16+FP32-LoRA GradScaler smoke test PASSED === grad_norm={gn.item():.4f} scale={scaler.get_scale()}")

    report = {
        "param_check": param_check,
        "frozen_base_val": all_res,
        "throughput_64seqs_sec": round(dt, 2),
        "throughput_tps": round(tps, 1),
    }
    with open("/kaggle/working/probe_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Saved /kaggle/working/probe_report.json")


if __name__ == "__main__":
    main()
