"""60-second Kaggle T4 x2 benchmark of 4 multi-turn fixed CoT prompts on frozen Qwen2.5-0.5B-Instruct."""

from __future__ import annotations

import csv
import glob
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_FINAL_LINE_RE = re.compile(r"^FINAL:\s*(-?\d+)$")

SYSTEM_COT = (
    "Solve the integer arithmetic expression step by step, breaking multi-digit "
    "multiplications into tens and ones. End with a separate final line: FINAL: <integer>"
)

TEMPLATES = {
    "chat_3shot_split": (
        SYSTEM_COT,
        [
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            ("(43 - 17) * 6", "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156"),
            ("34 * 73 - 22", "34 * 70 = 2380\n34 * 3 = 102\n2380 + 102 = 2482\n2482 - 22 = 2460\nFINAL: 2460"),
        ],
    ),
    "chat_3shot_4prod": (
        SYSTEM_COT,
        [
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            ("(43 - 17) * 6", "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156"),
            (
                "34 * 73 - 22",
                "30 * 70 = 2100\n30 * 3 = 90\n4 * 70 = 280\n4 * 3 = 12\n"
                "2100 + 90 = 2190\n2190 + 280 = 2470\n2470 + 12 = 2482\n"
                "2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
    "chat_4shot_4prod": (
        SYSTEM_COT,
        [
            ("47 + 38", "47 + 30 = 77\n77 + 8 = 85\nFINAL: 85"),
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            ("(43 - 17) * 6", "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156"),
            (
                "34 * 73 - 22",
                "30 * 70 = 2100\n30 * 3 = 90\n4 * 70 = 280\n4 * 3 = 12\n"
                "2100 + 90 = 2190\n2190 + 280 = 2470\n2470 + 12 = 2482\n"
                "2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
    "chat_4shot_grouped": (
        SYSTEM_COT,
        [
            ("47 + 38", "47 + 30 = 77\n77 + 8 = 85\nFINAL: 85"),
            ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
            ("(43 - 17) * 6", "43 - 17 = 26\n20 * 6 = 120\n6 * 6 = 36\n120 + 36 = 156\nFINAL: 156"),
            (
                "34 * 73 - 22",
                "30 * 70 = 2100\n4 * 70 = 280\n2100 + 280 = 2380\n"
                "30 * 3 = 90\n4 * 3 = 12\n90 + 12 = 102\n"
                "2380 + 102 = 2482\n2482 - 22 = 2460\nFINAL: 2460",
            ),
        ],
    ),
}


def parse_final_answer(text: str):
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    m = _FINAL_LINE_RE.fullmatch(lines[-1])
    return int(m.group(1)) if m else None


def build_messages(expr: str, pname: str):
    sys_msg, shots = TEMPLATES[pname]
    msgs = [{"role": "system", "content": sys_msg}]
    for u, a in shots:
        msgs.append({"role": "user", "content": f"Expression: {u}"})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": f"Expression: {expr}"})
    return msgs


def eval_on_gpu(gpu_idx: int, pnames: list[str], val_rows: list[dict]):
    device = f"cuda:{gpu_idx}"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16).to(device)
    model.eval()
    eos_ids = [151645, 151643]
    eos_set = set(eos_ids)
    out_res = {}
    for pname in pnames:
        t0 = time.time()
        prompts = [
            tok.apply_chat_template(build_messages(r["expression"], pname), tokenize=False, add_generation_prompt=True)
            for r in val_rows
        ]
        comps, glens, truncs = [], [], []
        with torch.inference_mode():
            for i in range(0, len(prompts), 64):
                enc = tok(prompts[i : i + 64], return_tensors="pt", padding=True).to(device)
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
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_ids,
                    use_cache=True,
                )
                for row in out[:, plen:]:
                    ids = row.tolist()
                    cut = len(ids)
                    stopped = False
                    for idx, t in enumerate(ids):
                        if t in eos_set:
                            cut = idx
                            stopped = True
                            break
                    glens.append(cut + (1 if stopped else 0))
                    truncs.append(not stopped)
                    comps.append(tok.decode(ids[:cut], skip_special_tokens=True))
        dt = time.time() - t0
        ok = 0
        by_diff = defaultdict(lambda: [0, 0])
        by_tpl = defaultdict(lambda: [0, 0])
        fails = []
        for r, c, gl in zip(val_rows, comps, glens):
            p = parse_final_answer(c)
            g = int(r["answer"])
            is_ok = (p is not None) and (p == g)
            ok += int(is_ok)
            by_diff[r["difficulty"]][0] += int(is_ok)
            by_diff[r["difficulty"]][1] += 1
            tpl = re.sub(r"\d+", "N", r["expression"])
            by_tpl[tpl][0] += int(is_ok)
            by_tpl[tpl][1] += 1
            if not is_ok and len(fails) < 8:
                fails.append({"expr": r["expression"], "gold": g, "pred": p, "tok": gl, "out": c})
        out_res[pname] = {
            "accuracy": round(ok / len(val_rows), 5),
            "correct": ok,
            "mean_tokens": round(sum(glens) / len(glens), 2),
            "max_tokens": max(glens),
            "trunc_rate": round(sum(truncs) / len(truncs), 5),
            "elapsed_sec": round(dt, 2),
            "by_difficulty": {k: round(v[0] / v[1], 4) for k, v in sorted(by_diff.items())},
            "by_template": {k: f"{v[0]}/{v[1]} ({v[0]/v[1]:.3f})" for k, v in sorted(by_tpl.items())},
            "sample_failures": fails,
        }
        print(f"[GPU {gpu_idx}] {pname}: acc={out_res[pname]['accuracy']} ({ok}/300) tok={out_res[pname]['mean_tokens']} max={out_res[pname]['max_tokens']} ({dt:.1f}s)")
    return out_res


def main():
    hits = glob.glob("/kaggle/input/**/validation.csv", recursive=True)
    with open(hits[0], newline="", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    # Pre-cache weights once
    AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16)

    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(eval_on_gpu, 0, ["chat_3shot_split", "chat_3shot_4prod"], val_rows)
        f1 = ex.submit(eval_on_gpu, 1, ["chat_4shot_4prod", "chat_4shot_grouped"], val_rows)
        res = {**f0.result(), **f1.result()}

    with open("/kaggle/working/prompt_bench.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved /kaggle/working/prompt_bench.json")


if __name__ == "__main__":
    main()
