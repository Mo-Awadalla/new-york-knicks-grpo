"""Compare fixed demonstrations on training and validation only. Never read test.csv."""

import argparse
import json
from pathlib import Path

from scripts.run_adaptive_grpo import BATCH, PROMPT, TARGET, write_json
from src.infer import evaluate_rows, load_model_and_tokenizer
from src.parser import template_of, trace_is_consistent
from src.train_grpo import load_csv

PROMPTS = (
    PROMPT, "chat_4shot_clean", "swap_0521", "swap_0841",
    "append_0521", "append_0841", "append_0328", "append_1248",
    "pair_0328_0521", "pair_0521_0841", "clean_0521", "clean_0841",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="adapters/adaptive_round4")
    parser.add_argument("--scan", required=True, type=Path, help="Training sweep.json")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    train = load_csv("data/train.csv")
    valid = load_csv("data/validation.csv")
    sweep = json.loads(args.scan.read_text())
    # The sweep lists rows with at least one incorrect completion out of eight.
    difficult = {r["id"] for r in sweep["worst_rows"] if template_of(r["expression"]) == TARGET}
    stress = [r for r in train if r["id"] in difficult]
    focus = [r for r in valid if template_of(r["expression"]) == TARGET]
    if not stress or len(stress) != len(difficult) or len(focus) != 50 or len(valid) != 300:
        raise ValueError("Check the training sweep and supplied splits")
    args.out.mkdir(parents=True, exist_ok=False)
    model, tokenizer, _, _ = load_model_and_tokenizer(adapter_path=args.adapter)
    panel = focus + stress
    ranked = []
    for name in PROMPTS:
        result = evaluate_rows(model, tokenizer, panel, name, batch_size=BATCH)
        write_json(args.out / f"{name}.screen.json", result)
        preds = result["predictions"]
        summary = result["summary"]
        family = sum(p["correct"] for p in preds[:len(focus)])
        training = summary["correct"] - family
        consistent = sum(p["correct"] and trace_is_consistent(p["completion"], p["prediction"]) for p in preds)
        print(f"{name}: family {family}/{len(focus)}, training {training}/{len(stress)}, "
              f"correct with consistent work {consistent}/{len(panel)}", flush=True)
        if name != PROMPT and family >= 49 and summary["parse_rate"] == 1 and not summary["truncation_rate"]:
            ranked.append((family, training, consistent, name))
    for _, _, _, name in sorted(ranked, reverse=True)[:4]:
        result = evaluate_rows(model, tokenizer, valid, name, batch_size=BATCH)
        write_json(args.out / f"{name}.val.json", result)
        s = result["summary"]
        print(f"{name}: validation {s['correct']}/{s['n']}, {s['by_difficulty']}", flush=True)


if __name__ == "__main__":
    main()
