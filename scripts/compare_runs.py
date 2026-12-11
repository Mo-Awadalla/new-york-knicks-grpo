"""Compare all experiment runs in artifacts/ and print Markdown report tables + failure analysis."""

from __future__ import annotations

import glob
import json
from pathlib import Path


def main() -> None:
    summary_paths = sorted(glob.glob("artifacts/**/run_summary.json", recursive=True))
    if not summary_paths:
        print("No run_summary.json files found yet.")
        return

    print("| Run | Prompt | LoRA Preset | Params | Loss | Best Val Acc | Easy | Medium | Hard | Time (s) | GPU |")
    print("|---|---|---|---:|---|---:|---:|---:|---:|---:|---|")
    for sp in summary_paths:
        p = Path(sp)
        run_name = p.parent.name
        s = json.loads(p.read_text(encoding="utf-8"))
        bv_path = p.parent / "best_val.json"
        easy = med = hard = "-"
        if bv_path.exists():
            bv = json.loads(bv_path.read_text(encoding="utf-8"))["summary"]
            bd = bv.get("by_difficulty", {})
            easy = f"{bd['easy']['accuracy']:.3f}" if "easy" in bd else "-"
            med = f"{bd['medium']['accuracy']:.3f}" if "medium" in bd else "-"
            hard = f"{bd['hard']['accuracy']:.3f}" if "hard" in bd else "-"
        print(
            f"| `{run_name}` | `{s['prompt_name']}` | `{s['lora_preset']}` | "
            f"{s['trainable_params']:,} | `{s['loss_type']}` | **{s['best_val_acc']:.5f}** | "
            f"{easy} | {med} | {hard} | {s['training_time_sec']} | {s['gpu_name']} |"
        )


if __name__ == "__main__":
    main()
