"""Bundle our src/ codebase into a self-contained dual-GPU Kaggle T4 x2 training kernel.

Each Kaggle T4 x2 kernel has 2x Tesla T4 GPUs (cuda:0 and cuda:1), so a single kernel
can execute TWO independent experiments concurrently in isolated subprocesses (CUDA_VISIBLE_DEVICES=0
and CUDA_VISIBLE_DEVICES=1), writing all checkpoints, metrics, plots, and submissions under
/kaggle/working/artifacts/<run_name>/!
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List

SRC_FILES = [
    "src/__init__.py",
    "src/parser.py",
    "src/prompts.py",
    "src/lora_configs.py",
    "src/infer.py",
    "src/train_grpo.py",
]


def build_dual_gpu_kernel(
    slug: str,
    gpu0_cmd: List[str],
    gpu1_cmd: List[str] | None = None,
    out_root: str = "kernels",
    owner: str = "moawadalla",
) -> Path:
    kdir = Path(out_root) / slug
    kdir.mkdir(parents=True, exist_ok=True)

    # Encode exact src/ files so the Kaggle script unpacks identical code from this repo
    encoded_files: Dict[str, str] = {}
    for rel in SRC_FILES:
        p = Path(rel)
        if p.exists():
            encoded_files[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
        elif rel.endswith("__init__.py"):
            encoded_files[rel] = ""

    script_name = slug.replace("-", "_") + ".py"
    script_body = f'''"""Auto-generated dual-GPU Kaggle T4 x2 runner for {slug}."""
from __future__ import annotations

import base64
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EMBEDDED_FILES = {json.dumps(encoded_files, indent=2)}

GPU0_ARGS = {json.dumps(gpu0_cmd, indent=2)}
GPU1_ARGS = {json.dumps(gpu1_cmd, indent=2)}


def unpack_repo(workdir: Path) -> None:
    for rel, b64 in EMBEDDED_FILES.items():
        dst = workdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(base64.b64decode(b64) if b64 else b"")


def find_data_dir() -> Path:
    hits = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if hits:
        return Path(hits[0]).parent
    if Path("data/train.csv").exists():
        return Path("data")
    raise FileNotFoundError("Could not locate train.csv")


def precache_model() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    t0 = time.time()
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16)
    print(f"[runner] Pre-cached Qwen/Qwen2.5-0.5B-Instruct in {{time.time()-t0:.1f}}s", flush=True)


def launch(gpu_id: int, extra_args: list[str], data_dir: Path, workdir: Path, log_path: Path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        sys.executable,
        str(workdir / "src/train_grpo.py"),
        "--train_csv", str(data_dir / "train.csv"),
        "--val_csv", str(data_dir / "validation.csv"),
        "--test_csv", str(data_dir / "test.csv"),
        "--sample_submission", str(data_dir / "sample_submission.csv"),
        *extra_args,
    ]
    print(f"[runner] GPU {{gpu_id}} CMD: {{' '.join(cmd)}}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, cwd=str(workdir), stdout=log_f, stderr=subprocess.STDOUT)
    return proc, log_f


def main() -> None:
    workdir = Path("/kaggle/working/project2")
    workdir.mkdir(parents=True, exist_ok=True)
    unpack_repo(workdir)
    data_dir = find_data_dir()
    print(f"[runner] data_dir={{data_dir}}", flush=True)
    precache_model()

    procs = []
    p0, f0 = launch(0, GPU0_ARGS, data_dir, workdir, Path("/kaggle/working/gpu0.log"))
    procs.append((0, p0, f0, Path("/kaggle/working/gpu0.log")))

    if GPU1_ARGS is not None:
        p1, f1 = launch(1, GPU1_ARGS, data_dir, workdir, Path("/kaggle/working/gpu1.log"))
        procs.append((1, p1, f1, Path("/kaggle/working/gpu1.log")))

    # Stream periodic progress while both run
    start_t = time.time()
    while any(p.poll() is None for _, p, _, _ in procs):
        time.sleep(30)
        elapsed = int(time.time() - start_t)
        statuses = []
        for gid, p, _, lp in procs:
            st = "running" if p.poll() is None else f"rc={{p.returncode}}"
            tail = ""
            if lp.exists():
                lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = lines[-1] if lines else ""
            statuses.append(f"GPU{{gid}}({{st}}): {{tail}}")
        print(f"[{{elapsed}}s] " + " | ".join(statuses), flush=True)

    failed = False
    for gid, p, f, lp in procs:
        f.close()
        print(f"\\n========== GPU {{gid}} LOG (rc={{p.returncode}}) ==========", flush=True)
        print(lp.read_text(encoding="utf-8", errors="ignore")[-8000:], flush=True)
        if p.returncode != 0:
            failed = True

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''
    (kdir / script_name).write_text(script_body, encoding="utf-8")

    meta = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": script_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": [],
        "kernel_sources": [],
        "competition_sources": ["nyu-dl-f26-project-2"],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return kdir
