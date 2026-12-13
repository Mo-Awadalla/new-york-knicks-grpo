#!/bin/bash
#SBATCH --job-name=nyu-dl-p2-grpo
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# NYU Cloud Bursting Open OnDemand batch job (cs_gy_6923-2026fa).
# Submit from a CPU-only Jupyter terminal:
#   mkdir -p logs && sbatch scripts/submit_nyu_hpc.sbatch
# To warm-start from a saved adapter, pass RESUME_ADAPTER=/path/to/adapter explicitly.

set -euo pipefail
mkdir -p logs

echo "Host: $(hostname) | Date: $(date)"
nvidia-smi || true

OUT_DIR="${OUT_DIR:-artifacts/hpc_drgrpo_all7}"
RESUME_ARGS=()
if [ -n "${RESUME_ADAPTER:-}" ]; then
    echo "Warm-starting from ${RESUME_ADAPTER}"
    RESUME_ARGS=(--resume_adapter "${RESUME_ADAPTER}")
fi

python3 src/train_grpo.py \
    --train_csv data/train.csv \
    --val_csv data/validation.csv \
    --test_csv data/test.csv \
    --sample_submission data/sample_submission.csv \
    --out_dir "${OUT_DIR}" \
    --lora_preset "${LORA_PRESET:-all7_attn1_mlp2}" \
    --prompt_name "${PROMPT_NAME:-chat_3shot_split}" \
    --loss_type "${LOSS_TYPE:-dr_grpo}" \
    --reward_mode "${REWARD_MODE:-concise_bonus}" \
    --group_size "${GROUP_SIZE:-8}" \
    --prompts_per_step "${PROMPTS_PER_STEP:-8}" \
    --micro_batch_size "${MICRO_BATCH_SIZE:-16}" \
    --num_iterations "${NUM_ITERATIONS:-2}" \
    --max_completion_tokens "${MAX_COMP_TOKENS:-96}" \
    --temperature "${TEMPERATURE:-0.8}" \
    --kl_beta "${KL_BETA:-0.01}" \
    --lr "${LR:-5e-5}" \
    --epochs "${EPOCHS:-3}" \
    --eval_every "${EVAL_EVERY:-50}" \
    --seed "${SEED:-42}" \
    --run_test_submission \
    "${RESUME_ARGS[@]}"
