# Arithmetic reasoning with LoRA and GRPO

NYU Deep Learning Fall 2026, Project 2, competition `nyu-dl-f26-project-2`.
Team New York Knicks, Kaggle team id 17513360.

Best public score: **0.98333**, which is 177 of 180 public questions.
Validation accuracy of the selected adapters: 298 to 299 of 300.
The private score is not visible during the competition.

## Constraints

The base model is `Qwen/Qwen2.5-0.5B-Instruct`, frozen. Only LoRA parameters
train, at most 1,000,000 of them. Training uses `train.csv` only. Inference is
one greedy completion per question with at most 128 new tokens, one fixed
prompt, and one fixed parser. No calculator, solver, reranker, or ensemble runs
at inference.

## Layout

```
src/                      parser, prompts, LoRA presets, trainer, inference
scripts/                  kernel builder, adaptive rounds, diagnostics, audits
kernels/                  Kaggle kernel sources used for the reported runs
adapters/                 the two scored LoRA adapters
submissions/              submitted CSVs, one per scored Kaggle reference
report/                   LaTeX source, PDF, training curve
```

## Environment

Python 3.12 with the packages in `requirements.txt`. Training ran on Kaggle
Tesla T4 GPUs. Diagnostics ran on an Apple M1 Pro through MPS. Both use the same
code; `src/infer.py` selects the device automatically.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download the competition files with the Kaggle CLI into `data/`:

```
kaggle competitions download -c nyu-dl-f26-project-2 -p data
cd data && unzip nyu-dl-f26-project-2.zip && cd ..
```

The repository does not redistribute the competition data.

## Reproduce the submitted predictions

```
python -m src.infer \
  --input_csv data/test.csv \
  --adapter_path adapters/exp2_qv_r8_3shot \
  --prompt_name chat_3shot_split \
  --max_new_tokens 128 \
  --batch_size 64 \
  --output_submission submission.csv \
  --sample_submission data/sample_submission.csv
```

`--prompt_name` must be passed. The argparse default still names a template that
no longer exists, and the run stops at startup if the flag is omitted.

The expected output is 600 rows with a parse rate of 1.0 and no truncation.
Regenerating the submitted file from this adapter produced all 600 answers
identical to `submissions/59571239_exp2_qv_r8_3shot.csv`.

## Train the main adapter

```
python src/train_grpo.py \
  --train_csv data/train.csv --val_csv data/validation.csv \
  --test_csv data/test.csv --sample_submission data/sample_submission.csv \
  --out_dir artifacts/exp2_qv_r8_3shot \
  --lora_preset starter_qv_r8 --prompt_name chat_3shot_split \
  --loss_type dr_grpo --reward_mode concise_bonus \
  --group_size 8 --prompts_per_step 8 --micro_batch_size 16 --num_iterations 2 \
  --max_completion_tokens 96 --eval_max_new_tokens 128 --temperature 0.8 \
  --kl_beta 0.01 --clip_low 0.2 --clip_high 0.28 \
  --lr 5e-5 --epochs 2 --hard_weight 1.35 \
  --eval_every 40 --eval_batch_size 64 --gen_batch_size 64 \
  --seed 42 --run_test_submission
```

This run took 7,059 seconds on one T4. The seed is 42, the group size is 8, and
the reward is 1.0 for a correct final answer, 0.1 for a formatted wrong answer,
and 0.0 otherwise, plus 0.05 for a concise canonical trace.

Kernel sources in `kernels/` contain the exact commands for the other reported
runs, including the 964,608-parameter all-layer adapter and the two supervised
warm-start arms.

## Adaptive continuation

`scripts/run_adaptive_grpo.py` runs scan, train, and gate rounds from a fixed
parent adapter. It reads the parent path from
`artifacts/exp2_ablations/artifacts/ablation_qv_r8_3shot/adapter_best` and writes
its own artifacts directory:

```
python -m scripts.run_adaptive_grpo --out artifacts/adaptive_rounds --rounds 4
```

Rounds are kept only if greedy validation gains no new error and the sampled
panels do not lose accuracy, consistency, or length control. Rounds 1 and 4 were
kept, rounds 2 and 3 were rolled back, and the result was 299 of 300 validation.

## Results

| Run | Adapter | Parameters | Validation | Public |
|---|---|---:|---:|---:|
| Frozen base, plain prompt | none | 0 | 114/300 | n/a |
| Frozen base, three-shot | none | 0 | 252/300 | n/a |
| Starter configuration, reproduced, plain prompt | q/v r8 | 540,672 | 154/300 | n/a |
| Dr. GRPO, three-shot | q/v r8 | 540,672 | 298/300 | 177/180 |
| Adaptive continuation | q/v r8 | 540,672 | 299/300 | 177/180 |
| All-seven, three-shot | all7 | 964,608 | 299/300 | 176/180 |
| All-seven, four-shot | all7 | 964,608 | 298/300 | 177/180 |
| Attention rank 4, MLP rank 1 | all7 | 955,392 | 298/300 | 175/180 |
| Trace-verified reward | q/v r8 | 540,672 | 296/300 | not submitted |
| Supervised warm start, one epoch | q/v r8 | 540,672 | 173/300 after GRPO | not submitted |
| Supervised warm start, three epochs | q/v r8 | 540,672 | 189/300 after GRPO | not submitted |

The two supervised rows report post-GRPO accuracy. Their supervised-only scores
were 175 and 187 of 300, with a mean completion of 6.6 tokens.

## Adapters

| Directory | Parameters | LoRA | SHA-256 of `adapter_model.safetensors` |
|---|---:|---|---|
| `adapters/exp2_qv_r8_3shot` | 540,672 | rank 8, alpha 16, `q_proj` and `v_proj` | `b59e07790e956bad6d1da105156a9bf1846948ed877c32767a3d2597c4b70a32` |
| `adapters/adaptive_round4` | 540,672 | rank 8, alpha 16, `q_proj` and `v_proj` | `d01279d31f59d4733c9cf58372a9735bcf465089e1c347c9ce20939bc0ff47e7` |

Both load on top of the public base model. The tokenizer loads from the base
model, so no tokenizer files are stored here.

## Submissions

| File | Kaggle reference | Public score |
|---|---|---:|
| `submissions/59571239_exp2_qv_r8_3shot.csv` | 59571239 | 0.98333 |
| `submissions/59623779_adaptive_round4.csv` | 59623779 | 0.98333 |
| `submissions/59660020_exp4_all7_4shot.csv` | 59660020 | 0.98333 |

Two scored files were not kept in the repository. Reference 59603890 scored
0.97777 and reference 59672200 scored 0.97222.

## Diagnostics

`scripts/diagnose_adaptive_grpo.py` reproduces the error analysis:

```
python -m scripts.diagnose_adaptive_grpo --out artifacts/diagnostics --phase sweep
```

It samples eight completions per training question, classifies the first false
equation, and writes the per-family table and the row identifiers. The order
panel and the prefill experiment are separate phases of the same script. These
runs are diagnostics only. They use no generated training data and produce no
competition predictions.

## Report

`report/project2_report.pdf` is the submitted write-up, 7 pages. It covers the
method, every scored run, the controlled variations, the error analysis, and the
reproduction steps.
