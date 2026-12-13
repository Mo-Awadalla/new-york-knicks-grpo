# Arithmetic reasoning with LoRA and GRPO

NYU Deep Learning Fall 2026, Project 2, competition `nyu-dl-f26-project-2`.
The New York Knicks, Kaggle team 17513360. Mohamed Awadalla.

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
adapters/                 the main and adaptive LoRA checkpoints
submissions/              selected Kaggle submissions
report/                   LaTeX source, PDF, training curve
```

## Environment

Use Python 3.12 with the packages in `requirements.txt`. We trained on Kaggle
Tesla T4 GPUs and ran the adaptive rounds and diagnostics on an Apple M1 Pro.
`src/infer.py` selects CUDA, MPS or CPU in that order. Use batch size 64 for
the recorded runs. Different devices can change the result of a close token
decision.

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
  --adapter_path adapters/adaptive_round4 \
  --prompt_name chat_3shot_split \
  --max_new_tokens 128 \
  --batch_size 64 \
  --output_submission submission.csv \
  --sample_submission data/sample_submission.csv
python scripts/verify_submission.py submission.csv
cmp submission.csv submissions/59623779_adaptive_round4.csv
```

The CSV should have 600 predictions in the supplied order and zero missing
answers. `cmp` prints nothing for identical files. For submission `59571239`,
change the adapter to `adapters/exp2_qv_r8_3shot` and compare against
`submissions/59571239_exp2_qv_r8_3shot.csv`. Both use `chat_3shot_split`,
the default prompt.

To print validation accuracy by difficulty, run the following command. Omit
`--adapter_path` and its value for the frozen model. Use `--prompt_name plain`
for the plain prompt.

```
python -m src.infer --input_csv data/validation.csv \
  --adapter_path adapters/adaptive_round4 --batch_size 64 \
  --prompt_name chat_3shot_split --output_json artifacts/round4_validation.json
```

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

This run took 7,059 seconds on one T4. A canonical answer has a single `FINAL:`
marker and a valid last line. A correct canonical answer of length `L` tokens
earns `1 + 0.05 * (1 - L/96)`. Other correct answers earn 0.95. Wrong answers
earn 0.1 if canonical and zero otherwise. The training script writes the
reward plot, split hashes, metrics and checkpoints under `--out_dir`.

For the controlled reward comparison, change `--reward_mode` to
`trace_verified` and use a fresh output directory. For the controlled LoRA
comparison, keep the original reward and change only `--lora_preset` to
`all7_attn4_mlp1` in another fresh directory.

Kernel sources in `kernels/` contain the exact commands for the other reported
runs, including the 964,608-parameter all-layer adapter and the two supervised
warm-start arms.

## Adaptive continuation

`scripts/run_adaptive_grpo.py` runs scan, train, and gate rounds from the
adapter directory given by `--parent` and writes its artifacts to `--out`:

```
python -m scripts.run_adaptive_grpo --out artifacts/adaptive_rounds \
  --parent artifacts/exp2_qv_r8_3shot --rounds 4
```

Rounds are kept only if greedy validation gains no new error and the sampled
panels do not lose accuracy, consistency, or length control. Rounds 1 and 4 were
kept, rounds 2 and 3 were rolled back, and the result was 299 of 300 validation.

## Results

Each difficulty column gives the percentage correct on 100 questions. The
validation and public columns count correct answers. The starter run uses the
competition's published settings in our own implementation.

| Run | Parameters | Easy | Medium | Hard | Validation | Public |
|---|---:|---:|---:|---:|---:|---:|
| Frozen, plain | 0 | 78 | 34 | 2 | 114/300 | n/a |
| Frozen, three-shot | 0 | 92 | 99 | 61 | 252/300 | n/a |
| Frozen, four-shot | 0 | 100 | 98 | 69 | 267/300 | n/a |
| Starter GRPO, plain | 540,672 | 99 | 50 | 5 | 154/300 | n/a |
| Dr. GRPO, three-shot | 540,672 | 100 | 100 | 98 | 298/300 | 177/180 |
| Adaptive round 4 | 540,672 | 100 | 100 | 99 | 299/300 | 177/180 |
| All seven projections, three-shot | 964,608 | 100 | 100 | 99 | 299/300 | 176/180 |
| All seven projections, four-shot | 964,608 | 100 | 100 | 98 | 298/300 | 177/180 |
| Attention rank 4, MLP rank 1 | 955,392 | 100 | 100 | 98 | 298/300 | 175/180 |
| Trace reward | 540,672 | 100 | 100 | 96 | 296/300 | n/a |
| One epoch of SFT | 540,672 | 100 | 65 | 10 | 175/300 | n/a |
| One epoch of SFT then GRPO | 540,672 | 98 | 68 | 7 | 173/300 | n/a |
| Three epochs of SFT | 540,672 | 100 | 70 | 17 | 187/300 | n/a |
| Three epochs of SFT then GRPO | 540,672 | 99 | 75 | 15 | 189/300 | n/a |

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
| `submissions/59827756_pair_0328_0521.csv` | 59827756 | 0.98333 |
| `submissions/59828001_append_0521.csv` | 59828001 | 0.98333 |

We reproduced `59571239` and `59623779` byte for byte against the original
Kaggle downloads. For `59827756` and `59828001`, use the same round-4
inference command with `--prompt_name pair_0328_0521` or
`--prompt_name append_0521`, respectively. Both scored 100/100 easy,
100/100 medium and 99/100 hard. They changed five and six predictions
relative to `59623779`. Neither improved the public score.

The four-shot CSV `59660020` is a comparison run. Its training command and
`chat_4shot_clean` prompt are in the exp4 kernel. The two packaged adapters
are for the other four files. We did not include the CSVs for `59603890`
and `59672200`, which scored 0.97777 and 0.97222.

## Diagnostics

Run the diagnostics with the packaged checkpoint. The script samples eight
completions per training question and records errors by expression family.
The `orders` and `prefill` phases use separate offline probes. They do not
supply training examples or test predictions.

```
python -m scripts.diagnose_adaptive_grpo --out artifacts/diagnostics \
  --adapter adapters/adaptive_round4 --phase all
python -m scripts.screen_prompts --scan artifacts/diagnostics/sweep.json \
  --out artifacts/prompt_comparison
```

The prompt comparison uses 50 validation questions and the training questions
with at least one sampled error in the multiply-subtract family. It ranks fixed
templates by validation count, training count and the number of correct
answers with consistent work. It runs the top four eligible alternatives on
all 300 validation rows. It never reads the test split.

For the two continuation experiments, first train the main and adaptive runs
above. Use the retained checkpoint from `artifacts/adaptive_rounds/result.json`.
These paired experiments require the recorded baseline of 299 correct and the
same panel sizes. Sampling on other hardware can change the panels.

```
retained=$(python -c 'import json; print(json.load(open("artifacts/adaptive_rounds/result.json"))["retained_adapter"])')
python -m src.infer --input_csv data/validation.csv --batch_size 64 \
  --adapter_path "$retained" --output_json artifacts/adaptive_rounds/retained_replay.json
python -m scripts.run_grounded_continuation --parent artifacts/exp2_qv_r8_3shot \
  --run artifacts/adaptive_rounds --scan artifacts/diagnostics/sweep.json \
  --out artifacts/grounded
python -m scripts.test_step_credit --control artifacts/grounded --out artifacts/step_credit
```

The SFT kernel under `kernels/knicks-p2-sft-warmstart-001/` records the
training exclusions and both supervised and post-GRPO evaluations. For the
separate local SFT experiment, pass `--control artifacts/grounded` to
`python -m scripts.run_sft_only` with a new `--out` directory.

## Report

[Read the report](report/project2_report.pdf) or build the LaTeX source with
`tectonic report/project2_report.tex`. We used OpenAI Codex for implementation,
analysis and report preparation. Only the adapted Qwen model generated test
predictions. See the [competition rules](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/rules).
