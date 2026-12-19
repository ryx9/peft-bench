# Prompt Tuning benchmark

Reproducible Prompt Tuning (Lester et al., 2021) SFT benchmark for Qwen2.5-1.5B and Qwen2.5-3B on Dolly 15K. A frozen base model (4-bit NF4 by default) is adapted by learning 20 virtual-token embeddings (about 31k trainable parameters for 1.5B and 41k for 3B). The experiment uses seed 1 per model (narrowed from 3 seeds per model by project owner directive) and a fixed 80/10/10 split. Data is CC BY-SA 3.0; see `artifacts/data/ATTRIBUTION.txt` and the dataset card before redistribution.

All settings live in `configs/benchmark.yaml` (`prompt_tuning:` block):

| Setting | Value |
|---|---|
| Virtual tokens | 20, added on top of the 512-token text budget |
| Initialization | `text` (instruction-style sentence); `random` is also supported |
| Base precision | 4-bit NF4 (`bits: 4`, same as the untuned baselines); `bits: null` = FP16 |
| Optimizer / LR | `adamw_torch`, `0.03` (soft prompts need a far larger LR than LoRA) |
| Training | 3 epochs, microbatch 1, accumulation 16 (effective batch 16), gradient checkpointing |
| Evaluation | greedy decoding, batch 1, 128 new tokens, all 1,501 test examples |

## Setup

Use Python 3.10-3.13 and a Linux NVIDIA CUDA runtime for training. Dependencies are pinned in `pyproject.toml`.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[train,report]'
pt-bench validate-config
```

`pt-bench prepare-data` downloads Dolly and writes the deterministic split to `artifacts/data/split_manifest.json`. The committed manifest must be reused, never regenerated. Each model's own tokenizer is used; prompt and padding labels are `-100`, so only response tokens contribute to the loss.

## Running (Kaggle, GPU T4 x2, Internet on)

Put the repo in the notebook (upload it as a dataset or clone it) and run from the repo folder:

```sh
python scripts/kaggle_entry.py --step install
python scripts/kaggle_entry.py --step pilot --model Qwen/Qwen2.5-1.5B --gpu 0     # 2-step train + 5-example eval + validate
python scripts/kaggle_entry.py --step full  --model Qwen/Qwen2.5-1.5B --gpu 0     # 3 epochs + full 1,501-example eval
python scripts/kaggle_entry.py --step full  --model Qwen/Qwen2.5-3B   --gpu 1     # can run at the same time on the second T4
```

Each job is pinned to one GPU so memory and speed figures stay comparable. Use `--step train --resume` to continue an interrupted training run. Copy the lightweight outputs from `/kaggle/working/artifacts/runs/prompt_tuning/<run-id>/` into `artifacts/runs/prompt_tuning/` (never the `trainer/` folder). `scripts/colab_entry.py` is the equivalent entry point for Colab.

The same steps can be run directly, for example:

```sh
pt-bench train --model Qwen/Qwen2.5-1.5B --seed 1 --run-id qwen25-15b-prompt-tuning-seed-1
pt-bench evaluate --model Qwen/Qwen2.5-1.5B --run-id qwen25-15b-prompt-tuning-seed-1 --adapter artifacts/runs/prompt_tuning/qwen25-15b-prompt-tuning-seed-1/checkpoint
pt-bench validate-metrics artifacts/runs/prompt_tuning/qwen25-15b-prompt-tuning-seed-1/metrics.json
pt-bench report
```

Run IDs are immutable and existing directories are never overwritten; retries need a new run ID. Untuned baselines (`artifacts/runs/base/`) are evaluated with `pt-bench evaluate --method base`.

## Reproduction and artifacts

`configs/prompt_template.txt` holds the single versioned prompt template. Each run writes atomic `metrics.json`, append-only `train_log.jsonl`, a config, the soft-prompt checkpoint (`adapter_model.safetensors`, well under 1 MB), and evaluation predictions and metrics. The run schema is `schemas/metrics.schema.json`. Missing metrics stay null and appear as missing, not zero. Checkpoints and trainer state are excluded from git via `.gitignore`.

Results are summarized in [`docs/results.md`](docs/results.md); methodology is in [`docs/methodology.md`](docs/methodology.md).
