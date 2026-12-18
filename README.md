# QLoRA and AdaLoRA benchmark

Reproducible supervised fine-tuning benchmark for Qwen2.5-1.5B and Qwen2.5-3B on Dolly 15K. QLoRA remains the default method; AdaLoRA is selected explicitly with `--method adalora`. Both methods use the same 4-bit NF4 base, double quantization, FP16 compute, target projections, seed, fixed split, training schedule, and evaluation protocol. AdaLoRA uses an initial rank of 12 and a target average rank of 8. The active matrix uses seed 1 per model. Data is CC BY-SA 3.0; see `artifacts/data/ATTRIBUTION.txt` and the dataset card before redistribution.

## Setup

Use Python 3.10–3.13 and a Linux NVIDIA CUDA runtime for training. The package pins its Python dependencies in `pyproject.toml`.

```sh
pip install -r requirements.txt
qlora-bench validate-config
```

For local data preparation, run `qlora-bench prepare-data`. This downloads Dolly and writes the deterministic split indices, category counts, dataset fingerprint, and split hash to `artifacts/data/split_manifest.json`. Each model's own tokenizer is used for tokenization. Prompt and padding labels are `-100`; only response tokens contribute to SFT loss.

## Colab workflow

Clone this repository in Colab, mount Google Drive, and install `requirements.txt`. Set `QLORA_ARTIFACT_DIR` to a directory on the mounted Drive before running a job. The entry script puts the Hugging Face model and dataset cache, split manifest, run logs, Trainer checkpoints, and final adapters under that persistent directory.

```sh
python scripts/colab_entry.py --mode train --method adalora --model Qwen/Qwen2.5-1.5B --seed 1 --run-id pilot-adalora-15b --max-steps 2
python scripts/colab_entry.py --mode evaluate --method adalora --model Qwen/Qwen2.5-1.5B --run-id pilot-adalora-15b --limit 5
```

For a full run, use a new run ID and omit `--max-steps`. Checkpoints are written every 100 optimizer steps and the latest two are retained. Re-running the same training command automatically resumes from the latest valid Trainer checkpoint; an existing run without a checkpoint is never silently restarted. The final adapter is saved separately under `runs/<method>/<run-id>/checkpoint`.

The command-line equivalents are:

```sh
qlora-bench train --method adalora --model Qwen/Qwen2.5-1.5B --seed 1 --run-id adalora-qwen25-15b-seed-1
qlora-bench evaluate --method adalora --model Qwen/Qwen2.5-1.5B --run-id adalora-qwen25-15b-seed-1 --adapter /path/to/checkpoint
```

Runs are method-scoped under `artifacts/runs/<method>/<run-id>`. Use `qlora-bench aggregate` and `qlora-bench report --method adalora` to generate method-specific results under `artifacts/reports/adalora/`. Intermediate AdaLoRA checkpoints retain full initial-rank tensors and save the current rank mask separately so resumed allocation has matching shapes; the final adapter export uses AdaLoRA's pruned rank pattern. Never commit model weights or Trainer checkpoints.

## Reproduction and artifacts

`configs/benchmark.yaml` is the shared benchmark configuration. `configs/prompt_template.txt` holds the single versioned prompt template. Each run writes atomic `metrics.json`, append-only `train_log.jsonl`, the resolved config, checkpoints, and evaluation predictions/metrics. AdaLoRA rank-allocator statistics are stored in each Trainer checkpoint so a resumed run can continue its allocation schedule. The run schema is `schemas/metrics.schema.json`. Report aggregates never overwrite raw run metrics. Missing metrics remain null and appear as missing, not zero.

Measured benchmark results (untuned baselines, pilots, and completed QLoRA seed-1 runs for `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B`) are summarized in [`docs/results.md`](docs/results.md) with full analysis and figures in [`artifacts/reports/report.md`](artifacts/reports/report.md). Heavy LoRA checkpoints and trainer states remain excluded from git via `.gitignore`.
