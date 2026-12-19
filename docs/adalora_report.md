# AdaLoRA implementation and training report

## Scope and implementation

This branch runs AdaLoRA only. The base model is frozen and loaded in 4-bit NF4 with double quantization and FP16 compute to fit the target models on a Colab GPU; the adapter method is PEFT AdaLoRA. No alternate adapter method is selectable.

| File | Responsibility |
|---|---|
| `configs/benchmark.yaml` | Dataset, model IDs, AdaLoRA rank schedule, shared training controls, and evaluation settings. |
| `src/adalora_bench/config.py` | Validates the benchmark settings and batch-size relationship. |
| `src/adalora_bench/model.py` | Loads the quantized base, attaches `AdaLoraConfig`, supplies the full planned optimizer-step count, and verifies that only adapter weights are trainable. |
| `src/adalora_bench/train.py` | Loads and tokenizes Dolly, masks prompt/padding loss, trains with the configured schedule, updates AdaLoRA allocation after optimizer steps, and saves resumable checkpoints. |
| `src/adalora_bench/evaluate.py` | Loads the adapter and evaluates held-out examples with greedy generation, BERTScore, ROUGE, response-only loss, and inference timing. |
| `src/adalora_bench/reporting.py` | Validates run metrics and writes aggregate JSON/CSV, plots, and a Markdown benchmark report. |
| `scripts/colab_entry.py` | Enforces persistent artifact storage, caches model weights on local Colab disk and dataset data/run outputs on Drive, prepares the dataset if needed, and automatically resumes a complete checkpoint. |

AdaLoRA starts at rank 12 and targets an average rank of 8 on `q_proj`, `k_proj`, `v_proj`, and `o_proj`. Its allocation settings are `beta1=0.85`, `beta2=0.85`, `tinit=200`, `tfinal=1000`, and `deltaT=10`. The full training schedule is three epochs, microbatch 1, gradient accumulation 16, learning rate `2e-4`, paged AdamW 8-bit, and sequence length 512. The checked-in split gives 2,253 planned optimizer steps. A two-step pilot still passes this full schedule to AdaLoRA; it verifies wiring, not meaningful rank pruning.

At each save point the Trainer stores the adapter, optimizer, scheduler, RNG, and Trainer state. AdaLoRA additionally saves its importance/uncertainty state and current rank mask. Incomplete or incompatible checkpoints are not treated as resumable. Intermediate checkpoints preserve full-rank tensor shapes; the final adapter export uses the allocated rank pattern.

## Colab setup

1. In a Colab notebook, mount Drive:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

2. Clone the `adalora` branch and install the pinned project requirements:

   ```sh
   git clone --branch adalora --single-branch https://github.com/ryx9/peft-bench.git
   cd peft-bench
   pip install -r requirements.txt
   ```

3. Point benchmark artifacts at persistent Drive storage:

   ```python
   import os
   os.environ['ADALORA_ARTIFACT_DIR'] = '/content/drive/MyDrive/adalora-bench'
   ```

The launcher creates that directory if necessary. On the first run, it downloads and prepares `databricks/databricks-dolly-15k`, then stores the fixed split manifest under Drive. It requires a CUDA GPU and refuses to train with an unset artifact directory.

The launcher keeps large Hugging Face model weights in `/content/adalora-hf-cache` on Colab's local disk, while the prepared dataset cache and all benchmark artifacts remain on Drive. This avoids repeatedly reading/writing large model files through Drive's mounted filesystem. A fresh Colab runtime will need to download the model weights again; the final adapter and resumable training checkpoints remain on Drive. Set `ADALORA_HF_HUB_CACHE` before launching only if a different local cache path is needed.

## Smoke test, pilot, and full runs

Run these commands from the cloned repository. A smoke check prepares data and verifies loading the model and adapter configuration:

```sh
python scripts/colab_entry.py --mode smoke --model Qwen/Qwen2.5-1.5B --run-id smoke-15b
```

Train a short pilot and evaluate five held-out examples before a full run:

```sh
python scripts/colab_entry.py --mode train --model Qwen/Qwen2.5-1.5B --seed 1 --run-id pilot-15b --max-steps 2
python scripts/colab_entry.py --mode evaluate --model Qwen/Qwen2.5-1.5B --run-id pilot-15b --limit 5
```

For the full three-epoch benchmark, use a new run ID and omit `--max-steps`. Run each model as a separate job:

```sh
python scripts/colab_entry.py --mode train --model Qwen/Qwen2.5-1.5B --seed 1 --run-id qwen25-15b-adalora-seed-1
python scripts/colab_entry.py --mode evaluate --model Qwen/Qwen2.5-1.5B --run-id qwen25-15b-adalora-seed-1

python scripts/colab_entry.py --mode train --model Qwen/Qwen2.5-3B --seed 1 --run-id qwen25-3b-adalora-seed-1
python scripts/colab_entry.py --mode evaluate --model Qwen/Qwen2.5-3B --run-id qwen25-3b-adalora-seed-1
```

Training checkpoints are written every 100 optimizer steps and the latest two are retained. If the Colab runtime disconnects, mount Drive again and rerun the same training command with the same run ID; the launcher finds the newest complete checkpoint and resumes it. It fails instead of silently restarting a run when no valid checkpoint exists. Keep the Drive artifact directory and its checkpoints intact until training and evaluation finish.

The full schedule is 2,253 optimizer steps per model. AdaLoRA runtime has not yet been measured on Colab, so no wall-clock estimate is presented as a result. Use pilot throughput to plan the session, keep Drive mounted, and rely on periodic checkpoints rather than assuming a session will last for an entire run.

## Metrics and reports

The evaluator writes per-run metrics and predictions beside each run under `<ADALORA_ARTIFACT_DIR>/runs/adalora/<run-id>/`. It reports BERTScore, ROUGE-1/2/L, response-only loss/perplexity, training and inference timing, trainable parameter counts, adapter size, and peak GPU memory when those values are available.

Validate a run and generate the aggregate report from Drive artifacts:

```sh
adalora-bench validate-metrics /content/drive/MyDrive/adalora-bench/runs/adalora/qwen25-15b-adalora-seed-1/metrics.json
adalora-bench validate-metrics /content/drive/MyDrive/adalora-bench/runs/adalora/qwen25-3b-adalora-seed-1/metrics.json
adalora-bench report --runs /content/drive/MyDrive/adalora-bench/runs --registry /content/drive/MyDrive/adalora-bench/registry --reports /content/drive/MyDrive/adalora-bench/reports/adalora --include-run-id qwen25-15b-adalora-seed-1 --include-run-id qwen25-3b-adalora-seed-1
```

Repeat `--include-run-id` for each benchmark run to exclude pilot and retry runs from the report. Baseline evaluations, if present, remain available for comparison.

Metric conclusions are intentionally pending until actual AdaLoRA runs and evaluations have completed. See [results status](results.md) and [the methodology](methodology.md).
