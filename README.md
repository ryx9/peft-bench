# AdaLoRA fine-tuning benchmark

Reproducible supervised fine-tuning of Qwen2.5-1.5B and Qwen2.5-3B on `databricks/databricks-dolly-15k`. This branch implements AdaLoRA only. The frozen base uses 4-bit NF4 with double quantization and FP16 compute; AdaLoRA starts at rank 12 and targets an average rank of 8. Both models use the same fixed data split, prompt format, training schedule, and evaluation protocol. Dataset license is CC BY-SA 3.0; see [dataset attribution](artifacts/data/ATTRIBUTION.txt).

## Install and prepare data

Use Python 3.10–3.13 and a Linux NVIDIA CUDA runtime for training.

```sh
pip install -r requirements.txt
adalora-bench validate-config
adalora-bench prepare-data
```

Data preparation downloads Dolly and writes the deterministic 80/10/10 split manifest to `artifacts/data/split_manifest.json`. Training uses response-only loss: prompt and padding labels are masked with `-100`.

## Google Colab

Mount Google Drive, clone this branch, install `requirements.txt`, and set `ADALORA_ARTIFACT_DIR` to a directory on Drive. The launcher stores the dataset cache, split manifest, run logs, resumable Trainer checkpoints, and final adapters there. Large model weights are cached on Colab's local disk to avoid corruption on Drive-mounted model caches; they must be downloaded again after a fresh runtime starts.

```sh
python scripts/colab_entry.py --mode smoke --model Qwen/Qwen2.5-1.5B --run-id smoke-15b
python scripts/colab_entry.py --mode train --model Qwen/Qwen2.5-1.5B --seed 1 --run-id pilot-15b --max-steps 2
python scripts/colab_entry.py --mode evaluate --model Qwen/Qwen2.5-1.5B --run-id pilot-15b --limit 5
```

After the pilot works, use a new run ID and omit `--max-steps` for the full three-epoch run. Repeat with `Qwen/Qwen2.5-3B` and a distinct run ID. Checkpoints are saved every 100 optimizer steps; rerunning the same command resumes from the latest complete checkpoint. The launcher refuses to restart an existing run without a valid checkpoint.

For code details, the complete training checklist, and report-generation steps, see the [AdaLoRA implementation and training report](docs/adalora_report.md). Generated run data is method-scoped under `artifacts/runs/adalora/`; generated metric reports belong under `artifacts/reports/adalora/`. Never commit model weights or Trainer checkpoints.

## Results

No AdaLoRA training results are included yet. After completing runs, generate the metrics report with:

```sh
adalora-bench report --reports artifacts/reports/adalora
```

See [current results status](docs/results.md) and [benchmark methodology](docs/methodology.md).
