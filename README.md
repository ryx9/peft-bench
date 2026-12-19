# PEFT-Bench: A Comparative Study of Parameter-Efficient Fine-Tuning Methods for LLMs

Unified, reproducible benchmark comparing five PEFT methods — **LoRA (FP16)**, **QLoRA (4-bit)**, **IA³ (4-bit)**, **AdaLoRA (4-bit)**, and **Prompt Tuning** — on untuned **Qwen2.5-1.5B** and **Qwen2.5-3B** models using Databricks **Dolly-15k** under a shared 80/10/10 split, 3-epoch budget, and greedy held-out evaluation (`n = 1,501`).

## Team & Branch Ownership

| Member | Roll No. | Method (1.5B & 3B) | Package | Branch |
| --- | --- | --- | --- | --- |
| Rizwan Abdullah (`@ryx9`) | BSAI23004 | QLoRA (4-bit) + Base | `src/qlora_bench` | `master` |
| Aurangzeb Imran Ayubi (`@aurangzebmalik`) | BSAI23021 | LoRA (FP16) | `src/lora_bench` | `lora-feat` |
| Emmanuel Ilyas (`@EmmanuelI-lyas`) | BSAI23032 | IA³ (4-bit) | `src/qlora_bench` | `feat/ia3` |
| Umer Siddiqui (`@umer-siddiqui-06`) | BSAI23038 | AdaLoRA (4-bit) | `src/adalora_bench` | `adalora` |
| Syed Agha Ali Shah Kirmani (`@AghaAliShah`) | BSAI23064 | Prompt Tuning | `src/prompt_tuning_bench` | `feat/prompt-tuning` |

## Reports & Presentation

- **ArXiv-style Paper (PDF & LaTeX)**: [`docs/paper/PEFT_Bench_ArXiv_Paper.pdf`](docs/paper/PEFT_Bench_ArXiv_Paper.pdf) · [`docs/paper/main.tex`](docs/paper/main.tex)
- **Presentation Deck (PPTX & PDF)**: [`docs/slides/PEFT_Benchmark_Presentation.pptx`](docs/slides/PEFT_Benchmark_Presentation.pptx) · [`docs/slides/PEFT_Benchmark_Presentation.pdf`](docs/slides/PEFT_Benchmark_Presentation.pdf)
- **Summary & Analysis Reports**: [`docs/PEFT_Benchmark_Summary_Report.pdf`](docs/PEFT_Benchmark_Summary_Report.pdf) · [`docs/PEFT_Benchmark_Analysis_Report.pdf`](docs/PEFT_Benchmark_Analysis_Report.pdf)
- **Unified Registry & Per-Method Artifacts**: `artifacts/registry/`, `artifacts/runs/<method>/`, `artifacts/reports/<method>/`

Data is CC BY-SA 3.0; see `artifacts/data/ATTRIBUTION.txt` and the dataset card before redistribution.

## Setup

Use Python 3.10–3.13, a Linux NVIDIA CUDA runtime for training, and Colab CLI for remote execution. The package pins its Python dependencies in `pyproject.toml`.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[train,report]'
qlora-bench validate-config
```

For local data preparation, run `qlora-bench prepare-data`. This downloads Dolly and writes the deterministic split indices, category counts, dataset fingerprint, and split hash to `artifacts/data/split_manifest.json`. Each model's own tokenizer is used for tokenization. Prompt and padding labels are `-100`; only response tokens contribute to SFT loss.

## Colab workflow

Inspect the installed CLI version and authentication/workflow status with `qlora-bench colab-check --dry-run`. Authentication uses the installed Colab CLI's own `colab sessions` flow. No credentials belong in this repository. The CLI's actual script runner accepts arguments after the script path:

```sh
colab run --gpu T4 scripts/colab_entry.py --mode smoke --model Qwen/Qwen2.5-1.5B --seed 1 --run-id smoke-1
```

The entry point requires `QLORA_REPO_URL` and `QLORA_ARTIFACT_DIR` environment values. The artifact directory must point to durable storage; the script refuses to train without it. It records actual GPU/CUDA/software facts and checks CUDA before model work. Use a storage destination configured in the remote environment; the CLI's `--env` flag is available to pass non-secret location settings. Do not pass access tokens this way.

After the smoke run succeeds and persistent outputs are verified, prepare one distinct run per model/seed. Example local command:

```sh
qlora-bench init-run --model Qwen/Qwen2.5-1.5B --seed 1 --run-id qwen25-15b-s1-attempt1
```

Run IDs are immutable and existing directories are never overwritten. Retries need a new attempt suffix and registry entry. `qlora-bench train --model MODEL --seed SEED --run-id RUN_ID` is available inside a GPU runtime. `qlora-bench evaluate --model MODEL --run-id RUN_ID --adapter PATH` evaluates the held-out split. Use `qlora-bench aggregate` and `qlora-bench report` to create derived outputs. `qlora-bench validate-metrics PATH` validates a run record.

Colab's `run` command creates and releases a fresh VM; it is not a durable job scheduler. Keep records and checkpoints in persistent storage (Google Drive), and verify retrieved `metrics.json`, `eval_metrics.json`, and checkpoints. Disconnected or partial runs remain incomplete until explicitly resumed and finished. The installed CLI version used was `0.8.1`.

## Kaggle IA3 notebook

Open [`notebooks/ia3_kaggle.ipynb`](notebooks/ia3_kaggle.ipynb) in Kaggle with GPU and Internet enabled. The notebook runs the repository CLI against the fixed split, starting with the required two-step training and five-example evaluation pilot. Push the IA3 code to a GitHub branch first, then set `REPO_REF` in the notebook to that branch; Kaggle cannot read uncommitted local changes. After the pilot succeeds, enable full runs. Run one model per Kaggle session, then download `/kaggle/working/ia3-artifacts/ia3-results.zip` before the session ends.

## Reproduction and artifacts

`configs/benchmark.yaml` is the shared benchmark configuration. `configs/prompt_template.txt` holds the single versioned prompt template. Each run writes atomic `metrics.json`, append-only `train_log.jsonl`, a config, checkpoint, and evaluation predictions/metrics. The run schema is `schemas/metrics.schema.json`. Report aggregates never overwrite raw run metrics. Missing metrics remain null and appear as missing, not zero.

Measured QLoRA results (untuned baselines, pilots, and completed seed-1 runs for `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B`) are summarized in [`docs/results.md`](docs/results.md) with full analysis and figures in [`artifacts/reports/report.md`](artifacts/reports/report.md). The separate IA3 pilot and full benchmark runs are stored in [`artifacts/runs/ia3`](artifacts/runs/ia3) and summarized in [`artifacts/reports/ia3/report.md`](artifacts/reports/ia3/report.md); the combined registry includes both methods. Heavy adapter checkpoints and Trainer states remain excluded from git via `.gitignore`.
