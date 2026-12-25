# PEFT-Bench: A Comparative Study of Parameter-Efficient Fine-Tuning Methods for LLMs

A single, streamlined benchmark comparing five PEFT methods — **LoRA (FP16)**, **QLoRA (4-bit)**, **IA³ (4-bit)**, **AdaLoRA (4-bit)**, and **Prompt Tuning (4-bit)** — on untuned **Qwen2.5-1.5B** and **Qwen2.5-3B** models using Databricks **Dolly-15k** under a fixed 80/10/10 split (`12,009 / 1,501 / 1,501`), 3-epoch training budget, and greedy held-out evaluation (`n = 1,501`).

## Repository Structure

```text
peft-bench/
├── configs/
│   ├── benchmark.yaml          # Unified configuration for all 5 PEFT methods, models, and seeds
│   └── prompt_template.txt     # Shared Alpaca instruction prompt template
├── schemas/
│   └── metrics.schema.json     # JSON Schema validating all run metrics
├── src/peft_bench/             # Single unified implementation & CLI
│   ├── cli.py                  # `peft-bench` CLI (runs all methods by default, or any subset)
│   ├── config.py               # Unified YAML config loader & validator
│   ├── methods.py              # Method registry, aliases, and CLI selector parsing
│   ├── data.py                 # Deterministic Dolly-15k 80/10/10 split & manifest
│   ├── formatting.py           # Prompt formatting & response-only loss masking (-100)
│   ├── model.py                # Unified model, quantization, and PEFT adapter loader
│   ├── train.py                # Unified trainer (LoRA, QLoRA, IA3, AdaLoRA, Prompt Tuning)
│   ├── evaluate.py             # Held-out test evaluator (BERTScore, ROUGE, PPL, latency/TTFT)
│   ├── metrics.py              # Atomic JSON metrics, artifact manifests, registry helpers
│   └── reporting.py            # Multi-method aggregation, plots, CSV/JSON & Markdown reports
├── scripts/
│   ├── run_remote.py           # Unified Colab / Kaggle GPU runner
│   └── reporting/              # Paper, analysis, and slide figure/deck builders
├── tests/                      # Unit tests covering config, data, CLI, AdaLoRA resume & reporting
├── docs/
│   ├── paper/                  # ArXiv paper (PDF, LaTeX, BibTeX, figures)
│   ├── reports/                # Full comparative analysis report (PDF)
│   ├── slides/                 # Final presentation deck (PPTX, PDF, slide figure)
│   └── markdown/               # Markdown documentation (ANALYSIS_REPORT.md)
└── artifacts/
    ├── data/                   # Fixed split manifest (SHA-256) & CC BY-SA 3.0 attribution
    ├── registry/               # Consolidated runs.json, metrics.json, results.csv
    ├── reports/                # Auto-generated report, tables, and comparison figures
    └── runs/                   # Measured run artifacts (base, lora, qlora, ia3, adalora, prompt_tuning)
```

## Installation

Requires Python 3.10–3.13 (and a Linux NVIDIA CUDA GPU for training/evaluation):

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[train,report]'
```

For lightweight config/report/test usage without GPU dependencies:

```sh
pip install -e '.[report]'
```

## CLI Usage

The `peft-bench` CLI (or `python -m peft_bench`) runs **all 5 PEFT methods by default** (`lora`, `qlora`, `ia3`, `adalora`, `prompt_tuning`), or any single method / list via `--methods` (`-m`) using either space-separated or comma-separated names.

```sh
# Inspect available methods and validate config
peft-bench list-methods
peft-bench validate-config

# Preview the exact execution plan without running GPU jobs
peft-bench run --dry-run
peft-bench run --methods lora qlora --models 1.5B --dry-run

# Run full pipeline (prepare-data -> train -> evaluate -> report) for ALL 5 methods (default)
peft-bench run

# Run a single method
peft-bench run --methods qlora
peft-bench run -m adalora

# Run a custom list of methods (space-separated or comma-separated)
peft-bench run --methods lora qlora ia3
peft-bench run --methods lora,qlora,prompt_tuning --models 1.5B 3B --seeds 1

# Quick 2-step / 5-example pilot smoke test
peft-bench run --methods qlora ia3 --models 1.5B --max-steps 2 --eval-limit 5 --skip-report
```

### Individual Stages

Every stage also supports `--methods` (defaulting to all 5), `--models` (`1.5B`, `3B`, or full HF IDs), and `--seeds`:

```sh
peft-bench prepare-data
peft-bench train --methods lora qlora --models 1.5B
peft-bench train --methods lora --models 3B --eval-batch-size 2
peft-bench evaluate --methods qlora ia3 --include-base
peft-bench aggregate                       # All 5 methods -> artifacts/registry/
peft-bench report                          # All 5 methods -> artifacts/reports/report.md
peft-bench report --methods lora,qlora --reports artifacts/reports_subset
peft-bench validate-metrics artifacts/runs/qlora/qwen25-3b-qlora-seed-1/metrics.json
```

### Remote GPU Execution (Colab / Kaggle)

Use the single unified entry script [`scripts/run_remote.py`](scripts/run_remote.py):

```sh
python scripts/run_remote.py --step install
python scripts/run_remote.py --step run --output-root /kaggle/working/artifacts/runs           # all 5 methods
python scripts/run_remote.py --step run --methods qlora,ia3 --models 1.5B --gpu 0
python scripts/run_remote.py --step pilot --methods prompt_tuning --models 1.5B --gpu 0
```

## Reports & Presentation

- **ArXiv Paper**: [`docs/paper/PEFT_Bench_ArXiv_Paper.pdf`](docs/paper/PEFT_Bench_ArXiv_Paper.pdf) · [`docs/paper/main.tex`](docs/paper/main.tex)
- **Full Analysis Report**: [`docs/reports/PEFT_Benchmark_Analysis_Report.pdf`](docs/reports/PEFT_Benchmark_Analysis_Report.pdf) · [`docs/markdown/ANALYSIS_REPORT.md`](docs/markdown/ANALYSIS_REPORT.md)
- **Presentation Deck**: [`docs/slides/PEFT_Benchmark_Presentation.pptx`](docs/slides/PEFT_Benchmark_Presentation.pptx) · [`docs/slides/PEFT_Benchmark_Presentation.pdf`](docs/slides/PEFT_Benchmark_Presentation.pdf)
- **Auto-Generated Unified Report**: [`artifacts/reports/report.md`](artifacts/reports/report.md)

## Team

| Member | Roll No. | Method Ownership (1.5B & 3B) |
| --- | --- | --- |
| Rizwan Abdullah (`@ryx9`) | BSAI23004 | QLoRA (4-bit) + Untuned Baselines |
| Aurangzeb Imran Ayubi (`@aurangzebmalik`) | BSAI23021 | LoRA (FP16) |
| Emmanuel Ilyas (`@EmmanuelI-lyas`) | BSAI23032 | IA³ (4-bit) |
| Umer Siddiqui (`@umer-siddiqui-06`) | BSAI23038 | AdaLoRA (4-bit) |
| Syed Agha Ali Shah Kirmani (`@AghaAliShah`) | BSAI23064 | Prompt Tuning (4-bit) |

## License & Data Attribution

Dataset `databricks/databricks-dolly-15k` is licensed under **CC BY-SA 3.0**; see [`artifacts/data/ATTRIBUTION.txt`](artifacts/data/ATTRIBUTION.txt).
