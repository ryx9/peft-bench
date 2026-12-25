<div align="center">

# PEFT-Bench

### Controlled Multi-Scale Benchmarking of Parameter-Efficient Fine-Tuning Methods on Untuned Qwen2.5 Language Models

[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Backbones: Qwen2.5 1.5B & 3B](https://img.shields.io/badge/Backbones-Qwen2.5--1.5B%20%26%203B-6D28D9)](configs/benchmark.yaml)
[![PEFT Methods: 5](https://img.shields.io/badge/PEFT%20Methods-LoRA%20%7C%20QLoRA%20%7C%20IA%C2%B3%20%7C%20AdaLoRA%20%7C%20Prompt%20Tuning-0F766E)](src/peft_bench/methods.py)
[![Dataset: Dolly-15k](https://img.shields.io/badge/Dataset-Dolly--15k%20(CC%20BY--SA%203.0)-B45309)](artifacts/data/ATTRIBUTION.txt)
[![Hardware: Single Tesla T4](https://img.shields.io/badge/Hardware-Single%20NVIDIA%20Tesla%20T4%20(15%20GiB)-15803D)](docs/report/PEFT_Benchmark_Report.pdf)

<br />

[**Read Benchmark Report (PDF)**](docs/report/PEFT_Benchmark_Report.pdf) · [**View Presentation Slides (PDF)**](docs/slides/PEFT_Benchmark_Presentation.pdf) · [**Download Deck (PPTX)**](docs/slides/PEFT_Benchmark_Presentation.pptx) · [**Explore Results (CSV)**](artifacts/registry/results.csv)

[Key Findings](#key-findings) · [Benchmark Results & Plots](#benchmark-results--plots) · [PEFT Methods & Protocol](#peft-methods--controlled-protocol) · [CLI Quickstart](#cli-quickstart) · [Repository Navigator](#repository-navigator) · [Team](#team--contributions)

</div>

---

**PEFT-Bench** is a unified, reproducible benchmark comparing five distinct Parameter-Efficient Fine-Tuning paradigms — **LoRA (FP16)**, **QLoRA (4-bit NF4)**, **IA³ (4-bit)**, **AdaLoRA (4-bit)**, and **Prompt Tuning (4-bit)** — on **untuned** `Qwen2.5-1.5B` and `Qwen2.5-3B` base models over `databricks/databricks-dolly-15k` under a single controlled protocol (`12,009 / 1,501 / 1,501` deterministic split, response-only loss masking, 3 epochs / `2,253` steps, greedy held-out decoding on single NVIDIA Tesla T4 GPUs).

Evaluating **untuned base checkpoints** rather than instruction-tuned models isolates genuine instruction adaptation from pre-existing alignment, while running all five methods through one unified package ([`src/peft_bench/`](src/peft_bench/)) ensures exact apples-to-apples comparisons.

---

## Key Findings

> [!IMPORTANT]
> **Strict Cross-Scale & Cross-Metric Rank Invariance**
> Across both model scales (`1.5B` and `3B`) and **all six** evaluated quality metrics (BERTScore F1, ROUGE-1, ROUGE-2, ROUGE-L, response-only test loss, and perplexity), the five methods follow the exact same ranking:
>
> **LoRA (FP16)  >  QLoRA (4-bit)  >  IA³ (4-bit)  >  Prompt Tuning (4-bit)  >  AdaLoRA (4-bit)  >  Untuned Base**

| Goal / Deployment Constraint | Recommended Method | Why It Wins (Measured on Qwen2.5-3B / Tesla T4) |
| :--- | :--- | :--- |
| **Peak quality & zero-overhead serving** | **LoRA (FP16)** | `#1` on every metric (`0.8920` BERTScore F1, `0.3697` ROUGE-L, `5.11` PPL); lossless weight merging; **`1.31×–1.49×` faster training** and **`1.43×–1.47×` lower latency** than QLoRA by avoiding Turing NF4 dequantization overhead. |
| **Larger backbones under tight VRAM** | **QLoRA (4-bit NF4)** | Retains nearly all of LoRA's quality (`-0.0008` to `-0.0014` BERTScore F1) while compressing the frozen backbone into 4-bit NormalFloat with double quantization. |
| **Best quality-per-megabyte balance** | **IA³ (4-bit)** | Captures **`85%–90%` of QLoRA's ROUGE-L gain** with **`8.2×–8.9×` smaller adapters** (`1.02–1.59 MB`), while training `16%–27%` faster and decoding `25%–31%` faster than QLoRA. |
| **Extreme multi-tenant storage & fastest decode** | **Prompt Tuning (4-bit)** | **`71×–90×` smaller adapters** (`0.12–0.16 MB` — 100 3B adapters fit in `15.7 MB`), fastest 3B training (`5.17 h`), and **lowest decoding latency** (`2.89 s` / `3.91 s`) with zero internal per-layer hooks. |
| **Adaptive SVD pruning caution** | **AdaLoRA (4-bit)** | Ranked 5th despite starting with `50%` more parameters (`r_init=12`) and taking longest (`7.05 h` / `9.26 h`). Global sensitivity pruning saturates narrow GQA `k_proj`/`v_proj` (`r ≈ 12.0`) while starving `q_proj`/`o_proj` (`r ≈ 3.5–4.5`). |

---

## Benchmark Results & Plots

### 1. Generation Quality & Model Scale Scaling

<p align="center">
  <a href="docs/report/figures/fig1_quality_scaling.png">
    <img src="docs/report/figures/fig1_quality_scaling.png" alt="Held-out test quality across Qwen2.5-1.5B and Qwen2.5-3B: BERTScore F1, ROUGE-L, and Response Perplexity" width="100%" />
  </a>
  <br />
  <em><strong>Figure 1.</strong> Held-out test quality (<code>n = 1,501</code>, greedy decoding) across untuned base checkpoints and all five PEFT paradigms on <code>Qwen2.5-1.5B</code> and <code>Qwen2.5-3B</code>. Source: <a href="docs/report/figures/fig1_quality_scaling.pdf">PDF</a> · <a href="scripts/reporting/generate_report_figures.py">figure script</a>.</em>
</p>

Every PEFT method shifts untuned checkpoints from verbose continuations (`57.5–65.5` words) to concise instruction-following answers (`39.3–45.0` words). Scaling the frozen backbone from `1.5B` to `3B` improves every method uniformly — notably, **3B Prompt Tuning** (`40,960` trainable parameters, `5.32` PPL) achieves lower perplexity than **1.5B LoRA** (`2.18M` parameters, `5.60` PPL), showing that doubling frozen backbone capacity outweighs `53×` more adapter parameters on a smaller model.

| Scale | Method | BERTScore F1 | Δ BERT | ROUGE-1 | ROUGE-2 | ROUGE-L | Δ ROUGE-L | Test Loss | Perplexity |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.5B** | Untuned Base | `0.8782` | — | `0.3689` | `0.1739` | `0.2840` | — | — | — |
| **1.5B** | **LoRA (FP16)** | **`0.8882`** | **`+0.0100`** | **`0.4209`** | **`0.2415`** | **`0.3553`** | **`+0.0713`** | **`1.7229`** | **`5.6007`** |
| **1.5B** | QLoRA (4-bit) | `0.8874` | `+0.0092` | `0.4173` | `0.2371` | `0.3503` | `+0.0664` | `1.7563` | `5.7912` |
| **1.5B** | IA³ (4-bit) | `0.8846` | `+0.0064` | `0.4085` | `0.2286` | `0.3419` | `+0.0580` | `1.7675` | `5.8563` |
| **1.5B** | Prompt Tuning (4-bit) | `0.8829` | `+0.0047` | `0.3977` | `0.2143` | `0.3273` | `+0.0433` | `1.7759` | `5.9055` |
| **1.5B** | AdaLoRA (4-bit) | `0.8824` | `+0.0042` | `0.3887` | `0.2054` | `0.3199` | `+0.0359` | `1.7877` | `5.9757` |
| **3B** | Untuned Base | `0.8760` | — | `0.3751` | `0.1822` | `0.2834` | — | `1.7792` | `5.9249` |
| **3B** | **LoRA (FP16)** | **`0.8920`** | **`+0.0160`** | **`0.4398`** | **`0.2575`** | **`0.3697`** | **`+0.0864`** | **`1.6303`** | **`5.1056`** |
| **3B** | QLoRA (4-bit) | `0.8906` | `+0.0146` | `0.4310` | `0.2498` | `0.3628` | `+0.0794` | `1.6571` | `5.2440` |
| **3B** | IA³ (4-bit) | `0.8887` | `+0.0127` | `0.4216` | `0.2400` | `0.3511` | `+0.0677` | `1.6637` | `5.2789` |
| **3B** | Prompt Tuning (4-bit) | `0.8856` | `+0.0096` | `0.4106` | `0.2286` | `0.3401` | `+0.0567` | `1.6706` | `5.3152` |
| **3B** | AdaLoRA (4-bit) | `0.8851` | `+0.0091` | `0.4024` | `0.2194` | `0.3332` | `+0.0498` | `1.6817` | `5.3749` |

---

### 2. Storage, Memory & Latency Pareto Frontiers

<p align="center">
  <a href="docs/report/figures/fig2_pareto_frontiers.png">
    <img src="docs/report/figures/fig2_pareto_frontiers.png" alt="Pareto frontiers: Quality vs Pure Adapter Storage Footprint and Quality vs Mean Greedy Generation Latency" width="100%" />
  </a>
  <br />
  <em><strong>Figure 2.</strong> Efficiency Pareto frontiers across all ten PEFT runs: (a) BERTScore F1 vs. pure adapter weight size (log MB), and (b) BERTScore F1 vs. mean greedy generation latency (s). Dash-dot curves trace the 3B Pareto frontier (Prompt Tuning, IA³, LoRA). Source: <a href="docs/report/figures/fig2_pareto_frontiers.pdf">PDF</a>.</em>
</p>

| Scale | Method | Trainable Params | % Base | Pure Adapter Size | Peak VRAM | Train Time (3 ep) | Train Speed | Mean Latency | Decode Speed |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.5B** | LoRA (FP16) | `2,179,072` | `0.141%` | `8.34 MB` | `9.15 GiB` | **`3.62 h`** | **`491.7 tok/s`** | `3,331 ms` | `17.58 tok/s` |
| **1.5B** | QLoRA (4-bit) | `2,179,072` | `0.141%` | `8.34 MB` | `7.36 GiB` | `5.40 h` | `329.6 tok/s` | `4,902 ms` | `12.04 tok/s` |
| **1.5B** | IA³ (4-bit) | `265,216` | `0.017%` | `1.02 MB` | **`7.35 GiB`** | `3.92 h` | `454.3 tok/s` | `3,646 ms` | `15.77 tok/s` |
| **1.5B** | Prompt Tuning | **`30,720`** | **`0.0020%`** | **`0.12 MB`** | `7.60 GiB` | `3.67 h` | `485.6 tok/s` | **`2,891 ms`** | **`19.75 tok/s`** |
| **1.5B** | AdaLoRA (4-bit) | `3,269,952` | `0.212%` | `7.31 MB` | `7.36 GiB` | `7.05 h` | `252.5 tok/s` | `4,644 ms` | `11.55 tok/s` |
| **3B** | LoRA (FP16) | `3,686,400` | `0.119%` | `14.10 MB` | **`7.25 GiB`** | `5.22 h` | `341.3 tok/s` | `4,164 ms` | — |
| **3B** | QLoRA (4-bit) | `3,686,400` | `0.119%` | `14.10 MB` | `8.38 GiB` | `6.83 h` | `260.6 tok/s` | `5,937 ms` | `9.74 tok/s` |
| **3B** | IA³ (4-bit) | `414,720` | `0.013%` | `1.59 MB` | `8.35 GiB` | `5.75 h` | `309.8 tok/s` | `4,781 ms` | `12.17 tok/s` |
| **3B** | Prompt Tuning | **`40,960`** | **`0.0013%`** | **`0.16 MB`** | `8.61 GiB` | **`5.17 h`** | **`344.7 tok/s`** | **`3,910 ms`** | **`15.47 tok/s`** |
| **3B** | AdaLoRA (4-bit) | `5,531,328` | `0.179%` | `12.19 MB` | `8.38 GiB` | `9.26 h` | `192.3 tok/s` | `6,355 ms` | `9.08 tok/s` |

> [!NOTE]
> **Why did 3B LoRA (FP16) use less peak VRAM (`7.25 GiB`) than 3B QLoRA (`8.38 GiB`)?**
> On `Qwen2.5-3B`, `LoRA` ran with `--eval-batch-size 2` (`eval_batch_size` vs. `4` in 4-bit runs) and avoided `bitsandbytes` FP16 dequantization scratch buffers during `bfloat16/float16` matmuls on Tesla T4. Full per-run metrics and hardware logs are preserved in [`artifacts/runs/`](artifacts/runs/) and [`artifacts/registry/metrics.json`](artifacts/registry/metrics.json).

---

### 3. Training Convergence & Wall-Clock Time

<p align="center">
  <a href="docs/report/figures/fig3_training_and_time.png">
    <img src="docs/report/figures/fig3_training_and_time.png" alt="Training loss convergence on Qwen2.5-3B and 3-epoch wall-clock training time across methods" width="100%" />
  </a>
  <br />
  <em><strong>Figure 3.</strong> (a) Smoothed training loss trajectories across <code>2,253</code> optimizer steps on <code>Qwen2.5-3B</code>, and (b) 3-epoch wall-clock training time on single Tesla T4 GPUs. High-capacity LoRA/QLoRA reach lowest validation loss at Epoch 2 before mild Epoch-3 overfitting, while IA³, Prompt Tuning, and AdaLoRA decrease monotonically. Source: <a href="docs/report/figures/fig3_training_and_time.pdf">PDF</a>.</em>
</p>

---

### 4. Diagnostic Deep Dives: Task Categories & AdaLoRA Rank Imbalance

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/slides/figures/ac_fig3_categories.png">
        <img src="docs/slides/figures/ac_fig3_categories.png" alt="Token-F1 gains by Dolly-15k task category" width="100%" />
      </a>
      <br />
      <em><strong>Task-Category Breakdown.</strong> Format-constrained &amp; grounded tasks drive the largest PEFT gains: <code>classification</code> jumps <code>+0.27</code> Token-F1 (<code>0.301 → 0.572</code> on 1.5B LoRA), while open-ended QA depends mainly on frozen backbone knowledge.</em>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/report/figures/fig4_adalora_ranks.png">
        <img src="docs/report/figures/fig4_adalora_ranks.png" alt="AdaLoRA final allocated SVD rank by attention projection" width="100%" />
      </a>
      <br />
      <em><strong>Figure 4 — AdaLoRA GQA Imbalance.</strong> Global sensitivity pruning pins narrow <code>k_proj</code>/<code>v_proj</code> near <code>r_init = 12</code> (<code>11.86–12.00</code>) while starving square <code>q_proj</code>/<code>o_proj</code> down to <code>3.53–4.50</code>, cutting effective adapter size by <code>12.4%–13.5%</code>.</em>
    </td>
  </tr>
</table>

---

## PEFT Methods & Controlled Protocol

All five adapters are defined in one unified configuration ([`configs/benchmark.yaml`](configs/benchmark.yaml)) and loaded via [`src/peft_bench/model.py`](src/peft_bench/model.py):

| Method | Paradigm | Backbone Precision | Target Modules / Attachment | Key Hyperparameters | Optimizer & LR |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **LoRA** | Additive low-rank (`W₀ + (α/r)BA`) | FP16 (dense) | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `r = 8`, `α = 16`, `dropout = 0.05` | `paged_adamw_8bit`, `2e-4` |
| **QLoRA** | Additive low-rank + NF4 | 4-bit NF4 (double quant) | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `r = 8`, `α = 16`, `dropout = 0.05` | `paged_adamw_8bit`, `2e-4` |
| **IA³** | Multiplicative activation rescaling | 4-bit NF4 (double quant) | `k_proj`, `v_proj`, `down_proj` | Elementwise `l_k`, `l_v`, `l_ff` init `1` | `paged_adamw_8bit`, `1e-3` |
| **AdaLoRA** | Dynamic SVD rank pruning (`PΛQ`) | 4-bit NF4 (double quant) | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `r_init = 12 → target_r = 8`, `γ = 0.5`, `t = 200..1000` | `paged_adamw_8bit`, `2e-4` |
| **Prompt Tuning** | Continuous virtual prefix (`[P; E(x)]`) | 4-bit NF4 (double quant) | Input embedding layer only | `20` text-initialized virtual tokens | `adamw_torch`, `3e-2` |

**Shared Experimental Controls** (enforced by [`src/peft_bench/data.py`](src/peft_bench/data.py), [`src/peft_bench/formatting.py`](src/peft_bench/formatting.py), and [`schemas/metrics.schema.json`](schemas/metrics.schema.json)):
- **Dataset**: `databricks/databricks-dolly-15k` (`15,011` examples across 8 task categories), deterministically partitioned with `seed = 2025` into `12,009` train (`2,136,350` input tokens / `853,015` response tokens), `1,501` validation, and `1,501` test examples ([`artifacts/data/split_manifest.json`](artifacts/data/split_manifest.json)).
- **Formatting & Loss Masking**: Shared Alpaca-style template ([`configs/prompt_template.txt`](configs/prompt_template.txt)), max length `512` tokens, prompt/padding labels masked with `-100` so cross-entropy loss optimizes strictly over response tokens.
- **Training & Evaluation**: `3` epochs (`2,253` steps), `seed = 1`, micro-batch `1 × 16` grad accumulation (`effective batch = 16`), gradient checkpointing, greedy decoding (`do_sample = False`, `max_new_tokens = 128`), `roberta-large` BERTScore F1, ROUGE-1/2/L, response-only loss/perplexity, and wall-clock/VRAM profiling.

---

## CLI Quickstart

### Installation

Requires Python 3.10–3.13 (and a Linux NVIDIA CUDA GPU for training/evaluation):

```sh
python -m venv .venv
source .venv/bin/activate

# Full training, evaluation, and reporting stack
pip install -e '.[train,report]'

# Lightweight config, reporting, and test stack (no GPU dependencies)
pip install -e '.[report]'
```

### Running Benchmarks with `peft-bench`

The [`peft-bench`](src/peft_bench/cli.py) CLI (or `python -m peft_bench`) runs **all 5 PEFT methods by default** (`lora`, `qlora`, `ia3`, `adalora`, `prompt_tuning`), or any single method / subset via `--methods` (`-m`) using space-separated or comma-separated names.

```sh
# 1. Inspect available methods and validate unified config
peft-bench list-methods
peft-bench validate-config

# 2. Preview the exact run matrix without launching GPU jobs
peft-bench run --dry-run
peft-bench run --methods lora qlora --models 1.5B --dry-run

# 3. Run full end-to-end pipeline (prepare-data -> train -> evaluate -> report)
peft-bench run                                                # All 5 methods, 1.5B & 3B
peft-bench run --methods qlora                                # Single method
peft-bench run -m lora,qlora,ia3 --models 1.5B 3B --seeds 1   # Custom subset

# 4. Fast 2-step / 5-example smoke test
peft-bench run --methods qlora ia3 --models 1.5B --max-steps 2 --eval-limit 5 --skip-report
```

<details>
<summary><strong>Individual Pipeline Stages, Remote GPU Runner &amp; Regenerating Figures/Slides</strong></summary>

#### Individual Stages
Every subcommand supports `--methods` (default: all 5), `--models` (`1.5B`, `3B`, or full HF IDs), and `--seeds`:

```sh
peft-bench prepare-data
peft-bench train --methods lora qlora --models 1.5B
peft-bench train --methods lora --models 3B --eval-batch-size 2
peft-bench evaluate --methods qlora ia3 --include-base
peft-bench aggregate                                          # -> artifacts/registry/
peft-bench report                                             # -> artifacts/reports/report.md
peft-bench report --methods lora,qlora --reports artifacts/reports_subset
peft-bench validate-metrics artifacts/runs/qlora/qwen25-3b-qlora-seed-1/metrics.json
```

#### Remote GPU Execution (Google Colab / Kaggle)
Use the single unified entry script [`scripts/run_remote.py`](scripts/run_remote.py):

```sh
python scripts/run_remote.py --step install
python scripts/run_remote.py --step run --output-root /kaggle/working/artifacts/runs
python scripts/run_remote.py --step run --methods qlora,ia3 --models 1.5B --gpu 0
python scripts/run_remote.py --step pilot --methods prompt_tuning --models 1.5B --gpu 0
```

#### Regenerating Publication Figures, Comparisons & Slides
```sh
python scripts/reporting/generate_report_figures.py           # -> docs/report/figures/ (PDF + PNG)
python scripts/reporting/generate_comparison_analysis.py      # -> artifacts/reports/comparison/
python scripts/reporting/generate_slide_charts.py             # -> docs/slides/figures/
python scripts/reporting/build_presentation.py                # -> docs/slides/PEFT_Benchmark_Presentation.pptx
```

#### Running the Test Suite
```sh
pytest -q
```

</details>

---

## Repository Navigator

### Reports, Presentation & Generated Results
| Deliverable | Files | Description |
| :--- | :--- | :--- |
| **Benchmark Report** | [`PEFT_Benchmark_Report.pdf`](docs/report/PEFT_Benchmark_Report.pdf) · [`main.tex`](docs/report/main.tex) · [`references.bib`](docs/report/references.bib) · [`figures/`](docs/report/figures/) | Complete 5-page two-column technical report with LaTeX source, bibliography, and 300 DPI PDF/PNG figures. |
| **Presentation Deck** | [`PEFT_Benchmark_Presentation.pptx`](docs/slides/PEFT_Benchmark_Presentation.pptx) · [`PEFT_Benchmark_Presentation.pdf`](docs/slides/PEFT_Benchmark_Presentation.pdf) · [`figures/`](docs/slides/figures/) | 10-slide presentation deck (editable PowerPoint + exported PDF). |
| **Consolidated Registry** | [`results.csv`](artifacts/registry/results.csv) · [`metrics.json`](artifacts/registry/metrics.json) · [`runs.json`](artifacts/registry/runs.json) | Machine-readable consolidated metrics across all 10 completed runs + baselines. |
| **Auto-Generated Report** | [`artifacts/reports/report.md`](artifacts/reports/report.md) · [`summary_aggregates.csv`](artifacts/reports/tables/summary_aggregates.csv) · [`artifacts/runs/`](artifacts/runs/) | Output of `peft-bench report` plus all per-run validated `metrics.json` & training logs. |

### Source Code, Configs, Scripts & Tests
| Component | Key Files | Purpose |
| :--- | :--- | :--- |
| **Core CLI & Config** | [`cli.py`](src/peft_bench/cli.py) · [`config.py`](src/peft_bench/config.py) · [`methods.py`](src/peft_bench/methods.py) · [`__main__.py`](src/peft_bench/__main__.py) | Unified `peft-bench` CLI, method registry/aliases, and YAML configuration validation. |
| **Data & Formatting** | [`data.py`](src/peft_bench/data.py) · [`formatting.py`](src/peft_bench/formatting.py) · [`split_manifest.json`](artifacts/data/split_manifest.json) | Deterministic 80/10/10 Dolly-15k split, prompt templating, and `-100` response-only loss masking. |
| **Training & Evaluation** | [`model.py`](src/peft_bench/model.py) · [`train.py`](src/peft_bench/train.py) · [`evaluate.py`](src/peft_bench/evaluate.py) | Unified model/NF4/PEFT loader, trainer (with AdaLoRA resume support), and held-out evaluator. |
| **Metrics & Reporting** | [`metrics.py`](src/peft_bench/metrics.py) · [`reporting.py`](src/peft_bench/reporting.py) · [`metrics.schema.json`](schemas/metrics.schema.json) | Atomic schema-validated metrics, registry aggregation, CSV/JSON/Markdown reports, and plots. |
| **Configurations** | [`benchmark.yaml`](configs/benchmark.yaml) · [`prompt_template.txt`](configs/prompt_template.txt) · [`pyproject.toml`](pyproject.toml) | Single source of truth for all 5 methods, models, seeds, prompt template, and package entry points. |
| **Automation & Plots** | [`run_remote.py`](scripts/run_remote.py) · [`generate_report_figures.py`](scripts/reporting/generate_report_figures.py) · [`build_presentation.py`](scripts/reporting/build_presentation.py) · [`generate_slide_charts.py`](scripts/reporting/generate_slide_charts.py) · [`generate_comparison_analysis.py`](scripts/reporting/generate_comparison_analysis.py) | Remote Colab/Kaggle execution and publication-grade figure & PowerPoint generation scripts. |
| **Test Suite** | [`test_config.py`](tests/test_config.py) · [`test_data_and_formatting.py`](tests/test_data_and_formatting.py) · [`test_methods_and_cli.py`](tests/test_methods_and_cli.py) · [`test_adalora_resume.py`](tests/test_adalora_resume.py) · [`test_reporting.py`](tests/test_reporting.py) | Unit tests covering config validation, deterministic splits, loss masking, CLI parsing, AdaLoRA resume, and reporting. |

---

## Team & Contributions

Each contributor independently fine-tuned and evaluated one PEFT paradigm across both `Qwen2.5-1.5B` and `Qwen2.5-3B` under the shared protocol; original method branches remain preserved alongside the unified `master` implementation:

| Contributor | GitHub | Roll No. | Method Ownership (1.5B & 3B) | Method Branch |
| :--- | :--- | :---: | :--- | :--- |
| **Rizwan Abdullah** | [@ryx9](https://github.com/ryx9) | `BSAI23004` | **QLoRA (4-bit)** + Untuned Baselines & Repo Consolidation | [`master`](https://github.com/ryx9/peft-bench/tree/master) |
| **Aurangzeb Imran Ayubi** | [@aurangzebmalik](https://github.com/aurangzebmalik) | `BSAI23021` | **LoRA (FP16)** | [`lora-feat`](https://github.com/ryx9/peft-bench/tree/lora-feat) |
| **Emmanuel Ilyas** | [@EmmanuelI-lyas](https://github.com/EmmanuelI-lyas) | `BSAI23032` | **IA³ (4-bit)** | [`feat/ia3`](https://github.com/ryx9/peft-bench/tree/feat/ia3) |
| **Umer Siddiqui** | [@umer-siddiqui-06](https://github.com/umer-siddiqui-06) | `BSAI23038` | **AdaLoRA (4-bit)** | [`adalora`](https://github.com/ryx9/peft-bench/tree/adalora) |
| **Syed Agha Ali Shah Kirmani** | [@AghaAliShah](https://github.com/AghaAliShah) | `BSAI23064` | **Prompt Tuning (4-bit)** | [`feat/prompt-tuning`](https://github.com/ryx9/peft-bench/tree/feat/prompt-tuning) |

---

## Citation & Data Attribution

If you reference this benchmark or report, please cite:

```bibtex
@techreport{abdullah2026peftbench,
  title  = {Controlled Benchmarking of Parameter-Efficient Fine-Tuning Methods on Untuned Qwen2.5 Language Models},
  author = {Abdullah, Rizwan and Ayubi, Aurangzeb Imran and Ilyas, Emmanuel and Siddiqui, Umer and Kirmani, Syed Agha Ali Shah},
  year   = {2026},
  url    = {https://github.com/ryx9/peft-bench}
}
```

Dataset [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) is licensed under **CC BY-SA 3.0** — see [`artifacts/data/ATTRIBUTION.txt`](artifacts/data/ATTRIBUTION.txt).
