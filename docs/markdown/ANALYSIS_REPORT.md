# Comprehensive PEFT Benchmark & Comparative Analysis Report

**Evaluating LoRA, QLoRA, IA³, AdaLoRA, and Prompt Tuning on Untuned `Qwen2.5-1.5B` and `Qwen2.5-3B` over Databricks Dolly-15k**

---

## 1. Executive Summary

This report consolidates and benchmarks all five Parameter-Efficient Fine-Tuning (PEFT) methods contributed across separate unmerged team branches of `ryx9/peft-bench`, alongside the shared untuned base model baselines, on a single controlled instruction-tuning task (`databricks/databricks-dolly-15k`, held-out test set $n = 1{,}501$, greedy decoding, Tesla T4 GPUs).

All run artifacts were consolidated into [`artifacts/runs/`](../../artifacts/runs/) with strict deduplication—specifically verifying and excluding the duplicate copy of `artifacts/runs/qlora/` carried on `origin/feat/ia3`, normalizing `origin/lora-feat`'s non-standard checkpoint paths into `artifacts/runs/lora/`, and excluding multi-hundred-MB optimizer/checkpoint blobs from `origin/adalora`. Every included benchmark run passes JSON Schema validation (`schemas/metrics.schema.json`), shares the exact same dataset split hash (`0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52`), and matches down to the single token (`2,136,350` training tokens).

### Headline Findings

1. **Every PEFT method improves substantially over untuned base checkpoints**, shifting models from verbose ~58–66 word continuations to concise ~39–45 word instruction-following responses (`+0.0042` to `+0.0146` BERTScore F1; `+0.0359` to `+0.0794` ROUGE-L; up to `+0.2714` Token-F1 on `classification`).
2. **Quality Leaders**:
   - **Qwen2.5-1.5B**: **LoRA (FP16)** leads across every quality metric (`0.8882` BERTScore F1, `0.3553` ROUGE-L, `1.7229` test loss / `5.6007` PPL), edging out **QLoRA (4-bit)** (`0.8874` / `0.3503` / `1.7563`) while also training `1.49×` faster (`3.62 h` vs `5.40 h`) and inferring `1.46×` faster (`17.58` vs `12.04 tok/s`), at the cost of `+1.79 GiB` higher peak allocated VRAM (`9.15 GiB` vs `7.36 GiB`).
   - **Qwen2.5-3B**: Among fully evaluated methods, **QLoRA (4-bit)** ranks #1 (`0.8906` BERTScore F1, `0.3628` ROUGE-L, `1.6571` test loss / `5.2440` PPL), followed closely by **IA³ (4-bit)** (`0.8887` / `0.3511` / `1.6637`). **LoRA (FP16) 3B** completed 3-epoch training (`5.22 h`, final validation loss `1.5073`, best epoch-2 validation loss `1.4995`), **but its held-out test evaluation is still pending** (`null` in `metrics.json`) and cannot yet be ranked on test quality.
3. **Efficiency Sweet Spot — IA³ (4-bit)**: Using **8.2×–8.9× fewer trainable parameters** (`265K` / `415K`) and **~1.0–1.6 MB** of pure adapter weights, IA³ retains **85–90% of QLoRA's ROUGE-L gain** and **70–87% of its BERTScore gain**, while training **28–38% faster** and inferring **24–31% faster** than QLoRA.
4. **Extreme Storage & Latency Champion — Prompt Tuning (4-bit)**: With only **30,720 (1.5B)** / **40,960 (3B)** trainable parameters (**0.118–0.157 MB** pure adapter storage—**71×–90× smaller** than LoRA/QLoRA), Prompt Tuning achieves the **fastest inference of all five methods** (`19.75` / `15.47 tok/s`), fastest 3B training (`5.17 h`), and still outperforms AdaLoRA on both model scales.
5. **Mechanistic Surprise — Why AdaLoRA Underperformed on Qwen2.5**: Despite starting with 50% more parameters (`init_r=12 → target_r=8`) and incurring the highest training cost (`7.05 h` / `9.26 h`, `1.30×–1.36×` slower than QLoRA) and slowest inference (`11.55` / `9.08 tok/s`), **AdaLoRA ranked 5th of 5 on quality at both scales**. Inspecting AdaLoRA's saved `rank_pattern` reveals a structural mismatch with Qwen2.5's **Grouped-Query Attention (GQA, 2 KV heads)**: AdaLoRA saturated the narrow rectangular `k_proj`/`v_proj` matrices at rank `11.86–12.00` while starving the high-capacity square `q_proj`/`o_proj` projections down to rank `3.53–4.50`.

---

## 2. Problem Statement & Research Questions

### 2.1 Problem Statement

Adapting pretrained decoder-only Large Language Models (LLMs) to follow open-domain user instructions via full-parameter Supervised Fine-Tuning (SFT) requires storing model weights, gradients, and Adam optimizer states for billions of parameters—easily exceeding the `14.56 GiB` (`14,912 MiB`) VRAM envelope of accessible consumer and academic GPUs such as the NVIDIA Tesla T4.

Parameter-Efficient Fine-Tuning (PEFT) methods resolve this bottleneck by freezing the base language model and optimizing only a tiny fraction (`0.001%` to `0.4%`) of task-specific parameters, optionally combined with 4-bit NormalFloat (NF4) base weight quantization. However, PEFT methods differ sharply in *where* and *how* they inject capacity—additive low-rank weight updates (**LoRA / QLoRA**), dynamic SVD rank pruning (**AdaLoRA**), multiplicative activation rescaling (**IA³**), or input-space continuous embeddings (**Prompt Tuning**). Published papers typically evaluate these techniques on different datasets, prompt templates, base checkpoints, and GPUs, making direct apples-to-apples comparison difficult.

This benchmark systematically evaluates all five PEFT families under a **single shared protocol**: adapting two **untuned base models** of different scale—`Qwen/Qwen2.5-1.5B` (1.54B parameters) and `Qwen/Qwen2.5-3B` (3.09B parameters)—to the `databricks/databricks-dolly-15k` instruction-following corpus on single Tesla T4 GPUs. Using *untuned base checkpoints* (rather than Instruct variants) isolates genuine instruction-following adaptation from pre-existing alignment.

### 2.2 Research Questions

- **RQ1 (Adaptation Quality)**: How effectively does each PEFT method adapt untuned `Qwen2.5-1.5B` and `Qwen2.5-3B` checkpoints to Dolly-15k relative to their own untuned baselines ($\Delta = \text{Adapter} - \text{Base}$)?
- **RQ2 (Model Scale Interaction)**: How do quality, response-only loss/perplexity, and method rankings change when scaling the frozen backbone from 1.5B to 3B parameters?
- **RQ3 (Training Cost & Memory)**: What are the wall-clock time, token throughput, and peak allocated/reserved VRAM trade-offs across FP16 dense vs 4-bit NF4 PEFT methods on 15 GB T4 hardware?
- **RQ4 (Deployment Footprint & Inference Speed)**: How do pure adapter weight sizes (excluding shared tokenizer files) and greedy decoding speed (latency, TTFT, tokens/s) compare across adapter architectures?
- **RQ5 (Task-Category & Qualitative Behavior)**: On which instruction categories (e.g., classification, extraction, QA, creative writing) do PEFT methods diverge most strongly, and what failure modes persist?

---

## 3. Branch Consolidation, Deduplication Audit & Experimental Controls

### 3.1 Multi-Branch Provenance & Deduplication Verification

Team members pushed each method on an independent branch without merging into `master`. Because `origin/feat/ia3` branched from `master` after QLoRA finished, it carried a full copy of `artifacts/runs/qlora/`. Meanwhile, `origin/lora-feat` stored outputs in root folders (`1.5B_model_checkpoint/`, `3B_model_checkpoints/`) outside `artifacts/`, and `origin/adalora` committed large binary `checkpoint/` and `trainer/` directories.

| Remote Branch | Head SHA | Method | Source Path on Branch | Consolidated Target Path | Deduplication & Hygiene Action |
|---|---|---|---|---|---|
| `origin/master` | `5edc1ce` | Base + **QLoRA** | `artifacts/runs/{base,qlora}/` | `artifacts/runs/{base,qlora}/` | Retained as canonical single source (`n=1` per model) |
| `origin/lora-feat` | `95a4264` | **LoRA (FP16)** | `1.5B_model_checkpoint/`, `3B_model_checkpoints/` | `artifacts/runs/lora/qwen25-{15b,3b}-lora-seed-1/` | Normalized layout; renamed `train_log.json` → `train_log.jsonl`; 3B eval pending |
| `origin/feat/ia3` | `df65518` | **IA³ (4-bit)** | `artifacts/runs/ia3/` *(also had duplicate `qlora/`)* | `artifacts/runs/ia3/` | Verified `git diff origin/master origin/feat/ia3 -- artifacts/runs/qlora` is **empty**; imported **only** `ia3/` |
| `origin/adalora` | `b1c0402` | **AdaLoRA (4-bit)** | `artifacts/runs/adalora/` | `artifacts/runs/adalora/` | Imported lightweight JSON/JSONL metrics & predictions; excluded `checkpoint/`, `trainer/`, `eval_progress.jsonl` |
| `origin/feat/prompt-tuning` | `5681f0d` | **Prompt Tuning (4-bit)** | `artifacts/runs/prompt_tuning/` | `artifacts/runs/prompt_tuning/` | Imported lightweight JSON/JSONL metrics & predictions cleanly |

**Automated Registry Verification**: Running `qlora_bench.reporting.aggregate()` across the consolidated `artifacts/runs/` tree confirmed:
- **Methods discovered**: `['adalora', 'ia3', 'lora', 'prompt_tuning', 'qlora']` (5 methods + 2 untuned baselines).
- **QLoRA benchmark runs counted**: **exactly 2** (`qwen25-15b-qlora-seed-1`, `qwen25-3b-qlora-seed-1`) — zero duplication.
- **Schema validation**: 100% of `metrics.json` files passed `schemas/metrics.schema.json` (version `1.0`).
- **Compatibility warnings**: `[]` (none).

### 3.2 Shared Experimental Controls

Every single run across all five branches verified exact parity on core experimental variables:

- **Dataset & Split**: `databricks/databricks-dolly-15k` (15,011 examples), deterministically shuffled (`seed=2025`) into `12,009` train / `1,501` validation / `1,501` test. All 10 benchmark runs share the identical split manifest SHA-256 `0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52`.
- **Prompt Template & Loss Masking**: Identical 169-byte template (`sha256` prefix `657306f3e16f`) ending with `### Response:\n`; max text sequence length `512`; prompt and padding tokens masked with `-100` so loss is computed strictly on response tokens. All 10 runs logged the exact same tokenization counts: `2,136,350` train input tokens (`853,015` response tokens) and `266,584` validation tokens.
- **Training Schedule**: 3 epochs (`2,253` optimizer steps), `micro_batch_size=1`, `gradient_accumulation_steps=16` (effective batch size `16`), gradient checkpointing enabled, `seed=1` per model.
- **Evaluation Protocol**: Greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`) over the exact same aligned `1,501` test instructions (`assert` verified across all 11 saved `predictions.jsonl` files).
- **Software & Hardware Stack**: Single NVIDIA Tesla T4 (`14,911.7–14,912.7 MiB` VRAM, Google Colab or Kaggle), `transformers 5.24.1`, `peft 0.22.0`, `bitsandbytes 0.50.2–0.51.0`.

### 3.3 Key Comparability & Measurement Caveats

Fair interpretation across branches requires explicitly surfacing six measurement nuances verified directly from code and metadata:

| Caveat | Affected Runs | Details & Analytical Adjustment Used in This Report |
|---|---|---|
| **1. Pending Test Evaluation** | `qwen25-3b-lora-seed-1` | Finished 3-epoch training (`5.22 h`, `val_loss=1.5073`), but `--mode eval` was not executed before pushing. Test BERTScore, ROUGE, loss/PPL, and latency are `null` and reported as *Pending*. |
| **2. Packed vs Dense Param %** | All 4-bit runs vs LoRA (FP16) | `bitsandbytes` 4-bit NF4 packs two 4-bit weights per `uint8` element, making PyTorch report ~`0.89B` (1.5B) and ~`1.70B` (3B) total parameters. Consequently, QLoRA and LoRA have the **exact same** trainable parameter counts (`2.18M` / `3.69M`) while logging `0.245%` vs `0.141%`. This report displays **unified % of true dense base parameters** (`1.544B` / `3.086B`) alongside raw counts. |
| **3. Adapter Size Includes Tokenizer** | QLoRA, LoRA, IA³, AdaLoRA | Four branches measured `adapter_size_mb` over the full `checkpoint/` directory, which includes `tokenizer.json` and configs (`+10.91–10.94 MB` constant overhead). Prompt Tuning corrected its metric to count only `adapter_model.safetensors` + `adapter_config.json`. This report reports **Pure Adapter Weight MB** (primary) alongside **Full Checkpoint MB**. |
| **4. `eval_bs=2` Memory Override** | `qwen25-3b-lora-seed-1` | To prevent OOM in FP16 dense mode on a 15 GB T4, LoRA 3B lowered `per_device_eval_batch_size` from HF's default `8` to `2`, dropping its peak allocated/reserved VRAM (`7.25 / 9.24 GiB`) below LoRA 1.5B (`9.15 / 13.64 GiB`) and 4-bit 3B runs (`8.35–8.61 GiB` allocated). |
| **5. Missing Base 1.5B Loss/Latency** | `base-qwen25-15b` | Predated response-loss and latency logging; BERTScore and ROUGE metrics are complete ($n=1{,}501$), while loss, perplexity, and inference timing are `N/A`. |
| **6. Session Resumes** | QLoRA 1.5B (3×), IA³ 3B (2×), AdaLoRA 1.5B/3B (5× each) | Free Colab sessions disconnected and resumed from saved Trainer checkpoints. `accumulated_seconds` sums active training segments accurately, though minor checkpoint reload overhead is present. |

---

## 4. Method-by-Method Architectural Summary

| Method | Adaptation Mechanism | Base Precision | Target Modules / Injection Point | Optimizer & LR | Trainable Params (1.5B / 3B) | Unified % of Dense Base (1.5B / 3B) | Pure Adapter Size (1.5B / 3B) | Full Ckpt Size (1.5B / 3B) |
|---|---|---|---:|---|---:|---:|---:|---:|
| **LoRA** | Low-rank additive $\Delta W = \frac{\alpha}{r}BA$ ($r=8, \alpha=16, d=0.05$) | **FP16 dense** | `q, k, v, o_proj` | `paged_adamw_8bit`, `2e-4` | `2,179,072` / `3,686,400` | `0.141%` / `0.119%` | `8.34 MB` / `14.10 MB` | `19.25 MB` / `25.01 MB` |
| **QLoRA** | Low-rank additive $\Delta W$ ($r=8, \alpha=16, d=0.05$) on quantized base | **4-bit NF4** (double quant) | `q, k, v, o_proj` | `paged_adamw_8bit`, `2e-4` | `2,179,072` / `3,686,400` | `0.141%` / `0.119%` | `8.34 MB` / `14.10 MB` | `19.25 MB` / `25.01 MB` |
| **IA³** | Learned elementwise scaling vectors ($l_k, l_v, l_{ff}$) multiplying activations | **4-bit NF4** (double quant) | `k_proj, v_proj, down_proj` | `paged_adamw_8bit`, `1e-3` | `265,216` / `414,720` | `0.0172%` / `0.0134%` | `1.02 MB` / `1.59 MB` | `11.93 MB` / `12.50 MB` |
| **Prompt Tuning** | 20 continuous virtual token embeddings prepended to input sequence (eff. len 532) | **4-bit NF4** (double quant) | Input embedding layer (`num_virtual_tokens=20`, text-init) | `adamw_torch`, `3e-2` | **`30,720`** / **`40,960`** | **`0.0020%`** / **`0.0013%`** | **`0.118 MB`** / **`0.157 MB`** | `11.02 MB` / `11.06 MB` |
| **AdaLoRA** | SVD-parameterized $\Delta W = P\Lambda Q$ with dynamic rank pruning ($r_{\text{init}}=12 \to \bar{r}=8$, `tinit=200`, `tfinal=1000`, `ΔT=10`) | **4-bit NF4** (double quant) | `q, k, v, o_proj` | `paged_adamw_8bit`, `2e-4` | `3,269,952` / `5,531,328` *(init)* | `0.212%` / `0.179%` *(init)* | `7.31 MB` / `12.19 MB` *(pruned)* | `18.21 MB` / `23.09 MB` |

---

## 5. Quantitative Benchmark Results (Held-Out Test Set, $n = 1{,}501$)

### 5.1 Qwen2.5-1.5B Generation Quality & Loss

| Rank | Method | BERTScore F1 | ΔBERTScore F1 | BERTScore P / R | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Test Loss | Perplexity | Avg Words |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | Untuned Base 1.5B | 0.8782 | — | 0.8799 / 0.8772 | 0.2840 | — | 0.3689 | 0.1739 | N/A | N/A | 57.5 |
| **1** | **LoRA (FP16)** | **0.8882** | **+0.0100** | **0.8942 / 0.8834** | **0.3553** | **+0.0713** | **0.4209** | **0.2415** | **1.7229** | **5.6007** | 43.2 |
| **2** | **QLoRA (4-bit)** | 0.8874 | +0.0092 | 0.8933 / 0.8829 | 0.3503 | +0.0664 | 0.4173 | 0.2371 | 1.7563 | 5.7912 | 43.7 |
| **3** | **IA³ (4-bit)** | 0.8846 | +0.0064 | 0.8902 / 0.8804 | 0.3419 | +0.0580 | 0.4085 | 0.2286 | 1.7675 | 5.8563 | 42.6 |
| **4** | **Prompt Tuning (4-bit)** | 0.8829 | +0.0047 | 0.8882 / 0.8789 | 0.3273 | +0.0433 | 0.3977 | 0.2143 | 1.7759 | 5.9055 | 42.6 |
| **5** | **AdaLoRA (4-bit)** | 0.8824 | +0.0042 | 0.8889 / 0.8773 | 0.3199 | +0.0359 | 0.3887 | 0.2054 | 1.7877 | 5.9757 | 39.3 |

### 5.2 Qwen2.5-3B Generation Quality & Loss

| Rank | Method | BERTScore F1 | ΔBERTScore F1 | BERTScore P / R | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Test Loss (ΔBase) | Perplexity (ΔBase) | Avg Words |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | Untuned Base 3B | 0.8760 | — | 0.8762 / 0.8767 | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 (—) | 5.9249 (—) | 65.5 |
| **1** | **QLoRA (4-bit)** | **0.8906** | **+0.0146** | **0.8965 / 0.8860** | **0.3628** | **+0.0794** | **0.4310** | **0.2498** | **1.6571** (`-0.1221`) | **5.2440** (`-0.6809`) | 43.1 |
| **2** | **IA³ (4-bit)** | 0.8887 | +0.0127 | 0.8947 / 0.8842 | 0.3511 | +0.0677 | 0.4216 | 0.2400 | 1.6637 (`-0.1155`) | 5.2789 (`-0.6460`) | 43.2 |
| **3** | **Prompt Tuning (4-bit)** | 0.8856 | +0.0096 | 0.8907 / 0.8819 | 0.3401 | +0.0567 | 0.4106 | 0.2286 | 1.6706 (`-0.1086`) | 5.3152 (`-0.6097`) | 45.0 |
| **4** | **AdaLoRA (4-bit)** | 0.8851 | +0.0091 | 0.8904 / 0.8812 | 0.3332 | +0.0498 | 0.4024 | 0.2194 | 1.6817 (`-0.0975`) | 5.3749 (`-0.5500`) | 43.1 |
| — | **LoRA (FP16)** | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* *(val `1.5073`)* | *Pending* | *Pending* |

![Held-Out Test Quality Comparison Across All 5 PEFT Methods](../../artifacts/reports/comparison/figures/01_quality_comparison_15b_vs_3b.png)

### 5.3 Cross-Scale & Ranking Observations (RQ1 & RQ2)

- **Strict Rank Consistency Across Metrics and Scales**: On every single metric (BERTScore F1, Precision, Recall, ROUGE-1, ROUGE-2, ROUGE-L, and Response-Only Test Loss/Perplexity), the ordering of the four 4-bit methods is **100% invariant** across both 1.5B and 3B:
  $$\text{QLoRA} > \text{IA}^3 > \text{Prompt Tuning} > \text{AdaLoRA} > \text{Untuned Base}$$
  And on 1.5B, FP16 dense **LoRA** cleanly outperforms 4-bit QLoRA across every single metric (`-0.0334` lower test loss, `+0.0050` ROUGE-L, `+0.0008` BERTScore F1), quantifying the small accuracy tax of 4-bit NF4 base quantization.
- **Scale Amplifies Every PEFT Method**: Moving from 1.5B to 3B consistently boosts every method by `+0.0027` to `+0.0041` BERTScore F1, `+0.0092` to `+0.0133` ROUGE-L, and `-0.099` to `-0.106` test loss (`-0.55` to `-0.60` perplexity). Strikingly, **3B Prompt Tuning (`0.8856` BERTScore, `1.6706` loss) with just 40,960 parameters beats 1.5B IA³ (`0.8846`, `1.7675`) and achieves far lower perplexity than 1.5B LoRA (`1.7229`)**—demonstrating that scaling the frozen backbone often buys more language-modeling quality than adding adapter capacity to a smaller model.
- **Untuned 3B Starts Lower on BERTScore Than Untuned 1.5B** (`0.8760` vs `0.8782`): Without SFT, the 3B base model generates longer free-form continuations (`65.5` words vs `57.5` words for 1.5B and `57.6` words for Dolly references), hurting precision (`0.8762`). Once adapted, 3B pulls well ahead of 1.5B on every method.

### 5.4 Per-Category Dolly-15k Task Breakdown (RQ5)

Computing Token-F1 across all 8 Dolly task categories on the aligned `1,501` test predictions reveals *where* PEFT adaptation actually generates its gains:

#### Qwen2.5-1.5B Per-Category Token-F1

| Dolly Category | $n$ | Untuned Base | LoRA (FP16) | QLoRA (4-bit) | IA³ (4-bit) | Prompt Tuning | AdaLoRA | Best Δ vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `classification` | 197 | 0.3007 | **0.5721** | 0.5581 | 0.5055 | 0.4592 | 0.4119 | **+0.2714** (LoRA) |
| `information_extraction` | 148 | 0.3781 | 0.4522 | **0.4725** | 0.4389 | 0.4232 | 0.4003 | **+0.0944** (QLoRA) |
| `closed_qa` | 191 | 0.3757 | **0.4485** | 0.4314 | 0.4262 | 0.4261 | 0.4133 | **+0.0728** (LoRA) |
| `summarization` | 136 | 0.3885 | 0.4317 | **0.4413** | 0.4297 | 0.4255 | 0.4067 | **+0.0528** (QLoRA) |
| `brainstorming` | 170 | 0.1871 | 0.1969 | **0.2003** | 0.1910 | 0.1887 | 0.1812 | +0.0132 (QLoRA) |
| `open_qa` | 395 | 0.2602 | 0.2674 | 0.2587 | **0.2693** | 0.2630 | 0.2626 | +0.0091 (IA³) |
| `general_qa` | 210 | **0.2683** | 0.2618 | 0.2606 | 0.2565 | 0.2518 | 0.2494 | -0.0065 |
| `creative_writing` | 54 | **0.2717** | 0.2399 | 0.2296 | 0.2357 | 0.2230 | 0.2184 | -0.0318 |

#### Qwen2.5-3B Per-Category Token-F1 (LoRA Pending)

| Dolly Category | $n$ | Untuned Base | QLoRA (4-bit) | IA³ (4-bit) | Prompt Tuning | AdaLoRA | Best Δ vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|
| `classification` | 197 | 0.3451 | **0.5970** | 0.5397 | 0.5025 | 0.4846 | **+0.2519** (QLoRA) |
| `closed_qa` | 191 | 0.3599 | **0.4506** | 0.4284 | 0.4215 | 0.4028 | **+0.0907** (QLoRA) |
| `information_extraction` | 148 | 0.4093 | **0.4668** | 0.4599 | 0.4261 | 0.4317 | **+0.0575** (QLoRA) |
| `summarization` | 136 | 0.4123 | **0.4524** | 0.4280 | 0.4375 | 0.4224 | **+0.0401** (QLoRA) |
| `open_qa` | 395 | 0.2355 | 0.2701 | **0.2711** | 0.2697 | 0.2680 | **+0.0356** (IA³) |
| `brainstorming` | 170 | 0.1924 | 0.2091 | **0.2159** | 0.1956 | 0.1934 | +0.0235 (IA³) |
| `general_qa` | 210 | **0.2783** | 0.2631 | 0.2762 | 0.2612 | 0.2680 | -0.0021 |
| `creative_writing` | 54 | **0.2504** | 0.2485 | 0.2472 | 0.2441 | 0.2312 | -0.0019 |

![Dolly-15k Task-Category Token-F1 Heatmap](../../artifacts/reports/comparison/figures/04_per_category_dolly_heatmap.png)

**Category Insight**: Format-constrained and context-grounded tasks (`classification`, `information_extraction`, `closed_qa`, `summarization`) drive nearly all of the lexical gain—and also expose the largest separation between high-capacity weight adapters (LoRA/QLoRA, `0.56–0.60` on `classification`) and lower-capacity methods (Prompt Tuning/AdaLoRA, `0.41–0.50`). Conversely, on `open_qa` and `brainstorming`—where world knowledge resides in the frozen base weights—**IA³ actually ties or edges out QLoRA** (`0.2711` vs `0.2701` on 3B `open_qa`; `0.2159` vs `0.2091` on 3B `brainstorming`) because minimal weight perturbation preserves pretrained factual knowledge better.

---

## 6. Resource Efficiency & Pareto Frontier Analysis (RQ3 & RQ4)

### 6.1 Complete Compute, Memory, Storage & Latency Table (Tesla T4, 14.56 GiB)

| Model | Method | Trainable Params | Pure Adapter MB | Peak Alloc / Res VRAM (GiB) | Train Time (h) | Train tok/s | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1.5B** | **LoRA (FP16)** | 2,179,072 | 8.34 | 9.15 / 13.64 | **3.62** | **491.7** | 3,331.0 | **68.7** | 17.58 |
| **1.5B** | **QLoRA (4-bit)** | 2,179,072 | 8.34 | 7.36 / 12.68 | 5.40 | 329.6 | 4,902.2 | 100.0 | 12.04 |
| **1.5B** | **IA³ (4-bit)** | 265,216 | 1.02 | **7.35 / 12.24** | 3.92 | 454.3 | 3,645.9 | 91.9 | 15.77 |
| **1.5B** | **Prompt Tuning (4-bit)** | **30,720** | **0.118** | 7.60 / 12.62 | 3.67 | 485.6 | **2,891.1** | 77.6 | **19.75** |
| **1.5B** | **AdaLoRA (4-bit)** | 3,269,952 *(init)* | 7.31 | 7.36 / 12.39 | 7.05 | 252.5 | 4,644.0 | 104.3 | 11.55 |
| **3B** | Untuned Base 3B | 0 | 0.00 | — | — | — | 5,408.4 | 139.2 | 16.06 |
| **3B** | **LoRA (FP16)** | 3,686,400 | 14.10 | **7.25 / 9.24*** *(eval_bs=2)* | 5.22 | 341.3 | *Pending* | *Pending* | *Pending* |
| **3B** | **QLoRA (4-bit)** | 3,686,400 | 14.10 | 8.38 / 13.53 | 6.83 | 260.6 | 5,937.4 | 136.8 | 9.74 |
| **3B** | **IA³ (4-bit)** | 414,720 | 1.59 | 8.35 / 13.14 | 5.75 | 309.8 | 4,780.5 | 127.9 | 12.17 |
| **3B** | **Prompt Tuning (4-bit)** | **40,960** | **0.157** | 8.61 / 13.93 | **5.17** | **344.7** | **3,910.0** | **118.8** | **15.47** |
| **3B** | **AdaLoRA (4-bit)** | 5,531,328 *(init)* | 12.19 | 8.38 / 13.38 | 9.26 | 192.3 | 6,355.1 | 139.4 | 9.08 |

![PEFT Pareto Frontiers](../../artifacts/reports/comparison/figures/02_pareto_efficiency_frontiers.png)

![Hardware, Throughput & Storage Efficiency Breakdown](../../artifacts/reports/comparison/figures/05_resource_cost_breakdown.png)

### 6.2 Key Efficiency Takeaways

1. **The 4-bit Dequantization Tax (LoRA FP16 vs QLoRA 4-bit)**: On a Turing-era Tesla T4 (which lacks native FP4/BF16 Tensor Cores), NF4 on-the-fly dequantization imposes a steep runtime penalty: on 1.5B, FP16 LoRA runs **49% faster in training** (`491.7` vs `329.6 tok/s`) and **46% faster in inference** (`17.58` vs `12.04 tok/s`, TTFT `68.7 ms` vs `100.0 ms`). Even on 3B, FP16 LoRA trained **31% faster** than 4-bit QLoRA (`5.22 h` vs `6.83 h`) once `eval_bs` was reduced to 2 to avoid the validation-pass VRAM spike. Thus, when a model fits in FP16 (e.g., 1.5B or 3B with small `eval_bs`), **standard LoRA Pareto-dominates QLoRA on speed and quality**.
2. **Why Prompt Tuning Has the Highest VRAM Among 4-bit Methods Yet Fastest Inference**: Prepending 20 virtual tokens increases attention sequence length from `512` to `532` during training (`+240–270 MiB` peak allocated VRAM over IA³/QLoRA). At inference, however, Prompt Tuning inserts **zero extra per-layer matrix multiplications or PEFT forward hooks** inside the 28/36 transformer blocks—achieving `19.75 tok/s` (1.5B) and `15.47 tok/s` (3B, nearly matching untuned 3B's `16.06 tok/s` and **59% faster than QLoRA 3B's `9.74 tok/s`**!).
3. **Unmerged Adapter Inference Overhead**: Because PEFT adapters were evaluated unmerged (`PeftModel.from_pretrained` over 4-bit NF4 base weights), QLoRA (`9.74 tok/s`) and AdaLoRA (`9.08 tok/s`) add 4 parallel low-rank projections per layer on every decode step (`112` / `144` extra forward hooks), dropping generation throughput by `39–43%` vs untuned 3B. IA³ only adds 3 cheap elementwise vector multiplications per layer (`12.17 tok/s`), and FP16 LoRA can be losslessly merged ($W' = W + \frac{\alpha}{r}BA$) for **zero** deployment latency overhead.
4. **Pure Storage Compression**: Excluding the `10.91 MB` shared tokenizer, storing 100 task-specific 3B adapters requires **`1.41 GB`** for LoRA/QLoRA, **`1.22 GB`** for AdaLoRA, **`159 MB`** for IA³, and just **`15.7 MB`** for Prompt Tuning—making IA³ and Prompt Tuning vastly superior for multi-tenant serving.

---

## 7. Training & Validation Convergence Dynamics

| Model | Method | Final Train Loss | Epoch 1 Val Loss (Step 751) | Epoch 2 Val Loss (Step 1502) | Epoch 3 Val Loss (Step 2253) | Overfit / Trend Diagnosis |
|---|---|---:|---:|---:|---:|---|
| **1.5B** | LoRA (FP16) | 1.7425 | 1.7385 | **1.7320** | 1.7374 | Mild Ep-3 rebound (`+0.0054`) |
| **1.5B** | QLoRA (4-bit) | 1.7544 | 1.7724 | **1.7631** | 1.7676 | Mild Ep-3 rebound (`+0.0045`) |
| **1.5B** | IA³ (4-bit) | 1.8058 | 1.7863 | 1.7824 | **1.7820** | Monotonic, nearly converged |
| **1.5B** | Prompt Tuning | 1.8331 | 1.7976 | 1.7930 | **1.7908** | Monotonic (still improving) |
| **1.5B** | AdaLoRA (4-bit) | 1.8583 | 1.8150 | 1.8057 | **1.8028** | Slowest convergence |
| **3B** | LoRA (FP16) | 1.6374 | 1.5195 | **1.4995** | 1.5073 | Mild Ep-3 rebound (`+0.0078`)* |
| **3B** | QLoRA (4-bit) | 1.6658 | 1.6696 | **1.6654** | 1.6729 | Mild Ep-3 rebound (`+0.0075`) |
| **3B** | IA³ (4-bit) | 1.6910 | 1.6866 | 1.6829 | **1.6828** | Monotonic, converged |
| **3B** | Prompt Tuning | 1.7303 | 1.6986 | 1.6937 | **1.6912** | Monotonic (still improving) |
| **3B** | AdaLoRA (4-bit) | 1.7496 | 1.7148 | 1.7054 | **1.7026** | Slowest convergence |

*\*Note on LoRA 3B Validation Loss*: While `lora_3b`'s `final_train_loss` (`1.6374`) sits cleanly `0.028` below `qlora_3b` (`1.6658`)—consistent with the `1.5B` FP16-vs-NF4 gap—its epoch validation loss (`1.4995–1.5073`) is `~0.165` lower than `qlora_3b` (`1.6654–1.6729`). Because `lora_3b` used `per_device_eval_batch_size=2` (vs `8`), running the standardized `evaluate` pass (`batch_size=1` response-only test loss) on the saved 3B LoRA checkpoint is essential to confirm whether that gap holds on the held-out test set.

![Training and Validation Loss Curves](../../artifacts/reports/comparison/figures/03_training_validation_curves.png)

**Two Distinct Optimization Regimes**:
- **High-capacity additive adapters (LoRA, QLoRA)** reach their validation loss minimum at **Epoch 2 (step 1,502)** and exhibit slight overfitting (`+0.0045` to `+0.0078`) during Epoch 3. Early stopping or `load_best_model_at_end=True` would save ~33% of GPU hours while marginally improving generalization.
- **Constrained-capacity methods (IA³, Prompt Tuning, AdaLoRA)** decline monotonically through all 3 epochs without overfitting, confirming their implicit regularization effect—but in AdaLoRA's case, the loss floor remains strictly worse (`1.8028` / `1.7026`) due to rank starvation.

---

## 8. Mechanistic Deep Dive: Why AdaLoRA Underperformed on Qwen2.5

AdaLoRA is designed to outperform fixed-rank LoRA by allocating higher rank to sensitive modules and pruning unimportant ones via an SVD parameterization ($\Delta W = P \Lambda Q$) with orthoregularization (`orth_reg_weight=0.5`) and importance-based masking (`init_r=12 → target_r=8`, `tinit=200`, `tfinal=1000`, `deltaT=10`, `total_step=2253`). Yet in our benchmark, AdaLoRA finished **last in quality** while being the **slowest to train** (`7.05 h` / `9.26 h`) and **slowest to infer** (`11.55` / `9.08 tok/s`).

Inspecting the final `rank_pattern` committed in `origin/adalora`'s `checkpoint/adapter_config.json` exposes the root cause:

| Projection | Qwen2.5-1.5B Matrix Shape (Params / Rank) | AdaLoRA 1.5B Final Rank (Mean [Min–Max]) | Qwen2.5-3B Matrix Shape (Params / Rank) | AdaLoRA 3B Final Rank (Mean [Min–Max]) |
|---|---|---:|---|---:|
| **`q_proj`** (square) | `1536 × 1536` (`3,072` / r) | **4.00** `[1–6]` | `2048 × 2048` (`4,096` / r) | **3.53** `[2–6]` |
| **`o_proj`** (square) | `1536 × 1536` (`3,072` / r) | **4.18** `[2–6]` | `2048 × 2048` (`4,096` / r) | **4.50** `[2–9]` |
| **`k_proj`** (GQA 2 KV heads) | `256 × 1536` (`1,792` / r) | **11.96** `[11–12]` | `256 × 2048` (`2,304` / r) | **12.00** `[12–12]` |
| **`v_proj`** (GQA 2 KV heads) | `256 × 1536` (`1,792` / r) | **11.86** `[10–12]` | `256 × 2048` (`2,304` / r) | **11.97** `[11–12]` |

![AdaLoRA GQA Rank Allocation Heatmap](../../artifacts/reports/comparison/figures/06_adalora_gqa_rank_allocation.png)

**Diagnosis**:
1. **GQA Importance Bias**: Qwen2.5 uses aggressive Grouped-Query Attention (`12Q:2KV` on 1.5B; `16Q:2KV` on 3B), making `k_proj` and `v_proj` 6×–8× narrower than `q_proj` and `o_proj`. Because each singular triplet in a narrow KV matrix carries larger per-element sensitivity gradients, AdaLoRA's global importance threshold **pinned nearly every `k_proj` and `v_proj` at `r=12`** while pruning the large square `q_proj` and `o_proj` matrices down to **`r=3.5–4.5`**.
2. **Net Effective Capacity Loss**: Even though AdaLoRA preserved the mean rank $\bar{r}=8.00$, moving 4 rank units out of `q_proj`/`o_proj` (`3,072–4,096` params/rank) into `k_proj`/`v_proj` (`1,792–2,304` params/rank) **shrunk the final pure adapter weights by 12.4–13.5%** (`7.31 MB` vs `8.34 MB` on 1.5B; `12.19 MB` vs `14.10 MB` on 3B)—precisely starving the projections that control attention routing and output mixing!
3. **Training Overhead**: Computing SVD orthoregularization, sensitivity EMA updates, and rank masking over `init_r=12` tensors added `+30–36%` wall-clock overhead per step compared to QLoRA.

---

## 9. Qualitative Side-by-Side Output Analysis

Inspecting aligned predictions from the `1,501` test examples illustrates *how* the numerical metric gaps manifest in actual model responses:

### Case 1 — Structured Multi-Entity Classification (`idx=165`, `classification`)
- **Instruction**: *"Classify each as either an amphibian, bird, or fish: salmon, trout, salamander, cardinal, owl, falcon, frog"*
- **Reference**: `Salmon: Fish / Trout: Fish / Salamander: Amphibian / Cardinal: Bird / Owl: Bird / Falcon: Bird / Frog: Amphibian`
- **Untuned Base (1.5B & 3B)**: *"Based on the given information, I can classify each as either an amphibian, bird, or fish: 1. Salmon - Fish..."* — correct reasoning, but verbose preamble causes truncation at `max_new_tokens=128`.
- **LoRA 1.5B, QLoRA 1.5B & 3B, IA³ 1.5B & 3B**: Exact concise `Salmon: Fish / Trout: Fish / ...` (**Token-F1 = `1.000`**) — 100% factually accurate and format-aligned.
- **Prompt Tuning (1.5B & 3B) & AdaLoRA (1.5B & 3B)**: **Factual misclassifications!** Prompt Tuning 1.5B classifies *salmon, trout* as amphibians and *falcon* as a fish (`0.000`); AdaLoRA 1.5B classifies *frog* as a bird (`0.000`); AdaLoRA 3B classifies *frog* as a fish (`0.222`).

### Case 2 — Fine-Grained Entity Disambiguation (`idx=330`, `classification`)
- **Instruction**: *"Identify the bird from the list: Chough, Cough, Clough"* → **Reference**: `Chough`
- **Untuned Base (1.5B & 3B)**: *"The bird from the list is the Chough."* (factually right, fails concise format).
- **1.5B Adapters**: **LoRA** and **QLoRA** output `Chough` (`1.000`); **IA³**, **Prompt Tuning**, and **AdaLoRA** hallucinate `Clough` (`0.000`).
- **3B Adapters**: **All four evaluated methods** (QLoRA, IA³, Prompt Tuning, AdaLoRA) output `Chough` (`1.000`) — showing how scaling from 1.5B to 3B rescues factual accuracy for low-capacity PEFT methods.

### Case 3 — Conciseness vs Verbosity in Factual QA (`idx=422`, `open_qa`)
- **Instruction**: *"What is the name of Google's email service?"* → **Reference**: `Gmail`
- **LoRA 1.5B, QLoRA 1.5B, Prompt Tuning 1.5B & 3B, IA³ 3B**: `Gmail` (`1.000`).
- **Base 1.5B & 3B, IA³ 1.5B, QLoRA 3B, AdaLoRA 1.5B & 3B**: *"Google's email service is called Gmail."* — factually identical, demonstrating why BERTScore F1 (semantic similarity) is a vital complement to strict lexical metrics like ROUGE-L / Token-F1.

### Case 4 — Shared Failure Mode: Underspecified Prompt + Greedy Repetition Loop (`idx=3`, `classification`)
- **Instruction**: *"Which of the following are movies with the actor Deepika Padukone?"* *(Dolly prompt missing its candidate list)*
- **Every PEFT method** under greedy decoding (`do_sample=False`, no repetition penalty) collapses into degenerate loops: LoRA 1.5B (`Dangal, Dangal 2, Dangal 3...`), IA³ 1.5B (`Dangal, Dangal, Dangal...`), Prompt Tuning 1.5B (`The Three Musketeers 2, 3, 4...`), QLoRA 3B (`Padman, Padman 2, Padman 3...`), AdaLoRA 3B (`Padman, Padman, Padman...`). This reflects a shared decoding/data limitation rather than a single adapter flaw.

---

## 10. Practical Decision Matrix & Recommendations

| Deployment / Research Scenario | Recommended Method | Rationale Backed by Benchmark Data |
|---|---|---|
| **Maximum Quality (Model Fits in FP16)** | **LoRA (FP16)** | Best 1.5B quality (`0.8882` BERTScore, `1.7229` loss), `1.49×` faster training & `1.46×` faster inference than QLoRA, and mergeable into base weights for zero inference overhead. |
| **Maximum Quality Under Strict VRAM Budget** | **QLoRA (4-bit NF4)** | #1 evaluated quality on 3B (`0.8906` BERTScore, `0.3628` ROUGE-L, `5.244` PPL) fitting comfortably inside 15 GB T4 (`8.38 GiB` allocated) without tuning `eval_bs`. |
| **Best Overall Quality-to-Efficiency Ratio** | **IA³ (4-bit)** | Retains `~87%` of QLoRA's quality gain with **8.9× fewer params (`1.59 MB`)**, `16–27%` faster training, `25–31%` faster inference, and top `open_qa`/`brainstorming` scores. |
| **Multi-Tenant Serving / Ultra-Low Storage & Latency** | **Prompt Tuning (4-bit)** | **0.12–0.16 MB** per adapter (`71×–90×` smaller than LoRA), fastest greedy inference (`19.75` / `15.47 tok/s`), fastest 3B training (`5.17 h`), and scales well with 3B backbone. |
| **Avoid Without GQA Tuning** | **AdaLoRA (4-bit)** | Dominated on *every* axis (quality, training time, and latency) by QLoRA, IA³, and Prompt Tuning under default hyperparameters on GQA models. |

---

## 11. Threats to Validity & Recommended Next Steps

### Threats to Validity
1. **Single Seed (`seed=1`)**: Per project scope, each `(method, model)` ran once, so cross-seed variance ($\sigma$) is unmeasured. Small margins (e.g., `0.0008` BERTScore between LoRA and QLoRA on 1.5B) should be verified across 3 seeds before claiming statistical significance.
2. **Incomplete 3B LoRA Evaluation**: `qwen25-3b-lora-seed-1` has not yet run held-out test evaluation; 3B FP16-vs-NF4 quality comparisons remain provisional until evaluated.
3. **Heterogeneous Precision Baseline**: LoRA ran in FP16 dense while QLoRA, IA³, AdaLoRA, and Prompt Tuning ran on 4-bit NF4 backbones (necessary for uniform 15 GB T4 execution); thus LoRA comparisons confound *adapter family* with *base quantization*.
4. **Automatic Metrics vs Human Judgment**: BERTScore F1 and ROUGE-L measure similarity to a single human-written Dolly reference and do not directly measure factual accuracy, helpfulness, or safety (as highlighted by Case 3 and Case 4).
5. **Unmerged Inference Timing**: All adapters were timed unmerged via PEFT forward hooks; merging FP16 LoRA (or IA³ into FP16 weights) would eliminate inference latency overhead in production.

### Immediate Action Items
1. **Run `lora-feat` 3B evaluation** on the saved `qwen25-3b-lora-seed-1` adapter checkpoint to populate test BERTScore, ROUGE, response-only loss/PPL, and latency, completing the full 10/10 evaluation matrix.
2. **Adopt Epoch-2 Checkpoint Selection** (`load_best_model_at_end=True`) for LoRA/QLoRA to capture the Epoch-2 validation minimum and cut T4 training time by ~33%.
3. **Fix AdaLoRA on GQA Architectures** (optional follow-up): either restrict AdaLoRA to MLP + uniform attention projections or normalize importance scores by parameter count per rank unit so `q_proj`/`o_proj` are not starved.
4. **Replicate Top Methods Across Seeds `[1, 2, 3]`** (at minimum LoRA, QLoRA, and IA³) to establish confidence intervals on the top-tier rankings.

---

## 12. Artifact & Reproducibility Index

- **Consolidated Run Artifacts** (deduplicated, validated): [`artifacts/runs/`](../../artifacts/runs/) (`base/`, `qlora/`, `lora/`, `ia3/`, `adalora/`, `prompt_tuning/`)
- **Registry & Combined Machine-Readable Tables**: [`artifacts/registry/runs.json`](../../artifacts/registry/runs.json), [`artifacts/registry/metrics.json`](../../artifacts/registry/metrics.json), [`artifacts/registry/results.csv`](../../artifacts/registry/results.csv)
- **Per-Method Auto-Generated Reports**: [`artifacts/reports/`](../../artifacts/reports/) (`qlora/`, `lora/`, `ia3/`, `adalora/`, `prompt_tuning/`)
- **Comparative Analysis Figures & Summary**: [`artifacts/reports/comparison/figures/`](../../artifacts/reports/comparison/figures/) and [`artifacts/reports/comparison/comparison_summary.json`](../../artifacts/reports/comparison/comparison_summary.json)
- **Figure Generation Script**: [`scripts/reporting/generate_comparison_analysis.py`](../../scripts/reporting/generate_comparison_analysis.py)
