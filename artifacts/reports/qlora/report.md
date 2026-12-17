# QLoRA Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-17T17:03:27.542548+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `qlora` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **2**; completed: **2**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`qlora`)** [complete (1/1)]: BERTScore F1 = 0.8874 (n=1), ΔBERTScore F1 vs base = 0.0092 (n=1), ROUGE-L = 0.3503 (n=1).
- **Qwen/Qwen2.5-3B (`qlora`)** [complete (1/1)]: BERTScore F1 = 0.8906 (n=1), ΔBERTScore F1 vs base = 0.0146 (n=1), ROUGE-L = 0.3628 (n=1).

## 2. Research Questions

1. How well does QLoRA adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?
2. How do generation quality and response-only loss/perplexity differ between the two model sizes?
3. What are the training costs in peak GPU memory (allocated vs reserved), wall-clock time, and throughput?
4. What are the adapter storage size and inference costs (latency, TTFT, generation throughput)?
5. How does the quality-versus-resource trade-off change as model size increases from 1.5B to 3B?

## 3. Methodology

- **Models**: Base checkpoints `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (not Instruct variants).
- **Dataset & Split**: `databricks/databricks-dolly-15k` (CC BY-SA 3.0), shuffled with fixed seed `2025` into 80% train / 10% validation / 10% test (`12,009 / 1,501 / 1,501` examples). Split manifest hashes are verified across runs.
- **Prompt & Masking**: Single template (`configs/prompt_template.txt`) including context only when present; max sequence length 512 tokens; prompt and padding tokens masked with `-100` so SFT loss and validation loss are computed on response tokens only.
- **QLoRA Configuration**: 4-bit NF4 (`bitsandbytes`), double quantization enabled, FP16 compute dtype, LoRA rank `r=8`, `alpha=16`, `dropout=0.05`, target modules `["q_proj", "k_proj", "v_proj", "o_proj"]`, gradient checkpointing enabled, microbatch size 1, gradient accumulation 16 (effective batch 16), 3 epochs, `paged_adamw_8bit`, learning rate `2e-4`.
- **Evaluation Protocol**: Greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`) on all 1,501 held-out test examples, evaluated with English BERTScore, ROUGE-1/2/L, response-only test loss, perplexity, latency, TTFT, and generation tokens/s. Each adapter is compared against its own untuned base checkpoint (`Δ = Adapter − Base`).

## 4. Execution Environment

| Run ID | Method | Phase | GPU | VRAM (MiB) | CUDA | Python | PyTorch | Transformers | PEFT | bitsandbytes |
|---|---|---|---|---:|---|---|---|---|---|---|
| pilot-qwen25-15b-s1 | qlora | pilot | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| pilot-qwen25-3b-s1 | qlora | pilot | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-15b-qlora-seed-1 | qlora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |
| qwen25-3b-qlora-seed-1 | qlora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |

## 5. Run Accounting

| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |
|---|---|---|---|---:|---|---|---|---|
| base-qwen25-15b | base | baseline | Qwen/Qwen2.5-1.5B | — | completed | — | 2026-12-11T12:21:25.768503+00:00 | `artifacts/runs/base/base-qwen25-15b` |
| base-qwen25-3b | base | baseline | Qwen/Qwen2.5-3B | — | completed | — | 2026-12-11T14:42:37.579803+00:00 | `artifacts/runs/base/base-qwen25-3b` |
| pilot-qwen25-15b-s1 | qlora | pilot | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-11T09:48:20.587768+00:00 | 2026-12-11T09:55:32.866338+00:00 | `artifacts/runs/qlora/pilot-qwen25-15b-s1` |
| pilot-qwen25-3b-s1 | qlora | pilot | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-11T09:56:39.444419+00:00 | 2026-12-11T10:03:56.654491+00:00 | `artifacts/runs/qlora/pilot-qwen25-3b-s1` |
| qwen25-15b-qlora-seed-1 | qlora | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-11T14:43:34.943298+00:00 | 2026-12-13T10:24:26.135815+00:00 | `artifacts/runs/qlora/qwen25-15b-qlora-seed-1` |
| qwen25-3b-qlora-seed-1 | qlora | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-15T18:00:45.684997+00:00 | 2026-12-16T00:53:04.567118+00:00 | `artifacts/runs/qlora/qwen25-3b-qlora-seed-1` |

## 6. Training Behavior

| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |
|---|---|---|---:|---|---:|---|---:|---:|
| pilot-qwen25-15b-s1 | qlora | Qwen/Qwen2.5-1.5B | 1 | completed | N/A (missing) | N/A | 166.9 | N/A (missing) |
| pilot-qwen25-3b-s1 | qlora | Qwen/Qwen2.5-3B | 1 | completed | 1.8628 | step 2: 1.7763 | 305.2 | N/A (missing) |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 1 | completed | 1.7544 | step 751: 1.7724; step 1502: 1.7631; step 2253: 1.7676 | 19442.0 | 329.6 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 1 | completed | 1.6658 | step 751: 1.6696; step 1502: 1.6654; step 2253: 1.6729 | 24597.5 | 260.6 |

## 7. Generation Quality (Held-Out Test Set, n=1,501)

> Note: Perplexity across different model tokenizers is only directly comparable within the same model family/tokenizer; `Qwen2.5-1.5B` and `Qwen2.5-3B` share the Qwen2.5 tokenizer vocabulary.

| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0.8782 | — | 0.2840 | — | 0.3689 | 0.1739 | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0.8760 | — | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 | 5.9249 |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 1 | 0.8874 | 0.0092 | 0.3503 | 0.0664 | 0.4157 | 0.2378 | 1.7563 | 5.7912 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 1 | 0.8906 | 0.0146 | 0.3628 | 0.0794 | 0.4306 | 0.2505 | 1.6571 | 5.2440 |

### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)

| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---|---|---|---|---|---|
| qlora | Qwen/Qwen2.5-1.5B | 1/1 | 0.8874 (n=1) | 0.0092 (n=1) | 0.3503 (n=1) | 0.0664 (n=1) | 1.7563 (n=1) | 5.7912 (n=1) |
| qlora | Qwen/Qwen2.5-3B | 1/1 | 0.8906 (n=1) | 0.0146 (n=1) | 0.3628 (n=1) | 0.0794 (n=1) | 1.6571 (n=1) | 5.2440 (n=1) |

## 8. Resource Efficiency

| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0 | 0.000% | 0.00 | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0 | 0.000% | 0.00 | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 1 | 2,179,072 | 0.245% | 19.25 | 7538.5 | 12980.0 | 4902.2 | 100.0 | 12.04 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 1 | 3,686,400 | 0.217% | 25.01 | 8576.8 | 13854.0 | 5937.4 | 136.8 | 9.74 |

## 9. Cross-Model Comparison (1.5B vs 3B)

| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B QLoRA (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B QLoRA (Mean ± Std) |
|---|---|---|---|---|
| BERTScore F1 | 0.8782 | 0.8874 (n=1) | 0.8760 | 0.8906 (n=1) |
| ROUGE-L | 0.2840 | 0.3503 (n=1) | 0.2834 | 0.3628 (n=1) |
| Test Response-Only Loss | N/A (missing) | 1.7563 (n=1) | 1.7792 | 1.6571 (n=1) |
| Test Perplexity | N/A (missing) | 5.7912 (n=1) | 5.9249 | 5.2440 (n=1) |
| Trainable Parameters | N/A (missing) | 2179072 (n=1) | N/A (missing) | 3686400 (n=1) |
| Adapter Size (MB) | N/A (missing) | 19.25 (n=1) | N/A (missing) | 25.01 (n=1) |
| Peak Allocated VRAM (MB) | N/A (missing) | 7538.5 (n=1) | N/A (missing) | 8576.8 (n=1) |
| Peak Reserved VRAM (MB) | N/A (missing) | 12980.0 (n=1) | N/A (missing) | 13854.0 (n=1) |
| Training Wall-Clock (hours) | N/A (missing) | 5.40 (n=1) | N/A (missing) | 6.83 (n=1) |
| Training Throughput (tok/s) | N/A (missing) | 329.6 (n=1) | N/A (missing) | 260.6 (n=1) |
| Inference Latency (ms) | N/A (missing) | 4902.2 (n=1) | 5408.4 | 5937.4 (n=1) |
| Inference TTFT (ms) | N/A (missing) | 100.0 (n=1) | N/A (missing) | 136.8 (n=1) |
| Inference Generation (tok/s) | N/A (missing) | 12.04 (n=1) | 16.06 | 9.74 (n=1) |

## 10. Visual Analysis

![bertscore_vs_peak_vram.png](figures/bertscore_vs_peak_vram.png)

![bertscore_vs_training_hours.png](figures/bertscore_vs_training_hours.png)

![delta_quality_vs_trainable_params.png](figures/delta_quality_vs_trainable_params.png)

![paired_15b_vs_3b_metrics.png](figures/paired_15b_vs_3b_metrics.png)

![training_curves.png](figures/training_curves.png)


## 11. Qualitative Analysis

Selection procedure: Deterministic ranking by Token-F1 over the 1501 aligned held-out test predictions comparing `qwen25-15b-qlora-seed-1` and `qwen25-3b-qlora-seed-1` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 Token-F1), and 2 lowest-scoring failure cases.

### Success (largest 3B improvement) — Test Index `330`
- **Instruction**: Identify the bird from the list: Chough, Cough, Clough
- **Reference**: Chough
- **Base 1.5B**: The bird from the list is the Chough.
- **QLORA 1.5B (qwen25-15b-qlora-seed-1)**: Chough
- **Base 3B**: The bird from the list is the Chough.
- **QLORA 3B (qwen25-3b-qlora-seed-1)**: Chough

### Success (2nd largest 3B improvement) — Test Index `782`
- **Instruction**: Identify the bird from the list: Butter, Bittern, Bitterness
- **Reference**: Bittern
- **Base 1.5B**: The bird from the list is the Bittern.
- **QLORA 1.5B (qwen25-15b-qlora-seed-1)**: Bittern
- **Base 3B**: The bird from the list is the Butter.
- **QLORA 3B (qwen25-3b-qlora-seed-1)**: Bittern

### Median case — Test Index `93`
- **Instruction**: Please summarize the MECE principle, give an example and explain how it can be used in business
- **Reference**: MECE stands for Mutually Exclusive, Collectively Exhaustive and serves as an organizing framework used by management consulting firms, such as McKinsey and BCG as a way to organize reports and complicated data.  Due to i...
- **Base 1.5B**: The MECE principle is a grouping principle that separates a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed by Barbara Minto at McKinsey & Company in the late...
- **QLORA 1.5B (qwen25-15b-qlora-seed-1)**: The MECE principle is a grouping principle for separating a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed in the late 1960s by Barbara Minto at McKinsey & C...
- **Base 3B**: The MECE principle is a method for organizing and categorizing information in a way that ensures that all possible categories are included and that no category is repeated. This principle is based on the idea that a set ...
- **QLORA 3B (qwen25-3b-qlora-seed-1)**: The MECE principle is a grouping principle for separating a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed in the late 1960s by Barbara Minto at McKinsey & C...

### Failure case 1 (lowest 3B Token-F1) — Test Index `3`
- **Instruction**: Which of the following are movies with the actor Deepika Padukone?
- **Reference**: Pathan, Citadel, Om Shanti Om, Love Aaj Kal, Milli, Bala
- **Base 1.5B**: I'm sorry, but I cannot provide a response to your request as I am an AI language model and do not have access to information about movies. Please provide me with more specific information or context so that I can assist...
- **QLORA 1.5B (qwen25-15b-qlora-seed-1)**: Dilwale Dulhania, Dil To Gaandmaan, Dil Chahta Hai, Dil Chahta Hai 2, Dilwale Dulhania Peepli Lega, Dilwale Dulhania Pehla Woh, Dilwale Dulhania Pehla Woh 2, Dilwale Dulhania Pehla Woh 3, Dilwale Dulhania Pehla Woh 4, Di...
- **Base 3B**: Deepika Padukone is an Indian actress who has appeared in several movies. Some of the movies in which she has appeared include:  1. "Padmaavat" (2018) 2. "Bajirao Mastani" (2015) 3. "Gangubai Kathiawadi" (2019) 4. "Padma...
- **QLORA 3B (qwen25-3b-qlora-seed-1)**: Deepika Padukone is an Indian actress. She has starred in many movies. Some of the movies she has starred in are: - Padmaavat - Padman - Padman 2 - Padman 3 - Padman 4 - Padman 5 - Padman 6 - Padman 7 - Padman 8 - Padman...

### Failure case 2 (2nd lowest 3B Token-F1) — Test Index `16`
- **Instruction**: Prince introduced his iconic symbol on the cover of which single?
- **Reference**: 1999.
- **Base 1.5B**: Prince introduced his iconic symbol on the cover of "Purple Rain".
- **QLORA 1.5B (qwen25-15b-qlora-seed-1)**: Purple Rain
- **Base 3B**: Prince introduced his iconic symbol, the "Love Symbol," on the cover of his 1987 album "Purple Rain." The album was a massive success and helped solidify Prince's status as a musical icon. The "Love Symbol" became a symb...
- **QLORA 3B (qwen25-3b-qlora-seed-1)**: Purple Rain


## 12. Threats to Validity

- **Seed count (scope deviation)**: Reduced to 1 seed per model (`[1]`) per project owner directive instead of the originally planned 3 seeds; cross-seed standard deviation is therefore unmeasured (`n=1`).
- **Metric limitations**: BERTScore and ROUGE-L measure semantic and lexical similarity to Dolly reference answers, not factual correctness or human preference.
- **Hardware & kernel determinism**: CUDA/cuDNN kernels and NF4/FP16 execution on Colab T4 GPUs do not guarantee bitwise determinism across runs.
- **Sequence truncation**: Examples exceeding 512 tokens have response tails truncated while preserving prompt structure.
- **Split stratification**: Dolly examples were shuffled deterministically with seed 2025 (`80/10/10`) without category stratification; category counts are documented in `split_manifest.json`.

## 13. Conclusion

- **RQ1 (Adaptation quality)**: Both models adapted to Dolly 15K via QLoRA (1.5B ΔBERTScore F1 = 0.0092 (n=1), ΔROUGE-L = 0.0664 (n=1); 3B ΔBERTScore F1 = 0.0146 (n=1), ΔROUGE-L = 0.0794 (n=1)).
- **RQ2 (Quality & loss across sizes)**: 3B achieved BERTScore F1 = 0.8906 (n=1) and test loss = 1.6571 (n=1) vs 1.5B BERTScore F1 = 0.8874 (n=1) and test loss = 1.7563 (n=1).
- **RQ3 (Training cost)**: 3B required 6.83 (n=1) hours and 8576.8 (n=1) MB peak allocated VRAM vs 5.40 (n=1) hours and 7538.5 (n=1) MB for 1.5B.
- **RQ4 (Adapter & inference cost)**: Adapter checkpoints are 19.25 (n=1) MB (1.5B) vs 25.01 (n=1) MB (3B); mean generation latency is 4902.2 (n=1) ms vs 5937.4 (n=1) ms.
- **RQ5 (Quality-vs-resource trade-off)**: Increasing base scale from 1.5B to 3B trades higher training wall-clock time, VRAM, and inference latency for stronger held-out loss/generation quality; neither size dominates across all efficiency and quality axes simultaneously.

## 14. Reproducibility Appendix

- **Configuration**: `configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **Commands**: `qlora-bench validate-config`, `qlora-bench prepare-data`, `qlora-bench train`, `qlora-bench evaluate`, `qlora-bench aggregate`, `qlora-bench report`
- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `artifacts/reports/qlora/results.json`, `artifacts/reports/qlora/results.csv`, `artifacts/reports/qlora/tables/summary_aggregates.csv`
