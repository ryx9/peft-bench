# AdaLoRA Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-19T16:39:18.310587+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `adalora` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **2**; completed: **2**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`adalora`)** [complete (1/1)]: BERTScore F1 = 0.8824 (n=1), ΔBERTScore F1 vs base = 0.0042 (n=1), ROUGE-L = 0.3199 (n=1).
- **Qwen/Qwen2.5-3B (`adalora`)** [complete (1/1)]: BERTScore F1 = 0.8851 (n=1), ΔBERTScore F1 vs base = 0.0091 (n=1), ROUGE-L = 0.3332 (n=1).

## 2. Research Questions

1. How well does AdaLoRA adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?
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
| qwen25-15b-adalora-seed-1 | adalora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-3b-adalora-seed-1 | adalora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |

## 5. Run Accounting

| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |
|---|---|---|---|---:|---|---|---|---|
| base-qwen25-15b | base | baseline | Qwen/Qwen2.5-1.5B | — | completed | — | 2026-12-11T12:21:25.768503+00:00 | `artifacts/runs/base/base-qwen25-15b` |
| base-qwen25-3b | base | baseline | Qwen/Qwen2.5-3B | — | completed | — | 2026-12-11T14:42:37.579803+00:00 | `artifacts/runs/base/base-qwen25-3b` |
| qwen25-15b-adalora-seed-1 | adalora | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T15:29:22.613973+00:00 | 2026-12-18T23:53:38.704100+00:00 | `artifacts/runs/adalora/qwen25-15b-adalora-seed-1` |
| qwen25-3b-adalora-seed-1 | adalora | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T20:59:58.434396+00:00 | 2026-12-19T08:54:26.925652+00:00 | `artifacts/runs/adalora/qwen25-3b-adalora-seed-1` |

## 6. Training Behavior

| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |
|---|---|---|---:|---|---:|---|---:|---:|
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | completed | 1.8583 | step 751: 1.8150; step 1502: 1.8057; step 2253: 1.8028 | 25379.3 | 252.5 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | completed | 1.7496 | step 751: 1.7148; step 1502: 1.7054; step 2253: 1.7026 | 33333.2 | 192.3 |

## 7. Generation Quality (Held-Out Test Set, n=1,501)

> Note: Perplexity across different model tokenizers is only directly comparable within the same model family/tokenizer; `Qwen2.5-1.5B` and `Qwen2.5-3B` share the Qwen2.5 tokenizer vocabulary.

| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0.8782 | — | 0.2840 | — | 0.3689 | 0.1739 | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0.8760 | — | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 | 5.9249 |
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | 0.8824 | 0.0042 | 0.3199 | 0.0359 | 0.3878 | 0.2035 | 1.7877 | 5.9757 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | 0.8851 | 0.0091 | 0.3332 | 0.0498 | 0.4088 | 0.2167 | 1.6817 | 5.3749 |

### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)

| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---|---|---|---|---|---|
| adalora | Qwen/Qwen2.5-1.5B | 1/1 | 0.8824 (n=1) | 0.0042 (n=1) | 0.3199 (n=1) | 0.0359 (n=1) | 1.7877 (n=1) | 5.9757 (n=1) |
| adalora | Qwen/Qwen2.5-3B | 1/1 | 0.8851 (n=1) | 0.0091 (n=1) | 0.3332 (n=1) | 0.0498 (n=1) | 1.6817 (n=1) | 5.3749 (n=1) |

## 8. Resource Efficiency

| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0 | 0.000% | 0.00 | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0 | 0.000% | 0.00 | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | 3,269,952 | 0.367% | 18.21 | 7541.1 | 12686.0 | 4644.0 | 104.3 | 11.55 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | 5,531,328 | 0.325% | 23.09 | 8581.4 | 13704.0 | 6355.1 | 139.4 | 9.08 |

## 9. Cross-Model Comparison (1.5B vs 3B)

| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B AdaLoRA (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B AdaLoRA (Mean ± Std) |
|---|---|---|---|---|
| BERTScore F1 | 0.8782 | 0.8824 (n=1) | 0.8760 | 0.8851 (n=1) |
| ROUGE-L | 0.2840 | 0.3199 (n=1) | 0.2834 | 0.3332 (n=1) |
| Test Response-Only Loss | N/A (missing) | 1.7877 (n=1) | 1.7792 | 1.6817 (n=1) |
| Test Perplexity | N/A (missing) | 5.9757 (n=1) | 5.9249 | 5.3749 (n=1) |
| Trainable Parameters | N/A (missing) | 3269952 (n=1) | N/A (missing) | 5531328 (n=1) |
| Adapter Size (MB) | N/A (missing) | 18.21 (n=1) | N/A (missing) | 23.09 (n=1) |
| Peak Allocated VRAM (MB) | N/A (missing) | 7541.1 (n=1) | N/A (missing) | 8581.4 (n=1) |
| Peak Reserved VRAM (MB) | N/A (missing) | 12686.0 (n=1) | N/A (missing) | 13704.0 (n=1) |
| Training Wall-Clock (hours) | N/A (missing) | 7.05 (n=1) | N/A (missing) | 9.26 (n=1) |
| Training Throughput (tok/s) | N/A (missing) | 252.5 (n=1) | N/A (missing) | 192.3 (n=1) |
| Inference Latency (ms) | N/A (missing) | 4644.0 (n=1) | 5408.4 | 6355.1 (n=1) |
| Inference TTFT (ms) | N/A (missing) | 104.3 (n=1) | N/A (missing) | 139.4 (n=1) |
| Inference Generation (tok/s) | N/A (missing) | 11.55 (n=1) | 16.06 | 9.08 (n=1) |

## 10. Visual Analysis

![bertscore_vs_peak_vram.png](figures/bertscore_vs_peak_vram.png)

![bertscore_vs_training_hours.png](figures/bertscore_vs_training_hours.png)

![delta_quality_vs_trainable_params.png](figures/delta_quality_vs_trainable_params.png)

![paired_15b_vs_3b_metrics.png](figures/paired_15b_vs_3b_metrics.png)

![training_curves.png](figures/training_curves.png)


## 11. Qualitative Analysis

Selection procedure: Deterministic ranking by Token-F1 over the 1501 aligned held-out test predictions comparing `qwen25-15b-adalora-seed-1` and `qwen25-3b-adalora-seed-1` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 Token-F1), and 2 lowest-scoring failure cases.

### Success (largest 3B improvement) — Test Index `330`
- **Instruction**: Identify the bird from the list: Chough, Cough, Clough
- **Reference**: Chough
- **Base 1.5B**: The bird from the list is the Chough.
- **ADALORA 1.5B (qwen25-15b-adalora-seed-1)**: Clough
- **Base 3B**: The bird from the list is the Chough.
- **ADALORA 3B (qwen25-3b-adalora-seed-1)**: Chough

### Success (2nd largest 3B improvement) — Test Index `566`
- **Instruction**: What's the oldest capital in the world?
- **Reference**: Damascus
- **Base 1.5B**: Damascus is the oldest capital in the world, with a history dating back to the 3rd millennium BC. It is located in the modern-day country of Syria and is considered one of the oldest continuously inhabited cities in the ...
- **ADALORA 1.5B (qwen25-15b-adalora-seed-1)**: Damascus is the oldest capital in the world.
- **Base 3B**: The oldest capital in the world is Damascus, which has been the capital of Syria since ancient times.
- **ADALORA 3B (qwen25-3b-adalora-seed-1)**: Damascus

### Median case — Test Index `36`
- **Instruction**: How old were the indigenous civilizations in Mexico prior to European contact?
- **Reference**: There were many civilizations that came prior to European contact, some that date back as early as 8,000 BCE. The last civilization to dominate Mexico a century prior to European contact were the Aztecs, whose capital, T...
- **Base 1.5B**: The indigenous civilizations in Mexico prior to European contact were quite old. The Olmec civilization, for example, dates back to around 1200 BCE, while the Maya civilization dates back to around 2000 BCE. The Zapotec ...
- **ADALORA 1.5B (qwen25-15b-adalora-seed-1)**: The indigenous civilizations in Mexico prior to European contact were the Olmec, Maya, Zapotec, Teotihuacan, and Purepecha.
- **Base 3B**: The indigenous civilizations in Mexico prior to European contact were very old and had a rich history. They were home to many intertwined civilizations, including the Olmec, Maya, Zapotec, Teotihuacan, and Purepecha. The...
- **ADALORA 3B (qwen25-3b-adalora-seed-1)**: The indigenous civilizations in Mexico prior to European contact were the Olmec, Maya, Zapotec, Teotihuacan, and Purepecha.

### Failure case 1 (lowest 3B Token-F1) — Test Index `3`
- **Instruction**: Which of the following are movies with the actor Deepika Padukone?
- **Reference**: Pathan, Citadel, Om Shanti Om, Love Aaj Kal, Milli, Bala
- **Base 1.5B**: I'm sorry, but I cannot provide a response to your request as I am an AI language model and do not have access to information about movies. Please provide me with more specific information or context so that I can assist...
- **ADALORA 1.5B (qwen25-15b-adalora-seed-1)**: The following are movies with the actor Deepika Padukone: 1. Love, Antony and the Queen 2. The Dirty Picture 3. The Three Idiots 4. The Love Letter 5. The Love Letter 2 6. The Love Letter 3 7. The Love Letter 4 8. The Lo...
- **Base 3B**: Deepika Padukone is an Indian actress who has appeared in several movies. Some of the movies in which she has appeared include:  1. "Padmaavat" (2018) 2. "Bajirao Mastani" (2015) 3. "Gangubai Kathiawadi" (2019) 4. "Padma...
- **ADALORA 3B (qwen25-3b-adalora-seed-1)**: Padmaavat, Padman, Padmaavat, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman, Padman...

### Failure case 2 (2nd lowest 3B Token-F1) — Test Index `16`
- **Instruction**: Prince introduced his iconic symbol on the cover of which single?
- **Reference**: 1999.
- **Base 1.5B**: Prince introduced his iconic symbol on the cover of "Purple Rain".
- **ADALORA 1.5B (qwen25-15b-adalora-seed-1)**: Prince introduced his iconic symbol on the cover of "Purple Rain".
- **Base 3B**: Prince introduced his iconic symbol, the "Love Symbol," on the cover of his 1987 album "Purple Rain." The album was a massive success and helped solidify Prince's status as a musical icon. The "Love Symbol" became a symb...
- **ADALORA 3B (qwen25-3b-adalora-seed-1)**: Purple Rain


## 12. Threats to Validity

- **Seed count (scope deviation)**: Reduced to 1 seed per model (`[1]`) per project owner directive instead of the originally planned 3 seeds; cross-seed standard deviation is therefore unmeasured (`n=1`).
- **Metric limitations**: BERTScore and ROUGE-L measure semantic and lexical similarity to Dolly reference answers, not factual correctness or human preference.
- **Hardware & kernel determinism**: CUDA/cuDNN kernels and NF4/FP16 execution on Colab T4 GPUs do not guarantee bitwise determinism across runs.
- **Sequence truncation**: Examples exceeding 512 tokens have response tails truncated while preserving prompt structure.
- **Split stratification**: Dolly examples were shuffled deterministically with seed 2025 (`80/10/10`) without category stratification; category counts are documented in `split_manifest.json`.

## 13. Conclusion

- **RQ1 (Adaptation quality)**: Both models adapted to Dolly 15K via AdaLoRA (1.5B ΔBERTScore F1 = 0.0042 (n=1), ΔROUGE-L = 0.0359 (n=1); 3B ΔBERTScore F1 = 0.0091 (n=1), ΔROUGE-L = 0.0498 (n=1)).
- **RQ2 (Quality & loss across sizes)**: 3B achieved BERTScore F1 = 0.8851 (n=1) and test loss = 1.6817 (n=1) vs 1.5B BERTScore F1 = 0.8824 (n=1) and test loss = 1.7877 (n=1).
- **RQ3 (Training cost)**: 3B required 9.26 (n=1) hours and 8581.4 (n=1) MB peak allocated VRAM vs 7.05 (n=1) hours and 7541.1 (n=1) MB for 1.5B.
- **RQ4 (Adapter & inference cost)**: Adapter checkpoints are 18.21 (n=1) MB (1.5B) vs 23.09 (n=1) MB (3B); mean generation latency is 4644.0 (n=1) ms vs 6355.1 (n=1) ms.
- **RQ5 (Quality-vs-resource trade-off)**: Increasing base scale from 1.5B to 3B trades higher training wall-clock time, VRAM, and inference latency for stronger held-out loss/generation quality; neither size dominates across all efficiency and quality axes simultaneously.

## 14. Reproducibility Appendix

- **Configuration**: `configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **Commands**: `qlora-bench validate-config`, `qlora-bench prepare-data`, `qlora-bench train`, `qlora-bench evaluate`, `qlora-bench aggregate`, `qlora-bench report`
- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `artifacts/reports/adalora/results.json`, `artifacts/reports/adalora/results.csv`, `artifacts/reports/adalora/tables/summary_aggregates.csv`
