# IA3 Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-19T16:19:20.046824+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `ia3` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **2**; completed: **2**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`ia3`)** [complete (1/1)]: BERTScore F1 = 0.8846 (n=1), ΔBERTScore F1 vs base = 0.0064 (n=1), ROUGE-L = 0.3419 (n=1).
- **Qwen/Qwen2.5-3B (`ia3`)** [complete (1/1)]: BERTScore F1 = 0.8887 (n=1), ΔBERTScore F1 vs base = 0.0127 (n=1), ROUGE-L = 0.3511 (n=1).

## 2. Research Questions

1. How well does IA3 adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?
2. How do generation quality and response-only loss/perplexity differ between the two model sizes?
3. What are the training costs in peak GPU memory (allocated vs reserved), wall-clock time, and throughput?
4. What are the adapter storage size and inference costs (latency, TTFT, generation throughput)?
5. How does the quality-versus-resource trade-off change as model size increases from 1.5B to 3B?

## 3. Methodology

- **Models**: Base checkpoints `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (not Instruct variants).
- **Dataset & Split**: `databricks/databricks-dolly-15k` (CC BY-SA 3.0), shuffled with fixed seed `2025` into 80% train / 10% validation / 10% test (`12,009 / 1,501 / 1,501` examples). Split manifest hashes are verified across runs.
- **Prompt & Masking**: Single template (`configs/prompt_template.txt`) including context only when present; max sequence length 512 tokens; prompt and padding tokens masked with `-100` so SFT loss and validation loss are computed on response tokens only.
- **QLoRA Configuration**: 4-bit NF4 (`bitsandbytes`), double quantization enabled, FP16 compute dtype, LoRA rank `r=8`, `alpha=16`, `dropout=0.05`, target modules `["q_proj", "k_proj", "v_proj", "o_proj"]`, gradient checkpointing enabled, microbatch size 1, gradient accumulation 16 (effective batch 16), 3 epochs, `paged_adamw_8bit`, learning rate `2e-4`.
- **IA3 Configuration**: 4-bit NF4 (`bitsandbytes`), double quantization enabled, FP16 compute dtype, target modules `["k_proj", "v_proj", "down_proj"]`, feed-forward module `["down_proj"]`, gradient checkpointing enabled, microbatch size 1, gradient accumulation 16 (effective batch 16), 3 epochs, `paged_adamw_8bit`, learning rate `1e-3`.
- **Evaluation Protocol**: Greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`) on all 1,501 held-out test examples, evaluated with English BERTScore, ROUGE-1/2/L, response-only test loss, perplexity, latency, TTFT, and generation tokens/s. Each adapter is compared against its own untuned base checkpoint (`Δ = Adapter − Base`).

## 4. Execution Environment

| Run ID | Method | Phase | GPU | VRAM (MiB) | CUDA | Python | PyTorch | Transformers | PEFT | bitsandbytes |
|---|---|---|---|---:|---|---|---|---|---|---|
| pilot-qwen25-15b-ia3-s1 | ia3 | pilot | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| pilot-qwen25-3b-ia3-s1 | ia3 | pilot | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-15b-ia3-seed-1 | ia3 | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-3b-ia3-seed-1 | ia3 | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |

## 5. Run Accounting

| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |
|---|---|---|---|---:|---|---|---|---|
| base-qwen25-15b | base | baseline | Qwen/Qwen2.5-1.5B | — | completed | — | 2026-12-11T12:21:25.768503+00:00 | `artifacts/runs/base/base-qwen25-15b` |
| base-qwen25-3b | base | baseline | Qwen/Qwen2.5-3B | — | completed | — | 2026-12-11T14:42:37.579803+00:00 | `artifacts/runs/base/base-qwen25-3b` |
| pilot-qwen25-15b-ia3-s1 | ia3 | pilot | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T15:30:56.463972+00:00 | 2026-12-18T15:34:43.046310+00:00 | `artifacts/runs/ia3/pilot-qwen25-15b-ia3-s1` |
| pilot-qwen25-3b-ia3-s1 | ia3 | pilot | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T16:08:49.701381+00:00 | 2026-12-18T16:16:15.047526+00:00 | `artifacts/runs/ia3/pilot-qwen25-3b-ia3-s1` |
| qwen25-15b-ia3-seed-1 | ia3 | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T15:35:47.982302+00:00 | 2026-12-18T19:31:09.077426+00:00 | `artifacts/runs/ia3/qwen25-15b-ia3-seed-1` |
| qwen25-3b-ia3-seed-1 | ia3 | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T16:18:14.108164+00:00 | 2026-12-19T04:13:07.195835+00:00 | `artifacts/runs/ia3/qwen25-3b-ia3-seed-1` |

## 6. Training Behavior

| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |
|---|---|---|---:|---|---:|---|---:|---:|
| pilot-qwen25-15b-ia3-s1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | completed | 1.9504 | step 2: 1.8708 | 174.3 | 32.7 |
| pilot-qwen25-3b-ia3-s1 | ia3 | Qwen/Qwen2.5-3B | 1 | completed | 1.8640 | step 2: 1.7817 | 342.5 | 16.6 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | completed | 1.8058 | step 751: 1.7863; step 1502: 1.7824; step 2253: 1.7820 | 14107.4 | 454.3 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | completed | 1.6910 | step 751: 1.6866; step 1502: 1.6829; step 2253: 1.6828 | 20688.4 | 309.8 |

## 7. Generation Quality (Held-Out Test Set, n=1,501)

> Note: Perplexity across different model tokenizers is only directly comparable within the same model family/tokenizer; `Qwen2.5-1.5B` and `Qwen2.5-3B` share the Qwen2.5 tokenizer vocabulary.

| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0.8782 | — | 0.2840 | — | 0.3689 | 0.1739 | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0.8760 | — | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 | 5.9249 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | 0.8846 | 0.0064 | 0.3419 | 0.0580 | 0.4080 | 0.2294 | 1.7675 | 5.8563 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | 0.8887 | 0.0127 | 0.3511 | 0.0677 | 0.4239 | 0.2365 | 1.6637 | 5.2789 |

### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)

| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---|---|---|---|---|---|
| ia3 | Qwen/Qwen2.5-1.5B | 1/1 | 0.8846 (n=1) | 0.0064 (n=1) | 0.3419 (n=1) | 0.0580 (n=1) | 1.7675 (n=1) | 5.8563 (n=1) |
| ia3 | Qwen/Qwen2.5-3B | 1/1 | 0.8887 (n=1) | 0.0127 (n=1) | 0.3511 (n=1) | 0.0677 (n=1) | 1.6637 (n=1) | 5.2789 (n=1) |

## 8. Resource Efficiency

| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0 | 0.000% | 0.00 | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0 | 0.000% | 0.00 | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | 265,216 | 0.030% | 11.93 | 7524.3 | 12532.0 | 3645.9 | 91.9 | 15.77 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | 414,720 | 0.024% | 12.50 | 8550.2 | 13456.0 | 4780.5 | 127.9 | 12.17 |

## 9. Cross-Model Comparison (1.5B vs 3B)

| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B IA3 (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B IA3 (Mean ± Std) |
|---|---|---|---|---|
| BERTScore F1 | 0.8782 | 0.8846 (n=1) | 0.8760 | 0.8887 (n=1) |
| ROUGE-L | 0.2840 | 0.3419 (n=1) | 0.2834 | 0.3511 (n=1) |
| Test Response-Only Loss | N/A (missing) | 1.7675 (n=1) | 1.7792 | 1.6637 (n=1) |
| Test Perplexity | N/A (missing) | 5.8563 (n=1) | 5.9249 | 5.2789 (n=1) |
| Trainable Parameters | N/A (missing) | 265216 (n=1) | N/A (missing) | 414720 (n=1) |
| Adapter Size (MB) | N/A (missing) | 11.93 (n=1) | N/A (missing) | 12.50 (n=1) |
| Peak Allocated VRAM (MB) | N/A (missing) | 7524.3 (n=1) | N/A (missing) | 8550.2 (n=1) |
| Peak Reserved VRAM (MB) | N/A (missing) | 12532.0 (n=1) | N/A (missing) | 13456.0 (n=1) |
| Training Wall-Clock (hours) | N/A (missing) | 3.92 (n=1) | N/A (missing) | 5.75 (n=1) |
| Training Throughput (tok/s) | N/A (missing) | 454.3 (n=1) | N/A (missing) | 309.8 (n=1) |
| Inference Latency (ms) | N/A (missing) | 3645.9 (n=1) | 5408.4 | 4780.5 (n=1) |
| Inference TTFT (ms) | N/A (missing) | 91.9 (n=1) | N/A (missing) | 127.9 (n=1) |
| Inference Generation (tok/s) | N/A (missing) | 15.77 (n=1) | 16.06 | 12.17 (n=1) |

## 10. Visual Analysis

![bertscore_vs_peak_vram.png](figures/bertscore_vs_peak_vram.png)

![bertscore_vs_training_hours.png](figures/bertscore_vs_training_hours.png)

![delta_quality_vs_trainable_params.png](figures/delta_quality_vs_trainable_params.png)

![paired_15b_vs_3b_metrics.png](figures/paired_15b_vs_3b_metrics.png)

![training_curves.png](figures/training_curves.png)


## 11. Qualitative Analysis

Selection procedure: Deterministic ranking by Token-F1 over the 1501 aligned held-out test predictions comparing `qwen25-15b-ia3-seed-1` and `qwen25-3b-ia3-seed-1` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 Token-F1), and 2 lowest-scoring failure cases.

### Success (largest 3B improvement) — Test Index `330`
- **Instruction**: Identify the bird from the list: Chough, Cough, Clough
- **Reference**: Chough
- **Base 1.5B**: The bird from the list is the Chough.
- **IA3 1.5B (qwen25-15b-ia3-seed-1)**: Clough
- **Base 3B**: The bird from the list is the Chough.
- **IA3 3B (qwen25-3b-ia3-seed-1)**: Chough

### Success (2nd largest 3B improvement) — Test Index `422`
- **Instruction**: What is the name of Google's email service?
- **Reference**: Gmail
- **Base 1.5B**: The name of Google's email service is Gmail.
- **IA3 1.5B (qwen25-15b-ia3-seed-1)**: Google's email service is called Gmail.
- **Base 3B**: Google's email service is called Gmail.
- **IA3 3B (qwen25-3b-ia3-seed-1)**: Gmail

### Median case — Test Index `93`
- **Instruction**: Please summarize the MECE principle, give an example and explain how it can be used in business
- **Reference**: MECE stands for Mutually Exclusive, Collectively Exhaustive and serves as an organizing framework used by management consulting firms, such as McKinsey and BCG as a way to organize reports and complicated data.  Due to i...
- **Base 1.5B**: The MECE principle is a grouping principle that separates a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed by Barbara Minto at McKinsey & Company in the late...
- **IA3 1.5B (qwen25-15b-ia3-seed-1)**: The MECE principle is a grouping principle for separating a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed in the late 1960s by Barbara Minto at McKinsey & C...
- **Base 3B**: The MECE principle is a method for organizing and categorizing information in a way that ensures that all possible categories are included and that no category is repeated. This principle is based on the idea that a set ...
- **IA3 3B (qwen25-3b-ia3-seed-1)**: The MECE principle is a grouping principle for separating a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed in the late 1960s by Barbara Minto at McKinsey & C...

### Failure case 1 (lowest 3B Token-F1) — Test Index `3`
- **Instruction**: Which of the following are movies with the actor Deepika Padukone?
- **Reference**: Pathan, Citadel, Om Shanti Om, Love Aaj Kal, Milli, Bala
- **Base 1.5B**: I'm sorry, but I cannot provide a response to your request as I am an AI language model and do not have access to information about movies. Please provide me with more specific information or context so that I can assist...
- **IA3 1.5B (qwen25-15b-ia3-seed-1)**: Kahaani, Dangal, Dabangg, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Dangal, Da...
- **Base 3B**: Deepika Padukone is an Indian actress who has appeared in several movies. Some of the movies in which she has appeared include:  1. "Padmaavat" (2018) 2. "Bajirao Mastani" (2015) 3. "Gangubai Kathiawadi" (2019) 4. "Padma...
- **IA3 3B (qwen25-3b-ia3-seed-1)**: The following movies have Deepika Padukone as an actor:

### Failure case 2 (2nd lowest 3B Token-F1) — Test Index `16`
- **Instruction**: Prince introduced his iconic symbol on the cover of which single?
- **Reference**: 1999.
- **Base 1.5B**: Prince introduced his iconic symbol on the cover of "Purple Rain".
- **IA3 1.5B (qwen25-15b-ia3-seed-1)**: The single was "Purple Rain"
- **Base 3B**: Prince introduced his iconic symbol, the "Love Symbol," on the cover of his 1987 album "Purple Rain." The album was a massive success and helped solidify Prince's status as a musical icon. The "Love Symbol" became a symb...
- **IA3 3B (qwen25-3b-ia3-seed-1)**: Purple Rain


## 12. Threats to Validity

- **Seed count (scope deviation)**: Reduced to 1 seed per model (`[1]`) per project owner directive instead of the originally planned 3 seeds; cross-seed standard deviation is therefore unmeasured (`n=1`).
- **Metric limitations**: BERTScore and ROUGE-L measure semantic and lexical similarity to Dolly reference answers, not factual correctness or human preference.
- **Hardware & kernel determinism**: CUDA/cuDNN kernels and NF4/FP16 execution on Colab T4 GPUs do not guarantee bitwise determinism across runs.
- **Sequence truncation**: Examples exceeding 512 tokens have response tails truncated while preserving prompt structure.
- **Split stratification**: Dolly examples were shuffled deterministically with seed 2025 (`80/10/10`) without category stratification; category counts are documented in `split_manifest.json`.

## 13. Conclusion

- **RQ1 (Adaptation quality)**: Both models adapted to Dolly 15K via IA3 (1.5B ΔBERTScore F1 = 0.0064 (n=1), ΔROUGE-L = 0.0580 (n=1); 3B ΔBERTScore F1 = 0.0127 (n=1), ΔROUGE-L = 0.0677 (n=1)).
- **RQ2 (Quality & loss across sizes)**: 3B achieved BERTScore F1 = 0.8887 (n=1) and test loss = 1.6637 (n=1) vs 1.5B BERTScore F1 = 0.8846 (n=1) and test loss = 1.7675 (n=1).
- **RQ3 (Training cost)**: 3B required 5.75 (n=1) hours and 8550.2 (n=1) MB peak allocated VRAM vs 3.92 (n=1) hours and 7524.3 (n=1) MB for 1.5B.
- **RQ4 (Adapter & inference cost)**: Adapter checkpoints are 11.93 (n=1) MB (1.5B) vs 12.50 (n=1) MB (3B); mean generation latency is 3645.9 (n=1) ms vs 4780.5 (n=1) ms.
- **RQ5 (Quality-vs-resource trade-off)**: Increasing base scale from 1.5B to 3B trades higher training wall-clock time, VRAM, and inference latency for stronger held-out loss/generation quality; neither size dominates across all efficiency and quality axes simultaneously.

## 14. Reproducibility Appendix

- **Configuration**: `configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **Commands**: `qlora-bench validate-config`, `qlora-bench prepare-data`, `qlora-bench train`, `qlora-bench evaluate`, `qlora-bench aggregate`, `qlora-bench report`
- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `artifacts\reports\ia3\results.json`, `artifacts\reports\ia3\results.csv`, `artifacts\reports\ia3\tables\summary_aggregates.csv`
