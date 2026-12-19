# Prompt Tuning Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-19T13:23:34.517518+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `prompt_tuning` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **2**; completed: **2**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`prompt_tuning`)** [complete (1/1)]: BERTScore F1 = 0.8829 (n=1), ΔBERTScore F1 vs base = 0.0047 (n=1), ROUGE-L = 0.3273 (n=1).
- **Qwen/Qwen2.5-3B (`prompt_tuning`)** [complete (1/1)]: BERTScore F1 = 0.8856 (n=1), ΔBERTScore F1 vs base = 0.0096 (n=1), ROUGE-L = 0.3401 (n=1).

## 2. Research Questions

1. How well does Prompt Tuning adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?
2. How do generation quality and response-only loss/perplexity differ between the two model sizes?
3. What are the training costs in peak GPU memory (allocated vs reserved), wall-clock time, and throughput?
4. What are the adapter storage size and inference costs (latency, TTFT, generation throughput)?
5. How does the quality-versus-resource trade-off change as model size increases from 1.5B to 3B?

## 3. Methodology

- **Models**: Base checkpoints `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (not Instruct variants).
- **Dataset & Split**: `databricks/databricks-dolly-15k` (CC BY-SA 3.0), shuffled with fixed seed `2025` into 80% train / 10% validation / 10% test (`12,009 / 1,501 / 1,501` examples). Split manifest hashes are verified across runs.
- **Prompt & Masking**: Single template (`configs/prompt_template.txt`) including context only when present; max sequence length 512 tokens; prompt and padding tokens masked with `-100` so SFT loss and validation loss are computed on response tokens only.
- **Prompt Tuning Configuration**: 20 learned virtual tokens (text initialization) on a frozen 4-bit NF4 base (`bitsandbytes`, double quantization, FP16 compute); only the soft prompt is trained; gradient checkpointing enabled, microbatch size 1, gradient accumulation 16 (effective batch 16), 3 epochs, `adamw_torch`, learning rate `0.03`. The virtual tokens are added on top of the 512-token text budget.
- **Evaluation Protocol**: Greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`) on all 1,501 held-out test examples, evaluated with English BERTScore, ROUGE-1/2/L, response-only test loss, perplexity, latency, TTFT, and generation tokens/s. Each adapter is compared against its own untuned base checkpoint (`Δ = Adapter − Base`).

## 4. Execution Environment

| Run ID | Method | Phase | GPU | VRAM (MiB) | CUDA | Python | PyTorch | Transformers | PEFT | bitsandbytes |
|---|---|---|---|---:|---|---|---|---|---|---|
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |

## 5. Run Accounting

| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |
|---|---|---|---|---:|---|---|---|---|
| base-qwen25-15b | base | baseline | Qwen/Qwen2.5-1.5B | — | completed | — | 2026-12-11T12:21:25.768503+00:00 | `artifacts\runs\base\base-qwen25-15b` |
| base-qwen25-3b | base | baseline | Qwen/Qwen2.5-3B | — | completed | — | 2026-12-11T14:42:37.579803+00:00 | `artifacts\runs\base\base-qwen25-3b` |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T19:35:56.503539+00:00 | 2026-12-18T23:17:31.710083+00:00 | `artifacts\runs\prompt_tuning\qwen25-15b-prompt-tuning-seed-1` |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T19:35:56.500375+00:00 | 2026-12-19T00:47:30.966953+00:00 | `artifacts\runs\prompt_tuning\qwen25-3b-prompt-tuning-seed-1` |

## 6. Training Behavior

| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |
|---|---|---|---:|---|---:|---|---:|---:|
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | completed | 1.8331 | step 751: 1.7976; step 1502: 1.7930; step 2253: 1.7908 | 13199.5 | 485.6 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | completed | 1.7303 | step 751: 1.6986; step 1502: 1.6937; step 2253: 1.6912 | 18594.8 | 344.7 |

## 7. Generation Quality (Held-Out Test Set, n=1,501)

> Note: Perplexity across different model tokenizers is only directly comparable within the same model family/tokenizer; `Qwen2.5-1.5B` and `Qwen2.5-3B` share the Qwen2.5 tokenizer vocabulary.

| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0.8782 | — | 0.2840 | — | 0.3689 | 0.1739 | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0.8760 | — | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 | 5.9249 |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | 0.8829 | 0.0047 | 0.3273 | 0.0433 | 0.3986 | 0.2158 | 1.7759 | 5.9055 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | 0.8856 | 0.0096 | 0.3401 | 0.0567 | 0.4132 | 0.2277 | 1.6706 | 5.3152 |

### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)

| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---|---|---|---|---|---|
| prompt_tuning | Qwen/Qwen2.5-1.5B | 1/1 | 0.8829 (n=1) | 0.0047 (n=1) | 0.3273 (n=1) | 0.0433 (n=1) | 1.7759 (n=1) | 5.9055 (n=1) |
| prompt_tuning | Qwen/Qwen2.5-3B | 1/1 | 0.8856 (n=1) | 0.0096 (n=1) | 0.3401 (n=1) | 0.0567 (n=1) | 1.6706 (n=1) | 5.3152 (n=1) |

## 8. Resource Efficiency

| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0 | 0.000% | 0.00 | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0 | 0.000% | 0.00 | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | 30,720 | 0.003% | 0.12 | 7781.7 | 12926.0 | 2891.1 | 77.6 | 19.75 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | 40,960 | 0.002% | 0.16 | 8817.7 | 14262.0 | 3910.0 | 118.8 | 15.47 |

## 9. Cross-Model Comparison (1.5B vs 3B)

| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B Prompt Tuning (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B Prompt Tuning (Mean ± Std) |
|---|---|---|---|---|
| BERTScore F1 | 0.8782 | 0.8829 (n=1) | 0.8760 | 0.8856 (n=1) |
| ROUGE-L | 0.2840 | 0.3273 (n=1) | 0.2834 | 0.3401 (n=1) |
| Test Response-Only Loss | N/A (missing) | 1.7759 (n=1) | 1.7792 | 1.6706 (n=1) |
| Test Perplexity | N/A (missing) | 5.9055 (n=1) | 5.9249 | 5.3152 (n=1) |
| Trainable Parameters | N/A (missing) | 30720 (n=1) | N/A (missing) | 40960 (n=1) |
| Adapter Size (MB) | N/A (missing) | 0.12 (n=1) | N/A (missing) | 0.16 (n=1) |
| Peak Allocated VRAM (MB) | N/A (missing) | 7781.7 (n=1) | N/A (missing) | 8817.7 (n=1) |
| Peak Reserved VRAM (MB) | N/A (missing) | 12926.0 (n=1) | N/A (missing) | 14262.0 (n=1) |
| Training Wall-Clock (hours) | N/A (missing) | 3.67 (n=1) | N/A (missing) | 5.17 (n=1) |
| Training Throughput (tok/s) | N/A (missing) | 485.6 (n=1) | N/A (missing) | 344.7 (n=1) |
| Inference Latency (ms) | N/A (missing) | 2891.1 (n=1) | 5408.4 | 3910.0 (n=1) |
| Inference TTFT (ms) | N/A (missing) | 77.6 (n=1) | N/A (missing) | 118.8 (n=1) |
| Inference Generation (tok/s) | N/A (missing) | 19.75 (n=1) | 16.06 | 15.47 (n=1) |

## 10. Visual Analysis

![bertscore_vs_peak_vram.png](figures/bertscore_vs_peak_vram.png)

![bertscore_vs_training_hours.png](figures/bertscore_vs_training_hours.png)

![delta_quality_vs_trainable_params.png](figures/delta_quality_vs_trainable_params.png)

![paired_15b_vs_3b_metrics.png](figures/paired_15b_vs_3b_metrics.png)

![training_curves.png](figures/training_curves.png)


## 11. Qualitative Analysis

Selection procedure: Deterministic ranking by Token-F1 over the 1501 aligned held-out test predictions comparing `qwen25-15b-prompt-tuning-seed-1` and `qwen25-3b-prompt-tuning-seed-1` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 Token-F1), and 2 lowest-scoring failure cases.

### Success (largest 3B improvement) — Test Index `330`
- **Instruction**: Identify the bird from the list: Chough, Cough, Clough
- **Reference**: Chough
- **Base 1.5B**: The bird from the list is the Chough.
- **PROMPT_TUNING 1.5B (qwen25-15b-prompt-tuning-seed-1)**: Clough
- **Base 3B**: The bird from the list is the Chough.
- **PROMPT_TUNING 3B (qwen25-3b-prompt-tuning-seed-1)**: Chough

### Success (2nd largest 3B improvement) — Test Index `422`
- **Instruction**: What is the name of Google's email service?
- **Reference**: Gmail
- **Base 1.5B**: The name of Google's email service is Gmail.
- **PROMPT_TUNING 1.5B (qwen25-15b-prompt-tuning-seed-1)**: Gmail
- **Base 3B**: Google's email service is called Gmail.
- **PROMPT_TUNING 3B (qwen25-3b-prompt-tuning-seed-1)**: Gmail

### Median case — Test Index `21`
- **Instruction**: Which of the following races do participants run in? A marathon, a triathlon, an aqua bike?
- **Reference**: A marathon and a triathlon
- **Base 1.5B**: Participants run in a marathon, a triathlon, and an aqua bike.
- **PROMPT_TUNING 1.5B (qwen25-15b-prompt-tuning-seed-1)**: A marathon is a race that is 26.2 miles long. A triathlon is a race that is 3.8 miles for swimming, 1.7 miles for cycling, and 4.2 miles for running. An aqua bike is a race that is 1.7 miles for cycling and 4.2 miles for...
- **Base 3B**: Participants run in a marathon, a triathlon, and an aqua bike.
- **PROMPT_TUNING 3B (qwen25-3b-prompt-tuning-seed-1)**: A marathon, a triathlon, and an aqua bike are all races that participants run in.

### Failure case 1 (lowest 3B Token-F1) — Test Index `3`
- **Instruction**: Which of the following are movies with the actor Deepika Padukone?
- **Reference**: Pathan, Citadel, Om Shanti Om, Love Aaj Kal, Milli, Bala
- **Base 1.5B**: I'm sorry, but I cannot provide a response to your request as I am an AI language model and do not have access to information about movies. Please provide me with more specific information or context so that I can assist...
- **PROMPT_TUNING 1.5B (qwen25-15b-prompt-tuning-seed-1)**: - Love, Antony and the Queen - The Three Musketeers - The Three Musketeers 2 - The Three Musketeers 3 - The Three Musketeers 4 - The Three Musketeers 5 - The Three Musketeers 6 - The Three Musketeers 7 - The Three Musket...
- **Base 3B**: Deepika Padukone is an Indian actress who has appeared in several movies. Some of the movies in which she has appeared include:  1. "Padmaavat" (2018) 2. "Bajirao Mastani" (2015) 3. "Gangubai Kathiawadi" (2019) 4. "Padma...
- **PROMPT_TUNING 3B (qwen25-3b-prompt-tuning-seed-1)**: The following movies have Deepika Padukone as an actor:

### Failure case 2 (2nd lowest 3B Token-F1) — Test Index `16`
- **Instruction**: Prince introduced his iconic symbol on the cover of which single?
- **Reference**: 1999.
- **Base 1.5B**: Prince introduced his iconic symbol on the cover of "Purple Rain".
- **PROMPT_TUNING 1.5B (qwen25-15b-prompt-tuning-seed-1)**: Prince introduced his iconic symbol on the cover of "Purple Rain"
- **Base 3B**: Prince introduced his iconic symbol, the "Love Symbol," on the cover of his 1987 album "Purple Rain." The album was a massive success and helped solidify Prince's status as a musical icon. The "Love Symbol" became a symb...
- **PROMPT_TUNING 3B (qwen25-3b-prompt-tuning-seed-1)**: Purple Rain


## 12. Threats to Validity

- **Seed count (scope deviation)**: Reduced to 1 seed per model (`[1]`) per project owner directive instead of the originally planned 3 seeds; cross-seed standard deviation is therefore unmeasured (`n=1`).
- **Metric limitations**: BERTScore and ROUGE-L measure semantic and lexical similarity to Dolly reference answers, not factual correctness or human preference.
- **Hardware & kernel determinism**: CUDA/cuDNN kernels and NF4/FP16 execution on Colab T4 GPUs do not guarantee bitwise determinism across runs.
- **Sequence truncation**: Examples exceeding 512 tokens have response tails truncated while preserving prompt structure.
- **Split stratification**: Dolly examples were shuffled deterministically with seed 2025 (`80/10/10`) without category stratification; category counts are documented in `split_manifest.json`.

## 13. Conclusion

- **RQ1 (Adaptation quality)**: Both models adapted to Dolly 15K via Prompt Tuning (1.5B ΔBERTScore F1 = 0.0047 (n=1), ΔROUGE-L = 0.0433 (n=1); 3B ΔBERTScore F1 = 0.0096 (n=1), ΔROUGE-L = 0.0567 (n=1)).
- **RQ2 (Quality & loss across sizes)**: 3B achieved BERTScore F1 = 0.8856 (n=1) and test loss = 1.6706 (n=1) vs 1.5B BERTScore F1 = 0.8829 (n=1) and test loss = 1.7759 (n=1).
- **RQ3 (Training cost)**: 3B required 5.17 (n=1) hours and 8817.7 (n=1) MB peak allocated VRAM vs 3.67 (n=1) hours and 7781.7 (n=1) MB for 1.5B.
- **RQ4 (Adapter & inference cost)**: Adapter checkpoints are 0.12 (n=1) MB (1.5B) vs 0.16 (n=1) MB (3B); mean generation latency is 2891.1 (n=1) ms vs 3910.0 (n=1) ms.
- **RQ5 (Quality-vs-resource trade-off)**: Increasing base scale from 1.5B to 3B trades higher training wall-clock time, VRAM, and inference latency for stronger held-out loss/generation quality; neither size dominates across all efficiency and quality axes simultaneously.

## 14. Reproducibility Appendix

- **Configuration**: `configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **Commands**: `pt-bench validate-config`, `pt-bench prepare-data`, `pt-bench train`, `pt-bench evaluate`, `pt-bench aggregate`, `pt-bench report`
- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `artifacts\reports\prompt_tuning\results.json`, `artifacts\reports\prompt_tuning\results.csv`, `artifacts\reports\prompt_tuning\tables\summary_aggregates.csv`
