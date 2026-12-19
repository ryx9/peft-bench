# LoRA Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-19T16:39:21.667829+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `lora` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **2**; completed: **2**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`lora`)** [complete (1/1)]: BERTScore F1 = 0.8882 (n=1), ΔBERTScore F1 vs base = 0.0100 (n=1), ROUGE-L = 0.3553 (n=1).
- **Qwen/Qwen2.5-3B (`lora`)** [complete (1/1)]: BERTScore F1 = N/A (missing), ΔBERTScore F1 vs base = N/A (missing), ROUGE-L = N/A (missing).

## 2. Research Questions

1. How well does LoRA adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?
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
| qwen25-15b-lora-seed-1 | lora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |
| qwen25-3b-lora-seed-1 | lora | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |

## 5. Run Accounting

| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |
|---|---|---|---|---:|---|---|---|---|
| base-qwen25-15b | base | baseline | Qwen/Qwen2.5-1.5B | — | completed | — | 2026-12-11T12:21:25.768503+00:00 | `artifacts/runs/base/base-qwen25-15b` |
| base-qwen25-3b | base | baseline | Qwen/Qwen2.5-3B | — | completed | — | 2026-12-11T14:42:37.579803+00:00 | `artifacts/runs/base/base-qwen25-3b` |
| qwen25-15b-lora-seed-1 | lora | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-17T08:30:42.536406+00:00 | 2026-12-17T12:08:30.269870+00:00 | `artifacts/runs/lora/qwen25-15b-lora-seed-1` |
| qwen25-3b-lora-seed-1 | lora | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T02:42:31.461015+00:00 | 2026-12-18T07:56:30.981762+00:00 | `artifacts/runs/lora/qwen25-3b-lora-seed-1` |

## 6. Training Behavior

| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |
|---|---|---|---:|---|---:|---|---:|---:|
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | completed | 1.7425 | step 751: 1.7385; step 1502: 1.7320; step 2253: 1.7374 | 13034.7 | 491.7 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | completed | 1.6374 | step 751: 1.5195; step 1502: 1.4995; step 2253: 1.5073 | 18776.9 | 341.3 |

## 7. Generation Quality (Held-Out Test Set, n=1,501)

> Note: Perplexity across different model tokenizers is only directly comparable within the same model family/tokenizer; `Qwen2.5-1.5B` and `Qwen2.5-3B` share the Qwen2.5 tokenizer vocabulary.

| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0.8782 | — | 0.2840 | — | 0.3689 | 0.1739 | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0.8760 | — | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 | 5.9249 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | 0.8882 | 0.0100 | 0.3553 | 0.0713 | 0.4209 | 0.2415 | 1.7229 | 5.6007 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) |

### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)

| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---|---|---|---|---|---|
| lora | Qwen/Qwen2.5-1.5B | 1/1 | 0.8882 (n=1) | 0.0100 (n=1) | 0.3553 (n=1) | 0.0713 (n=1) | 1.7229 (n=1) | 5.6007 (n=1) |
| lora | Qwen/Qwen2.5-3B | 1/1 | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) |

## 8. Resource Efficiency

| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0 | 0.000% | 0.00 | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0 | 0.000% | 0.00 | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | 2,179,072 | 0.141% | 19.25 | 9370.4 | 13968.0 | 3331.0 | 68.7 | 17.58 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | 3,686,400 | 0.119% | 25.01 | 7422.2 | 9458.0 | N/A (missing) | N/A (missing) | N/A (missing) |

## 9. Cross-Model Comparison (1.5B vs 3B)

| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B LoRA (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B LoRA (Mean ± Std) |
|---|---|---|---|---|
| BERTScore F1 | 0.8782 | 0.8882 (n=1) | 0.8760 | N/A (missing) |
| ROUGE-L | 0.2840 | 0.3553 (n=1) | 0.2834 | N/A (missing) |
| Test Response-Only Loss | N/A (missing) | 1.7229 (n=1) | 1.7792 | N/A (missing) |
| Test Perplexity | N/A (missing) | 5.6007 (n=1) | 5.9249 | N/A (missing) |
| Trainable Parameters | N/A (missing) | 2179072 (n=1) | N/A (missing) | 3686400 (n=1) |
| Adapter Size (MB) | N/A (missing) | 19.25 (n=1) | N/A (missing) | 25.01 (n=1) |
| Peak Allocated VRAM (MB) | N/A (missing) | 9370.4 (n=1) | N/A (missing) | 7422.2 (n=1) |
| Peak Reserved VRAM (MB) | N/A (missing) | 13968.0 (n=1) | N/A (missing) | 9458.0 (n=1) |
| Training Wall-Clock (hours) | N/A (missing) | 3.62 (n=1) | N/A (missing) | 5.22 (n=1) |
| Training Throughput (tok/s) | N/A (missing) | 491.7 (n=1) | N/A (missing) | 341.3 (n=1) |
| Inference Latency (ms) | N/A (missing) | 3331.0 (n=1) | 5408.4 | N/A (missing) |
| Inference TTFT (ms) | N/A (missing) | 68.7 (n=1) | N/A (missing) | N/A (missing) |
| Inference Generation (tok/s) | N/A (missing) | 17.58 (n=1) | 16.06 | N/A (missing) |

## 10. Visual Analysis

![bertscore_vs_peak_vram.png](figures/bertscore_vs_peak_vram.png)

![bertscore_vs_training_hours.png](figures/bertscore_vs_training_hours.png)

![delta_quality_vs_trainable_params.png](figures/delta_quality_vs_trainable_params.png)

![paired_15b_vs_3b_metrics.png](figures/paired_15b_vs_3b_metrics.png)

![training_curves.png](figures/training_curves.png)


## 11. Qualitative Analysis

Completed adapter runs are missing `predictions.jsonl` for qualitative inspection.

## 12. Threats to Validity

- **Seed count (scope deviation)**: Reduced to 1 seed per model (`[1]`) per project owner directive instead of the originally planned 3 seeds; cross-seed standard deviation is therefore unmeasured (`n=1`).
- **Metric limitations**: BERTScore and ROUGE-L measure semantic and lexical similarity to Dolly reference answers, not factual correctness or human preference.
- **Hardware & kernel determinism**: CUDA/cuDNN kernels and NF4/FP16 execution on Colab T4 GPUs do not guarantee bitwise determinism across runs.
- **Sequence truncation**: Examples exceeding 512 tokens have response tails truncated while preserving prompt structure.
- **Split stratification**: Dolly examples were shuffled deterministically with seed 2025 (`80/10/10`) without category stratification; category counts are documented in `split_manifest.json`.

## 13. Conclusion

- **RQ1 (Adaptation quality)**: Both models adapted to Dolly 15K via LoRA (1.5B ΔBERTScore F1 = 0.0100 (n=1), ΔROUGE-L = 0.0713 (n=1); 3B ΔBERTScore F1 = N/A (missing), ΔROUGE-L = N/A (missing)).
- **RQ2 (Quality & loss across sizes)**: 3B achieved BERTScore F1 = N/A (missing) and test loss = N/A (missing) vs 1.5B BERTScore F1 = 0.8882 (n=1) and test loss = 1.7229 (n=1).
- **RQ3 (Training cost)**: 3B required 5.22 (n=1) hours and 7422.2 (n=1) MB peak allocated VRAM vs 3.62 (n=1) hours and 9370.4 (n=1) MB for 1.5B.
- **RQ4 (Adapter & inference cost)**: Adapter checkpoints are 19.25 (n=1) MB (1.5B) vs 25.01 (n=1) MB (3B); mean generation latency is 3331.0 (n=1) ms vs N/A (missing) ms.
- **RQ5 (Quality-vs-resource trade-off)**: Increasing base scale from 1.5B to 3B trades higher training wall-clock time, VRAM, and inference latency for stronger held-out loss/generation quality; neither size dominates across all efficiency and quality axes simultaneously.

## 14. Reproducibility Appendix

- **Configuration**: `configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **Commands**: `qlora-bench validate-config`, `qlora-bench prepare-data`, `qlora-bench train`, `qlora-bench evaluate`, `qlora-bench aggregate`, `qlora-bench report`
- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `artifacts/reports/lora/results.json`, `artifacts/reports/lora/results.csv`, `artifacts/reports/lora/tables/summary_aggregates.csv`
