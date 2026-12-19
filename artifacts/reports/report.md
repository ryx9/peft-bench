# PEFT Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-19T16:39:12.966572+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `adalora, ia3, lora, prompt_tuning, qlora` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **2**; completed: **10**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`adalora`)** [complete (1/1)]: BERTScore F1 = 0.8824 (n=1), ΔBERTScore F1 vs base = 0.0042 (n=1), ROUGE-L = 0.3199 (n=1).
- **Qwen/Qwen2.5-3B (`adalora`)** [complete (1/1)]: BERTScore F1 = 0.8851 (n=1), ΔBERTScore F1 vs base = 0.0091 (n=1), ROUGE-L = 0.3332 (n=1).
- **Qwen/Qwen2.5-1.5B (`ia3`)** [complete (1/1)]: BERTScore F1 = 0.8846 (n=1), ΔBERTScore F1 vs base = 0.0064 (n=1), ROUGE-L = 0.3419 (n=1).
- **Qwen/Qwen2.5-3B (`ia3`)** [complete (1/1)]: BERTScore F1 = 0.8887 (n=1), ΔBERTScore F1 vs base = 0.0127 (n=1), ROUGE-L = 0.3511 (n=1).
- **Qwen/Qwen2.5-1.5B (`lora`)** [complete (1/1)]: BERTScore F1 = 0.8882 (n=1), ΔBERTScore F1 vs base = 0.0100 (n=1), ROUGE-L = 0.3553 (n=1).
- **Qwen/Qwen2.5-3B (`lora`)** [complete (1/1)]: BERTScore F1 = N/A (missing), ΔBERTScore F1 vs base = N/A (missing), ROUGE-L = N/A (missing).
- **Qwen/Qwen2.5-1.5B (`prompt_tuning`)** [complete (1/1)]: BERTScore F1 = 0.8829 (n=1), ΔBERTScore F1 vs base = 0.0047 (n=1), ROUGE-L = 0.3273 (n=1).
- **Qwen/Qwen2.5-3B (`prompt_tuning`)** [complete (1/1)]: BERTScore F1 = 0.8856 (n=1), ΔBERTScore F1 vs base = 0.0096 (n=1), ROUGE-L = 0.3401 (n=1).
- **Qwen/Qwen2.5-1.5B (`qlora`)** [complete (1/1)]: BERTScore F1 = 0.8874 (n=1), ΔBERTScore F1 vs base = 0.0092 (n=1), ROUGE-L = 0.3503 (n=1).
- **Qwen/Qwen2.5-3B (`qlora`)** [complete (1/1)]: BERTScore F1 = 0.8906 (n=1), ΔBERTScore F1 vs base = 0.0146 (n=1), ROUGE-L = 0.3628 (n=1).

## 2. Research Questions

1. How well does PEFT adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?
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
| pilot-qwen25-15b-ia3-s1 | ia3 | pilot | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| pilot-qwen25-3b-ia3-s1 | ia3 | pilot | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-15b-ia3-seed-1 | ia3 | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-3b-ia3-seed-1 | ia3 | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-15b-lora-seed-1 | lora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |
| qwen25-3b-lora-seed-1 | lora | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Tesla T4 | 14911.7 | 13.0 | 3.13.16 | 2.11.0+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| pilot-qwen25-15b-s1 | qlora | pilot | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| pilot-qwen25-3b-s1 | qlora | pilot | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.50.2 |
| qwen25-15b-qlora-seed-1 | qlora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |
| qwen25-3b-qlora-seed-1 | qlora | benchmark | Tesla T4 | 14912.7 | 13.0 | 3.13.18 | 2.14.1+cu130 | 5.24.1 | 0.22.0 | 0.51.0 |

## 5. Run Accounting

| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |
|---|---|---|---|---:|---|---|---|---|
| base-qwen25-15b | base | baseline | Qwen/Qwen2.5-1.5B | — | completed | — | 2026-12-11T12:21:25.768503+00:00 | `artifacts/runs/base/base-qwen25-15b` |
| base-qwen25-3b | base | baseline | Qwen/Qwen2.5-3B | — | completed | — | 2026-12-11T14:42:37.579803+00:00 | `artifacts/runs/base/base-qwen25-3b` |
| qwen25-15b-adalora-seed-1 | adalora | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T15:29:22.613973+00:00 | 2026-12-18T23:53:38.704100+00:00 | `artifacts/runs/adalora/qwen25-15b-adalora-seed-1` |
| qwen25-3b-adalora-seed-1 | adalora | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T20:59:58.434396+00:00 | 2026-12-19T08:54:26.925652+00:00 | `artifacts/runs/adalora/qwen25-3b-adalora-seed-1` |
| pilot-qwen25-15b-ia3-s1 | ia3 | pilot | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T15:30:56.463972+00:00 | 2026-12-18T15:34:43.046310+00:00 | `artifacts/runs/ia3/pilot-qwen25-15b-ia3-s1` |
| pilot-qwen25-3b-ia3-s1 | ia3 | pilot | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T16:08:49.701381+00:00 | 2026-12-18T16:16:15.047526+00:00 | `artifacts/runs/ia3/pilot-qwen25-3b-ia3-s1` |
| qwen25-15b-ia3-seed-1 | ia3 | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T15:35:47.982302+00:00 | 2026-12-18T19:31:09.077426+00:00 | `artifacts/runs/ia3/qwen25-15b-ia3-seed-1` |
| qwen25-3b-ia3-seed-1 | ia3 | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T16:18:14.108164+00:00 | 2026-12-19T04:13:07.195835+00:00 | `artifacts/runs/ia3/qwen25-3b-ia3-seed-1` |
| qwen25-15b-lora-seed-1 | lora | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-17T08:30:42.536406+00:00 | 2026-12-17T12:08:30.269870+00:00 | `artifacts/runs/lora/qwen25-15b-lora-seed-1` |
| qwen25-3b-lora-seed-1 | lora | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T02:42:31.461015+00:00 | 2026-12-18T07:56:30.981762+00:00 | `artifacts/runs/lora/qwen25-3b-lora-seed-1` |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-18T19:35:56.503539+00:00 | 2026-12-18T23:17:31.710083+00:00 | `artifacts/runs/prompt_tuning/qwen25-15b-prompt-tuning-seed-1` |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-18T19:35:56.500375+00:00 | 2026-12-19T00:47:30.966953+00:00 | `artifacts/runs/prompt_tuning/qwen25-3b-prompt-tuning-seed-1` |
| pilot-qwen25-15b-s1 | qlora | pilot | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-11T09:48:20.587768+00:00 | 2026-12-11T09:55:32.866338+00:00 | `artifacts/runs/qlora/pilot-qwen25-15b-s1` |
| pilot-qwen25-3b-s1 | qlora | pilot | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-11T09:56:39.444419+00:00 | 2026-12-11T10:03:56.654491+00:00 | `artifacts/runs/qlora/pilot-qwen25-3b-s1` |
| qwen25-15b-qlora-seed-1 | qlora | benchmark | Qwen/Qwen2.5-1.5B | 1 | completed | 2026-12-11T14:43:34.943298+00:00 | 2026-12-13T10:24:26.135815+00:00 | `artifacts/runs/qlora/qwen25-15b-qlora-seed-1` |
| qwen25-3b-qlora-seed-1 | qlora | benchmark | Qwen/Qwen2.5-3B | 1 | completed | 2026-12-15T18:00:45.684997+00:00 | 2026-12-16T00:53:04.567118+00:00 | `artifacts/runs/qlora/qwen25-3b-qlora-seed-1` |

## 6. Training Behavior

| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |
|---|---|---|---:|---|---:|---|---:|---:|
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | completed | 1.8583 | step 751: 1.8150; step 1502: 1.8057; step 2253: 1.8028 | 25379.3 | 252.5 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | completed | 1.7496 | step 751: 1.7148; step 1502: 1.7054; step 2253: 1.7026 | 33333.2 | 192.3 |
| pilot-qwen25-15b-ia3-s1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | completed | 1.9504 | step 2: 1.8708 | 174.3 | 32.7 |
| pilot-qwen25-3b-ia3-s1 | ia3 | Qwen/Qwen2.5-3B | 1 | completed | 1.8640 | step 2: 1.7817 | 342.5 | 16.6 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | completed | 1.8058 | step 751: 1.7863; step 1502: 1.7824; step 2253: 1.7820 | 14107.4 | 454.3 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | completed | 1.6910 | step 751: 1.6866; step 1502: 1.6829; step 2253: 1.6828 | 20688.4 | 309.8 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | completed | 1.7425 | step 751: 1.7385; step 1502: 1.7320; step 2253: 1.7374 | 13034.7 | 491.7 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | completed | 1.6374 | step 751: 1.5195; step 1502: 1.4995; step 2253: 1.5073 | 18776.9 | 341.3 |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | completed | 1.8331 | step 751: 1.7976; step 1502: 1.7930; step 2253: 1.7908 | 13199.5 | 485.6 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | completed | 1.7303 | step 751: 1.6986; step 1502: 1.6937; step 2253: 1.6912 | 18594.8 | 344.7 |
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
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | 0.8824 | 0.0042 | 0.3199 | 0.0359 | 0.3878 | 0.2035 | 1.7877 | 5.9757 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | 0.8851 | 0.0091 | 0.3332 | 0.0498 | 0.4088 | 0.2167 | 1.6817 | 5.3749 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | 0.8846 | 0.0064 | 0.3419 | 0.0580 | 0.4080 | 0.2294 | 1.7675 | 5.8563 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | 0.8887 | 0.0127 | 0.3511 | 0.0677 | 0.4239 | 0.2365 | 1.6637 | 5.2789 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | 0.8882 | 0.0100 | 0.3553 | 0.0713 | 0.4209 | 0.2415 | 1.7229 | 5.6007 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | 0.8829 | 0.0047 | 0.3273 | 0.0433 | 0.3986 | 0.2158 | 1.7759 | 5.9055 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | 0.8856 | 0.0096 | 0.3401 | 0.0567 | 0.4132 | 0.2277 | 1.6706 | 5.3152 |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 1 | 0.8874 | 0.0092 | 0.3503 | 0.0664 | 0.4157 | 0.2378 | 1.7563 | 5.7912 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 1 | 0.8906 | 0.0146 | 0.3628 | 0.0794 | 0.4306 | 0.2505 | 1.6571 | 5.2440 |

### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)

| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---|---|---|---|---|---|
| adalora | Qwen/Qwen2.5-1.5B | 1/1 | 0.8824 (n=1) | 0.0042 (n=1) | 0.3199 (n=1) | 0.0359 (n=1) | 1.7877 (n=1) | 5.9757 (n=1) |
| adalora | Qwen/Qwen2.5-3B | 1/1 | 0.8851 (n=1) | 0.0091 (n=1) | 0.3332 (n=1) | 0.0498 (n=1) | 1.6817 (n=1) | 5.3749 (n=1) |
| ia3 | Qwen/Qwen2.5-1.5B | 1/1 | 0.8846 (n=1) | 0.0064 (n=1) | 0.3419 (n=1) | 0.0580 (n=1) | 1.7675 (n=1) | 5.8563 (n=1) |
| ia3 | Qwen/Qwen2.5-3B | 1/1 | 0.8887 (n=1) | 0.0127 (n=1) | 0.3511 (n=1) | 0.0677 (n=1) | 1.6637 (n=1) | 5.2789 (n=1) |
| lora | Qwen/Qwen2.5-1.5B | 1/1 | 0.8882 (n=1) | 0.0100 (n=1) | 0.3553 (n=1) | 0.0713 (n=1) | 1.7229 (n=1) | 5.6007 (n=1) |
| lora | Qwen/Qwen2.5-3B | 1/1 | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) | N/A (missing) |
| prompt_tuning | Qwen/Qwen2.5-1.5B | 1/1 | 0.8829 (n=1) | 0.0047 (n=1) | 0.3273 (n=1) | 0.0433 (n=1) | 1.7759 (n=1) | 5.9055 (n=1) |
| prompt_tuning | Qwen/Qwen2.5-3B | 1/1 | 0.8856 (n=1) | 0.0096 (n=1) | 0.3401 (n=1) | 0.0567 (n=1) | 1.6706 (n=1) | 5.3152 (n=1) |
| qlora | Qwen/Qwen2.5-1.5B | 1/1 | 0.8874 (n=1) | 0.0092 (n=1) | 0.3503 (n=1) | 0.0664 (n=1) | 1.7563 (n=1) | 5.7912 (n=1) |
| qlora | Qwen/Qwen2.5-3B | 1/1 | 0.8906 (n=1) | 0.0146 (n=1) | 0.3628 (n=1) | 0.0794 (n=1) | 1.6571 (n=1) | 5.2440 (n=1) |

## 8. Resource Efficiency

| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0 | 0.000% | 0.00 | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0 | 0.000% | 0.00 | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | 3,269,952 | 0.367% | 18.21 | 7541.1 | 12686.0 | 4644.0 | 104.3 | 11.55 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | 5,531,328 | 0.325% | 23.09 | 8581.4 | 13704.0 | 6355.1 | 139.4 | 9.08 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | 265,216 | 0.030% | 11.93 | 7524.3 | 12532.0 | 3645.9 | 91.9 | 15.77 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | 414,720 | 0.024% | 12.50 | 8550.2 | 13456.0 | 4780.5 | 127.9 | 12.17 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | 2,179,072 | 0.141% | 19.25 | 9370.4 | 13968.0 | 3331.0 | 68.7 | 17.58 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | 3,686,400 | 0.119% | 25.01 | 7422.2 | 9458.0 | N/A (missing) | N/A (missing) | N/A (missing) |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | 30,720 | 0.003% | 0.12 | 7781.7 | 12926.0 | 2891.1 | 77.6 | 19.75 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | 40,960 | 0.002% | 0.16 | 8817.7 | 14262.0 | 3910.0 | 118.8 | 15.47 |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 1 | 2,179,072 | 0.245% | 19.25 | 7538.5 | 12980.0 | 4902.2 | 100.0 | 12.04 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 1 | 3,686,400 | 0.217% | 25.01 | 8576.8 | 13854.0 | 5937.4 | 136.8 | 9.74 |

## 9. Cross-Model Comparison (1.5B vs 3B)

| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B PEFT (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B PEFT (Mean ± Std) |
|---|---|---|---|---|
| BERTScore F1 | 0.8782 | 0.8851 ± 0.0026 (n=5) | 0.8760 | 0.8875 ± 0.0026 (n=4) |
| ROUGE-L | 0.2840 | 0.3389 ± 0.0150 (n=5) | 0.2834 | 0.3468 ± 0.0130 (n=4) |
| Test Response-Only Loss | N/A (missing) | 1.7621 ± 0.0247 (n=5) | 1.7792 | 1.6683 ± 0.0105 (n=4) |
| Test Perplexity | N/A (missing) | 5.8259 ± 0.1428 (n=5) | 5.9249 | 5.3033 ± 0.0559 (n=4) |
| Trainable Parameters | N/A (missing) | 1584806 ± 1387671 (n=5) | N/A (missing) | 2671962 ± 2358572 (n=5) |
| Adapter Size (MB) | N/A (missing) | 13.75 ± 8.21 (n=5) | N/A (missing) | 17.15 ± 10.83 (n=5) |
| Peak Allocated VRAM (MB) | N/A (missing) | 7951.2 ± 800.6 (n=5) | N/A (missing) | 8389.7 ± 551.5 (n=5) |
| Peak Reserved VRAM (MB) | N/A (missing) | 13018.4 ± 561.0 (n=5) | N/A (missing) | 12946.8 ± 1972.1 (n=5) |
| Training Wall-Clock (hours) | N/A (missing) | 4.73 ± 1.49 (n=5) | N/A (missing) | 6.44 ± 1.71 (n=5) |
| Training Throughput (tok/s) | N/A (missing) | 402.7 ± 106.5 (n=5) | N/A (missing) | 289.7 ± 64.1 (n=5) |
| Inference Latency (ms) | N/A (missing) | 3882.8 ± 860.6 (n=5) | 5408.4 | 5245.7 ± 1112.0 (n=4) |
| Inference TTFT (ms) | N/A (missing) | 88.5 ± 15.1 (n=5) | N/A (missing) | 130.7 ± 9.4 (n=4) |
| Inference Generation (tok/s) | N/A (missing) | 15.34 ± 3.53 (n=5) | 16.06 | 11.62 ± 2.90 (n=4) |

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

Benchmark incomplete (10/2 planned runs completed). Empirical conclusions are deferred until all planned runs and evaluations complete.

## 14. Reproducibility Appendix

- **Configuration**: `configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **Commands**: `qlora-bench validate-config`, `qlora-bench prepare-data`, `qlora-bench train`, `qlora-bench evaluate`, `qlora-bench aggregate`, `qlora-bench report`
- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `artifacts/reports/results.json`, `artifacts/reports/results.csv`, `artifacts/reports/tables/summary_aggregates.csv`
