# PEFT Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K

_Generated at 2026-12-25T05:38:54.696830+00:00 from validated run artifacts._

## 1. Executive Summary

- **Methods Covered**: `lora, qlora, ia3, adalora, prompt_tuning` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `[1]`).
- **Run Status**: Planned benchmark runs: **10**; completed: **10**; active/incomplete/failed: **0**; unstarted: **0**.
- **Qwen/Qwen2.5-1.5B (`lora`)** [complete (1/1)]: BERTScore F1 = 0.8882 (n=1), ΔBERTScore F1 vs base = 0.0100 (n=1), ROUGE-L = 0.3553 (n=1).
- **Qwen/Qwen2.5-3B (`lora`)** [complete (1/1)]: BERTScore F1 = 0.8920 (n=1), ΔBERTScore F1 vs base = 0.0160 (n=1), ROUGE-L = 0.3697 (n=1).
- **Qwen/Qwen2.5-1.5B (`qlora`)** [complete (1/1)]: BERTScore F1 = 0.8874 (n=1), ΔBERTScore F1 vs base = 0.0092 (n=1), ROUGE-L = 0.3503 (n=1).
- **Qwen/Qwen2.5-3B (`qlora`)** [complete (1/1)]: BERTScore F1 = 0.8906 (n=1), ΔBERTScore F1 vs base = 0.0146 (n=1), ROUGE-L = 0.3628 (n=1).
- **Qwen/Qwen2.5-1.5B (`ia3`)** [complete (1/1)]: BERTScore F1 = 0.8846 (n=1), ΔBERTScore F1 vs base = 0.0064 (n=1), ROUGE-L = 0.3419 (n=1).
- **Qwen/Qwen2.5-3B (`ia3`)** [complete (1/1)]: BERTScore F1 = 0.8887 (n=1), ΔBERTScore F1 vs base = 0.0127 (n=1), ROUGE-L = 0.3511 (n=1).
- **Qwen/Qwen2.5-1.5B (`adalora`)** [complete (1/1)]: BERTScore F1 = 0.8824 (n=1), ΔBERTScore F1 vs base = 0.0042 (n=1), ROUGE-L = 0.3199 (n=1).
- **Qwen/Qwen2.5-3B (`adalora`)** [complete (1/1)]: BERTScore F1 = 0.8851 (n=1), ΔBERTScore F1 vs base = 0.0091 (n=1), ROUGE-L = 0.3332 (n=1).
- **Qwen/Qwen2.5-1.5B (`prompt_tuning`)** [complete (1/1)]: BERTScore F1 = 0.8829 (n=1), ΔBERTScore F1 vs base = 0.0047 (n=1), ROUGE-L = 0.3273 (n=1).
- **Qwen/Qwen2.5-3B (`prompt_tuning`)** [complete (1/1)]: BERTScore F1 = 0.8856 (n=1), ΔBERTScore F1 vs base = 0.0096 (n=1), ROUGE-L = 0.3401 (n=1).

## 2. Generation Quality (Held-Out Test Set, n=1,501)

| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | base | 0.8782 | — | 0.2840 | — | 0.3689 | 0.1739 | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | base | 0.8760 | — | 0.2834 | — | 0.3751 | 0.1822 | 1.7792 | 5.9249 |
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 1 | 0.8824 | 0.0042 | 0.3199 | 0.0359 | 0.3878 | 0.2035 | 1.7877 | 5.9757 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 1 | 0.8851 | 0.0091 | 0.3332 | 0.0498 | 0.4088 | 0.2167 | 1.6817 | 5.3749 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 1 | 0.8846 | 0.0064 | 0.3419 | 0.0580 | 0.4080 | 0.2294 | 1.7675 | 5.8563 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 1 | 0.8887 | 0.0127 | 0.3511 | 0.0677 | 0.4239 | 0.2365 | 1.6637 | 5.2789 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 1 | 0.8882 | 0.0100 | 0.3553 | 0.0713 | 0.4209 | 0.2415 | 1.7229 | 5.6007 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 1 | 0.8920 | 0.0160 | 0.3697 | 0.0864 | 0.4398 | 0.2575 | 1.6303 | 5.1056 |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 1 | 0.8829 | 0.0047 | 0.3273 | 0.0433 | 0.3986 | 0.2158 | 1.7759 | 5.9055 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 1 | 0.8856 | 0.0096 | 0.3401 | 0.0567 | 0.4132 | 0.2277 | 1.6706 | 5.3152 |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 1 | 0.8874 | 0.0092 | 0.3503 | 0.0664 | 0.4157 | 0.2378 | 1.7563 | 5.7912 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 1 | 0.8906 | 0.0146 | 0.3628 | 0.0794 | 0.4306 | 0.2505 | 1.6571 | 5.2440 |

## 3. Resource Efficiency & Training Behavior

| Run ID | Method | Model | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Train Time (h) | Train tok/s | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base-qwen25-15b | base | Qwen/Qwen2.5-1.5B | 0 | 0.000% | 0.00 | — | — | — | — | N/A (missing) | N/A (missing) | N/A (missing) |
| base-qwen25-3b | base | Qwen/Qwen2.5-3B | 0 | 0.000% | 0.00 | — | — | — | — | 5408.4 | N/A (missing) | 16.06 |
| qwen25-15b-adalora-seed-1 | adalora | Qwen/Qwen2.5-1.5B | 3,269,952 | 0.367% | 18.21 | 7541.1 | 12686.0 | 7.05 | 252.5 | 4644.0 | 104.3 | 11.55 |
| qwen25-3b-adalora-seed-1 | adalora | Qwen/Qwen2.5-3B | 5,531,328 | 0.325% | 23.09 | 8581.4 | 13704.0 | 9.26 | 192.3 | 6355.1 | 139.4 | 9.08 |
| qwen25-15b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-1.5B | 265,216 | 0.030% | 11.93 | 7524.3 | 12532.0 | 3.92 | 454.3 | 3645.9 | 91.9 | 15.77 |
| qwen25-3b-ia3-seed-1 | ia3 | Qwen/Qwen2.5-3B | 414,720 | 0.024% | 12.50 | 8550.2 | 13456.0 | 5.75 | 309.8 | 4780.5 | 127.9 | 12.17 |
| qwen25-15b-lora-seed-1 | lora | Qwen/Qwen2.5-1.5B | 2,179,072 | 0.141% | 19.25 | 9370.4 | 13968.0 | 3.62 | 491.7 | 3331.0 | 68.7 | 17.58 |
| qwen25-3b-lora-seed-1 | lora | Qwen/Qwen2.5-3B | 3,686,400 | 0.119% | 25.01 | 7422.2 | 9458.0 | 5.22 | 341.3 | 4164.0 | N/A (missing) | N/A (missing) |
| qwen25-15b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-1.5B | 30,720 | 0.003% | 0.12 | 7781.7 | 12926.0 | 3.67 | 485.6 | 2891.1 | 77.6 | 19.75 |
| qwen25-3b-prompt-tuning-seed-1 | prompt_tuning | Qwen/Qwen2.5-3B | 40,960 | 0.002% | 0.16 | 8817.7 | 14262.0 | 5.17 | 344.7 | 3910.0 | 118.8 | 15.47 |
| qwen25-15b-qlora-seed-1 | qlora | Qwen/Qwen2.5-1.5B | 2,179,072 | 0.245% | 19.25 | 7538.5 | 12980.0 | 5.40 | 329.6 | 4902.2 | 100.0 | 12.04 |
| qwen25-3b-qlora-seed-1 | qlora | Qwen/Qwen2.5-3B | 3,686,400 | 0.217% | 25.01 | 8576.8 | 13854.0 | 6.83 | 260.6 | 5937.4 | 136.8 | 9.74 |

## 4. Visual Analysis

![bertscore_vs_peak_vram.png](figures/bertscore_vs_peak_vram.png)

![bertscore_vs_training_hours.png](figures/bertscore_vs_training_hours.png)

![delta_quality_vs_trainable_params.png](figures/delta_quality_vs_trainable_params.png)

![paired_15b_vs_3b_metrics.png](figures/paired_15b_vs_3b_metrics.png)

![training_curves.png](figures/training_curves.png)


## 5. Qualitative Analysis

Selection procedure: Deterministic ranking by Token-F1 over 1501 aligned held-out test predictions comparing `qwen25-15b-qlora-seed-1` and `qwen25-3b-qlora-seed-1` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 Token-F1), and 2 lowest-scoring failure cases.

### Success (largest 3B improvement) — Test Index `330`
- **Instruction**: Identify the bird from the list: Chough, Cough, Clough
- **Reference**: Chough
- **Base 1.5B**: The bird from the list is the Chough.
- **QLoRA 1.5B (qwen25-15b-qlora-seed-1)**: Chough
- **Base 3B**: The bird from the list is the Chough.
- **QLoRA 3B (qwen25-3b-qlora-seed-1)**: Chough

### Success (2nd largest 3B improvement) — Test Index `782`
- **Instruction**: Identify the bird from the list: Butter, Bittern, Bitterness
- **Reference**: Bittern
- **Base 1.5B**: The bird from the list is the Bittern.
- **QLoRA 1.5B (qwen25-15b-qlora-seed-1)**: Bittern
- **Base 3B**: The bird from the list is the Butter.
- **QLoRA 3B (qwen25-3b-qlora-seed-1)**: Bittern

### Median case — Test Index `93`
- **Instruction**: Please summarize the MECE principle, give an example and explain how it can be used in business
- **Reference**: MECE stands for Mutually Exclusive, Collectively Exhaustive and serves as an organizing framework used by management consulting firms, such as McKinsey and BCG as a way to organize reports and complicated data.  Due to i...
- **Base 1.5B**: The MECE principle is a grouping principle that separates a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed by Barbara Minto at McKinsey & Company in the late...
- **QLoRA 1.5B (qwen25-15b-qlora-seed-1)**: The MECE principle is a grouping principle for separating a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed in the late 1960s by Barbara Minto at McKinsey & C...
- **Base 3B**: The MECE principle is a method for organizing and categorizing information in a way that ensures that all possible categories are included and that no category is repeated. This principle is based on the idea that a set ...
- **QLoRA 3B (qwen25-3b-qlora-seed-1)**: The MECE principle is a grouping principle for separating a set of items into subsets that are mutually exclusive (ME) and collectively exhaustive (CE). It was developed in the late 1960s by Barbara Minto at McKinsey & C...

### Failure case 1 (lowest 3B Token-F1) — Test Index `3`
- **Instruction**: Which of the following are movies with the actor Deepika Padukone?
- **Reference**: Pathan, Citadel, Om Shanti Om, Love Aaj Kal, Milli, Bala
- **Base 1.5B**: I'm sorry, but I cannot provide a response to your request as I am an AI language model and do not have access to information about movies. Please provide me with more specific information or context so that I can assist...
- **QLoRA 1.5B (qwen25-15b-qlora-seed-1)**: Dilwale Dulhania, Dil To Gaandmaan, Dil Chahta Hai, Dil Chahta Hai 2, Dilwale Dulhania Peepli Lega, Dilwale Dulhania Pehla Woh, Dilwale Dulhania Pehla Woh 2, Dilwale Dulhania Pehla Woh 3, Dilwale Dulhania Pehla Woh 4, Di...
- **Base 3B**: Deepika Padukone is an Indian actress who has appeared in several movies. Some of the movies in which she has appeared include:  1. "Padmaavat" (2018) 2. "Bajirao Mastani" (2015) 3. "Gangubai Kathiawadi" (2019) 4. "Padma...
- **QLoRA 3B (qwen25-3b-qlora-seed-1)**: Deepika Padukone is an Indian actress. She has starred in many movies. Some of the movies she has starred in are: - Padmaavat - Padman - Padman 2 - Padman 3 - Padman 4 - Padman 5 - Padman 6 - Padman 7 - Padman 8 - Padman...

### Failure case 2 (2nd lowest 3B Token-F1) — Test Index `16`
- **Instruction**: Prince introduced his iconic symbol on the cover of which single?
- **Reference**: 1999.
- **Base 1.5B**: Prince introduced his iconic symbol on the cover of "Purple Rain".
- **QLoRA 1.5B (qwen25-15b-qlora-seed-1)**: Purple Rain
- **Base 3B**: Prince introduced his iconic symbol, the "Love Symbol," on the cover of his 1987 album "Purple Rain." The album was a massive success and helped solidify Prince's status as a musical icon. The "Love Symbol" became a symb...
- **QLoRA 3B (qwen25-3b-qlora-seed-1)**: Purple Rain


## 6. Conclusion

- **Coverage**: All **10/10** planned runs across `lora, qlora, ia3, adalora, prompt_tuning` completed.
- **1.5B Aggregate (PEFT)**: BERTScore F1 = 0.8851 ± 0.0026 (n=5), ROUGE-L = 0.3389 ± 0.0150 (n=5), Perplexity = 5.8259 ± 0.1428 (n=5).
- **3B Aggregate (PEFT)**: BERTScore F1 = 0.8884 ± 0.0030 (n=5), ROUGE-L = 0.3514 ± 0.0152 (n=5), Perplexity = 5.2637 ± 0.1008 (n=5).

## 7. Reproducibility Appendix

- **Configuration**: `/home/rixx/.t3/worktrees/qlora-bench/t3-66bde5e0/configs/benchmark.yaml`
- **Prompt template**: `configs/prompt_template.txt`
- **Schema**: `schemas/metrics.schema.json` (version `1.0`)
- **Split manifest hashes**: `['0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52']`
- **CLI**: `peft-bench run [--methods all|lora|qlora|ia3|adalora|prompt_tuning]`
