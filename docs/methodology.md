# AdaLoRA benchmark methodology

The benchmark fine-tunes the base (not instruct) checkpoints `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` on `databricks/databricks-dolly-15k`. Dolly examples are shuffled deterministically with split seed 2025 into 80/10/10 train, validation, and test partitions. The shared manifest fixes example indices for each model and seed.

## Adaptation and training

The frozen model is loaded in 4-bit NF4 with double quantization and FP16 compute. AdaLoRA targets `q_proj`, `k_proj`, `v_proj`, and `o_proj`; it starts at rank 12 and allocates toward target rank 8. The allocation parameters are `beta1=0.85`, `beta2=0.85`, `tinit=200`, `tfinal=1000`, and `deltaT=10`. The full planned `total_step` is derived from the training split before model initialization (2,253 steps with the checked-in split).

Training settings are held constant: three epochs, microbatch 1, gradient accumulation 16 (effective batch 16), learning rate `2e-4`, paged AdamW 8-bit, gradient checkpointing, and maximum sequence length 512. The prompt template is versioned in `configs/prompt_template.txt`; prompt and padding tokens are masked so loss is computed on response tokens.

PEFT's `update_and_allocate()` is called after each optimizer step. Each Trainer checkpoint stores the rank allocator importance/uncertainty state and rank mask. Intermediate adapters retain full-rank tensor shapes so Trainer optimizer state can be restored; the final adapter export uses the pruned rank pattern. Resume is restricted to complete checkpoints with model, optimizer, scheduler, RNG, Trainer state, and AdaLoRA allocator state.

## Evaluation

Evaluation uses greedy decoding (`do_sample=false`), batch size 1, and up to 128 new tokens on the held-out test partition. Reports include BERTScore, ROUGE-1/2/L, response-only test loss and perplexity, generation latency and throughput, trainable parameter counts, adapter size, training time, and peak GPU memory. Metric reports should be generated only from actual run artifacts; missing metrics remain missing rather than being estimated.

## Status

AdaLoRA GPU training and metric results have not yet been collected on this branch. See [the implementation and training report](adalora_report.md) for Colab instructions, smoke/pilot checks, full-run commands, and recovery guidance.
