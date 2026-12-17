# Methodology

The benchmark compares QLoRA SFT of the base (not instruct) Qwen/Qwen2.5-1.5B and Qwen/Qwen2.5-3B checkpoints on databricks/databricks-dolly-15k. Dolly is CC BY-SA 3.0. Its published training records are shuffled with a fixed seed (2025 by default) into 80/10/10 train, validation, and test partitions. Split indices and a hash are stored in a manifest so every model and seed uses the same examples.

The prompt template in `configs/prompt_template.txt` includes context only when present. The model tokenizer is applied per checkpoint, with a 512-token maximum. Prompt labels and padding labels are masked with -100; response tokens alone contribute to training and validation loss.

QLoRA loads NF4 4-bit weights with double quantization and FP16 compute, prepares the frozen base for k-bit training, and attaches rank-8 LoRA adapters (alpha 16, dropout 0.05) to q_proj, k_proj, v_proj, and o_proj. Training uses microbatch 1, accumulation 16, three epochs, gradient checkpointing, paged AdamW 8-bit, and learning rate 2e-4. Pilot measurements are required before a full matrix.

IA3 uses the same NF4 4-bit base weights, double quantization, FP16 compute, fixed Dolly split, prompt, sequence length, batch sizes, epochs, gradient checkpointing, optimizer, and evaluation protocol. It applies IA3 scaling to k_proj, v_proj, and down_proj, with down_proj designated as the feed-forward module, and uses learning rate 1e-3. IA3 has no LoRA rank, alpha, or dropout; those metrics remain null. Run the two-step training and five-example evaluation pilot before full runs.

Generation is greedy with batch size 1 and max-new-tokens 128. Test quality uses BERTScore (English) and ROUGE-1/2/L. Response-only loss/perplexity and inference latency remain unreported until measured. Compare each adapter with that model's own untuned base. Perplexity across model tokenizers is not directly comparable.

Reproducibility caveats: kernels and hardware may prevent bitwise determinism; Dolly split stratification is not implemented (the plan says stratify where practical); per project owner directive, the active benchmark matrix in `configs/benchmark.yaml` runs 1 seed per model (`seeds: [1]`, 2 runs total) instead of the original 3 seeds per model (`[1, 2, 3]`), so cross-seed standard deviation is not measured (`n=1`). No test examples may be used for tuning.
