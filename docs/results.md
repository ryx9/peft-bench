# Results

Prompt Tuning (20 virtual tokens, frozen 4-bit NF4 base, 3 epochs, seed 1 per model) on `databricks/databricks-dolly-15k` (fixed `12,009 / 1,501 / 1,501` train/validation/test split) was trained on Kaggle T4 GPUs and evaluated on the full held-out test set (`n = 1,501`, greedy decoding). Both runs completed with status `completed` and passed `validate-metrics`.

## Summary (Held-Out Test Set)

| Run ID | Model | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---:|---:|---:|---:|---:|---:|
| `base-qwen25-15b` | `Qwen/Qwen2.5-1.5B` | 0.8782 | — | 0.2840 | — | N/A (missing) | N/A (missing) |
| `qwen25-15b-prompt-tuning-seed-1` | `Qwen/Qwen2.5-1.5B` | 0.8829 | +0.0047 | 0.3273 | +0.0433 | 1.7759 | 5.906 |
| `base-qwen25-3b` | `Qwen/Qwen2.5-3B` | 0.8760 | — | 0.2834 | — | 1.7792 | 5.9249 |
| `qwen25-3b-prompt-tuning-seed-1` | `Qwen/Qwen2.5-3B` | 0.8856 | +0.0096 | 0.3401 | +0.0567 | 1.6706 | 5.315 |

## Training cost

| Run ID | Trainable Params | Trainable % | Train Time (h) | Peak Alloc / Reserved VRAM (MB) | Final validation loss |
|---|---:|---:|---:|---:|---:|
| `qwen25-15b-prompt-tuning-seed-1` | 30,720 | 0.0035% | 3.67 | 7782 / 12926 | 1.791 |
| `qwen25-3b-prompt-tuning-seed-1` | 40,960 | 0.0024% | 5.17 | 8818 / 14262 | 1.691 |

## Notes

- Both models improved over their untuned base on BERTScore F1 and ROUGE-L; the 3B model also reduced test loss by 0.1086 and perplexity by about 0.61 versus `base-qwen25-3b` (the 1.5B base predates response-loss logging, so its loss stays unmeasured).
- Only the 20 soft-prompt embeddings are trained, so the adapter file is far smaller than any weight-adapter method. The recorded adapter size in each `metrics.json` counts the tokenizer files saved next to it and overstates the real size; use `adapter_model.safetensors` (about 0.12 MB for 1.5B and 0.16 MB for 3B).
- Per project owner directive the matrix uses 1 seed per model (`seeds: [1]`), so cross-seed standard deviation is unmeasured.
