# Results

The QLoRA-only SFT benchmark comparing `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints, 4-bit NF4, rank 8, alpha 16, 3 epochs, seed 1 per model) on `databricks/databricks-dolly-15k` (fixed `12,009 / 1,501 / 1,501` train/validation/test split, hash `0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52`) has completed on Google Colab Tesla T4 GPUs.

Full report, training curves, visual comparisons, qualitative examples, and reproducibility metadata are generated in [`artifacts/reports/qlora/report.md`](../artifacts/reports/qlora/report.md) (and mirrored in the combined [`artifacts/reports/report.md`](../artifacts/reports/report.md), with machine-readable outputs in [`artifacts/reports/qlora/results.json`](../artifacts/reports/qlora/results.json), [`artifacts/reports/qlora/results.csv`](../artifacts/reports/qlora/results.csv), and [`artifacts/reports/qlora/tables/summary_aggregates.csv`](../artifacts/reports/qlora/tables/summary_aggregates.csv)).

## Summary (Held-Out Test Set, `n = 1,501`, Greedy Decoding)

| Run ID | Model | Phase | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `base-qwen25-15b` | `Qwen/Qwen2.5-1.5B` | baseline | 0.8782 | — | 0.2840 | — | N/A (missing) | N/A (missing) |
| `qwen25-15b-qlora-seed-1` | `Qwen/Qwen2.5-1.5B` | benchmark (`seed=1`) | 0.8874 | +0.0092 | 0.3503 | +0.0664 | 1.7563 | 5.7912 |
| `base-qwen25-3b` | `Qwen/Qwen2.5-3B` | baseline | 0.8760 | — | 0.2834 | — | 1.7792 | 5.9249 |
| `qwen25-3b-qlora-seed-1` | `Qwen/Qwen2.5-3B` | benchmark (`seed=1`) | 0.8906 | +0.0146 | 0.3628 | +0.0794 | 1.6571 | 5.2440 |

## Resource & Efficiency Summary (`Tesla T4`, `14912.7 MiB`)

| Run ID | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc / Reserved VRAM (MB) | Train Time (h) | Train tok/s | Inf Latency (ms) | TTFT (ms) | Inf tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25-15b-qlora-seed-1` | 2,179,072 | 0.245% | 19.25 | 7538.5 / 12980.0 | 5.40 | 329.6 | 4902.2 | 100.0 | 12.04 |
| `qwen25-3b-qlora-seed-1` | 3,686,400 | 0.217% | 25.01 | 8576.8 / 13854.0 | 6.83 | 260.6 | 5937.4 | 136.8 | 9.74 |

## Key Takeaways & Scope Note

- Both QLoRA models improved over their respective untuned base checkpoints on BERTScore F1 and ROUGE-L (`Qwen2.5-3B` also reduced held-out response-only test loss by `-0.1221` and perplexity by `-0.6809` vs `base-qwen25-3b`; `base-qwen25-15b` predated response-loss logging so those fields remain unmeasured/`null`).
- Scaling from `Qwen2.5-1.5B` to `Qwen2.5-3B` improved test BERTScore F1 (`0.8906` vs `0.8874`), ROUGE-L (`0.3628` vs `0.3503`), and response-only loss (`1.6571` vs `1.7563`), at the cost of `+26.5%` training wall-clock time (`6.83 h` vs `5.40 h`), `+13.8%` peak allocated VRAM (`8576.8` vs `7538.5 MB`), and `+21.1%` mean inference latency (`5937.4` vs `4902.2 ms`).
- Per project owner directive, the active matrix in [`configs/benchmark.yaml`](../configs/benchmark.yaml) uses 1 seed per model (`seeds: [1]`, `n = 1`), so cross-seed standard deviation is unmeasured.
