# AdaLoRA branch workflow

This branch contains one fine-tuning method: AdaLoRA. The shared 4-bit NF4 base, dataset split, prompt, optimizer, schedule, and evaluation settings are fixed in `configs/benchmark.yaml`.

## Five implementation milestones

1. Define AdaLoRA rank allocation and shared benchmark settings.
2. Load the quantized base and attach the PEFT AdaLoRA adapter.
3. Run Trainer with allocator updates and complete checkpoint recovery.
4. Add method-specific evaluation, metrics, and report generation.
5. Document Colab execution and validate the run/report workflow.

## Execution checklist

1. Install `requirements.txt` in the Colab runtime and mount Drive.
2. Set `ADALORA_ARTIFACT_DIR` to a persistent Drive directory.
3. Run config validation and a model-load smoke check.
4. Run a two-step training pilot and evaluate five held-out examples.
5. Run full three-epoch training for both Qwen model sizes, evaluate all test examples, then generate the AdaLoRA report.

The detailed commands, checkpoint behavior, metrics, and known validation limits are in [the AdaLoRA report](adalora_report.md). Do not publish metric conclusions until the corresponding training and evaluation artifacts exist.
