# AdaLoRA results status

This branch has not yet run AdaLoRA training or evaluation on a GPU. Consequently, it contains no measured AdaLoRA scores, resource measurements, or comparisons. No values should be inferred from previous methods or presented as AdaLoRA results.

After both model runs and evaluations complete, create the method-scoped metric report:

```sh
adalora-bench report --reports artifacts/reports/adalora
```

The report generator reads validated run metrics under `artifacts/runs/adalora/`. See the [AdaLoRA implementation and training report](adalora_report.md) for the Colab workflow and verification checklist.
