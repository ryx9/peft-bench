PLAN.md
Project: QLoRA Benchmark for Small Language Models
1. Objective

Build a reproducible experimental pipeline for QLoRA-only supervised
fine-tuning (SFT) of small decoder-only language models.

The benchmark will measure the trade-off between instruction-following
quality and the resources required to fine-tune and run an adapter. It
will compare the same QLoRA procedure across two model scales from one
model family.
Research questions

    How well does QLoRA adapt each selected base model to the
    instruction dataset?
    How do generation quality and response-only validation loss differ
    between the two model sizes?
    What are the training costs in peak GPU memory, wall-clock time, and
    throughput?
    What are the adapter storage size and inference costs?
    How does the quality-versus-resource trade-off change as model size
    increases?

Scope rule: This repository implements QLoRA experiments only. Do
not implement or benchmark standard LoRA, IA³, Prompt Tuning, Prefix
Tuning, P-Tuning, AdaLoRA, VeRA, or full fine-tuning as experimental
methods. QLoRA uses a LoRA adapter over a quantized frozen base model;
describe it as QLoRA throughout the experiment reports.
2. Experimental scope
Models

Use the base checkpoints, not Instruct checkpoints:

    Qwen/Qwen2.5-1.5B
    Qwen/Qwen2.5-3B

Both models satisfy the study's strict size constraint: greater than
0.5B and less than 4B parameters. Record the exact model ID, model
configuration, Transformers revision, and parameter count used for every
run. Do not substitute the 0.5B or 4B checkpoints.
Dataset

Use databricks/databricks-dolly-15k.

Create a reproducible split:

Split Share Approximate examples

Train 80% 12,000
Validation 10% 1,500
Test 10% 1,500

    Use a fixed, documented random seed.
    Stratify by Dolly instruction category where practical.
    Save split indices or stable example identifiers so every run uses
    identical data.
    Record the dataset revision and license information. Dolly 15K is
    distributed under CC BY-SA 3.0; preserve required attribution and
    comply with its terms when redistributing dataset-derived material.
    Do not use the test split for training, prompt selection, or
    hyperparameter decisions.

Run matrix

The full benchmark contains:

2 models × 3 independent seeds = 6 QLoRA runs

Use the same three seed values for both models. Keep the data split,
prompt template, training protocol, evaluation prompts, and decoding
settings fixed across runs unless a documented hardware constraint makes
a change unavoidable.

An untuned base-model evaluation is a reference measurement, not another
fine-tuning method. Evaluate both base checkpoints before training.
3. QLoRA configuration

Use Hugging Face Transformers, PEFT, TRL, and bitsandbytes, with
versions pinned in the project environment.

Starting configuration:

Setting Initial value

Quantization 4-bit NF4

Double quantization Enabled; record the actual setting

Compute dtype FP16 on NVIDIA T4

Adapter rank (r) 8

LoRA alpha 16

LoRA dropout 0.05

Target modules Attention projections, consistently
applied and verified for Qwen2.5

Optimizer AdamW or a documented
bitsandbytes-compatible paged
optimizer

Maximum sequence length 512 tokens initially

Microbatch size 1--2, subject to memory pilot

Effective batch size Target 16 using gradient
accumulation

Epochs 3

Gradient checkpointing Enabled
Seeds 3 per model

These are starting values, not guaranteed optimal settings. Run a small
pilot for each model, verify that loss decreases and training fits in
memory, and record any changes before the main benchmark. Do not
silently change settings between seeds or model sizes.
Important implementation checks

    Confirm that the selected model is loaded in 4-bit NF4 and that the
    base weights remain frozen.
    Prepare the quantized model for k-bit training before attaching the
    adapter.
    Attach a PEFT LoRA adapter using the QLoRA configuration.
    Verify and log the exact target module names found in the model.
    Verify the number and percentage of trainable parameters. Only
    adapter parameters should be trainable.
    Record quantization configuration, compute dtype, adapter
    configuration, package versions, and model revision in each run's
    metadata.
    Do not claim that two T4 GPUs provide one shared 32 GB memory pool.
    Treat each GPU's memory separately unless a deliberately configured
    distributed setup is used.
    If a run requires a smaller microbatch to avoid OOM, preserve the
    target effective batch size with gradient accumulation where
    possible and record the adjustment.

4. Data preparation and SFT formatting

Use one shared preprocessing implementation for both model sizes and
every seed.

    Load Dolly 15K and validate required fields.
    Normalize the instruction, optional context, and response fields
    without changing their meaning.
    Format examples with a consistent instruction template. Include the
    context only when it is present.
    Tokenize using the tokenizer belonging to the relevant base model.
    Apply the same maximum sequence length and truncation policy.
    Mask instruction/prompt tokens from the training loss; calculate SFT
    loss on response tokens only.
    Ensure padding tokens are excluded from loss.
    Track examples truncated and response tokens retained.
    Save a preprocessing summary and split manifest.

The exact template must be stored in the repository and included in run
metadata. Do not let each training script invent its own formatting.
5. Evaluation protocol

Evaluate the untuned base model and each trained QLoRA adapter on the
same held-out test prompts.
Primary quality metrics

    BERTScore F1: primary generation similarity metric.
    Response-only validation loss and perplexity: report using the
    same response-token masking convention.
    ROUGE-L: complementary lexical-overlap metric.

Perplexity is meaningful for comparisons only when tokenization and loss
masking are consistent. Do not compare raw perplexity across different
tokenizers as if it were directly equivalent.

These metrics measure similarity and token prediction, not factuality on
their own. Include a small qualitative error analysis. If resources
permit, conduct a blinded human evaluation on a fixed sample and
document its rubric and sampling procedure.
Efficiency metrics

Record for every run:

    Trainable parameter count and percentage of total base-model
    parameters.
    Peak allocated and peak reserved GPU memory, clearly distinguished.
    Training wall-clock time.
    Training throughput in tokens per second.
    Adapter checkpoint size on disk.
    Inference latency under a fixed evaluation setup.
    Time-to-first-token and generation tokens per second where
    practical.

For inference measurements, fix the prompt set, batch size, maximum
generated tokens, decoding parameters, hardware, warm-up procedure, and
measurement procedure. Report these settings alongside the results.
Baselines and comparisons

For each model, report the untuned base-model result alongside its QLoRA
results. Calculate the change from that model's own untuned baseline:

Δquality = QLoRA score − untuned base-model score

Report absolute measurements and normalized comparisons. Do not compare
raw training time or VRAM across model sizes without acknowledging the
difference in base-model size.
6. Reproducibility requirements

Every run must be independently reproducible from its saved
configuration and metadata.

Record at minimum:

    Run ID, model ID, model revision, and exact parameter count.
    Dataset ID/revision, split seed, and split-manifest hash or
    identifier.
    Training seed and all effective hyperparameters.
    Prompt template version and maximum sequence length.
    Quantization and adapter configuration.
    Python, CUDA, PyTorch, Transformers, PEFT, TRL, and bitsandbytes
    versions.
    GPU model and available VRAM.
    Start/end timestamps, elapsed time, and exit status.
    Training and validation logs.
    Evaluation configuration and metric outputs.

Use deterministic settings where supported, while documenting that
complete determinism may not be guaranteed across hardware and kernels.
Never overwrite a completed run. Give each run a unique output
directory.
7. Suggested repository structure

Keep the implementation modular and avoid putting the entire experiment
in one notebook.
.
├── PLAN.md
├── README.md
├── pyproject.toml                 # or requirements/lock files
├── configs/
│   ├── benchmark.yaml
│   ├── qwen2.5-1.5b.yaml
│   └── qwen2.5-3b.yaml
├── src/
│   └── qlora_bench/
│       ├── config.py
│       ├── data.py
│       ├── formatting.py
│       ├── quantization.py
│       ├── model.py
│       ├── train.py
│       ├── evaluate.py
│       ├── metrics.py
│       ├── profiling.py
│       ├── reporting.py
│       └── utils.py
├── scripts/
│   ├── prepare_data.py
│   ├── run_base_eval.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_benchmark.py
│   └── build_report.py
├── tests/
│   ├── test_data.py
│   ├── test_formatting.py
│   ├── test_loss_masking.py
│   ├── test_config.py
│   └── test_trainable_parameters.py
├── artifacts/                      # generated; normally git-ignored
│   ├── data/
│   ├── runs/
│   └── reports/
└── docs/
    ├── methodology.md
    └── results.md

The agent may adjust this layout if the repository already has an
established structure. Keep the same separation of responsibilities.
8. Implementation phases and acceptance criteria
Phase 1 --- Repository and environment

    Inspect the existing repository before creating or replacing files.
    Set up a pinned, documented environment.
    Add configuration validation and a clear command-line interface.
    Add a .gitignore for datasets, model caches, checkpoints, logs,
    and generated artifacts.

Acceptance: environment setup instructions work on the target
machine, and a config can be loaded and validated without starting
training.
Phase 2 --- Dataset pipeline

    Download/load Dolly 15K.
    Generate the fixed 80/10/10 split and persist its manifest.
    Implement the shared formatting, tokenization, truncation, and
    response-only label masking.
    Add data validation and summary reporting.

Acceptance: split counts and category distributions are reported;
repeated preparation with the same seed produces the same split; tests
confirm prompt and padding tokens are masked from loss.
Phase 3 --- QLoRA model loading

    Load each supported base checkpoint in 4-bit NF4.
    Prepare the model for k-bit training.
    Attach the QLoRA adapter.
    Validate target modules, frozen base weights, trainable parameter
    count, and memory use.

Acceptance: a smoke test loads each model and adapter configuration,
confirms that only adapter parameters are trainable, and completes a
short forward/backward pass on the target GPU.
Phase 4 --- Pilot training

    Run a short pilot for each model.
    Check loss behavior, memory headroom, throughput, checkpoint saving,
    and adapter reload.
    Finalize the shared configuration before full runs.
    Document any necessary model-specific microbatch or accumulation
    adjustments.

Acceptance: both pilots complete without OOM, produce reloadable
adapters, and log the required metadata and resource measurements.
Phase 5 --- Main benchmark

    Run both models with all three seeds: six runs total.
    Use unique run IDs and output directories.
    Resume interrupted runs safely without corrupting completed runs.
    Preserve logs and checkpoint metadata.

Acceptance: all six runs have complete configurations, logs, adapter
checkpoints, and status records. Any failed or incomplete run is
explicitly marked and is not treated as a completed result.
Phase 6 --- Evaluation and reporting

    Evaluate base checkpoints and all completed adapters on the fixed
    test split.
    Calculate quality and efficiency metrics.
    Aggregate the three seeds using mean and standard deviation.
    Generate comparison tables and plots.

Acceptance: the report shows per-seed results and mean ± standard
deviation, includes the untuned baseline, and identifies missing runs
rather than silently dropping them.
9. Required report outputs

Produce:

    A run manifest with configuration and completion status.
    Per-run training logs and resource measurements.
    Per-run evaluation predictions and metric scores.
    A consolidated CSV/JSON results table.
    A Markdown results report with mean ± standard deviation across
    seeds.
    Plots:
        BERTScore F1 versus peak VRAM.
        BERTScore F1 versus training hours.
        Quality improvement versus trainable parameters.
        Paired 1.5B and 3B comparison for each metric.
    A short qualitative error analysis.

The report must distinguish measured results from interpretation. Do not
declare a universal winner based on one metric. Explain the
quality/resource trade-off and whether it changes between the two model
sizes.
10. Agent operating rules

The coding agent should follow these rules:

    Inspect before editing. Check the current repository,
    environment, and existing code before making changes. Preserve
    useful existing work.
    Implement QLoRA only. Do not add other PEFT methods or broaden
    the benchmark.
    Work incrementally. Complete and test one phase before
    proceeding to the next.
    Prefer small smoke tests. Do not launch all six full runs until
    data, masking, model loading, checkpointing, and evaluation have
    been tested.
    Do not fabricate results. If a run has not executed, leave its
    result blank or mark it pending.
    Do not hide deviations. Log OOMs, changed batch settings,
    skipped examples, failed evaluations, and version differences.
    Keep runs resumable and isolated. Never overwrite completed
    checkpoints or mix outputs from different seeds.
    Avoid unnecessary complexity. Use scripts and configuration
    files for repeatability; add abstractions only where they improve
    correctness or maintainability.
    Document commands. Keep setup, data preparation, smoke-test,
    training, evaluation, and report commands in the README.
    Ask before expensive execution. Do not start the complete
    six-run benchmark, download large checkpoints, or consume
    substantial GPU time without explicit approval from the project
    owner.

11. Definition of done

The project is complete when:

    The two specified base models can be fine-tuned using the same
    documented QLoRA pipeline.
    Dolly preprocessing and the fixed split are reproducible.
    Prompt and padding tokens are excluded from response-only SFT loss.
    All six planned runs are completed or their deviations are
    transparently documented.
    Base and adapted models are evaluated on the same held-out test set.
    Quality, trainable parameters, VRAM, training time, throughput,
    adapter size, and inference measurements are reported.
    Results include per-seed data, mean ± standard deviation, tables,
    plots, and limitations.
    Another researcher can follow the repository documentation to
    reproduce the pipeline.

12. Google Colab execution through the Colab CLI

All experiment execution must be orchestrated through the Google Colab CLI from the local development environment, rather than relying on manually maintained browser sessions or running the full benchmark on the developer's local machine.

Before implementing this workflow, inspect the currently installed Colab CLI, its authentication state, and its available commands. Use the installed CLI's actual syntax and documented capabilities; do not assume command names or flags.
Execution workflow

    Keep source code, experiment configs, scripts, and documentation in the Git repository.
    Authenticate and verify the Colab CLI locally. Never put credentials, access tokens, cookies, or secrets in the repository or notebook outputs.
    Prepare a self-contained Colab execution entry point that:
        Checks the runtime environment and GPU availability.
        Prints GPU model, VRAM, CUDA, Python, and package versions.
        Installs the pinned project dependencies.
        Checks that the requested model and dataset can be loaded.
        Runs a short smoke test before accepting a full training job.
    Launch each model/seed combination as a separately identifiable experiment. The planned matrix is six runs:
        Qwen2.5-1.5B: seeds 1, 2, and 3.
        Qwen2.5-3B: seeds 1, 2, and 3.
    Pass configuration and run identity explicitly to each Colab execution. Do not rely on hidden notebook state or manually edited cells.
    Capture the Colab execution identifier, submission time, runtime details, status, logs, and output locations in the local experiment ledger.
    Poll or inspect executions using supported CLI commands. Handle queued, running, completed, failed, interrupted, and disconnected states distinctly.
    On completion, retrieve and validate artifacts. A Colab session ending is not proof that a run completed successfully.
    If a runtime disconnects, inspect its last checkpoint and metrics before deciding whether to resume or restart. Never silently count a partial run as complete.
    Make the workflow safe to rerun: completed runs must not be overwritten, and a retry must receive a new attempt identifier while retaining the same logical run identity.

Colab and artifact persistence

Colab runtimes are ephemeral. Treat the Git repository and a persistent artifact destination as the source of truth, not the runtime's temporary filesystem.

    Store durable checkpoints, logs, predictions, metric files, and run metadata in the configured persistent destination (for example, mounted Google Drive or another explicitly configured artifact store).
    Keep large model caches separate from experiment outputs. Avoid repeatedly downloading models when a persistent cache is available and permitted.
    Upload or sync artifacts incrementally, especially checkpoints and metric snapshots, rather than waiting until the end of a long run.
    Verify uploaded files by checking their existence, size, and parseability after transfer.
    Do not commit model weights, datasets, checkpoints, credentials, or large generated artifacts to Git.
    Document the exact persistent storage location and required permissions. Do not hard-code a personal Drive path into shared source code.
    If persistent storage is unavailable, stop before a long run and explain the risk; do not pretend temporary Colab storage is durable.

Resource and runtime controls

    Check GPU type and available VRAM at runtime. A Colab GPU is not guaranteed to be a T4.
    Record the actual accelerator assigned to every run; never label a run as T4 unless the runtime confirms it.
    Validate the QLoRA configuration against the assigned GPU before full training.
    Record runtime limits, interruptions, OOM errors, and any configuration changes.
    Do not run multiple jobs concurrently unless the available Colab account/runtime capacity and the experiment design explicitly support it.
    Do not assume that separate Colab runtimes share GPU memory.
    Do not automatically spend paid compute or enable paid resources. Ask the project owner before any action that could incur a charge.
    Provide local commands for submitting, checking status, retrieving artifacts, and retrying a run. Include a dry-run or validation mode where supported.

13. Structured metrics and experiment ledger

A central requirement is to maintain machine-readable metrics continuously. Do not leave metric collection until the end of training. Every run must create and update its own metrics.json, and the project must maintain a consolidated experiment-level record for reporting.
Required files

Use a structure similar to:
artifacts/
├── runs/
│   └── <run_id>/
│       ├── config.json
│       ├── metadata.json
│       ├── metrics.json
│       ├── train_log.jsonl
│       ├── eval_metrics.json
│       ├── predictions.jsonl
│       ├── environment.json
│       ├── checkpoint/
│       └── status.json
├── registry/
│   ├── runs.json
│   └── metrics.json
└── reports/
    ├── report.md
    ├── results.csv
    ├── results.json
    ├── tables/
    └── figures/

The exact layout may be adapted, but every field and artifact must have a documented, stable meaning. Keep generated artifacts out of Git unless the project owner explicitly chooses otherwise.
Per-run metrics.json

Each run's metrics.json must be valid JSON and updated atomically. It should contain:

    Schema version and run ID.
    Model ID, model revision, model parameter count, and seed.
    Dataset revision, split-manifest identifier, and sample counts.
    QLoRA configuration, including NF4, double quantization, compute dtype, adapter rank, alpha, dropout, and target modules.
    Training configuration, including epochs, effective batch size, microbatch size, gradient accumulation, sequence length, optimizer, and learning rate.
    Trainable parameter count and trainable percentage.
    Step- or epoch-level training loss and response-only validation loss.
    Learning rate and progress counters where available.
    Elapsed training time and throughput.
    Peak allocated and peak reserved GPU memory, with units.
    Accelerator name, GPU memory capacity, CUDA version, and package versions.
    Checkpoint path, adapter size, and checkpoint-save status.
    Evaluation metrics when available: BERTScore precision/recall/F1, ROUGE-1/2/L, response-only loss, and perplexity.
    Inference measurements when available: latency, time-to-first-token, tokens per second, batch size, and decoding configuration.
    Run status, timestamps, warnings, errors, and any deviations from the benchmark configuration.

Use explicit units in field names or metadata (for example, training_time_seconds, peak_vram_allocated_mb, tokens_per_second, and adapter_size_mb). Use JSON null for values not measured; never substitute zero for missing data.

A conceptual example:
{
  "schema_version": "1.0",
  "run_id": "qwen2.5-1.5b-qlora-seed-1",
  "status": "running",
  "model": {
    "id": "Qwen/Qwen2.5-1.5B",
    "revision": null,
    "parameters": null
  },
  "dataset": {
    "id": "databricks/databricks-dolly-15k",
    "revision": null,
    "split_manifest": null,
    "train_examples": 12000,
    "validation_examples": 1500,
    "test_examples": 1500
  },
  "seed": 1,
  "quantization": {
    "method": "QLoRA",
    "bits": 4,
    "quant_type": "nf4",
    "double_quant": true,
    "compute_dtype": "float16"
  },
  "adapter": {
    "rank": 8,
    "alpha": 16,
    "dropout": 0.05,
    "target_modules": [],
    "trainable_parameters": null,
    "trainable_percentage": null,
    "adapter_size_mb": null
  },
  "training": {
    "epochs": 3,
    "max_sequence_length": 512,
    "micro_batch_size": null,
    "gradient_accumulation_steps": null,
    "effective_batch_size": 16,
    "optimizer": null,
    "learning_rate": null,
    "training_time_seconds": null,
    "tokens_per_second": null,
    "peak_vram_allocated_mb": null,
    "peak_vram_reserved_mb": null,
    "train_loss": [],
    "response_only_validation_loss": []
  },
  "evaluation": {
    "bertscore_precision": null,
    "bertscore_recall": null,
    "bertscore_f1": null,
    "rouge1": null,
    "rouge2": null,
    "rougeL": null,
    "response_only_loss": null,
    "perplexity": null
  },
  "inference": {
    "latency_ms": null,
    "time_to_first_token_ms": null,
    "tokens_per_second": null,
    "batch_size": null,
    "generation_config": null
  },
  "environment": {
    "gpu_name": null,
    "gpu_vram_mb": null,
    "cuda_version": null,
    "python_version": null,
    "torch_version": null,
    "transformers_version": null,
    "peft_version": null,
    "trl_version": null,
    "bitsandbytes_version": null
  },
  "timestamps": {
    "created_at": null,
    "started_at": null,
    "last_updated_at": null,
    "completed_at": null
  },
  "warnings": [],
  "errors": [],
  "deviations": []
}

This is a schema illustration, not a source of fabricated measurements. Populate values from actual runtime observations and configuration. Add fields through a documented schema-version change rather than silently changing their meaning.
Update and integrity rules

    Write an initial metrics.json before training starts.
    Update it after environment checks, model loading, training progress, validation, checkpoint saves, final evaluation, and completion/failure.
    Write to a temporary file and atomically replace the prior JSON file so interruptions do not leave truncated JSON.
    Keep detailed step-level events in append-only train_log.jsonl; keep metrics.json as the current structured summary.
    Record timestamps in UTC using ISO 8601.
    Store units explicitly and use consistent numeric types.
    Distinguish pending, queued, running, completed, failed, interrupted, and incomplete statuses.
    Record missing or unsupported metrics as null with an explanation in warnings or metadata.
    Never infer a completed run from the presence of a checkpoint alone.
    Validate every metrics file against a JSON schema before aggregation.
    Preserve the raw per-run metrics. Aggregation must create new report artifacts, not rewrite individual run records.
    Record an artifact manifest with relative paths, file sizes, and checksums for important outputs.

Consolidated registry

Maintain artifacts/registry/runs.json as the index of all logical runs and attempts. Include run ID, model, seed, Colab execution ID, attempt number, status, timestamps, and artifact location.

Maintain artifacts/registry/metrics.json as a generated consolidated view of all validated per-run metrics. It must be reproducible from the per-run metrics.json files. Do not manually edit this aggregate.

The aggregation tool must:

    Discover run records from the registry or run directories.
    Validate each run's metrics schema.
    Check that model, seed, dataset split, and benchmark configuration are compatible.
    Detect duplicate attempts and avoid counting retries as independent seeds.
    Exclude failed, interrupted, and incomplete runs from completed-run statistics while listing them transparently.
    Confirm expected seed coverage for each model.
    Calculate mean and standard deviation across independent completed seeds.
    Preserve individual seed values alongside aggregates.
    Export machine-readable JSON and CSV tables.
    Report missing metrics instead of silently dropping rows or substituting values.

14. Detailed reporting requirements

The project must produce a detailed, research-oriented report, not merely a short summary or a few plots.

Generate artifacts/reports/report.md from the validated run records and evaluation outputs. The report should be reproducible by running the reporting script and must never contain hand-invented metrics.
Required report sections

    Executive summary: scope, models, dataset, number of planned/completed/failed runs, and principal findings.
    Research questions: restate the questions the benchmark is designed to answer.
    Methodology: model checkpoints, dataset and license, split procedure, prompt template, response-only loss masking, QLoRA configuration, and evaluation protocol.
    Execution environment: actual Colab GPU types, VRAM, CUDA, software versions, runtime details, and any variation between runs.
    Run accounting: table of all six planned model/seed combinations, Colab execution IDs, attempts, statuses, and artifact links/paths.
    Training behavior: loss curves, validation curves, learning-rate behavior, convergence observations, elapsed time, throughput, and interruptions.
    Generation quality: per-seed and aggregate BERTScore, ROUGE, response-only loss, and perplexity, with metric definitions and caveats.
    Resource efficiency: trainable parameter count/percentage, peak allocated/reserved VRAM, training time, throughput, adapter size, and inference measurements.
    Cross-model comparison: compare 1.5B and 3B results using absolute and normalized measurements.
    Visual analysis: quality-versus-VRAM, quality-versus-time, quality improvement-versus-trainable-parameters, training curves, and paired model-size comparisons.
    Qualitative analysis: representative successes, failure cases, and common response-quality issues, selected using a documented procedure.
    Threats to validity: seed count, metric limitations, hardware variation, quantization effects, truncation, and any deviations.
    Conclusion: answer each research question separately and state what the results do and do not establish.
    Reproducibility appendix: exact commands, configs, revisions, split identifier, run IDs, schema version, and artifact inventory.

Reporting standards

    Show individual seed results as well as mean ± standard deviation.
    Include units, sample counts, and metric definitions in every table or figure where relevant.
    Identify incomplete seed coverage and do not present a partial mean as a full three-seed result.
    Distinguish validation results from held-out test results.
    Do not tune on the test set or select examples after seeing outcomes without disclosing the selection procedure.
    Use the same metric implementation and version across all runs.
    Label measured results, calculated aggregates, and qualitative interpretations distinctly.
    Include plots with readable titles, axes, units, legends, and captions.
    Every table and figure must be traceable to source run IDs and metrics files.
    Include a machine-readable results.json and results.csv alongside the Markdown report.
    Re-running the report generator with unchanged validated inputs must produce equivalent results.

15. Additional acceptance criteria for Colab and reporting

The Colab and reporting implementation is not complete until:

    A local command can validate the Colab CLI setup and show the available execution workflow.
    A smoke-test execution can be submitted and tracked through the CLI.
    Each benchmark run has a unique run ID and Colab execution ID.
    Artifacts survive the end of the Colab runtime and can be retrieved and verified.
    Each run writes valid, incrementally updated metrics.json and append-only training events.
    Interrupted runs are identifiable and cannot be mistaken for completed runs.
    A schema validator rejects malformed or incompatible metrics files.
    An aggregation command builds the registry's consolidated metrics from per-run records.
    A report command generates the detailed Markdown report, CSV/JSON tables, and plots from recorded artifacts.
    The report identifies missing runs and missing metrics explicitly.
    No results are fabricated, silently imputed, or manually inserted to make the benchmark appear complete.

