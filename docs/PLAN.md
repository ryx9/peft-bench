# Team Implementation Plan: `peft-bench`

> **Repo:** `ryx9/peft-bench`
> **Team:** `@ryx9` (QLoRA baseline — complete), `@AghaAliShah`, `@umer-siddiqui-06`, `@aurangzebmalik`, `@EmmanuelI-lyas`
> **Goal:** Extend this repository cleanly from **QLoRA-only** to **LoRA**, **IA³**, **AdaLoRA** (and optionally **DoRA** / **VeRA**) so every method runs on the exact same models, dataset split, prompt template, and evaluation metrics.

---

## 0. Read This First (All Members)

### What Is Already Done (`master`)
- **Untuned base baselines** (`n = 1,501` test examples): `artifacts/runs/base/base-qwen25-15b`, `artifacts/runs/base/base-qwen25-3b`
- **QLoRA 4-bit NF4 runs** (`seed = 1`, 3 epochs): `artifacts/runs/qlora/qwen25-15b-qlora-seed-1`, `artifacts/runs/qlora/qwen25-3b-qlora-seed-1` (pilots in `artifacts/runs/qlora/pilot-qwen25-*-s1`)
- **Fixed data split**: `artifacts/data/split_manifest.json` (`databricks/databricks-dolly-15k`, seed `2025`, `12,009 / 1,501 / 1,501`, SHA-256 `0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52`)
- **Current reports**: `docs/results.md`, `artifacts/reports/qlora/report.md` (QLoRA-only), and `artifacts/reports/report.md` (combined cross-method report)

### Artifact & Folder Layout
Keep all runs and reports organized by method so branches never collide:
```text
artifacts/
├── data/                         # Fixed split_manifest.json + ATTRIBUTION.txt (DO NOT EDIT)
├── registry/                     # Cross-method runs.json, metrics.json, results.csv
├── runs/
│   ├── base/                     # Untuned baselines (base-qwen25-15b, base-qwen25-3b)
│   ├── qlora/                    # QLoRA pilots & seed runs
│   ├── lora/                     # Standard LoRA pilots & seed runs
│   ├── ia3/                      # IA3 pilots & seed runs
│   └── adalora/                  # AdaLoRA pilots & seed runs
└── reports/
    ├── report.md                 # Combined cross-method comparison report
    ├── qlora/                    # QLoRA standalone report, CSV/JSON, tables, figures
    └── <method>/                 # Standalone report/figures per method (`--method <method>`)
```

### Rules Everyone Must Follow
1. **Never modify** `src/qlora_bench/data.py`, `src/qlora_bench/formatting.py`, `configs/prompt_template.txt`, `artifacts/data/split_manifest.json`, or any existing `artifacts/runs/base/*` or `artifacts/runs/qlora/*` folder.
2. **Keep experimental controls identical** unless noted in your method section:
   - Base models: `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints, never Instruct)
   - Sequence length `512`, prompt/padding masked with `-100`, `epochs = 3`, `effective_batch_size = 16`, `seed = 1`
   - Evaluation: greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`) on all `1,501` held-out test examples
3. **Never train full runs blindly**: always run a `--max-steps 2` GPU pilot + `evaluate --limit 5` first.
4. **Never commit weights/checkpoints**: `artifacts/runs/**/checkpoint/`, `artifacts/runs/**/trainer/`, `artifacts/runs/**/eval_progress.jsonl`, and `*.safetensors`/`*.bin`/`*.pt` are ignored by `.gitignore`. Only commit code, configs, tests, and lightweight run metrics/predictions/reports.
5. **Don't fabricate or zero-fill missing fields**: unsupported fields for a method (like `rank` for IA³) stay `null`.

### Who Edits What (Overview)

| Track | Branch | Primary Files Touched |
|---|---|---|
| **Shared Infra** (do first, 1 PR) | `feat/multi-method-core` | `configs/benchmark.yaml`, `config.py`, `model.py`, `train.py`, `evaluate.py`, `metrics.py`, `reporting.py`, `tests/` |
| **LoRA** | `feat/lora` | `configs/benchmark.yaml` (`lora`), `model.py` (16-bit loader + `LoraConfig`), `train.py` (`enable_input_require_grads` / optimizer), `tests/test_trainable_parameters.py`, `artifacts/runs/lora/`, `artifacts/reports/lora/` |
| **IA³** | `feat/ia3` | `configs/benchmark.yaml` (`ia3`), `model.py` (`IA3Config` + `ia3_` param guard), `metrics.py` (`null` rank/alpha), `tests/test_trainable_parameters.py`, `artifacts/runs/ia3/`, `artifacts/reports/ia3/` |
| **AdaLoRA** | `feat/adalora` | `configs/benchmark.yaml` (`adalora`), `model.py` (`AdaLoraConfig` + `total_step`), `train.py` (`on_step_end` -> `update_and_allocate`), `tests/`, `artifacts/runs/adalora/`, `artifacts/reports/adalora/` |
| **Optional 4th Method** (DoRA / VeRA) | `feat/dora` or `feat/vera` | `configs/benchmark.yaml`, `model.py` (`use_dora=True` or `VeraConfig` + `vera_lambda_` guard), `tests/`, `artifacts/runs/<method>/`, `artifacts/reports/<method>/` |

> **Merge order matters:** Merge `feat/multi-method-core` into `master` **first**. Then the LoRA, IA³, AdaLoRA, and optional 4th-method owners branch off the updated `master` and work completely in parallel without merge conflicts.

---

## 1. Track 0 — Shared Multi-Method Core (Do First Before Parallel Method Work)

One member should take this small refactor first so every method plugs into the same CLI, config, metrics schema, and report generator cleanly (`--method`, `resolve_run_dir`, nested `artifacts/runs/<method>/` discovery, `schemas/metrics.schema.json`, and `(model_id, method, seed)` deduplication in `reporting.py` are already wired on `master`):

1. **`configs/benchmark.yaml`**:
   - Replace the top-level `qlora:`-only block with a `methods:` dictionary keyed by method (`qlora`, `lora`, `ia3`, `adalora`, ...), where each entry specifies `quantization` (`bits: 4` NF4 vs `bits: null` FP16) and adapter hyperparameters.
2. **`src/qlora_bench/config.py`**:
   - Remove the QLoRA-only check on line 9 (`assert cfg['qlora']['bits'] == 4 and cfg['qlora']['quant_type'] == 'nf4'`). Validate each method entry in `methods:` instead, and update `tests/test_config.py`.
3. **`src/qlora_bench/model.py`**:
   - Refactor `load_qlora_model(model_id, training=True)` into `load_peft_model(model_id, method='qlora', method_cfg=None, training=True, total_steps=None)` (keep `load_qlora_model` as a backward-compatible wrapper).
   - Accept an `allowed_param_substr` per method (`"lora_"` for QLoRA/LoRA/AdaLoRA/DoRA, `"ia3_"` for IA³, `"vera_lambda_"` for VeRA) in the trainable-parameter check on line 13.
4. **`src/qlora_bench/metrics.py` & `src/qlora_bench/train.py` & `src/qlora_bench/evaluate.py`**:
   - Pass `method` and `method_cfg` into `initial_metrics(...)` so `metrics.json` records the real `quantization` and `adapter` fields instead of the QLoRA defaults (`L106-123`).
   - Pass `method` to `load_peft_model(...)` inside `train.py` and `evaluate.py`.
5. **`src/qlora_bench/reporting.py`**:
   - Update `_generate_plots` and cross-method tables in `report.md` so multiple methods (`qlora`, `lora`, `ia3`, `adalora`, ...) plot distinct series/legends side by side in the combined `artifacts/reports/report.md` (`artifacts/reports/<method>/` already emits standalone per-method reports).
   - Add a multi-method plot/table test in `tests/test_reporting.py`.

---

## 2. Track 1 — Standard LoRA Owner (`feat/lora`)

**Your goal:** Run **non-quantized 16-bit LoRA** with the exact same LoRA rank/alpha/dropout/targets as QLoRA (`r=8`, `alpha=16`, `dropout=0.05`, `q/k/v/o_proj`) so we can measure the pure impact of 4-bit quantization (`LoRA` vs `QLoRA`).

### Exact Code Changes for LoRA
1. **`configs/benchmark.yaml`**: Add `lora:` method config:
   - `quantization: { bits: null, compute_dtype: float16 }`
   - `adapter: { rank: 8, alpha: 16, dropout: 0.05, target_modules: [q_proj, k_proj, v_proj, o_proj] }`
   - `optimizer: adamw_torch` (or `adamw_bnb_8bit` if needed for 3B T4 memory — document if changed)
2. **`src/qlora_bench/model.py`**:
   - When `quantization.bits` is `None` / `16`, do **not** create `BitsAndBytesConfig` and do **not** call `prepare_model_for_kbit_training` (that unnecessarily upcasts norms and `lm_head` to FP32).
   - Load with `AutoModelForCausalLM.from_pretrained(model_id, device_map='auto', torch_dtype=torch.float16)`.
   - When `training=True`, enable gradient checkpointing cleanly via:
     ```python
     model.enable_input_require_grads()
     model.gradient_checkpointing_enable()
     ```
   - Wrap with `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'], task_type='CAUSAL_LM', bias='none')`.
   - Trainable guard substring: `"lora_"`.
3. **`src/qlora_bench/train.py` & `src/qlora_bench/evaluate.py`**:
   - Ensure `train.py` uses the configured optimizer (line 140) and `evaluate.py` loads the 16-bit base model before `PeftModel.from_pretrained` (lines 54–57).
4. **`tests/test_trainable_parameters.py`**:
   - Add a unit test verifying 16-bit LoRA does **not** invoke `BitsAndBytesConfig` or `prepare_model_for_kbit_training`, while still rejecting non-`lora_` trainable weights.

### VRAM Watch-Out on Tesla T4 (15 GB)
- `Qwen2.5-1.5B` FP16 (~3 GB weights) will fit comfortably.
- `Qwen2.5-3B` FP16 (~6 GB weights + activations + Adam states) will be tight near 15 GB (3B QLoRA already reserved `13,854 MB`). Test `pilot-qwen25-3b-lora-s1` first; if 3B OOMs on T4, switch optimizer to `adamw_bnb_8bit` (keeping `micro_batch_size=1`, `gradient_accumulation_steps=16`) or use Colab L4 and record it in `deviations`.

### Run IDs & Commands for LoRA
- Pilots (`--max-steps 2`): `pilot-qwen25-15b-lora-s1`, `pilot-qwen25-3b-lora-s1`
- Full runs (`n=1,501` eval after): `qwen25-15b-lora-seed-1`, `qwen25-3b-lora-seed-1`

---

## 3. Track 2 — IA³ Owner (`feat/ia3`)

**Your goal:** Implement and benchmark **IA³** (Infused Adapter by Inhibiting and Amplifying Inner Activations), which has dramatically fewer trainable parameters (~0.01–0.03%) and near-zero adapter storage compared to LoRA/QLoRA.

### Exact Code Changes for IA³
1. **`configs/benchmark.yaml`**: Add `ia3:` method config:
   - **Team decision before running:** Decide whether IA³ runs in **16-bit (`bits: null`)** or **4-bit NF4 (`bits: 4`, Q-IA³)**, and use the **same precision** for both `1.5B` and `3B`. (If 3B FP16 OOMs on T4, 4-bit NF4 + IA³ fits both sizes easily on T4.)
   - Targets for Qwen2.5 (`Qwen2ForCausalLM` linear layers):
     ```yaml
     ia3:
       target_modules: [k_proj, v_proj, down_proj]
       feedforward_modules: [down_proj]
       learning_rate: 0.001  # Document in docs/methodology.md if raised from 2e-4 (standard IA3 LR is 1e-3 to 3e-3)
     ```
   - **PEFT rule:** Every module in `feedforward_modules` **must** also be listed in `target_modules`. Do **not** include `q_proj` or `o_proj` for standard IA³.
2. **`src/qlora_bench/model.py`**:
   - Import `IA3Config` from `peft`:
     ```python
     IA3Config(
         target_modules=cfg['target_modules'],
         feedforward_modules=cfg['feedforward_modules'],
         task_type='CAUSAL_LM',
     )
     ```
   - **Mandatory trainable guard update:** PEFT names IA³ weights `ia3_l` (not `lora_`). Change line 13 check to use `"ia3_"` for IA³, otherwise `load_peft_model` will raise `RuntimeError('Only LoRA adapter parameters may be trainable')`!
3. **`src/qlora_bench/metrics.py`**:
   - In `initial_metrics()`, set `rank: null`, `alpha: null`, `dropout: null` in `adapter` for IA³, and record `target_modules` and `feedforward_modules`.
4. **`tests/test_trainable_parameters.py`**:
   - Add a unit test mocking `IA3Config` with `ia3_l` trainable parameters and confirming non-`ia3_` trainable weights still fail.

### Run IDs & Commands for IA³
- Pilots (`--max-steps 2`): `pilot-qwen25-15b-ia3-s1`, `pilot-qwen25-3b-ia3-s1`
- Full runs (`n=1,501` eval after): `qwen25-15b-ia3-seed-1`, `qwen25-3b-ia3-seed-1`

---

## 4. Track 3 — AdaLoRA Owner (`feat/adalora`)

**Your goal:** Implement and benchmark **AdaLoRA** (Adaptive Low-Rank Adaptation), which starts from a higher initial rank (`init_r=12`) and dynamically reallocates/prunes rank down to a target budget (`target_r=8`) using SVD importance scores.

### Exact Code Changes for AdaLoRA
1. **`configs/benchmark.yaml`**: Add `adalora:` method config:
   - Precision: Use the existing QLoRA 4-bit NF4, double-quantized base with FP16 compute so the adaptation method is the controlled change.
   - Recommended AdaLoRA parameters (matched to `target_r=8`, `alpha=16`, `q/k/v/o_proj`):
     ```yaml
     adalora:
       init_r: 12
       target_r: 8
       beta1: 0.85
       beta2: 0.85
       tinit: 200
       tfinal: 1000
       deltaT: 10
       alpha: 16
       dropout: 0.05
       target_modules: [q_proj, k_proj, v_proj, o_proj]
     ```
2. **`src/qlora_bench/model.py`**:
   - Compute and pass `total_step` (with the current 12,009-example train split, effective batch 16, and 3 epochs = **`2,253` optimizer steps**) into `AdaLoraConfig`:
     ```python
     AdaLoraConfig(
         init_r=cfg['init_r'],
         target_r=cfg['target_r'],
         beta1=cfg['beta1'],
         beta2=cfg['beta2'],
         tinit=tinit,
         tfinal=tfinal,
         deltaT=delta_t,
         lora_alpha=cfg['alpha'],
         lora_dropout=cfg['dropout'],
         target_modules=cfg['target_modules'],
         total_step=total_steps,
         task_type='CAUSAL_LM',
     )
     ```
   - Always set AdaLoRA's `total_step` to the full planned benchmark run, including for a short smoke/pilot; a two-step pilot checks model/trainer/save/load wiring, not adaptive rank pruning.
   - Call `update_and_allocate(global_step)` from Trainer's `on_optimizer_step` callback. This hook runs after the optimizer update and before gradients are zeroed, as required by PEFT.
   - Save full-rank intermediate adapter tensors and AdaLoRA rank allocator importance/uncertainty plus mask state alongside each Trainer checkpoint; the final adapter export may use the pruned rank pattern. Do not resume from a checkpoint if this method state is missing.
   - Trainable parameter substring: `"lora_"` (`lora_A`, `lora_B`, `lora_E`; `ranknum` must remain non-trainable).
3. **`src/qlora_bench/train.py`** *(critical)*:
   - AdaLoRA **does not prune ranks automatically** inside Hugging Face `Trainer` unless you call `update_and_allocate` after each optimizer step! Add `on_step_end` to `Callback` (around line 162):
     ```python
     def on_step_end(self, args, state, control, model=None, **kwargs):
         if method == 'adalora' and model is not None:
             model.base_model.update_and_allocate(state.global_step)
     ```
4. **`src/qlora_bench/evaluate.py`** *(verify in pilot!)*:
   - Confirm `PeftModel.from_pretrained(model, adapter_path)` cleanly reloads the saved AdaLoRA checkpoint (`rank_pattern` in `adapter_config.json`) during your `pilot-qwen25-15b-adalora-s1` check before starting the full 5–7 hr run.
5. **`tests/test_trainable_parameters.py`**:
   - Add a unit test for `AdaLoraConfig` wiring, pilot `tinit`/`tfinal` clamping, and `"lora_"` trainable-parameter validation.

### Run IDs & Commands for AdaLoRA
- Pilots (`--max-steps 2`): `pilot-qwen25-15b-adalora-s1`, `pilot-qwen25-3b-adalora-s1`
- Full runs (`n=1,501` eval after): `qwen25-15b-adalora-seed-1`, `qwen25-3b-adalora-seed-1`

---

## 5. Track 4 — Optional 4th Method Owner (`feat/dora` or `feat/vera`)

If a 4th collaborator is benchmarking an additional PEFT method (so all 5 team members own one method each):

- **Option A — DoRA (`dora`)**:
  - Uses `LoraConfig(..., use_dora=True)` with `"lora_"` trainable parameters (`lora_A`, `lora_B`, `lora_magnitude_vector`).
  - Verify `use_dora=True` works cleanly with `peft==0.22.0` (and with `bitsandbytes` if quantized) in a `--max-steps 2` pilot; expect slightly slower throughput and higher VRAM than standard LoRA.
- **Option B — VeRA (`vera`)**:
  - Uses `peft.VeraConfig(r=256, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")` (shared frozen random projections + tiny trainable `vera_lambda_b` / `vera_lambda_d` scaling vectors).
  - Trainable guard substring in `model.py`: `"vera_lambda_"`. Record `null` for `lora_alpha` and document VeRA `r` in `metrics.json`.
- **Option C — Prompt Tuning / Prefix Tuning**:
  - Note: virtual tokens consume tokens from `max_sequence_length=512` and require verifying prompt-length slicing (`ids[0][inp['input_ids'].shape[1]:]`) in `evaluate.py`.

---

## 6. Standard Execution & PR Checklist (Every Member)

Run these steps for **your** method before opening a PR into `master`:

1. **Pull latest `master` and create your branch:**
   ```sh
   git checkout master && git pull origin master
   git checkout -b feat/<method>
   ```
2. **Run local unit tests:**
   ```sh
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
3. **Run 2-step GPU pilot + 5-example eval smoke on Colab (with Drive mounted):**
   ```sh
   python3 -m qlora_bench.cli train --method <method> --model Qwen/Qwen2.5-1.5B --seed 1 --run-id pilot-qwen25-15b-<method>-s1 --max-steps 2 --data-dir /content/drive/MyDrive/qlora-bench-artifacts/data --output-root /content/drive/MyDrive/qlora-bench-artifacts/runs
   python3 -m qlora_bench.cli evaluate --method <method> --model Qwen/Qwen2.5-1.5B --run-id pilot-qwen25-15b-<method>-s1 --adapter /content/drive/MyDrive/qlora-bench-artifacts/runs/<method>/pilot-qwen25-15b-<method>-s1/checkpoint --limit 5 --split-path /content/drive/MyDrive/qlora-bench-artifacts/data/split_manifest.json --output-root /content/drive/MyDrive/qlora-bench-artifacts/runs
   ```
   Verify loss decreases/logs cleanly, `eval_metrics.json` writes, and `validate-metrics` says `valid`.
4. **Run full 3-epoch training + full `n = 1,501` test evaluation** for both `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (save checkpoints to Google Drive; stop Colab VM when finished).
5. **Sync lightweight outputs locally** (`config.json`, `metrics.json`, `eval_metrics.json`, `train_log.jsonl`, `predictions.jsonl`, `artifact_manifest.json`) into `artifacts/runs/<method>/<run-id>/` (never commit `checkpoint/`, `trainer/`, or `eval_progress.jsonl`).
6. **Validate & regenerate reports:**
   ```sh
   PYTHONPATH=src python3 -m qlora_bench.cli validate-metrics artifacts/runs/<method>/qwen25-15b-<method>-seed-1/metrics.json
   PYTHONPATH=src python3 -m qlora_bench.cli validate-metrics artifacts/runs/<method>/qwen25-3b-<method>-seed-1/metrics.json
   PYTHONPATH=src python3 -m qlora_bench.cli report --method <method>   # updates artifacts/reports/<method>/
   PYTHONPATH=src python3 -m qlora_bench.cli report                     # updates registry + combined artifacts/reports/ + all per-method reports
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   git diff --check
   ```
7. **Update `docs/results.md`** with your method's verified rows from `artifacts/reports/<method>/report.md`, commit, push your branch, and open a PR into `master`.
