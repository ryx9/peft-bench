"""Schema-compliant metrics initialization, atomic JSON I/O, and artifact manifests."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .config import get_method_config, load_config
from .methods import format_method_label, normalize_method


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_artifact_manifest(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    entries = []
    important = [
        run_dir / "config.json",
        run_dir / "metrics.json",
        run_dir / "train_log.jsonl",
        run_dir / "eval_metrics.json",
        run_dir / "predictions.jsonl",
    ]
    ckpt_dir = run_dir / "checkpoint"
    if ckpt_dir.exists():
        important.extend(sorted(p for p in ckpt_dir.rglob("*") if p.is_file()))
    for p in important:
        if p.exists() and p.is_file():
            entries.append({
                "path": str(p.relative_to(run_dir)),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    manifest = {
        "schema_version": "1.0",
        "run_id": run_dir.name,
        "generated_at": utcnow(),
        "files": entries,
    }
    atomic_json(run_dir / "artifact_manifest.json", manifest)
    return manifest


def upsert_registry_run(registry_path: str | Path, entry: dict) -> None:
    path = Path(registry_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        runs = list(data.get("runs", []))
    else:
        runs = []
    idx = next((i for i, r in enumerate(runs) if r.get("run_id") == entry.get("run_id")), None)
    if idx is None:
        runs.append(entry)
    else:
        runs[idx] = entry
    atomic_json(path, {"schema_version": "1.0", "updated_at": utcnow(), "runs": runs})


def resolve_run_dir(output_root: str | Path, run_id: str, method: str = "qlora") -> Path:
    root = Path(output_root)
    if (root / run_id).exists():
        return root / run_id
    m = (method or "").lower()
    if m and root.name != m:
        return root / m / run_id
    return root / run_id


def _build_adapter_metadata(method: str, method_cfg: dict, total_steps: int | None = None) -> dict:
    base_fields = {
        "trainable_parameters": None,
        "trainable_percentage": None,
        "adapter_size_mb": None,
        "checkpoint_path": None,
        "checkpoint_saved": False,
    }
    if method in ("lora", "qlora"):
        return {
            "rank": method_cfg["rank"],
            "alpha": method_cfg["alpha"],
            "dropout": method_cfg["dropout"],
            "target_modules": list(method_cfg["target_modules"]),
            **base_fields,
        }
    if method == "ia3":
        return {
            "rank": None,
            "alpha": None,
            "dropout": None,
            "target_modules": list(method_cfg["target_modules"]),
            "feedforward_modules": list(method_cfg["feedforward_modules"]),
            **base_fields,
        }
    if method == "adalora":
        return {
            "init_r": method_cfg["init_r"],
            "target_r": method_cfg["target_r"],
            "beta1": method_cfg["beta1"],
            "beta2": method_cfg["beta2"],
            "tinit": method_cfg["tinit"],
            "tfinal": method_cfg["tfinal"],
            "deltaT": method_cfg["deltaT"],
            "total_step": total_steps,
            "alpha": method_cfg["alpha"],
            "dropout": method_cfg["dropout"],
            "target_modules": list(method_cfg["target_modules"]),
            **base_fields,
        }
    if method == "prompt_tuning":
        return {
            "num_virtual_tokens": int(method_cfg["num_virtual_tokens"]),
            "init": method_cfg.get("init", "text"),
            "init_text": method_cfg.get("init_text") if method_cfg.get("init", "text") == "text" else None,
            "target_modules": [],
            **base_fields,
        }
    return base_fields


def initial_metrics(
    run_id: str,
    model_id: str,
    seed: int,
    *,
    method: str = "qlora",
    split_manifest: str | None = None,
    phase: str = "benchmark",
    config_path: str | Path | None = None,
    cfg: dict | None = None,
    total_steps: int | None = None,
) -> dict:
    """Create a fresh schema-compliant metrics dictionary for any supported PEFT method."""
    now = utcnow()
    canonical = normalize_method(method)
    loaded_cfg = cfg if cfg is not None else load_config(config_path)
    method_cfg = get_method_config(loaded_cfg, canonical)
    training_cfg = loaded_cfg["training"]
    dataset_cfg = loaded_cfg["dataset"]

    bits = method_cfg.get("bits", 4)
    quant_type = method_cfg.get("quant_type") if bits == 4 else None
    double_quant = bool(method_cfg.get("double_quant", False)) if bits == 4 else False
    lr = float(method_cfg.get("learning_rate", training_cfg["learning_rate"]))
    optim = method_cfg.get("optimizer", training_cfg["optimizer"])

    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "method": canonical,
        "phase": phase,
        "status": "pending",
        "model": {"id": model_id, "revision": None, "parameters": None},
        "dataset": {
            "id": dataset_cfg["id"],
            "revision": None,
            "split_manifest": split_manifest,
            "train_examples": None,
            "validation_examples": None,
            "test_examples": None,
        },
        "seed": int(seed),
        "quantization": {
            "method": format_method_label(canonical) if bits == 4 else "none (LoRA fp16)",
            "bits": bits,
            "quant_type": quant_type,
            "double_quant": double_quant,
            "compute_dtype": method_cfg.get("compute_dtype", "float16"),
        },
        "adapter": _build_adapter_metadata(canonical, method_cfg, total_steps=total_steps),
        "training": {
            "epochs": int(training_cfg["epochs"]),
            "max_sequence_length": int(dataset_cfg["max_sequence_length"]),
            "micro_batch_size": int(training_cfg["micro_batch_size"]),
            "gradient_accumulation_steps": int(training_cfg["gradient_accumulation_steps"]),
            "effective_batch_size": int(training_cfg["effective_batch_size"]),
            "optimizer": optim,
            "learning_rate": lr,
            "training_time_seconds": None,
            "tokens_per_second": None,
            "peak_vram_allocated_mb": None,
            "peak_vram_reserved_mb": None,
            "train_loss": [],
            "response_only_validation_loss": [],
        },
        "evaluation": {
            "bertscore_precision": None,
            "bertscore_recall": None,
            "bertscore_f1": None,
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
            "response_only_loss": None,
            "perplexity": None,
        },
        "inference": {
            "latency_ms": None,
            "time_to_first_token_ms": None,
            "tokens_per_second": None,
            "batch_size": None,
            "generation_config": None,
        },
        "environment": {
            "gpu_name": None,
            "gpu_vram_mb": None,
            "cuda_version": None,
            "python_version": None,
            "torch_version": None,
            "transformers_version": None,
            "peft_version": None,
            "trl_version": None,
            "bitsandbytes_version": None,
        },
        "timestamps": {
            "created_at": now,
            "started_at": None,
            "last_updated_at": now,
            "completed_at": None,
        },
        "warnings": [],
        "errors": [],
        "deviations": [],
    }
