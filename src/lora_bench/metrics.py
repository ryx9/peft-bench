import json, os, platform, tempfile
from datetime import datetime, timezone
from importlib import metadata as md
from pathlib import Path


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False); f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def dir_mb(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 2**20


def env_facts():
    import torch
    cuda = torch.cuda.is_available()
    e = {"gpu_name": torch.cuda.get_device_name(0) if cuda else None,
         "gpu_vram_mb": torch.cuda.get_device_properties(0).total_memory / 2**20 if cuda else None,
         "gpu_count_visible": torch.cuda.device_count(),
         "cuda_version": torch.version.cuda,
         "python_version": platform.python_version(),
         "torch_version": torch.__version__}
    for pkg, key in [("transformers", "transformers_version"), ("peft", "peft_version"),
                     ("datasets", "datasets_version"), ("bitsandbytes", "bitsandbytes_version"),
                     ("bert_score", "bertscore_version"), ("accelerate", "accelerate_version")]:
        try:
            e[key] = md.version(pkg)
        except Exception:
            e[key] = None
    return e


def initial_metrics(cfg, run_id, phase, optimizer, split_sha, deviations):
    now = utcnow()
    return {
        "schema_version": "1.0", "run_id": run_id, "method": cfg.method,
        "phase": phase, "status": "pending",
        "model": {"id": cfg.model_id, "revision": None, "parameters": None},
        "dataset": {"id": cfg.dataset_id, "revision": None, "split_manifest": split_sha,
                    "train_examples": 12009, "validation_examples": 1501, "test_examples": 1501},
        "seed": cfg.seed,
        "quantization": {"method": "none (lora fp16)", "bits": 16, "quant_type": None,
                         "double_quant": False, "compute_dtype": "float16"},
        "adapter": {"rank": cfg.rank, "alpha": cfg.alpha, "dropout": cfg.dropout,
                    "target_modules": list(cfg.targets), "trainable_parameters": None,
                    "trainable_percentage": None, "adapter_size_mb": None,
                    "checkpoint_path": None, "checkpoint_saved": False},
        "training": {"epochs": cfg.epochs, "max_sequence_length": cfg.max_len,
                     "micro_batch_size": cfg.micro_bs, "gradient_accumulation_steps": cfg.grad_accum,
                     "effective_batch_size": cfg.micro_bs * cfg.grad_accum,
                     "eval_batch_size": cfg.eval_bs, "optimizer": optimizer, "learning_rate": cfg.lr,
                     "training_time_seconds": None, "tokens_per_second": None,
                     "peak_vram_allocated_mb": None, "peak_vram_reserved_mb": None,
                     "train_loss": [], "response_only_validation_loss": []},
        "evaluation": {k: None for k in ["bertscore_precision", "bertscore_recall", "bertscore_f1",
                                         "rouge1", "rouge2", "rougeL", "response_only_loss", "perplexity"]},
        "inference": {"latency_ms": None, "time_to_first_token_ms": None, "tokens_per_second": None,
                      "batch_size": None, "generation_config": None},
        "environment": env_facts(),
        "timestamps": {"created_at": now, "started_at": None, "last_updated_at": now, "completed_at": None},
        "warnings": [], "errors": [], "deviations": list(deviations),
    }
