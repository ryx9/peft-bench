"""Unified YAML configuration loader and validator for PEFT-Bench."""

from __future__ import annotations

from pathlib import Path
import yaml

from .methods import ALL_METHODS, normalize_method

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "benchmark.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load and validate the unified benchmark configuration."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if cfg.get("schema_version") != "1.0":
        raise ValueError(f"Unsupported schema_version: {cfg.get('schema_version')!r}")

    fractions = [round(float(x), 2) for x in cfg["dataset"]["fractions"]]
    if fractions != [0.8, 0.1, 0.1]:
        raise ValueError(f"Expected dataset fractions [0.8, 0.1, 0.1], got {fractions}")

    if not cfg.get("models") or not cfg.get("seeds"):
        raise ValueError("Config must specify non-empty 'models' and 'seeds'")
    if not set(cfg["seeds"]).issubset({1, 2, 3}):
        raise ValueError(f"Configured seeds must be a subset of {{1, 2, 3}}, got {cfg['seeds']}")

    tr = cfg["training"]
    if tr["micro_batch_size"] * tr["gradient_accumulation_steps"] != tr["effective_batch_size"]:
        raise ValueError("micro_batch_size * gradient_accumulation_steps must equal effective_batch_size")

    methods_cfg = cfg.get("methods", {})
    missing_methods = [m for m in ALL_METHODS if m not in methods_cfg]
    if missing_methods:
        raise ValueError(f"Config is missing method sections: {', '.join(missing_methods)}")

    # Method-specific invariants
    if methods_cfg["lora"].get("bits") != 16:
        raise ValueError("LoRA config must use bits=16 (FP16 dense base)")
    for q_method in ("qlora", "ia3", "adalora"):
        mc = methods_cfg[q_method]
        if mc.get("bits") != 4 or mc.get("quant_type") != "nf4":
            raise ValueError(f"{q_method} requires bits=4 and quant_type='nf4'")

    ia3 = methods_cfg["ia3"]
    if not ia3.get("feedforward_modules") or not set(ia3["feedforward_modules"]).issubset(ia3["target_modules"]):
        raise ValueError("IA3 feedforward_modules must be a non-empty subset of target_modules")

    adalora_required = (
        "init_r", "target_r", "beta1", "beta2", "tinit", "tfinal", "deltaT",
        "alpha", "dropout", "target_modules",
    )
    missing_ada = [k for k in adalora_required if k not in methods_cfg["adalora"]]
    if missing_ada:
        raise ValueError(f"AdaLoRA config missing keys: {', '.join(missing_ada)}")

    pt = methods_cfg["prompt_tuning"]
    if int(pt.get("num_virtual_tokens", 0)) <= 0:
        raise ValueError("Prompt Tuning requires num_virtual_tokens > 0")
    if pt.get("init") not in ("text", "random"):
        raise ValueError("Prompt Tuning init must be 'text' or 'random'")

    return cfg


def get_method_config(cfg: dict, method: str) -> dict:
    """Return the validated method block from a loaded benchmark config."""
    canonical = normalize_method(method)
    return dict(cfg["methods"][canonical])
