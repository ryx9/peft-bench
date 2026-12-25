"""Deterministic 80/10/10 split preparation for Databricks Dolly-15k."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .metrics import atomic_json, utcnow


def split_indices(n: int, seed: int = 2025, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> dict[str, list[int]]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_train = round(n * fractions[0])
    n_val = round(n * fractions[1])
    return {"train": idx[:n_train], "validation": idx[n_train:n_train + n_val], "test": idx[n_train + n_val:]}


def prepare_data(output_dir: str | Path = "artifacts/data", seed: int = 2025, dataset_id: str = "databricks/databricks-dolly-15k") -> dict:
    from datasets import load_dataset

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_id, split="train")
    parts = split_indices(len(ds), seed)
    counts = {k: dict(Counter(ds.select(v)["category"])) for k, v in parts.items()}
    payload = {
        "schema_version": "1.0",
        "dataset_id": dataset_id,
        "license": "CC BY-SA 3.0",
        "revision": getattr(ds, "_fingerprint", None),
        "seed": seed,
        "total_examples": len(ds),
        "split_sizes": {k: len(v) for k, v in parts.items()},
        "category_counts": counts,
        "split_indices": parts,
        "generated_at": utcnow(),
    }
    raw = json.dumps(parts, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(raw).hexdigest()
    atomic_json(out / "split_manifest.json", payload)
    (out / "ATTRIBUTION.txt").write_text(
        f"Dataset: {dataset_id}\n"
        "License: Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)\n"
        "Derived outputs must preserve attribution and ShareAlike obligations.\n",
        encoding="utf-8",
    )
    return payload
