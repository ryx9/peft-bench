import hashlib, json, random, urllib.request
from pathlib import Path
from .metrics import atomic_json


def http_text(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def split_indices(size, seed=2025):
    order = list(range(size)); random.Random(seed).shuffle(order)
    n_tr, n_va = round(size * 0.8), round(size * 0.1)
    return {"train": order[:n_tr], "validation": order[n_tr:n_tr + n_va], "test": order[n_tr + n_va:]}


def split_hash(ids):
    raw = json.dumps({k: [int(i) for i in v] for k, v in ids.items()},
                     sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def load_splits(cfg, data_dir):
    from datasets import load_dataset
    ds = load_dataset(cfg.dataset_id, split="train")
    data_dir = Path(data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    mp = data_dir / "split_manifest.json"
    if mp.exists():
        manifest = json.loads(mp.read_text())
    else:
        try:
            manifest = json.loads(http_text(cfg.reference_raw + "/artifacts/data/split_manifest.json"))
            print("split manifest: downloaded from reference repo")
        except Exception:
            manifest = {"dataset_id": cfg.dataset_id, "split_seed": cfg.split_seed,
                        "revision": getattr(ds, "_fingerprint", None),
                        "split_indices": split_indices(len(ds), cfg.split_seed)}
            print("split manifest: recomputed locally")
        atomic_json(mp, manifest)
    ids = {k: [int(i) for i in v] for k, v in manifest["split_indices"].items()}
    h = split_hash(ids)
    if h != cfg.split_sha256:
        raise ValueError(f"split hash mismatch: {h}")
    if (len(ids["train"]), len(ids["validation"]), len(ids["test"])) != (12009, 1501, 1501):
        raise ValueError("unexpected split sizes")
    manifest["sha256"] = h
    print("split ok:", {k: len(v) for k, v in ids.items()}, "| hash verified")
    return ds, ids, manifest
