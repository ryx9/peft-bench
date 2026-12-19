import hashlib, json
from pathlib import Path

def split_indices(size, seed=2025):
    import random
    order = list(range(size)); random.Random(seed).shuffle(order)
    n_train = round(size * .8); n_val = round(size * .1)
    return {'train': order[:n_train], 'validation': order[n_train:n_train+n_val], 'test': order[n_train+n_val:]}

def prepare_data(output='artifacts/data', seed=2025):
    from datasets import load_dataset
    ds = load_dataset('databricks/databricks-dolly-15k', split='train')
    required = {'instruction', 'context', 'response', 'category'}
    if not required.issubset(ds.column_names): raise ValueError(f'Missing Dolly fields: {required-set(ds.column_names)}')
    split = split_indices(len(ds), seed)
    ids = {k: [int(i) for i in v] for k,v in split.items()}
    raw = json.dumps(ids, sort_keys=True, separators=(',', ':')).encode()
    manifest = {'dataset_id':'databricks/databricks-dolly-15k', 'revision':getattr(ds, '_fingerprint', None), 'license':'CC BY-SA 3.0', 'split_seed':seed, 'split_indices':ids, 'sha256':hashlib.sha256(raw).hexdigest(), 'counts':{k:len(v) for k,v in ids.items()}, 'category_counts':{k: dict(__import__('collections').Counter(ds[int(i)]['category'] for i in v)) for k,v in ids.items()}}
    p=Path(output); p.mkdir(parents=True,exist_ok=True); (p/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (p/'ATTRIBUTION.txt').write_text('Dataset: databricks/databricks-dolly-15k, licensed CC BY-SA 3.0. See dataset card for attribution and share-alike requirements.\n')
    print(json.dumps({k:manifest[k] for k in ('counts','category_counts','sha256')},indent=2))
    return manifest
