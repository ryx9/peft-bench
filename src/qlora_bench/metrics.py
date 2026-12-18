import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_artifact_manifest(run_dir):
    run_dir = Path(run_dir)
    entries = []
    important = [
        run_dir / 'config.json',
        run_dir / 'metrics.json',
        run_dir / 'train_log.jsonl',
        run_dir / 'eval_metrics.json',
        run_dir / 'predictions.jsonl',
    ]
    ckpt_dir = run_dir / 'checkpoint'
    if ckpt_dir.exists():
        important.extend(sorted(p for p in ckpt_dir.rglob('*') if p.is_file()))
    for p in important:
        if p.exists() and p.is_file():
            entries.append({
                'path': str(p.relative_to(run_dir)),
                'size_bytes': p.stat().st_size,
                'sha256': sha256_file(p),
            })
    manifest = {
        'schema_version': '1.0',
        'run_id': run_dir.name,
        'generated_at': utcnow(),
        'files': entries,
    }
    atomic_json(run_dir / 'artifact_manifest.json', manifest)
    return manifest


def upsert_registry_run(registry_path, entry):
    path = Path(registry_path)
    if path.exists():
        data = json.loads(path.read_text())
        runs = list(data.get('runs', []))
    else:
        runs = []
    idx = next((i for i, r in enumerate(runs) if r.get('run_id') == entry.get('run_id')), None)
    if idx is None:
        runs.append(entry)
    else:
        runs[idx] = entry
    atomic_json(path, {'schema_version': '1.0', 'updated_at': utcnow(), 'runs': runs})


def resolve_run_dir(output_root, run_id, method='qlora'):
    root = Path(output_root)
    if (root / run_id).exists():
        return root / run_id
    if method and root.name != method.lower():
        return root / method.lower() / run_id
    return root / run_id


def initial_metrics(
    run_id,
    model_id,
    seed,
    split_manifest=None,
    phase='benchmark',
    method='qlora',
    method_cfg=None,
    total_steps=None,
):
    now = utcnow()
    method = (method or 'qlora').lower()
    metrics = {
        'schema_version': '1.0',
        'run_id': run_id,
        'method': method,
        'phase': phase,
        'status': 'pending',
        'model': {'id': model_id, 'revision': None, 'parameters': None},
        'dataset': {
            'id': 'databricks/databricks-dolly-15k',
            'revision': None,
            'split_manifest': split_manifest,
            'train_examples': None,
            'validation_examples': None,
            'test_examples': None,
        },
        'seed': seed,
        'quantization': {
            'method': 'QLoRA',
            'bits': 4,
            'quant_type': 'nf4',
            'double_quant': True,
            'compute_dtype': 'float16',
        },
        'adapter': {
            'rank': 8,
            'alpha': 16,
            'dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            'trainable_parameters': None,
            'trainable_percentage': None,
            'adapter_size_mb': None,
            'checkpoint_path': None,
            'checkpoint_saved': False,
        },
        'training': {
            'epochs': 3,
            'max_sequence_length': 512,
            'micro_batch_size': 1,
            'gradient_accumulation_steps': 16,
            'effective_batch_size': 16,
            'optimizer': 'paged_adamw_8bit',
            'learning_rate': 0.0002,
            'training_time_seconds': None,
            'tokens_per_second': None,
            'peak_vram_allocated_mb': None,
            'peak_vram_reserved_mb': None,
            'train_loss': [],
            'response_only_validation_loss': [],
        },
        'evaluation': {
            'bertscore_precision': None,
            'bertscore_recall': None,
            'bertscore_f1': None,
            'rouge1': None,
            'rouge2': None,
            'rougeL': None,
            'response_only_loss': None,
            'perplexity': None,
        },
        'inference': {
            'latency_ms': None,
            'time_to_first_token_ms': None,
            'tokens_per_second': None,
            'batch_size': None,
            'generation_config': None,
        },
        'environment': {
            'gpu_name': None,
            'gpu_vram_mb': None,
            'cuda_version': None,
            'python_version': None,
            'torch_version': None,
            'transformers_version': None,
            'peft_version': None,
            'trl_version': None,
            'bitsandbytes_version': None,
        },
        'timestamps': {
            'created_at': now,
            'started_at': None,
            'last_updated_at': now,
            'completed_at': None,
        },
        'warnings': [],
        'errors': [],
        'deviations': [],
    }
    if method == 'adalora':
        metrics['quantization']['method'] = 'NF4'
    if method == 'adalora' and method_cfg:
        metrics['quantization'].update({
            'method': 'NF4',
            'bits': method_cfg['bits'],
            'quant_type': method_cfg['quant_type'],
            'double_quant': method_cfg['double_quant'],
            'compute_dtype': method_cfg['compute_dtype'],
        })
        metrics['adapter'].update({
            'rank': method_cfg['target_r'],
            'init_rank': method_cfg['init_r'],
            'target_rank': method_cfg['target_r'],
            'alpha': method_cfg['alpha'],
            'dropout': method_cfg['dropout'],
            'target_modules': method_cfg['target_modules'],
            'beta1': method_cfg['beta1'],
            'beta2': method_cfg['beta2'],
            'tinit': method_cfg['tinit'],
            'tfinal': method_cfg['tfinal'],
            'deltaT': method_cfg['deltaT'],
            'total_steps': total_steps,
        })
    return metrics
