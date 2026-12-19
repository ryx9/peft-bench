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


def resolve_run_dir(output_root, run_id, method='prompt_tuning'):
    root = Path(output_root)
    if (root / run_id).exists():
        return root / run_id
    if method and root.name != method.lower():
        return root / method.lower() / run_id
    return root / run_id


def _prompt_tuning_overrides(m, cfg):
    """Fill in the real prompt-tuning setup from the config block. Fields that do not apply stay null."""
    bits = cfg.get('bits')
    quantized = bits == 4
    m['quantization'] = {
        'method': 'NF4' if quantized else 'FP16',
        'bits': 4 if quantized else 16,
        'quant_type': 'nf4' if quantized else None,
        'double_quant': True if quantized else None,
        'compute_dtype': cfg.get('compute_dtype', 'float16'),
    }
    m['adapter'].update({
        'rank': None, 'alpha': None, 'dropout': None, 'target_modules': None,
        'num_virtual_tokens': int(cfg['num_virtual_tokens']),
        'prompt_init': cfg.get('init', 'text'),
        'prompt_init_text': cfg.get('init_text') if cfg.get('init', 'text') == 'text' else None,
    })
    m['training'].update({'optimizer': cfg['optimizer'], 'learning_rate': float(cfg['learning_rate'])})
    m['deviations'].append(
        f"Prompt Tuning prepends {int(cfg['num_virtual_tokens'])} virtual tokens in addition to the 512-token text budget "
        "(effective sequence length 512 + virtual tokens; text, labels and split are unchanged)."
    )
    m['deviations'].append(
        'Soft prompts need a much larger learning rate than adapter methods such as LoRA (2e-4); '
        'optimizer is adamw_torch because only the soft prompt is trained.'
    )
    return m


def initial_metrics(run_id, model_id, seed, split_manifest=None, phase='benchmark', method='prompt_tuning', method_cfg=None):
    if (method or 'prompt_tuning').lower() != 'prompt_tuning':
        raise ValueError('Only the prompt_tuning method is supported')
    if method_cfg is None:
        from .model import load_method_config
        method_cfg = load_method_config()
    return _prompt_tuning_overrides(_blank_record(run_id, model_id, seed, split_manifest, phase), method_cfg)


def _blank_record(run_id, model_id, seed, split_manifest=None, phase='benchmark'):
    now = utcnow()
    return {
        'schema_version': '1.0',
        'run_id': run_id,
        'method': 'prompt_tuning',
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
        'quantization': {'method': None, 'bits': None, 'quant_type': None, 'double_quant': None, 'compute_dtype': None},
        'adapter': {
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
            'optimizer': None,
            'learning_rate': None,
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
