import json
import math
import os
import platform
import random
import re
import tempfile
import time
from importlib import metadata as package_metadata
from pathlib import Path

from .metrics import atomic_json, initial_metrics, resolve_run_dir, utcnow, write_artifact_manifest
from .model import load_peft_model


def _resolve_model_revision(model, model_id):
    rev = getattr(getattr(model, 'config', None), '_commit_hash', None)
    if rev:
        return rev
    ref_path = Path.home() / '.cache' / 'huggingface' / 'hub' / f"models--{model_id.replace('/', '--')}" / 'refs' / 'main'
    if ref_path.exists():
        txt = ref_path.read_text().strip()
        if txt:
            return txt
    try:
        from huggingface_hub import model_info
        return model_info(model_id).sha
    except Exception:
        return None


def _adalora_allocator(model):
    tuner = getattr(model, 'base_model', None)
    allocator = getattr(tuner, 'rankallocator', None)
    if allocator is None:
        raise RuntimeError('AdaLoRA rank allocator is missing from the training model')
    return allocator


def _update_adalora_after_optimizer_step(model, global_step):
    tuner = getattr(model, 'base_model', None)
    update_and_allocate = getattr(tuner, 'update_and_allocate', None)
    if not callable(update_and_allocate):
        raise RuntimeError('AdaLoRA model does not expose update_and_allocate()')
    update_and_allocate(global_step)


def _latest_trainer_checkpoint(trainer_dir, method):
    trainer_dir = Path(trainer_dir)
    if not trainer_dir.is_dir():
        return None
    if method != 'adalora':
        from transformers.trainer_utils import get_last_checkpoint

        return get_last_checkpoint(str(trainer_dir))

    required = (
        'trainer_state.json',
        'optimizer.pt',
        'scheduler.pt',
        'rng_state.pth',
        'adalora_rank_allocator.pt',
    )
    checkpoints = []
    for path in trainer_dir.iterdir():
        match = re.fullmatch(r'checkpoint-(\d+)', path.name)
        if path.is_dir() and match:
            checkpoints.append((int(match.group(1)), path))
    for _, path in sorted(checkpoints, reverse=True):
        has_model = any((path / name).is_file() for name in (
            'adapter_model.safetensors',
            'adapter_model.bin',
            'model.safetensors',
            'pytorch_model.bin',
        ))
        if has_model and all((path / name).is_file() for name in required):
            return str(path)
    return None


def _save_adalora_allocator_state(model, checkpoint_dir):
    import torch

    allocator = _adalora_allocator(model)
    peft_config = getattr(model, 'peft_config', {}).get('default')
    if peft_config is None:
        raise RuntimeError('AdaLoRA adapter configuration is missing from the training model')
    state = {
        key: {name: tensor.detach().cpu() for name, tensor in getattr(allocator, key).items()}
        for key in ('ipt', 'exp_avg_ipt', 'exp_avg_unc')
    }
    state['rank_pattern'] = peft_config.rank_pattern
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix='adalora-rank-state-', suffix='.tmp', dir=checkpoint_dir)
    os.close(fd)
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, checkpoint_dir / 'adalora_rank_allocator.pt')
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _restore_adalora_allocator_state(model, state_path):
    import torch

    allocator = _adalora_allocator(model)
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or set(state) != {'ipt', 'exp_avg_ipt', 'exp_avg_unc', 'rank_pattern'}:
        raise RuntimeError(f'Invalid AdaLoRA allocator state in checkpoint: {state_path}')
    rank_pattern = state['rank_pattern']
    if rank_pattern is not None and not isinstance(rank_pattern, dict):
        raise RuntimeError(f'Invalid AdaLoRA rank pattern in checkpoint: {state_path}')
    peft_config = getattr(model, 'peft_config', {}).get('default')
    if peft_config is None:
        raise RuntimeError('AdaLoRA adapter configuration is missing from the training model')
    peft_config.rank_pattern = rank_pattern

    params = dict(model.named_parameters())
    for key in ('ipt', 'exp_avg_ipt', 'exp_avg_unc'):
        values = state[key]
        if not isinstance(values, dict):
            raise RuntimeError(f'Invalid AdaLoRA allocator field {key!r} in checkpoint: {state_path}')
        restored = {}
        for name, value in values.items():
            parameter = params.get(name)
            if parameter is None or not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                raise RuntimeError(f'Incompatible AdaLoRA allocator tensor {name!r} in checkpoint: {state_path}')
            restored[name] = value.to(device=parameter.device, dtype=parameter.dtype)
        setattr(allocator, key, restored)


def run_train(
    model_id,
    seed,
    run_id,
    data_dir='artifacts/data',
    output_root='artifacts/runs',
    max_steps=None,
    resume=False,
    method='qlora',
    config_path='configs/benchmark.yaml',
):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
    from .formatting import tokenize_example
    from .config import load_config

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    method = (method or 'qlora').lower()
    if method not in {'qlora', 'adalora'}:
        raise ValueError(f'Unsupported PEFT method: {method}')
    cfg = load_config(config_path)
    method_cfg = cfg.get(method)
    if method_cfg is None:
        raise ValueError(f'Method {method!r} is not configured in {config_path}')
    training_cfg = cfg['training']
    manifest_path = Path(data_dir) / 'split_manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f'Data split manifest not found: {manifest_path}; run prepare-data first.')
    manifest = json.loads(manifest_path.read_text())
    parts = manifest['split_indices']
    examples_per_update = training_cfg['micro_batch_size'] * training_cfg['gradient_accumulation_steps']
    planned_steps = math.ceil(len(parts['train']) / examples_per_update) * training_cfg['epochs']

    root = resolve_run_dir(output_root, run_id, method=method)
    metrics_path = root / 'metrics.json'
    trainer_dir = root / 'trainer'
    resume_checkpoint = _latest_trainer_checkpoint(trainer_dir, method)
    prior_seconds = 0.0
    if root.exists():
        if resume:
            if not metrics_path.exists():
                raise FileNotFoundError(f'Cannot resume without run metrics: {metrics_path}')
            if resume_checkpoint is None:
                raise FileNotFoundError(f'Cannot resume; no Trainer checkpoint found under {trainer_dir}')
            m = json.loads(metrics_path.read_text())
            if m['status'] == 'completed':
                raise FileExistsError(f'Completed run is immutable: {root}')
        elif metrics_path.exists() and json.loads(metrics_path.read_text())['status'] == 'pending' and resume_checkpoint is None:
            m = json.loads(metrics_path.read_text())
        else:
            raise FileExistsError(f'Run directory exists; refusing overwrite: {root}')
    else:
        if resume:
            raise FileNotFoundError(f'Cannot resume a run that does not exist: {root}')
        root.mkdir(parents=True)
        m = initial_metrics(
            run_id,
            model_id,
            seed,
            phase='pilot' if max_steps else 'benchmark',
            method=method,
            method_cfg=method_cfg,
            total_steps=planned_steps,
        )
        atomic_json(root / 'config.json', {
            'model_id': model_id,
            'method': method,
            'seed': seed,
            'max_steps': max_steps,
            'total_steps': planned_steps,
            'method_settings': method_cfg,
            'training_settings': training_cfg,
        })

    if resume:
        if m['status'] == 'completed':
            raise FileExistsError(f'Completed run is immutable: {root}')
        from datetime import datetime
        acc = m.get('training', {}).get('accumulated_seconds')
        if acc is not None:
            prior_seconds = float(acc)
        else:
            s_at = m.get('training', {}).get('segment_started_at') or m.get('timestamps', {}).get('started_at')
            u_at = m.get('timestamps', {}).get('last_updated_at')
            if s_at and u_at:
                prior_seconds = max(0.0, (datetime.fromisoformat(u_at) - datetime.fromisoformat(s_at)).total_seconds())
        m['training']['prior_segment_seconds'] = prior_seconds
        m['deviations'].append(f'Resumed from latest available Trainer checkpoint (prior_segment_seconds={prior_seconds:.1f}).')
    atomic_json(root / 'metrics.json', m)

    with (root / 'train_log.jsonl').open('a') as log:
        try:
            m['status'] = 'running'
            now = utcnow()
            m['timestamps']['started_at'] = m['timestamps'].get('started_at') or now
            m['training']['segment_started_at'] = now
            atomic_json(root / 'metrics.json', m)

            ds = load_dataset(cfg['dataset']['id'], split='train')
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.pad_token = tokenizer.eos_token

            raw_tokenized = {
                k: ds.select(v).map(
                    lambda x: tokenize_example(x, tokenizer, cfg['dataset']['max_sequence_length']),
                    remove_columns=ds.column_names,
                )
                for k, v in parts.items()
            }
            m['dataset']['tokenization_summary'] = {
                k: {
                    'examples': len(raw_tokenized[k]),
                    'truncated_examples': sum(1 for x in raw_tokenized[k]['truncated'] if x),
                    'total_input_tokens': sum(len(x) for x in raw_tokenized[k]['input_ids']),
                    'total_response_tokens': sum(int(x) for x in raw_tokenized[k]['response_tokens_retained']),
                }
                for k in ('train', 'validation')
            }
            tokenized = {
                k: raw_tokenized[k].remove_columns(['truncated', 'response_tokens_retained'])
                for k in ('train', 'validation', 'test')
            }

            model = load_peft_model(
                model_id,
                method=method,
                method_cfg=method_cfg,
                training=True,
                total_steps=planned_steps,
            )
            trainable, total = model.peft_parameter_counts
            m['adapter']['trainable_parameters'] = trainable
            m['adapter']['trainable_percentage'] = 100.0 * trainable / total
            m['model']['parameters'] = total
            m['model']['revision'] = _resolve_model_revision(model, model_id)
            m['environment'].update({
                'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'gpu_vram_mb': torch.cuda.get_device_properties(0).total_memory / 2**20 if torch.cuda.is_available() else None,
                'cuda_version': torch.version.cuda,
                'python_version': platform.python_version(),
                'torch_version': torch.__version__,
            })
            for package, key in [
                ('transformers', 'transformers_version'),
                ('peft', 'peft_version'),
                ('trl', 'trl_version'),
                ('bitsandbytes', 'bitsandbytes_version'),
            ]:
                try:
                    m['environment'][key] = package_metadata.version(package)
                except package_metadata.PackageNotFoundError:
                    m['environment'][key] = None
            m['dataset'].update({
                'revision': manifest.get('revision'),
                'split_manifest': manifest['sha256'],
                'train_examples': len(parts['train']),
                'validation_examples': len(parts['validation']),
                'test_examples': len(parts['test']),
            })

            args = TrainingArguments(
                output_dir=str(trainer_dir),
                num_train_epochs=training_cfg['epochs'],
                per_device_train_batch_size=training_cfg['micro_batch_size'],
                gradient_accumulation_steps=training_cfg['gradient_accumulation_steps'],
                learning_rate=training_cfg['learning_rate'],
                logging_steps=10,
                save_strategy='steps',
                save_steps=training_cfg['save_steps'],
                save_total_limit=training_cfg['save_total_limit'],
                eval_strategy='epoch',
                gradient_checkpointing=training_cfg['gradient_checkpointing'],
                fp16=True,
                optim=training_cfg['optimizer'],
                report_to=[],
                max_steps=max_steps if max_steps else -1,
                seed=seed,
                remove_unused_columns=False,
            )

            segment_t0 = time.time()

            class Callback(TrainerCallback):
                def __init__(self):
                    self.allocator_state_checked = False

                def on_step_begin(self, args, state, control, model=None, **kwargs):
                    if method != 'adalora' or self.allocator_state_checked:
                        return
                    self.allocator_state_checked = True
                    if state.global_step == 0:
                        return
                    state_path = Path(args.output_dir) / f'checkpoint-{state.global_step}' / 'adalora_rank_allocator.pt'
                    if not state_path.exists():
                        raise FileNotFoundError(
                            f'AdaLoRA allocator state is missing from the resume checkpoint: {state_path}'
                        )
                    _restore_adalora_allocator_state(model, state_path)

                def on_optimizer_step(self, args, state, control, model=None, **kwargs):
                    if method != 'adalora':
                        return
                    _update_adalora_after_optimizer_step(model, state.global_step + 1)

                def on_save(self, args, state, control, model=None, **kwargs):
                    if method == 'adalora':
                        checkpoint_dir = Path(args.output_dir) / f'checkpoint-{state.global_step}'
                        _save_adalora_allocator_state(model, checkpoint_dir)

                def on_log(self, args, state, control, logs=None, **kwargs):
                    item = {'step': state.global_step, 'time_utc': utcnow(), **(logs or {})}
                    log.write(json.dumps(item) + '\n')
                    log.flush()
                    if logs and 'loss' in logs:
                        m['training']['train_loss'].append({'step': state.global_step, 'loss': logs['loss']})
                    if logs and 'eval_loss' in logs:
                        m['training']['response_only_validation_loss'].append({'step': state.global_step, 'loss': logs['eval_loss']})
                    if logs and 'learning_rate' in logs:
                        m['training']['learning_rate_current'] = logs['learning_rate']
                    m['training']['accumulated_seconds'] = prior_seconds + (time.time() - segment_t0)
                    m['timestamps']['last_updated_at'] = utcnow()
                    atomic_json(root / 'metrics.json', m)

            trainer_class = Trainer
            if method == 'adalora':
                class AdaLoRATrainer(Trainer):
                    def _save_checkpoint(self, model, trial):
                        peft_config = self.model.peft_config['default']
                        rank_pattern = peft_config.rank_pattern
                        peft_config.rank_pattern = None
                        try:
                            super()._save_checkpoint(model, trial)
                        finally:
                            peft_config.rank_pattern = rank_pattern

                trainer_class = AdaLoRATrainer

            trainer = trainer_class(
                model=model,
                args=args,
                train_dataset=tokenized['train'],
                eval_dataset=tokenized['validation'],
                data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100),
                callbacks=[Callback()],
            )
            start = time.time()
            result = trainer.train(resume_from_checkpoint=resume_checkpoint)
            elapsed = prior_seconds + (time.time() - start)

            ckpt_dir = root / 'checkpoint'
            trainer.save_model(str(ckpt_dir))
            m['training']['accumulated_seconds'] = elapsed
            m['training']['training_time_seconds'] = elapsed
            m['training']['final_train_loss'] = result.training_loss
            m['training']['train_samples_per_second'] = result.metrics.get('train_samples_per_second')

            total_train_tokens_epoch = m['dataset']['tokenization_summary']['train']['total_input_tokens']
            if max_steps:
                avg_tokens = total_train_tokens_epoch / max(1, len(tokenized['train']))
                processed_tokens = avg_tokens * min(len(tokenized['train']), max_steps * args.per_device_train_batch_size * args.gradient_accumulation_steps)
            else:
                processed_tokens = total_train_tokens_epoch * training_cfg['epochs']
            m['training']['tokens_per_second'] = processed_tokens / elapsed if elapsed > 0 else None

            m['training']['peak_vram_allocated_mb'] = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
            m['training']['peak_vram_reserved_mb'] = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None
            m['adapter']['adapter_size_mb'] = sum(p.stat().st_size for p in ckpt_dir.rglob('*') if p.is_file()) / 2**20
            m['adapter']['checkpoint_path'] = str(ckpt_dir)
            m['adapter']['checkpoint_saved'] = ckpt_dir.exists()
            m['status'] = 'completed'
            m['timestamps']['completed_at'] = utcnow()
        except Exception as e:
            m['status'] = 'failed'
            m['errors'].append(f'{type(e).__name__}: {e}')
            raise
        finally:
            m['timestamps']['last_updated_at'] = utcnow()
            atomic_json(root / 'metrics.json', m)
            write_artifact_manifest(root)
    return root
