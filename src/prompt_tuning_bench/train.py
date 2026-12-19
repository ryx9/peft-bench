import json
import platform
import random
import time
from importlib import metadata as package_metadata
from pathlib import Path

from .metrics import atomic_json, initial_metrics, resolve_run_dir, utcnow, write_artifact_manifest
from .model import load_method_config, load_prompt_tuning_model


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


def run_train(model_id, seed, run_id, data_dir='artifacts/data', output_root='artifacts/runs', max_steps=None, resume=False, method='prompt_tuning'):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
    from .formatting import tokenize_example

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    method = (method or 'prompt_tuning').lower()
    if method != 'prompt_tuning':
        raise ValueError('Only the prompt_tuning method is supported')
    root = resolve_run_dir(output_root, run_id, method=method)
    if root.exists() and not resume:
        raise FileExistsError(f'Run directory exists; refusing overwrite: {root}')
    root.mkdir(parents=True, exist_ok=True)
    prior_seconds = 0.0
    if resume and (root / 'metrics.json').exists():
        m = json.loads((root / 'metrics.json').read_text())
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
    else:
        m = initial_metrics(run_id, model_id, seed, phase='pilot' if max_steps else 'benchmark', method=method)
        (root / 'config.json').write_text(json.dumps({'model_id': model_id, 'method': method, 'seed': seed, 'max_steps': max_steps,
                                                    'method_config': load_method_config()}, indent=2) + '\n')
    atomic_json(root / 'metrics.json', m)

    with (root / 'train_log.jsonl').open('a') as log:
        try:
            m['status'] = 'running'
            now = utcnow()
            m['timestamps']['started_at'] = m['timestamps'].get('started_at') or now
            m['training']['segment_started_at'] = now
            atomic_json(root / 'metrics.json', m)

            ds = load_dataset('databricks/databricks-dolly-15k', split='train')
            manifest = json.loads((Path(data_dir) / 'split_manifest.json').read_text())
            parts = manifest['split_indices']
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tokenizer.pad_token = tokenizer.eos_token

            raw_tokenized = {
                k: ds.select(v).map(lambda x: tokenize_example(x, tokenizer, 512), remove_columns=ds.column_names)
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

            model = load_prompt_tuning_model(model_id)
            trainable, total = model.parameter_counts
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

            method_cfg = load_method_config()
            lr = float(method_cfg['learning_rate'])
            optim = method_cfg['optimizer']
            gc_kwargs = {'use_reentrant': False}

            args = TrainingArguments(
                output_dir=str(root / 'trainer'),
                num_train_epochs=3,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=16,
                learning_rate=lr,
                logging_steps=10,
                save_strategy='steps',
                save_steps=100,
                save_total_limit=2,
                eval_strategy='epoch',
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs=gc_kwargs,
                fp16=True,
                optim=optim,
                report_to=[],
                max_steps=max_steps if max_steps else -1,
                seed=seed,
                remove_unused_columns=False,
            )

            segment_t0 = time.time()

            class Callback(TrainerCallback):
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

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=tokenized['train'],
                eval_dataset=tokenized['validation'],
                data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100),
                callbacks=[Callback()],
            )
            from transformers.trainer_utils import get_last_checkpoint
            resume_checkpoint = get_last_checkpoint(str(root / 'trainer')) if resume else None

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
                processed_tokens = total_train_tokens_epoch * args.num_train_epochs
            m['training']['tokens_per_second'] = processed_tokens / elapsed if elapsed > 0 else None

            m['training']['peak_vram_allocated_mb'] = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
            m['training']['peak_vram_reserved_mb'] = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None
            m['adapter']['adapter_size_mb'] = sum((ckpt_dir / n).stat().st_size for n in ('adapter_model.safetensors', 'adapter_config.json') if (ckpt_dir / n).exists()) / 2**20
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
