#!/usr/bin/env python3
"""Run AdaLoRA from a cloned checkout with persistent Colab artifacts."""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def _configure_huggingface_caches(artifact_dir):
    hub_cache = Path(
        os.environ.get('ADALORA_HF_HUB_CACHE', '/content/adalora-hf-cache')
    ).expanduser()
    dataset_cache = artifact_dir / 'hf-cache' / 'datasets'
    (hub_cache / 'hub').mkdir(parents=True, exist_ok=True)
    dataset_cache.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(hub_cache)
    os.environ['HF_HUB_CACHE'] = str(hub_cache / 'hub')
    os.environ['HF_DATASETS_CACHE'] = str(dataset_cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'train', 'evaluate'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--repo', default=os.environ.get('ADALORA_REPO_URL'))
    parser.add_argument('--artifact-dir', default=os.environ.get('ADALORA_ARTIFACT_DIR'))
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--adapter')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    if not args.artifact_dir:
        raise SystemExit('Set ADALORA_ARTIFACT_DIR to persistent storage; refusing ephemeral-only training.')

    artifact_dir = Path(args.artifact_dir).expanduser().resolve()
    if str(artifact_dir).startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
        raise SystemExit('Mount Google Drive before starting; the configured artifact path is not on mounted Drive.')
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _configure_huggingface_caches(artifact_dir)

    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / 'pyproject.toml').exists():
        if not args.repo:
            raise SystemExit('Run this script from a cloned repository or set ADALORA_REPO_URL.')
        repo_root = Path('/content/adalora-bench')
        if not repo_root.exists():
            subprocess.check_call(['git', 'clone', '--depth', '1', args.repo, str(repo_root)])
    os.chdir(repo_root)

    import torch

    env = {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_vram_mb': torch.cuda.get_device_properties(0).total_memory / 2**20 if torch.cuda.is_available() else None,
    }
    print(json.dumps(env, indent=2))
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU unavailable')

    data_dir = artifact_dir / 'data'
    runs_dir = artifact_dir / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)
    if not (data_dir / 'split_manifest.json').exists():
        subprocess.check_call([
            sys.executable, '-m', 'adalora_bench.cli', 'prepare-data', '--output', str(data_dir),
        ])

    from adalora_bench.config import load_config

    config_path = str(repo_root / 'configs' / 'benchmark.yaml')
    config = load_config(config_path)
    method_cfg = config['adalora']
    manifest = json.loads((data_dir / 'split_manifest.json').read_text())
    examples_per_update = config['training']['micro_batch_size'] * config['training']['gradient_accumulation_steps']
    total_steps = (
        (len(manifest['split_indices']['train']) + examples_per_update - 1) // examples_per_update
    ) * config['training']['epochs']
    if args.mode == 'smoke':
        subprocess.check_call([
            sys.executable, '-m', 'adalora_bench.cli', 'validate-config', '--config', config_path,
        ])
        from adalora_bench.model import load_adalora_model

        model = load_adalora_model(
            args.model,
            method_cfg=method_cfg,
            training=True,
            total_steps=total_steps,
        )
        print('AdaLoRA model load and adapter check succeeded')
        del model
    elif args.mode == 'train':
        cmd = [
            sys.executable, '-m', 'adalora_bench.cli', 'train',
            '--model', args.model,
            '--seed', str(args.seed),
            '--run-id', args.run_id,
            '--data-dir', str(data_dir),
            '--output-root', str(runs_dir),
            '--config', config_path,
        ]
        if args.max_steps is not None:
            cmd.extend(['--max-steps', str(args.max_steps)])

        run_dir = runs_dir / 'adalora' / args.run_id
        checkpoint_dir = run_dir / 'trainer'
        from adalora_bench.train import _latest_trainer_checkpoint

        latest_checkpoint = _latest_trainer_checkpoint(checkpoint_dir)
        if args.resume and latest_checkpoint is None:
            raise SystemExit(f'--resume was requested but no Trainer checkpoint exists under {checkpoint_dir}.')
        if latest_checkpoint:
            cmd.append('--resume')
            print(f'Resuming AdaLoRA from checkpoint: {latest_checkpoint}')
        elif run_dir.exists() and (run_dir / 'metrics.json').exists():
            existing_metrics = json.loads((run_dir / 'metrics.json').read_text())
            if existing_metrics.get('status') != 'pending':
                raise SystemExit(
                    f'Run exists but has no resumable Trainer checkpoint: {run_dir}. '
                    'Use a new run ID rather than silently restarting it.'
                )
        subprocess.check_call(cmd)
    elif args.mode == 'evaluate':
        cmd = [
            sys.executable, '-m', 'adalora_bench.cli', 'evaluate',
            '--model', args.model,
            '--run-id', args.run_id,
            '--split-path', str(data_dir / 'split_manifest.json'),
            '--output-root', str(runs_dir),
            '--config', config_path,
        ]
        adapter = args.adapter
        if adapter is None and not args.run_id.startswith('base'):
            adapter = str(runs_dir / 'adalora' / args.run_id / 'checkpoint')
        if adapter:
            if not Path(adapter).exists():
                raise SystemExit(f'Adapter checkpoint does not exist: {adapter}')
            cmd.extend(['--adapter', adapter])
        if args.limit is not None:
            cmd.extend(['--limit', str(args.limit)])
        subprocess.check_call(cmd)


if __name__ == '__main__':
    main()
