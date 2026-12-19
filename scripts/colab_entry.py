#!/usr/bin/env python3
"""Self-contained Colab entry: install dependencies, verify GPU, then run a pilot/full run."""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['smoke', 'train', 'evaluate'], required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--run-id', required=True)
    p.add_argument('--method', default='prompt_tuning')
    p.add_argument('--repo', default=os.environ.get('PT_REPO_URL'))
    p.add_argument('--artifact-dir', default=os.environ.get('PT_ARTIFACT_DIR'))
    p.add_argument('--max-steps', type=int, default=2)
    p.add_argument('--adapter')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    if not a.repo:
        raise SystemExit('Set PT_REPO_URL to the repository containing this project.')
    if not a.artifact_dir:
        raise SystemExit('Set PT_ARTIFACT_DIR to persistent storage; refusing ephemeral-only training.')

    if not Path('/content/prompt-tuning-bench').exists():
        subprocess.check_call(['git', 'clone', '--depth', '1', a.repo, '/content/prompt-tuning-bench'])
    os.chdir('/content/prompt-tuning-bench')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-e', '.[train]'])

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

    data_dir = Path(a.artifact_dir) / 'data'
    runs_dir = Path(a.artifact_dir) / 'runs'
    if not (data_dir / 'split_manifest.json').exists():
        subprocess.check_call([sys.executable, '-m', 'prompt_tuning_bench.cli', 'prepare-data', '--output', str(data_dir)])

    if a.mode == 'smoke':
        subprocess.check_call([sys.executable, '-m', 'prompt_tuning_bench.cli', 'validate-config'])
        from prompt_tuning_bench.model import load_prompt_tuning_model
        model = load_prompt_tuning_model(a.model)
        print('Prompt tuning model load and soft-prompt check succeeded')
        del model
    elif a.mode == 'train':
        cmd = [
            sys.executable, '-m', 'prompt_tuning_bench.cli', 'train',
            '--model', a.model,
            '--seed', str(a.seed),
            '--run-id', a.run_id,
            '--method', a.method,
            '--data-dir', str(data_dir),
            '--output-root', str(runs_dir),
        ]
        if a.resume:
            cmd.append('--resume')
        subprocess.check_call(cmd)
    elif a.mode == 'evaluate':
        cmd = [
            sys.executable, '-m', 'prompt_tuning_bench.cli', 'evaluate',
            '--model', a.model,
            '--run-id', a.run_id,
            '--method', a.method,
            '--split-path', str(data_dir / 'split_manifest.json'),
            '--output-root', str(runs_dir),
        ]
        if a.adapter:
            cmd.extend(['--adapter', a.adapter])
        subprocess.check_call(cmd)


if __name__ == '__main__':
    main()
