#!/usr/bin/env python3
"""Kaggle entry for the Prompt Tuning benchmark. Run from a notebook cell:

    !python scripts/kaggle_entry.py --step pilot --model Qwen/Qwen2.5-1.5B --run-tag 15b --gpu 0

Steps: install | pilot | train | evaluate | full (= train then evaluate)

Design notes
- Uses ONE GPU per job (CUDA_VISIBLE_DEVICES) so peak-VRAM / speed numbers stay comparable with the single-T4
  Colab runs. Kaggle has 2x T4: you can run the 1.5B job on --gpu 0 and the 3B job on --gpu 1 at the same time.
- Does NOT reinstall torch (Kaggle's CUDA build is kept). Installs the repo's other pinned packages only.
- Does not `pip install -e` the repo, so the repo may live in read-only /kaggle/input; it is put on PYTHONPATH.
- The split manifest shipped in the repo (artifacts/data/split_manifest.json) is used as-is: never regenerate it.
- Outputs go to --output-root (default /kaggle/working/artifacts/runs/<method>/<run-id>/). Kaggle keeps
  /kaggle/working only for the notebook's saved/committed version, so download it before the session ends.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PINNED = [
    'PyYAML==6.0.2', 'jsonschema==4.23.0', 'transformers==5.24.1', 'peft==0.22.0', 'datasets==5.0.1',
    'accelerate==1.16.0', 'bitsandbytes==0.50.2', 'bert-score==0.3.13', 'rouge-score==0.1.2', 'matplotlib==3.10.0',
]
SHORT = {'Qwen/Qwen2.5-1.5B': '15b', 'Qwen/Qwen2.5-3B': '3b'}


def run(cmd, env):
    print('+', ' '.join(map(str, cmd)), flush=True)
    subprocess.check_call(cmd, env=env, cwd=str(REPO))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--step', choices=['install', 'pilot', 'train', 'evaluate', 'full'], required=True)
    p.add_argument('--model', choices=list(SHORT), help='required except for --step install')
    p.add_argument('--method', default='prompt_tuning')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--gpu', default='0', help='single GPU index to use (keeps VRAM numbers comparable)')
    p.add_argument('--output-root', default='/kaggle/working/artifacts/runs')
    p.add_argument('--run-id', help='override the generated run id (full/train/evaluate only)')
    p.add_argument('--resume', action='store_true', help='resume an interrupted train from its last Trainer checkpoint')
    a = p.parse_args()

    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = a.gpu
    env['PYTHONPATH'] = str(REPO / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    env.setdefault('PYTHONUTF8', '1')
    env.setdefault('TOKENIZERS_PARALLELISM', 'false')

    if a.step == 'install':
        run([sys.executable, '-m', 'pip', 'install', '-q', *PINNED], env)
        run([sys.executable, '-c', 'import torch,peft,transformers;print(torch.__version__,peft.__version__,transformers.__version__,'
             'torch.cuda.is_available(),torch.cuda.device_count())'], env)
        return
    if not a.model:
        raise SystemExit('--model is required for this step')

    tag = SHORT[a.model]
    dashed = a.method.replace('_', '-')
    out_root = Path(a.output_root)
    split = REPO / 'artifacts' / 'data' / 'split_manifest.json'
    data_dir = split.parent
    if not split.exists():
        raise SystemExit(f'Missing {split}; the repo copy must be present (do not regenerate the split).')

    import torch  # noqa: F401  (fails early if the environment has no torch)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU unavailable: set the Kaggle notebook accelerator to GPU T4 x2 and enable Internet.')

    cli = [sys.executable, '-m', 'prompt_tuning_bench.cli']
    if a.step == 'pilot':
        rid = f'pilot-qwen25-{tag}-{dashed}-s{a.seed}'
        run(cli + ['train', '--method', a.method, '--model', a.model, '--seed', str(a.seed), '--run-id', rid,
                   '--max-steps', '2', '--data-dir', str(data_dir), '--output-root', str(out_root)], env)
        run(cli + ['evaluate', '--method', a.method, '--model', a.model, '--run-id', rid, '--limit', '5',
                   '--adapter', str(out_root / a.method / rid / 'checkpoint'), '--split-path', str(split),
                   '--output-root', str(out_root)], env)
        run(cli + ['validate-metrics', str(out_root / a.method / rid / 'metrics.json')], env)
        return

    rid = a.run_id or f'qwen25-{tag}-{dashed}-seed-{a.seed}'
    run_dir = out_root / a.method / rid
    if a.step in ('train', 'full'):
        cmd = cli + ['train', '--method', a.method, '--model', a.model, '--seed', str(a.seed), '--run-id', rid,
                     '--data-dir', str(data_dir), '--output-root', str(out_root)]
        if a.resume:
            cmd.append('--resume')
        run(cmd, env)
    if a.step in ('evaluate', 'full'):
        run(cli + ['evaluate', '--method', a.method, '--model', a.model, '--run-id', rid,
                   '--adapter', str(run_dir / 'checkpoint'), '--split-path', str(split),
                   '--output-root', str(out_root)], env)
        run(cli + ['validate-metrics', str(run_dir / 'metrics.json')], env)
    print(f'Done. Lightweight outputs to copy into the repo: {run_dir}', flush=True)


if __name__ == '__main__':
    main()
