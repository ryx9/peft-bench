import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .metrics import atomic_json, initial_metrics, resolve_run_dir, upsert_registry_run


def main():
    p = argparse.ArgumentParser(prog='qlora-bench')
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('validate-config')
    c.add_argument('--config', default='configs/benchmark.yaml')

    d = sub.add_parser('prepare-data')
    d.add_argument('--output', default='artifacts/data')
    d.add_argument('--seed', type=int, default=2025)

    r = sub.add_parser('init-run')
    r.add_argument('--model', required=True)
    r.add_argument('--seed', required=True, type=int)
    r.add_argument('--run-id', required=True)
    r.add_argument('--method', default='qlora')
    r.add_argument('--output-root', default='artifacts/runs')
    r.add_argument('--registry-dir', default='artifacts/registry')

    t = sub.add_parser('train')
    t.add_argument('--model', required=True)
    t.add_argument('--seed', type=int, required=True)
    t.add_argument('--run-id', required=True)
    t.add_argument('--method', default='qlora')
    t.add_argument('--max-steps', type=int)
    t.add_argument('--data-dir', default='artifacts/data')
    t.add_argument('--output-root', default='artifacts/runs')
    t.add_argument('--config', default='configs/benchmark.yaml')
    t.add_argument('--resume', action='store_true')

    e = sub.add_parser('evaluate')
    e.add_argument('--model', required=True)
    e.add_argument('--run-id', required=True)
    e.add_argument('--method')
    e.add_argument('--adapter')
    e.add_argument('--limit', type=int)
    e.add_argument('--split-path', default='artifacts/data/split_manifest.json')
    e.add_argument('--output-root', default='artifacts/runs')
    e.add_argument('--config', default='configs/benchmark.yaml')

    s = sub.add_parser('score-predictions')
    s.add_argument('path')

    v = sub.add_parser('validate-metrics')
    v.add_argument('path')

    a = sub.add_parser('aggregate')
    a.add_argument('--runs', default='artifacts/runs')
    a.add_argument('--out', default='artifacts/registry')
    a.add_argument('--method')

    rep = sub.add_parser('report')
    rep.add_argument('--runs', default='artifacts/runs')
    rep.add_argument('--registry', default='artifacts/registry')
    rep.add_argument('--reports', default='artifacts/reports')
    rep.add_argument('--method')

    col = sub.add_parser('colab-check')
    col.add_argument('--submit', action='store_true')
    col.add_argument('--dry-run', action='store_true')

    args = p.parse_args()
    if args.cmd == 'validate-config':
        from .config import load_config
        cfg = load_config(args.config)
        print(json.dumps({
            'valid': True,
            'models': [m['id'] for m in cfg['models']],
            'seeds': cfg['seeds'],
            'methods': [name for name in ('qlora', 'adalora') if name in cfg],
        }, indent=2))
    elif args.cmd == 'prepare-data':
        from .data import prepare_data
        prepare_data(args.output, args.seed)
    elif args.cmd == 'init-run':
        method = args.method.lower()
        from .config import load_config
        cfg = load_config('configs/benchmark.yaml')
        if method not in cfg:
            raise SystemExit(f'Method {method!r} is not configured')
        training_cfg = cfg['training']
        split_path = Path('artifacts/data/split_manifest.json')
        total_steps = None
        if split_path.exists():
            parts = json.loads(split_path.read_text())['split_indices']
            examples_per_update = training_cfg['micro_batch_size'] * training_cfg['gradient_accumulation_steps']
            total_steps = (
                (len(parts['train']) + examples_per_update - 1) // examples_per_update
            ) * training_cfg['epochs']
        path = resolve_run_dir(args.output_root, args.run_id, method=method)
        if path.exists():
            raise SystemExit(f'Will not overwrite existing run: {path}')
        path.mkdir(parents=True)
        m = initial_metrics(
            args.run_id,
            args.model,
            args.seed,
            method=method,
            method_cfg=cfg[method],
            total_steps=total_steps,
        )
        atomic_json(path / 'metrics.json', m)
        atomic_json(path / 'config.json', {
            'model_id': args.model,
            'method': method,
            'seed': args.seed,
            'total_steps': total_steps,
            'method_settings': cfg[method],
            'training_settings': training_cfg,
        })
        (path / 'train_log.jsonl').touch()
        upsert_registry_run(
            Path(args.registry_dir) / 'runs.json',
            {
                'run_id': args.run_id,
                'method': method,
                'role': 'benchmark',
                'model': args.model,
                'seed': args.seed,
                'attempt': 1,
                'execution_id': None,
                'status': 'pending',
                'timestamps': m['timestamps'],
                'artifact_location': str(path),
            },
        )
        print(path)
    elif args.cmd == 'train':
        from .train import run_train
        run_train(
            args.model,
            args.seed,
            args.run_id,
            data_dir=args.data_dir,
            output_root=args.output_root,
            max_steps=args.max_steps,
            resume=args.resume,
            method=args.method,
            config_path=args.config,
        )
    elif args.cmd == 'evaluate':
        from .evaluate import evaluate
        print(
            json.dumps(
                evaluate(
                    args.model,
                    args.run_id,
                    args.adapter,
                    split_path=args.split_path,
                    output_root=args.output_root,
                    limit=args.limit,
                    method=args.method,
                    config_path=args.config,
                ),
                indent=2,
            )
        )
    elif args.cmd == 'score-predictions':
        from .evaluate import score_saved_predictions
        print(json.dumps(score_saved_predictions(args.path), indent=2))
    elif args.cmd == 'validate-metrics':
        from .reporting import validate_metrics
        validate_metrics(json.loads(Path(args.path).read_text()))
        print('valid')
    elif args.cmd == 'aggregate':
        from .reporting import aggregate
        aggregate(args.runs, args.out, method=args.method)
    elif args.cmd == 'report':
        from .reporting import build_report
        build_report(runs_dir=args.runs, registry_dir=args.registry, reports_dir=args.reports, method=args.method)
    elif args.cmd == 'colab-check':
        exe = shutil.which('colab')
        if not exe:
            raise SystemExit('Colab CLI not found; install it following its upstream instructions.')
        print(subprocess.run([exe, 'version'], capture_output=True, text=True).stdout.strip())
        print('Workflow: colab run --gpu T4 scripts/colab_entry.py --mode smoke --model MODEL --seed SEED --run-id ID')
        if args.submit and not args.dry_run:
            raise SystemExit(
                'Submission is intentionally gated: authenticate with `colab sessions`, configure persistent storage, then review an explicit job command. No jobs were submitted.'
            )
        if args.dry_run:
            print('Dry run: no remote execution or paid resource request made.')
        if args.submit:
            print('Submission requested in dry-run mode; no execution occurred.')


if __name__ == '__main__':
    main()
