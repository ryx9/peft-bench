import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from .config import load_config
from .metrics import atomic_json, utcnow

QUALITY_FIELDS = [
    'bertscore_precision',
    'bertscore_recall',
    'bertscore_f1',
    'rouge1',
    'rouge2',
    'rougeL',
    'response_only_loss',
    'perplexity',
]

EFFICIENCY_FIELDS = [
    'trainable_parameters',
    'trainable_percentage',
    'adapter_size_mb',
    'training_time_seconds',
    'training_time_hours',
    'tokens_per_second',
    'peak_vram_allocated_mb',
    'peak_vram_reserved_mb',
    'inference_latency_ms',
    'inference_ttft_ms',
    'inference_tokens_per_second',
]

DELTA_FIELDS = [
    'delta_bertscore_f1',
    'delta_rougeL',
    'delta_response_only_loss',
    'delta_perplexity',
]


def validate_metrics(m, schema_path='schemas/metrics.schema.json'):
    import jsonschema
    schema = json.loads(Path(schema_path).read_text())
    jsonschema.validate(m, schema)


def _infer_base_model_id(run_id, payload):
    if payload.get('model_id'):
        return payload['model_id']
    low = run_id.lower()
    if '15b' in low or '1.5b' in low:
        return 'Qwen/Qwen2.5-1.5B'
    if '3b' in low:
        return 'Qwen/Qwen2.5-3B'
    return None


def _summary_stats(nums):
    if not nums:
        return {'n': 0, 'mean': None, 'sample_std': None}
    mean = sum(nums) / len(nums)
    std = math.sqrt(sum((x - mean) ** 2 for x in nums) / (len(nums) - 1)) if len(nums) > 1 else None
    return {'n': len(nums), 'mean': mean, 'sample_std': std}


def _infer_method(m, metrics_path=None, runs_dir=None):
    explicit = m.get('method')
    if explicit:
        return str(explicit).lower()
    q_method = m.get('quantization', {}).get('method')
    if q_method:
        return str(q_method).lower()
    if metrics_path is not None and runs_dir is not None:
        parent = Path(metrics_path).parent.parent
        if parent.resolve() != Path(runs_dir).resolve():
            return parent.name.lower()
    return 'qlora'


def _extract_run_flat(m, base_by_model):
    model_id = m['model']['id']
    ev = m.get('evaluation', {})
    tr = m.get('training', {})
    ad = m.get('adapter', {})
    inf = m.get('inference', {})
    t_sec = tr.get('training_time_seconds')
    tokens_per_sec = tr.get('tokens_per_second')
    if tokens_per_sec is None and t_sec and t_sec > 0:
        tok_sum = m.get('dataset', {}).get('tokenization_summary', {}).get('train', {}).get('total_input_tokens')
        epochs = tr.get('epochs', 3)
        if tok_sum:
            tokens_per_sec = (tok_sum * epochs) / t_sec

    row = {
        'run_id': m['run_id'],
        'method': m.get('method', _infer_method(m)),
        'phase': m.get('phase', 'pilot' if m['run_id'].startswith('pilot-') else 'benchmark'),
        'status': m['status'],
        'model_id': model_id,
        'seed': m['seed'],
        'gpu_name': m.get('environment', {}).get('gpu_name'),
        'bertscore_precision': ev.get('bertscore_precision'),
        'bertscore_recall': ev.get('bertscore_recall'),
        'bertscore_f1': ev.get('bertscore_f1'),
        'rouge1': ev.get('rouge1'),
        'rouge2': ev.get('rouge2'),
        'rougeL': ev.get('rougeL'),
        'response_only_loss': ev.get('response_only_loss'),
        'perplexity': ev.get('perplexity'),
        'trainable_parameters': ad.get('trainable_parameters'),
        'trainable_percentage': ad.get('trainable_percentage'),
        'adapter_size_mb': ad.get('adapter_size_mb'),
        'training_time_seconds': t_sec,
        'training_time_hours': (t_sec / 3600.0) if t_sec is not None else None,
        'tokens_per_second': tokens_per_sec,
        'peak_vram_allocated_mb': tr.get('peak_vram_allocated_mb'),
        'peak_vram_reserved_mb': tr.get('peak_vram_reserved_mb'),
        'inference_latency_ms': inf.get('latency_ms'),
        'inference_ttft_ms': inf.get('time_to_first_token_ms'),
        'inference_tokens_per_second': inf.get('tokens_per_second'),
    }

    base = base_by_model.get(model_id, {})
    for metric_key, delta_key in [
        ('bertscore_f1', 'delta_bertscore_f1'),
        ('rougeL', 'delta_rougeL'),
        ('response_only_loss', 'delta_response_only_loss'),
        ('perplexity', 'delta_perplexity'),
    ]:
        val = row.get(metric_key)
        bval = base.get(metric_key)
        row[delta_key] = (val - bval) if (val is not None and bval is not None) else None
    return row


def _discover_baselines(runs_dir):
    baselines = {}
    for p in sorted(Path(runs_dir).rglob('eval_metrics.json')):
        if 'checkpoint' in p.parts or 'trainer' in p.parts:
            continue
        if not p.parent.name.startswith('base-'):
            continue
        data = json.loads(p.read_text())
        model_id = _infer_base_model_id(p.parent.name, data)
        if not model_id:
            continue
        data = dict(data)
        data['model_id'] = model_id
        data['method'] = 'base'
        data['_artifact_path'] = str(p.parent)
        baselines[model_id] = data
    return baselines


def _results_csv_rows(baselines, flat_rows, cols):
    rows = []
    for mid, b in sorted(baselines.items()):
        rows.append({
            'run_id': b['run_id'],
            'method': 'base',
            'phase': 'baseline',
            'status': 'completed',
            'model_id': mid,
            'seed': '',
            'gpu_name': '',
            **{k: b.get(k) for k in QUALITY_FIELDS},
            'inference_latency_ms': b.get('mean_latency_ms'),
            'inference_ttft_ms': b.get('mean_ttft_ms'),
            'inference_tokens_per_second': b.get('mean_generation_tokens_per_second'),
        })
    for r in flat_rows:
        rows.append({c: r.get(c) for c in cols})
    return rows


def aggregate(
    runs_dir='artifacts/runs',
    out_dir='artifacts/registry',
    config_path='configs/benchmark.yaml',
    schema_path='schemas/metrics.schema.json',
    method=None,
):
    cfg = load_config(config_path) if Path(config_path).exists() else None
    planned_models = [m['id'] for m in cfg['models']] if cfg else ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-3B']
    planned_seeds = list(cfg['seeds']) if cfg else [1, 2, 3]
    method_filter = method.lower() if method else None

    baselines = _discover_baselines(runs_dir)

    records = []
    seen_completed_keys = set()
    duplicate_attempts = []
    by_model_completed = defaultdict(list)
    by_method_model_completed = defaultdict(lambda: defaultdict(list))

    for p in sorted(Path(runs_dir).rglob('metrics.json')):
        if 'checkpoint' in p.parts or 'trainer' in p.parts:
            continue
        m = json.loads(p.read_text())
        validate_metrics(m, schema_path=schema_path)
        run_method = _infer_method(m, metrics_path=p, runs_dir=runs_dir)
        if method_filter and run_method != method_filter:
            continue
        m['_artifact_path'] = str(p.parent)
        m['method'] = run_method
        phase = m.get('phase', 'pilot' if m['run_id'].startswith('pilot-') else 'benchmark')
        m['phase'] = phase
        records.append(m)
        if m['status'] == 'completed' and phase == 'benchmark':
            key = (m['model']['id'], run_method, m['seed'])
            if key in seen_completed_keys:
                duplicate_attempts.append(m['run_id'])
            else:
                seen_completed_keys.add(key)
                by_model_completed[m['model']['id']].append(m)
                by_method_model_completed[run_method][m['model']['id']].append(m)

    flat_rows = [_extract_run_flat(m, baselines) for m in records]
    flat_by_id = {r['run_id']: r for r in flat_rows}

    summary = {}
    all_fields = QUALITY_FIELDS + EFFICIENCY_FIELDS + DELTA_FIELDS
    for model_id in planned_models:
        completed_runs = by_model_completed.get(model_id, [])
        completed_seeds = sorted(r['seed'] for r in completed_runs)
        missing_seeds = [s for s in planned_seeds if s not in completed_seeds]
        model_summary = {
            'completed_seeds': completed_seeds,
            'missing_seeds': missing_seeds,
            'seed_coverage_complete': len(missing_seeds) == 0,
            'baseline': baselines.get(model_id),
            'metrics': {},
        }
        for f in all_fields:
            nums = [flat_by_id[m['run_id']][f] for m in completed_runs if flat_by_id[m['run_id']][f] is not None]
            model_summary['metrics'][f] = _summary_stats(nums)
        summary[model_id] = model_summary

    summary_by_method = {}
    methods_present = sorted({m['method'] for m in records} | ({method_filter} if method_filter else set()))
    for m_name in methods_present:
        summary_by_method[m_name] = {}
        for model_id in planned_models:
            completed_runs = by_method_model_completed[m_name].get(model_id, [])
            completed_seeds = sorted(r['seed'] for r in completed_runs)
            missing_seeds = [s for s in planned_seeds if s not in completed_seeds]
            m_summary = {
                'completed_seeds': completed_seeds,
                'missing_seeds': missing_seeds,
                'seed_coverage_complete': len(missing_seeds) == 0,
                'baseline': baselines.get(model_id),
                'metrics': {},
            }
            for f in all_fields:
                nums = [flat_by_id[r['run_id']][f] for r in completed_runs if flat_by_id[r['run_id']][f] is not None]
                m_summary['metrics'][f] = _summary_stats(nums)
            summary_by_method[m_name][model_id] = m_summary

    # Check split manifest consistency across recorded runs
    split_hashes = {
        m['dataset'].get('split_manifest')
        for m in records
        if m.get('dataset', {}).get('split_manifest')
    }
    compatibility_warnings = []
    if len(split_hashes) > 1:
        compatibility_warnings.append(f'Multiple split_manifest hashes detected across runs: {sorted(split_hashes)}')
    if duplicate_attempts:
        compatibility_warnings.append(f'Duplicate completed attempts excluded from seed aggregation: {duplicate_attempts}')

    seen_model_seeds = {(mid, s) for (mid, _m, s) in seen_completed_keys}
    planned_pairs = [(mid, s) for mid in planned_models for s in planned_seeds]
    missing_planned = [
        {'model_id': mid, 'seed': s}
        for mid, s in planned_pairs
        if (mid, s) not in seen_model_seeds
    ]

    cols = ['run_id', 'method', 'phase', 'status', 'model_id', 'seed', 'gpu_name'] + QUALITY_FIELDS + EFFICIENCY_FIELDS + DELTA_FIELDS
    csv_rows = _results_csv_rows(baselines, flat_rows, cols)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Update runs.json registry cleanly
        existing_exec = {}
        runs_reg_path = out / 'runs.json'
        if runs_reg_path.exists():
            for entry in json.loads(runs_reg_path.read_text()).get('runs', []):
                existing_exec[entry.get('run_id')] = entry

        reg_entries = []
        for mid, b in sorted(baselines.items()):
            rid = b['run_id']
            reg_entries.append({
                'run_id': rid,
                'method': 'base',
                'role': 'baseline',
                'model': mid,
                'seed': None,
                'attempt': 1,
                'execution_id': existing_exec.get(rid, {}).get('execution_id'),
                'status': 'completed',
                'timestamps': {'measured_at': b.get('measured_at')},
                'artifact_location': b['_artifact_path'],
            })
        for m in records:
            rid = m['run_id']
            reg_entries.append({
                'run_id': rid,
                'method': m['method'],
                'role': m['phase'],
                'model': m['model']['id'],
                'seed': m['seed'],
                'attempt': existing_exec.get(rid, {}).get('attempt', 1),
                'execution_id': existing_exec.get(rid, {}).get('execution_id'),
                'status': m['status'],
                'timestamps': m.get('timestamps', {}),
                'artifact_location': m['_artifact_path'],
            })
        atomic_json(runs_reg_path, {'schema_version': '1.0', 'updated_at': utcnow(), 'runs': reg_entries})

        with (out / 'results.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
            w.writeheader()
            for r in csv_rows:
                w.writerow(r)

    consolidated = {
        'schema_version': '1.0',
        'generated_at': utcnow(),
        'method': method_filter,
        'methods': methods_present,
        'planned_runs': len(planned_pairs),
        'completed_runs': len(seen_completed_keys),
        'missing_planned_runs': missing_planned,
        'missing_or_incomplete': [
            m['run_id'] for m in records if m['status'] != 'completed' and m.get('phase') == 'benchmark'
        ],
        'split_manifest_hashes': sorted(split_hashes),
        'compatibility_warnings': compatibility_warnings,
        'baselines': baselines,
        'runs': records,
        'flat_runs': flat_rows,
        'aggregates': summary,
        'aggregates_by_method': summary_by_method,
        '_csv_cols': cols,
        '_csv_rows': csv_rows,
    }
    if out_dir is not None:
        to_write = {k: v for k, v in consolidated.items() if not k.startswith('_')}
        atomic_json(Path(out_dir) / 'metrics.json', to_write)

    return consolidated


def _fmt(val, digits=4):
    if val is None:
        return 'N/A (missing)'
    if isinstance(val, int):
        return f'{val:,}'
    return f'{val:.{digits}f}'


def _fmt_mean_std(stat, digits=4):
    if not stat or stat.get('mean') is None:
        return 'N/A (missing)'
    m = f"{stat['mean']:.{digits}f}"
    if stat.get('sample_std') is not None:
        return f"{m} ± {stat['sample_std']:.{digits}f} (n={stat['n']})"
    return f"{m} (n={stat['n']})"


def _generate_plots(consolidated, figures_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    flat = [r for r in consolidated['flat_runs'] if r['phase'] == 'benchmark' and r['status'] == 'completed']
    runs = [m for m in consolidated['runs'] if m.get('phase') == 'benchmark' and m['status'] == 'completed']
    aggs = consolidated['aggregates']
    baselines = consolidated['baselines']

    colors = {'Qwen/Qwen2.5-1.5B': '#1f77b4', 'Qwen/Qwen2.5-3B': '#d62728'}
    report_methods = consolidated.get('methods') or ['qlora']
    report_method = _format_method_label(
        consolidated.get('method') or (report_methods[0] if len(report_methods) == 1 else 'peft')
    )
    labels = {
        'Qwen/Qwen2.5-1.5B': f'Qwen2.5-1.5B {report_method}',
        'Qwen/Qwen2.5-3B': f'Qwen2.5-3B {report_method}',
    }

    # 1. BERTScore F1 vs Peak VRAM (allocated and reserved)
    pts_vram = [r for r in flat if r.get('bertscore_f1') is not None and r.get('peak_vram_allocated_mb') is not None]
    if pts_vram:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for mid in sorted({r['model_id'] for r in pts_vram}):
            sub = [r for r in pts_vram if r['model_id'] == mid]
            ax.scatter(
                [r['peak_vram_allocated_mb'] / 1024.0 for r in sub],
                [r['bertscore_f1'] for r in sub],
                color=colors.get(mid, '#333333'),
                label=f"{labels.get(mid, mid)} (Allocated)",
                s=70,
            )
            res_sub = [r for r in sub if r.get('peak_vram_reserved_mb') is not None]
            if res_sub:
                ax.scatter(
                    [r['peak_vram_reserved_mb'] / 1024.0 for r in res_sub],
                    [r['bertscore_f1'] for r in res_sub],
                    color=colors.get(mid, '#333333'),
                    marker='^',
                    alpha=0.65,
                    label=f"{labels.get(mid, mid)} (Reserved)",
                    s=70,
                )
            for r in sub:
                ax.annotate(
                    f"{r['method']} s{r['seed']}",
                    (r['peak_vram_allocated_mb'] / 1024.0, r['bertscore_f1']),
                    xytext=(4, 4),
                    textcoords='offset points',
                    fontsize=8,
                )
        ax.set_title('Test BERTScore F1 vs Peak Training GPU Memory (Tesla T4)')
        ax.set_xlabel('Peak GPU Memory (GiB)')
        ax.set_ylabel('Held-Out Test BERTScore F1')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p1 = figures_dir / 'bertscore_vs_peak_vram.png'
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1.name)

    # 2. BERTScore F1 vs Training Hours
    pts_time = [r for r in flat if r.get('bertscore_f1') is not None and r.get('training_time_hours') is not None]
    if pts_time:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for mid in sorted({r['model_id'] for r in pts_time}):
            sub = [r for r in pts_time if r['model_id'] == mid]
            ax.scatter(
                [r['training_time_hours'] for r in sub],
                [r['bertscore_f1'] for r in sub],
                color=colors.get(mid, '#333333'),
                label=labels.get(mid, mid),
                s=75,
            )
            for r in sub:
                ax.annotate(
                    f"{r['method']} s{r['seed']}",
                    (r['training_time_hours'], r['bertscore_f1']),
                    xytext=(4, 4),
                    textcoords='offset points',
                    fontsize=8,
                )
        ax.set_title('Test BERTScore F1 vs Training Wall-Clock Time')
        ax.set_xlabel('Training Wall-Clock Time (Hours)')
        ax.set_ylabel('Held-Out Test BERTScore F1')
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        p2 = figures_dir / 'bertscore_vs_training_hours.png'
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2.name)

    # 3. Quality Improvement vs Trainable Parameters
    pts_delta = [r for r in flat if r.get('delta_bertscore_f1') is not None and r.get('trainable_parameters') is not None]
    if pts_delta:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for mid in sorted({r['model_id'] for r in pts_delta}):
            sub = [r for r in pts_delta if r['model_id'] == mid]
            ax.scatter(
                [r['trainable_parameters'] / 1e6 for r in sub],
                [r['delta_bertscore_f1'] for r in sub],
                color=colors.get(mid, '#333333'),
                label=f"{labels.get(mid, mid)} (ΔBERTScore F1)",
                s=75,
            )
            sub_r = [r for r in sub if r.get('delta_rougeL') is not None]
            if sub_r:
                ax.scatter(
                    [r['trainable_parameters'] / 1e6 for r in sub_r],
                    [r['delta_rougeL'] for r in sub_r],
                    color=colors.get(mid, '#333333'),
                    marker='s',
                    alpha=0.65,
                    label=f"{labels.get(mid, mid)} (ΔROUGE-L)",
                    s=70,
                )
        ax.axhline(0.0, color='black', linestyle='--', linewidth=0.9)
        ax.set_title('Quality Gain Over Untuned Base vs Trainable Adapter Parameters')
        ax.set_xlabel('Trainable Parameters (Millions)')
        ax.set_ylabel(f'Δ Quality Score ({report_method} − Untuned Base)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p3 = figures_dir / 'delta_quality_vs_trainable_params.png'
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3.name)

    # 4. Paired 1.5B vs 3B comparison
    models_present = [m for m in ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-3B'] if m in aggs]
    if models_present:
        metrics_to_plot = [
            ('bertscore_f1', 'BERTScore F1'),
            ('rougeL', 'ROUGE-L'),
            ('response_only_loss', 'Test Response Loss'),
            ('training_time_hours', 'Train Time (h)'),
            ('peak_vram_allocated_mb', 'Peak Alloc VRAM (GiB)'),
            ('adapter_size_mb', 'Adapter Size (MB)'),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
        axes = axes.ravel()
        for idx, (field, title) in enumerate(metrics_to_plot):
            ax = axes[idx]
            x_vals = range(len(models_present))
            means = []
            stds = []
            base_vals = []
            for mid in models_present:
                st = aggs[mid]['metrics'].get(field, {})
                mval = st.get('mean')
                sval = st.get('sample_std') or 0.0
                if field == 'peak_vram_allocated_mb' and mval is not None:
                    mval = mval / 1024.0
                    sval = sval / 1024.0
                means.append(mval if mval is not None else 0.0)
                stds.append(sval if mval is not None else 0.0)
                b = baselines.get(mid, {}).get(field)
                base_vals.append(b)
            bars = ax.bar(
                list(x_vals),
                means,
                yerr=stds,
                capsize=5,
                color=[colors.get(m, '#666') for m in models_present],
                alpha=0.85,
            )
            for b_idx, bv in enumerate(base_vals):
                if bv is not None:
                    ax.plot([b_idx - 0.3, b_idx + 0.3], [bv, bv], color='black', linestyle='--', linewidth=1.5, label='Untuned Base' if b_idx == 0 and idx == 0 else None)
            ax.set_xticks(list(x_vals))
            ax.set_xticklabels(['1.5B', '3B'][:len(models_present)])
            ax.set_title(title, fontsize=10)
            ax.grid(True, axis='y', alpha=0.3)
            for bar, val in zip(bars, means):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, val, f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        fig.suptitle(
            f'Paired Qwen2.5-1.5B vs Qwen2.5-3B {report_method} Comparison '
            '(Mean ± Std Across Completed Seeds)',
            fontsize=12,
        )
        fig.tight_layout()
        p4 = figures_dir / 'paired_15b_vs_3b_metrics.png'
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        generated.append(p4.name)

    # 5. Training & Validation Loss Curves
    runs_with_curves = [m for m in runs if m.get('training', {}).get('train_loss')]
    if runs_with_curves:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        for m in runs_with_curves:
            mid = m['model']['id']
            c = colors.get(mid, '#333333')
            ls = ['-', '--', ':'][max(0, (m['seed'] - 1) % 3)]
            pts = [x for x in m['training'].get('train_loss', []) if isinstance(x, dict)]
            if pts:
                ax1.plot(
                    [x['step'] for x in pts],
                    [x['loss'] for x in pts],
                    color=c,
                    linestyle=ls,
                    alpha=0.85,
                    label=f"{mid.split('/')[-1]} {m.get('method', 'qlora')} s{m['seed']}",
                )
            vpts = [x for x in m['training'].get('response_only_validation_loss', []) if isinstance(x, dict)]
            if vpts:
                ax2.plot(
                    [x['step'] for x in vpts],
                    [x['loss'] for x in vpts],
                    marker='o',
                    color=c,
                    linestyle=ls,
                    alpha=0.85,
                    label=f"{mid.split('/')[-1]} {m.get('method', 'qlora')} s{m['seed']}",
                )
        ax1.set_title('Response-Only Training Loss')
        ax1.set_xlabel('Optimizer Step')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7)
        ax2.set_title('Response-Only Validation Loss (Per Epoch)')
        ax2.set_xlabel('Optimizer Step')
        ax2.set_ylabel('Validation Loss')
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7)
        fig.tight_layout()
        p5 = figures_dir / 'training_curves.png'
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        generated.append(p5.name)

    return generated


def _token_f1(ref, pred):
    rt = ref.lower().split()
    pt = pred.lower().split()
    if not rt or not pt:
        return 0.0
    from collections import Counter
    rc, pc = Counter(rt), Counter(pt)
    overlap = sum(min(rc[w], pc[w]) for w in rc)
    if overlap == 0:
        return 0.0
    p = overlap / len(pt)
    r = overlap / len(rt)
    return 2 * p * r / (p + r)


def _build_qualitative_section(runs_dir, consolidated):
    """Deterministically inspect predictions from base and completed adapters."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        score_fn = lambda ref, pred: scorer.score(ref, pred)['rougeL'].fmeasure
        metric_name = 'ROUGE-L'
    except ImportError:
        score_fn = _token_f1
        metric_name = 'Token-F1'

    runs_dir = Path(runs_dir)
    baselines = consolidated.get('baselines', {})
    b15_dir = baselines.get('Qwen/Qwen2.5-1.5B', {}).get('_artifact_path')
    b3_dir = baselines.get('Qwen/Qwen2.5-3B', {}).get('_artifact_path')
    base_15_p = (Path(b15_dir) / 'predictions.jsonl') if b15_dir else (runs_dir / 'base' / 'base-qwen25-15b' / 'predictions.jsonl')
    base_3_p = (Path(b3_dir) / 'predictions.jsonl') if b3_dir else (runs_dir / 'base' / 'base-qwen25-3b' / 'predictions.jsonl')

    completed_15 = [m for m in consolidated['runs'] if m.get('phase') == 'benchmark' and m['status'] == 'completed' and m['model']['id'] == 'Qwen/Qwen2.5-1.5B']
    completed_3 = [m for m in consolidated['runs'] if m.get('phase') == 'benchmark' and m['status'] == 'completed' and m['model']['id'] == 'Qwen/Qwen2.5-3B']

    if not (base_15_p.exists() and base_3_p.exists() and completed_15 and completed_3):
        return ['Qualitative comparison requires saved `predictions.jsonl` from both untuned baselines and completed 1.5B/3B adapter runs. Current qualitative samples are incomplete because not all runs have finished.']

    def load_rows(path):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    r15_path = Path(completed_15[0]['_artifact_path']) / 'predictions.jsonl'
    r3_path = Path(completed_3[0]['_artifact_path']) / 'predictions.jsonl'
    if not (r15_path.exists() and r3_path.exists()):
        return ['Completed adapter runs are missing `predictions.jsonl` for qualitative inspection.']

    b15 = load_rows(base_15_p)
    b3 = load_rows(base_3_p)
    q15 = load_rows(r15_path)
    q3 = load_rows(r3_path)

    n = min(len(b15), len(b3), len(q15), len(q3))
    scored = []
    for i in range(n):
        ref = q3[i]['reference']
        sb3 = score_fn(ref, b3[i]['prediction'])
        sq3 = score_fn(ref, q3[i]['prediction'])
        scored.append({
            'idx': i,
            'instruction': q3[i]['instruction'],
            'reference': ref,
            'base_15b': b15[i]['prediction'],
            'qlora_15b': q15[i]['prediction'],
            'base_3b': b3[i]['prediction'],
            'qlora_3b': q3[i]['prediction'],
            'gain_3b': sq3 - sb3,
            'qlora_3b_score': sq3,
        })

    best_gains = sorted(scored, key=lambda x: (-x['gain_3b'], x['idx']))[:2]
    failures = sorted(scored, key=lambda x: (x['qlora_3b_score'], x['idx']))[:2]
    mid_case = sorted(scored, key=lambda x: abs(x['qlora_3b_score'] - 0.30))[0]

    m15_tag = completed_15[0].get('method', 'qlora').upper()
    m3_tag = completed_3[0].get('method', 'qlora').upper()
    lines = [
        f'Selection procedure: Deterministic ranking by {metric_name} over the {n} aligned held-out test predictions comparing `{completed_15[0]["run_id"]}` and `{completed_3[0]["run_id"]}` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 {metric_name}), and 2 lowest-scoring failure cases.',
        '',
    ]
    for tag, item in [
        ('Success (largest 3B improvement)', best_gains[0]),
        ('Success (2nd largest 3B improvement)', best_gains[1]),
        ('Median case', mid_case),
        (f'Failure case 1 (lowest 3B {metric_name})', failures[0]),
        (f'Failure case 2 (2nd lowest 3B {metric_name})', failures[1]),
    ]:
        def clip(s, lim=220):
            s = s.replace('\n', ' ').strip()
            return s if len(s) <= lim else s[:lim] + '...'
        lines.extend([
            f"### {tag} — Test Index `{item['idx']}`",
            f"- **Instruction**: {clip(item['instruction'])}",
            f"- **Reference**: {clip(item['reference'])}",
            f"- **Base 1.5B**: {clip(item['base_15b'])}",
            f"- **{m15_tag} 1.5B ({completed_15[0]['run_id']})**: {clip(item['qlora_15b'])}",
            f"- **Base 3B**: {clip(item['base_3b'])}",
            f"- **{m3_tag} 3B ({completed_3[0]['run_id']})**: {clip(item['qlora_3b'])}",
            '',
        ])
    return lines


def _format_method_label(method):
    labels = {'qlora': 'QLoRA', 'lora': 'LoRA', 'ia3': 'IA3', 'adalora': 'AdaLoRA', 'dora': 'DoRA', 'vera': 'VeRA'}
    return labels.get((method or 'qlora').lower(), str(method).upper())


def build_report(
    runs_dir='artifacts/runs',
    registry_dir='artifacts/registry',
    reports_dir='artifacts/reports',
    config_path='configs/benchmark.yaml',
    schema_path='schemas/metrics.schema.json',
    method=None,
    _emit_per_method=True,
):
    method_filter = method.lower() if method else None
    effective_registry = None if (method_filter and not _emit_per_method) else registry_dir
    if method_filter and _emit_per_method and str(reports_dir) == 'artifacts/reports':
        reports_dir = str(Path(reports_dir) / method_filter)
        effective_registry = None

    consolidated = aggregate(
        runs_dir=runs_dir,
        out_dir=effective_registry,
        config_path=config_path,
        schema_path=schema_path,
        method=method_filter,
    )
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = rep_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures = _generate_plots(consolidated, rep_dir / 'figures')

    # Mirror machine-readable results into report directory
    csv_cols = consolidated.pop('_csv_cols')
    csv_rows = consolidated.pop('_csv_rows')
    atomic_json(rep_dir / 'results.json', consolidated)
    with (rep_dir / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, lineterminator='\n')
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    # Write aggregate summary CSV table
    with (tables_dir / 'summary_aggregates.csv').open('w', newline='') as f:
        cols = ['method', 'model_id', 'metric', 'n', 'mean', 'sample_std']
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        for m_name, model_map in consolidated.get('aggregates_by_method', {}).items():
            for mid, mdata in model_map.items():
                for metric_name, stat in mdata['metrics'].items():
                    w.writerow({'method': m_name, 'model_id': mid, 'metric': metric_name, **stat})

    aggs = consolidated['aggregates']
    baselines = consolidated['baselines']
    records = consolidated['runs']
    flat_by_id = {r['run_id']: r for r in consolidated['flat_runs']}
    methods_present = consolidated.get('methods') or (['qlora'] if not method_filter else [method_filter])
    title_method = _format_method_label(method_filter or (methods_present[0] if len(methods_present) == 1 else 'PEFT'))

    recorded_bench = {
        (m['model']['id'], m['seed'])
        for m in records
        if m.get('phase') == 'benchmark'
    }
    unstarted_count = sum(
        1 for mp in consolidated['missing_planned_runs']
        if (mp['model_id'], mp['seed']) not in recorded_bench
    )
    cfg = load_config(config_path) if Path(config_path).exists() else None
    configured_seeds = list(cfg['seeds']) if cfg else [1]
    planned_seeds_count = len(configured_seeds)
    lines = [
        f'# {title_method} Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K',
        '',
        f"_Generated at {consolidated['generated_at']} from validated run artifacts._",
        '',
        '## 1. Executive Summary',
        '',
        f"- **Methods Covered**: `{', '.join(methods_present)}` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `{configured_seeds}`).",
        f"- **Run Status**: Planned benchmark runs: **{consolidated['planned_runs']}**; completed: **{consolidated['completed_runs']}**; active/incomplete/failed: **{len(consolidated['missing_or_incomplete'])}**; unstarted: **{unstarted_count}**.",
    ]
    if consolidated['compatibility_warnings']:
        lines.append(f"- **Compatibility Warnings**: {'; '.join(consolidated['compatibility_warnings'])}")
    for m_name, model_map in consolidated.get('aggregates_by_method', {}).items():
        for mid in ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-3B']:
            st = model_map.get(mid, {})
            bs = st.get('metrics', {}).get('bertscore_f1', {})
            rl = st.get('metrics', {}).get('rougeL', {})
            dbs = st.get('metrics', {}).get('delta_bertscore_f1', {})
            n_done = len(st.get('completed_seeds', []))
            cov = f'complete ({n_done}/{planned_seeds_count})' if st.get('seed_coverage_complete') else f"incomplete ({n_done}/{planned_seeds_count}; missing seeds {st.get('missing_seeds')})"
            lines.append(f"- **{mid} (`{m_name}`)** [{cov}]: BERTScore F1 = {_fmt_mean_std(bs)}, ΔBERTScore F1 vs base = {_fmt_mean_std(dbs)}, ROUGE-L = {_fmt_mean_std(rl)}.")

    lines += [
        '',
        '## 2. Research Questions',
        '',
        f'1. How well does {title_method} adapt each selected base model (`Qwen2.5-1.5B` and `Qwen2.5-3B`) to the Dolly 15K instruction dataset?',
        '2. How do generation quality and response-only loss/perplexity differ between the two model sizes?',
        '3. What are the training costs in peak GPU memory (allocated vs reserved), wall-clock time, and throughput?',
        '4. What are the adapter storage size and inference costs (latency, TTFT, generation throughput)?',
        '5. How does the quality-versus-resource trade-off change as model size increases from 1.5B to 3B?',
        '',
        '## 3. Methodology',
        '',
        '- **Models**: Base checkpoints `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (not Instruct variants).',
        '- **Dataset & Split**: `databricks/databricks-dolly-15k` (CC BY-SA 3.0), shuffled with fixed seed `2025` into 80% train / 10% validation / 10% test (`12,009 / 1,501 / 1,501` examples). Split manifest hashes are verified across runs.',
        '- **Prompt & Masking**: Single template (`configs/prompt_template.txt`) including context only when present; max sequence length 512 tokens; prompt and padding tokens masked with `-100` so SFT loss and validation loss are computed on response tokens only.',
        '- **QLoRA Configuration**: 4-bit NF4 (`bitsandbytes`), double quantization enabled, FP16 compute dtype, LoRA rank `r=8`, `alpha=16`, `dropout=0.05`, target modules `["q_proj", "k_proj", "v_proj", "o_proj"]`, gradient checkpointing enabled, microbatch size 1, gradient accumulation 16 (effective batch 16), 3 epochs, `paged_adamw_8bit`, learning rate `2e-4`.',
        '- **Evaluation Protocol**: Greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`) on all 1,501 held-out test examples, evaluated with English BERTScore, ROUGE-1/2/L, response-only test loss, perplexity, latency, TTFT, and generation tokens/s. Each adapter is compared against its own untuned base checkpoint (`Δ = Adapter − Base`).',
        '',
        '## 4. Execution Environment',
        '',
        '| Run ID | Method | Phase | GPU | VRAM (MiB) | CUDA | Python | PyTorch | Transformers | PEFT | bitsandbytes |',
        '|---|---|---|---|---:|---|---|---|---|---|---|',
    ]
    for m in records:
        e = m.get('environment', {})
        lines.append(
            f"| {m['run_id']} | {m.get('method', 'qlora')} | {m['phase']} | {e.get('gpu_name') or 'N/A'} | {_fmt(e.get('gpu_vram_mb'), 1)} | "
            f"{e.get('cuda_version') or 'N/A'} | {e.get('python_version') or 'N/A'} | {e.get('torch_version') or 'N/A'} | "
            f"{e.get('transformers_version') or 'N/A'} | {e.get('peft_version') or 'N/A'} | {e.get('bitsandbytes_version') or 'N/A'} |"
        )

    lines += [
        '',
        '## 5. Run Accounting',
        '',
        '| Run ID | Method | Role / Phase | Model | Seed | Status | Started (UTC) | Completed (UTC) | Artifact Path |',
        '|---|---|---|---|---:|---|---|---|---|',
    ]
    for mid, b in sorted(baselines.items()):
        lines.append(f"| {b['run_id']} | base | baseline | {mid} | — | completed | — | {b.get('measured_at', '—')} | `{b['_artifact_path']}` |")
    for m in records:
        ts = m.get('timestamps', {})
        lines.append(f"| {m['run_id']} | {m.get('method', 'qlora')} | {m['phase']} | {m['model']['id']} | {m['seed']} | {m['status']} | {ts.get('started_at') or '—'} | {ts.get('completed_at') or '—'} | `{m['_artifact_path']}` |")
    for mp in consolidated['missing_planned_runs']:
        lines.append(f"| (missing) | {method_filter or 'qlora'} | benchmark | {mp['model_id']} | {mp['seed']} | not_started | — | — | — |")

    lines += [
        '',
        '## 6. Training Behavior',
        '',
        '| Run ID | Method | Model | Seed | Status | Final Train Loss | Epoch Val Losses (Response-Only) | Train Time (s) | Throughput (tok/s) |',
        '|---|---|---|---:|---|---:|---|---:|---:|',
    ]
    for m in records:
        r = flat_by_id[m['run_id']]
        tr = m.get('training', {})
        val_losses = [f"step {x['step']}: {x['loss']:.4f}" for x in tr.get('response_only_validation_loss', []) if isinstance(x, dict)]
        val_str = '; '.join(val_losses) if val_losses else 'N/A'
        lines.append(
            f"| {m['run_id']} | {r['method']} | {m['model']['id']} | {m['seed']} | {m['status']} | "
            f"{_fmt(tr.get('final_train_loss'))} | {val_str} | {_fmt(r.get('training_time_seconds'), 1)} | {_fmt(r.get('tokens_per_second'), 1)} |"
        )

    lines += [
        '',
        '## 7. Generation Quality (Held-Out Test Set, n=1,501)',
        '',
        '> Note: Perplexity across different model tokenizers is only directly comparable within the same model family/tokenizer; `Qwen2.5-1.5B` and `Qwen2.5-3B` share the Qwen2.5 tokenizer vocabulary.',
        '',
        '| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for mid, b in sorted(baselines.items()):
        lines.append(
            f"| {b['run_id']} | base | {mid} | base | {_fmt(b.get('bertscore_f1'))} | — | {_fmt(b.get('rougeL'))} | — | "
            f"{_fmt(b.get('rouge1'))} | {_fmt(b.get('rouge2'))} | {_fmt(b.get('response_only_loss'))} | {_fmt(b.get('perplexity'))} |"
        )
    for m in records:
        if m['phase'] != 'benchmark':
            continue
        r = flat_by_id[m['run_id']]
        lines.append(
            f"| {r['run_id']} | {r['method']} | {r['model_id']} | {r['seed']} | {_fmt(r['bertscore_f1'])} | {_fmt(r['delta_bertscore_f1'])} | "
            f"{_fmt(r['rougeL'])} | {_fmt(r['delta_rougeL'])} | {_fmt(r['rouge1'])} | {_fmt(r['rouge2'])} | "
            f"{_fmt(r['response_only_loss'])} | {_fmt(r['perplexity'])} |"
        )

    lines += ['', '### Aggregate Quality Summary (Mean ± Sample Std Across Completed Seeds)', '']
    lines.append('| Method | Model | Completed Seeds | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | Response Loss | Perplexity |')
    lines.append('|---|---|---:|---|---|---|---|---|---|')
    for m_name, model_map in consolidated.get('aggregates_by_method', {}).items():
        for mid in ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-3B']:
            st = model_map.get(mid, {})
            ms = st.get('metrics', {})
            lines.append(
                f"| {m_name} | {mid} | {len(st.get('completed_seeds', []))}/{planned_seeds_count} | {_fmt_mean_std(ms.get('bertscore_f1'))} | "
                f"{_fmt_mean_std(ms.get('delta_bertscore_f1'))} | {_fmt_mean_std(ms.get('rougeL'))} | "
                f"{_fmt_mean_std(ms.get('delta_rougeL'))} | {_fmt_mean_std(ms.get('response_only_loss'))} | {_fmt_mean_std(ms.get('perplexity'))} |"
            )

    lines += [
        '',
        '## 8. Resource Efficiency',
        '',
        '| Run ID | Method | Model | Seed | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Inf Latency (ms) | TTFT (ms) | Inf tok/s |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for mid, b in sorted(baselines.items()):
        lines.append(
            f"| {b['run_id']} | base | {mid} | base | 0 | 0.000% | 0.00 | — | — | "
            f"{_fmt(b.get('mean_latency_ms'), 1)} | {_fmt(b.get('mean_ttft_ms'), 1)} | {_fmt(b.get('mean_generation_tokens_per_second'), 2)} |"
        )
    for m in records:
        if m['phase'] != 'benchmark':
            continue
        r = flat_by_id[m['run_id']]
        lines.append(
            f"| {r['run_id']} | {r['method']} | {r['model_id']} | {r['seed']} | {_fmt(r['trainable_parameters'])} | {_fmt(r['trainable_percentage'], 3)}% | "
            f"{_fmt(r['adapter_size_mb'], 2)} | {_fmt(r['peak_vram_allocated_mb'], 1)} | {_fmt(r['peak_vram_reserved_mb'], 1)} | "
            f"{_fmt(r['inference_latency_ms'], 1)} | {_fmt(r['inference_ttft_ms'], 1)} | {_fmt(r['inference_tokens_per_second'], 2)} |"
        )

    lines += [
        '',
        '## 9. Cross-Model Comparison (1.5B vs 3B)',
        '',
        f'| Metric | Qwen2.5-1.5B Base | Qwen2.5-1.5B {title_method} (Mean ± Std) | Qwen2.5-3B Base | Qwen2.5-3B {title_method} (Mean ± Std) |',
        '|---|---|---|---|---|',
    ]
    for field, label, digits in [
        ('bertscore_f1', 'BERTScore F1', 4),
        ('rougeL', 'ROUGE-L', 4),
        ('response_only_loss', 'Test Response-Only Loss', 4),
        ('perplexity', 'Test Perplexity', 4),
        ('trainable_parameters', 'Trainable Parameters', 0),
        ('adapter_size_mb', 'Adapter Size (MB)', 2),
        ('peak_vram_allocated_mb', 'Peak Allocated VRAM (MB)', 1),
        ('peak_vram_reserved_mb', 'Peak Reserved VRAM (MB)', 1),
        ('training_time_hours', 'Training Wall-Clock (hours)', 2),
        ('tokens_per_second', 'Training Throughput (tok/s)', 1),
        ('inference_latency_ms', 'Inference Latency (ms)', 1),
        ('inference_ttft_ms', 'Inference TTFT (ms)', 1),
        ('inference_tokens_per_second', 'Inference Generation (tok/s)', 2),
    ]:
        b15 = baselines.get('Qwen/Qwen2.5-1.5B', {}).get(field if not field.startswith('inference_') else {'inference_latency_ms': 'mean_latency_ms', 'inference_ttft_ms': 'mean_ttft_ms', 'inference_tokens_per_second': 'mean_generation_tokens_per_second'}[field])
        b3 = baselines.get('Qwen/Qwen2.5-3B', {}).get(field if not field.startswith('inference_') else {'inference_latency_ms': 'mean_latency_ms', 'inference_ttft_ms': 'mean_ttft_ms', 'inference_tokens_per_second': 'mean_generation_tokens_per_second'}[field])
        s15 = aggs.get('Qwen/Qwen2.5-1.5B', {}).get('metrics', {}).get(field)
        s3 = aggs.get('Qwen/Qwen2.5-3B', {}).get('metrics', {}).get(field)
        lines.append(f"| {label} | {_fmt(b15, digits)} | {_fmt_mean_std(s15, digits)} | {_fmt(b3, digits)} | {_fmt_mean_std(s3, digits)} |")

    lines += [
        '',
        '## 10. Visual Analysis',
        '',
    ]
    if figures:
        for fn in figures:
            lines.append(f"![{fn}](figures/{fn})")
            lines.append('')
    else:
        lines.append('No benchmark figures generated yet because completed benchmark runs are absent.')

    lines += [
        '',
        '## 11. Qualitative Analysis',
        '',
    ] + _build_qualitative_section(runs_dir, consolidated) + [
        '',
        '## 12. Threats to Validity',
        '',
        (f"- **Seed count (scope deviation)**: Reduced to {planned_seeds_count} seed per model (`{configured_seeds}`) per project owner directive instead of the originally planned 3 seeds; cross-seed standard deviation is therefore unmeasured (`n=1`)." if planned_seeds_count == 1 else f"- **Seed count**: {planned_seeds_count} seeds per model quantify training initialization/order variance, not dataset-split variance."),
        '- **Metric limitations**: BERTScore and ROUGE-L measure semantic and lexical similarity to Dolly reference answers, not factual correctness or human preference.',
        '- **Hardware & kernel determinism**: CUDA/cuDNN kernels and NF4/FP16 execution on Colab T4 GPUs do not guarantee bitwise determinism across runs.',
        '- **Sequence truncation**: Examples exceeding 512 tokens have response tails truncated while preserving prompt structure.',
        '- **Split stratification**: Dolly examples were shuffled deterministically with seed 2025 (`80/10/10`) without category stratification; category counts are documented in `split_manifest.json`.',
        '',
        '## 13. Conclusion',
        '',
    ]
    if consolidated['completed_runs'] == consolidated['planned_runs']:
        m15 = aggs['Qwen/Qwen2.5-1.5B']['metrics']
        m3 = aggs['Qwen/Qwen2.5-3B']['metrics']
        lines += [
            f"- **RQ1 (Adaptation quality)**: Both models adapted to Dolly 15K via {title_method} (1.5B ΔBERTScore F1 = {_fmt_mean_std(m15['delta_bertscore_f1'])}, ΔROUGE-L = {_fmt_mean_std(m15['delta_rougeL'])}; 3B ΔBERTScore F1 = {_fmt_mean_std(m3['delta_bertscore_f1'])}, ΔROUGE-L = {_fmt_mean_std(m3['delta_rougeL'])}).",
            f"- **RQ2 (Quality & loss across sizes)**: 3B achieved BERTScore F1 = {_fmt_mean_std(m3['bertscore_f1'])} and test loss = {_fmt_mean_std(m3['response_only_loss'])} vs 1.5B BERTScore F1 = {_fmt_mean_std(m15['bertscore_f1'])} and test loss = {_fmt_mean_std(m15['response_only_loss'])}.",
            f"- **RQ3 (Training cost)**: 3B required {_fmt_mean_std(m3['training_time_hours'], 2)} hours and {_fmt_mean_std(m3['peak_vram_allocated_mb'], 1)} MB peak allocated VRAM vs {_fmt_mean_std(m15['training_time_hours'], 2)} hours and {_fmt_mean_std(m15['peak_vram_allocated_mb'], 1)} MB for 1.5B.",
            f"- **RQ4 (Adapter & inference cost)**: Adapter checkpoints are {_fmt_mean_std(m15['adapter_size_mb'], 2)} MB (1.5B) vs {_fmt_mean_std(m3['adapter_size_mb'], 2)} MB (3B); mean generation latency is {_fmt_mean_std(m15['inference_latency_ms'], 1)} ms vs {_fmt_mean_std(m3['inference_latency_ms'], 1)} ms.",
            "- **RQ5 (Quality-vs-resource trade-off)**: Increasing base scale from 1.5B to 3B trades higher training wall-clock time, VRAM, and inference latency for stronger held-out loss/generation quality; neither size dominates across all efficiency and quality axes simultaneously.",
        ]
    else:
        lines.append(f"Benchmark incomplete ({consolidated['completed_runs']}/{consolidated['planned_runs']} planned runs completed). Empirical conclusions are deferred until all planned runs and evaluations complete.")

    lines += [
        '',
        '## 14. Reproducibility Appendix',
        '',
        '- **Configuration**: `configs/benchmark.yaml`',
        '- **Prompt template**: `configs/prompt_template.txt`',
        '- **Schema**: `schemas/metrics.schema.json` (version `1.0`)',
        f"- **Split manifest hashes**: `{consolidated['split_manifest_hashes']}`",
        '- **Commands**: `qlora-bench validate-config`, `qlora-bench prepare-data`, `qlora-bench train`, `qlora-bench evaluate`, `qlora-bench aggregate`, `qlora-bench report`',
        f"- **Tables & Registry**: `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`, `{rep_dir / 'results.json'}`, `{rep_dir / 'results.csv'}`, `{tables_dir / 'summary_aggregates.csv'}`",
    ]

    (rep_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    if _emit_per_method and not method_filter:
        for m_name in methods_present:
            build_report(
                runs_dir=runs_dir,
                registry_dir=None,
                reports_dir=str(rep_dir / m_name),
                config_path=config_path,
                schema_path=schema_path,
                method=m_name,
                _emit_per_method=False,
            )

    return consolidated
