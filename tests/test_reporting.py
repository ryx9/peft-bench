import json
import tempfile
import unittest
from pathlib import Path

from adalora_bench.metrics import atomic_json, initial_metrics
from adalora_bench.reporting import aggregate, build_report, validate_metrics
from adalora_bench.config import load_config


class TestReporting(unittest.TestCase):
    def test_schema_validation_and_missing_runs_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / 'runs'
            reg = root / 'registry'
            rep = root / 'reports'

            # Baseline
            (runs / 'base-qwen25-15b').mkdir(parents=True)
            atomic_json(runs / 'base-qwen25-15b' / 'eval_metrics.json', {
                'schema_version': '1.0',
                'run_id': 'base-qwen25-15b',
                'model_id': 'Qwen/Qwen2.5-1.5B',
                'bertscore_f1': 0.87,
                'rougeL': 0.28,
                'response_only_loss': 1.9,
                'perplexity': 6.68,
                'mean_latency_ms': 3000.0,
                'mean_ttft_ms': 120.0,
                'mean_generation_tokens_per_second': 20.0,
            })

            # One completed benchmark run + one failed run (must not be aggregated)
            benchmark_cfg = load_config('configs/benchmark.yaml')
            m1 = initial_metrics(
                'qwen25-15b-adalora-seed-1',
                'Qwen/Qwen2.5-1.5B',
                1,
                split_manifest='abc',
                method_cfg=benchmark_cfg['adalora'],
                total_steps=2253,
            )
            m1['status'] = 'completed'
            m1['evaluation'].update({'bertscore_f1': 0.90, 'rougeL': 0.34, 'response_only_loss': 1.5, 'perplexity': 4.48})
            m1['training'].update({'training_time_seconds': 3600.0, 'peak_vram_allocated_mb': 7000.0, 'peak_vram_reserved_mb': 11000.0, 'tokens_per_second': 500.0})
            m1['adapter'].update({'trainable_parameters': 2179072, 'trainable_percentage': 0.24, 'adapter_size_mb': 19.2})
            m1['inference'].update({'latency_ms': 2800.0, 'time_to_first_token_ms': 110.0, 'tokens_per_second': 22.0})
            validate_metrics(m1)
            atomic_json(runs / 'adalora' / 'qwen25-15b-adalora-seed-1' / 'metrics.json', m1)

            m2 = initial_metrics(
                'qwen25-15b-adalora-seed-2',
                'Qwen/Qwen2.5-1.5B',
                2,
                split_manifest='abc',
                method_cfg=benchmark_cfg['adalora'],
                total_steps=2253,
            )
            m2['status'] = 'failed'
            atomic_json(runs / 'adalora' / 'qwen25-15b-adalora-seed-2' / 'metrics.json', m2)

            consolidated = build_report(runs_dir=str(runs), registry_dir=str(reg), reports_dir=str(rep))
            self.assertEqual(consolidated['completed_runs'], 1)
            self.assertEqual(consolidated['planned_runs'], 2)
            self.assertIn('qwen25-15b-adalora-seed-2', consolidated['missing_or_incomplete'])
            self.assertTrue(consolidated['aggregates']['Qwen/Qwen2.5-1.5B']['seed_coverage_complete'])
            self.assertFalse(consolidated['aggregates']['Qwen/Qwen2.5-3B']['seed_coverage_complete'])
            self.assertAlmostEqual(consolidated['aggregates']['Qwen/Qwen2.5-1.5B']['metrics']['delta_bertscore_f1']['mean'], 0.03, places=5)
            self.assertTrue((rep / 'report.md').exists())
            self.assertTrue((rep / 'results.csv').exists())
            self.assertTrue((rep / 'results.json').exists())
            self.assertTrue((rep / 'figures' / 'bertscore_vs_peak_vram.png').exists())

    def test_nested_adalora_directory_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / 'runs'
            reg = root / 'registry'
            rep = root / 'reports'

            (runs / 'base' / 'base-qwen25-15b').mkdir(parents=True)
            atomic_json(runs / 'base' / 'base-qwen25-15b' / 'eval_metrics.json', {
                'schema_version': '1.0',
                'run_id': 'base-qwen25-15b',
                'model_id': 'Qwen/Qwen2.5-1.5B',
                'bertscore_f1': 0.87,
                'rougeL': 0.28,
            })

            benchmark_cfg = load_config('configs/benchmark.yaml')
            rid = 'qwen25-15b-adalora-seed-1'
            m = initial_metrics(
                rid,
                'Qwen/Qwen2.5-1.5B',
                1,
                split_manifest='abc',
                method_cfg=benchmark_cfg['adalora'],
                total_steps=2253,
            )
            m['status'] = 'completed'
            m['evaluation'].update({'bertscore_f1': 0.89, 'rougeL': 0.34})
            validate_metrics(m)
            atomic_json(runs / 'adalora' / rid / 'metrics.json', m)

            consolidated = build_report(runs_dir=str(runs), registry_dir=str(reg), reports_dir=str(rep))
            self.assertEqual(consolidated['completed_runs'], 1)
            self.assertEqual(consolidated['methods'], ['adalora'])
            self.assertTrue((rep / 'report.md').exists())
            self.assertIn('AdaLoRA Benchmark Report', (rep / 'report.md').read_text(encoding='utf-8'))
            reg_runs = json.loads((reg / 'runs.json').read_text())['runs']
            methods_by_id = {r['run_id']: r['method'] for r in reg_runs}
            self.assertEqual(methods_by_id['base-qwen25-15b'], 'base')
            self.assertEqual(methods_by_id['qwen25-15b-adalora-seed-1'], 'adalora')

    def test_aggregate_can_include_only_selected_run_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / 'runs'
            benchmark_cfg = load_config('configs/benchmark.yaml')
            selected = {
                'qwen25-15b-adalora-seed-1': 'Qwen/Qwen2.5-1.5B',
                'qwen25-3b-adalora-seed-1': 'Qwen/Qwen2.5-3B',
            }
            all_runs = {
                **selected,
                'pilot-15b-retry1': 'Qwen/Qwen2.5-1.5B',
            }
            for run_id, model_id in all_runs.items():
                metrics = initial_metrics(
                    run_id,
                    model_id,
                    1,
                    method_cfg=benchmark_cfg['adalora'],
                    total_steps=2253,
                    phase='pilot' if run_id.startswith('pilot-') else 'benchmark',
                )
                metrics['status'] = 'completed'
                atomic_json(runs / 'adalora' / run_id / 'metrics.json', metrics)

            result = aggregate(
                runs_dir=str(runs),
                out_dir=None,
                include_run_ids=list(selected),
            )

            self.assertEqual({run['run_id'] for run in result['runs']}, set(selected))
            with self.assertRaisesRegex(ValueError, 'Requested run IDs were not found'):
                aggregate(
                    runs_dir=str(runs),
                    out_dir=None,
                    include_run_ids=['missing-run'],
                )


if __name__ == '__main__':
    unittest.main()
