import json
import tempfile
import unittest
from pathlib import Path

from qlora_bench.metrics import atomic_json, initial_metrics
from qlora_bench.reporting import _build_qualitative_section, aggregate, build_report, validate_metrics


class TestReporting(unittest.TestCase):
    def test_qualitative_report_reads_utf8_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / 'runs'
            baseline_15 = runs_dir / 'base' / 'base-qwen25-15b'
            baseline_3 = runs_dir / 'base' / 'base-qwen25-3b'
            adapter_15 = runs_dir / 'ia3' / 'qwen25-15b-ia3-seed-1'
            adapter_3 = runs_dir / 'ia3' / 'qwen25-3b-ia3-seed-1'
            rows = [
                {'instruction': 'Explain this symbol 🧪', 'reference': 'A test tube.', 'prediction': 'A test tube.'},
                {'instruction': 'Explain this symbol 🚀', 'reference': 'A rocket.', 'prediction': 'A rocket.'},
            ]
            for directory in (baseline_15, baseline_3, adapter_15, adapter_3):
                directory.mkdir(parents=True)
                (directory / 'predictions.jsonl').write_text(
                    ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                    encoding='utf-8',
                )

            consolidated = {
                'baselines': {
                    'Qwen/Qwen2.5-1.5B': {'_artifact_path': str(baseline_15)},
                    'Qwen/Qwen2.5-3B': {'_artifact_path': str(baseline_3)},
                },
                'runs': [
                    {'run_id': 'qwen25-15b-ia3-seed-1', 'phase': 'benchmark', 'status': 'completed', 'method': 'ia3', 'seed': 1, 'model': {'id': 'Qwen/Qwen2.5-1.5B'}, '_artifact_path': str(adapter_15)},
                    {'run_id': 'qwen25-3b-ia3-seed-1', 'phase': 'benchmark', 'status': 'completed', 'method': 'ia3', 'seed': 1, 'model': {'id': 'Qwen/Qwen2.5-3B'}, '_artifact_path': str(adapter_3)},
                ],
            }

            section = _build_qualitative_section(runs_dir, consolidated)
            self.assertTrue(any('🧪' in line for line in section))

    def test_ia3_metrics_keep_unsupported_lora_fields_null(self):
        metrics = initial_metrics('qwen25-15b-ia3-seed-1', 'Qwen/Qwen2.5-1.5B', 1, method='ia3')
        self.assertEqual(metrics['quantization']['method'], 'IA3')
        self.assertEqual(metrics['quantization']['quant_type'], 'nf4')
        self.assertIsNone(metrics['adapter']['rank'])
        self.assertIsNone(metrics['adapter']['alpha'])
        self.assertIsNone(metrics['adapter']['dropout'])
        self.assertEqual(metrics['adapter']['feedforward_modules'], ['down_proj'])
        self.assertEqual(metrics['training']['learning_rate'], 0.001)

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
            m1 = initial_metrics('qwen25-15b-qlora-seed-1', 'Qwen/Qwen2.5-1.5B', 1, split_manifest='abc')
            m1['status'] = 'completed'
            m1['evaluation'].update({'bertscore_f1': 0.90, 'rougeL': 0.34, 'response_only_loss': 1.5, 'perplexity': 4.48})
            m1['training'].update({'training_time_seconds': 3600.0, 'peak_vram_allocated_mb': 7000.0, 'peak_vram_reserved_mb': 11000.0, 'tokens_per_second': 500.0})
            m1['adapter'].update({'trainable_parameters': 2179072, 'trainable_percentage': 0.24, 'adapter_size_mb': 19.2})
            m1['inference'].update({'latency_ms': 2800.0, 'time_to_first_token_ms': 110.0, 'tokens_per_second': 22.0})
            validate_metrics(m1)
            atomic_json(runs / 'qwen25-15b-qlora-seed-1' / 'metrics.json', m1)

            m2 = initial_metrics('qwen25-15b-qlora-seed-2', 'Qwen/Qwen2.5-1.5B', 2, split_manifest='abc')
            m2['status'] = 'failed'
            atomic_json(runs / 'qwen25-15b-qlora-seed-2' / 'metrics.json', m2)

            consolidated = build_report(runs_dir=str(runs), registry_dir=str(reg), reports_dir=str(rep))
            self.assertEqual(consolidated['completed_runs'], 1)
            self.assertEqual(consolidated['planned_runs'], 2)
            self.assertIn('qwen25-15b-qlora-seed-2', consolidated['missing_or_incomplete'])
            self.assertTrue(consolidated['aggregates']['Qwen/Qwen2.5-1.5B']['seed_coverage_complete'])
            self.assertFalse(consolidated['aggregates']['Qwen/Qwen2.5-3B']['seed_coverage_complete'])
            self.assertAlmostEqual(consolidated['aggregates']['Qwen/Qwen2.5-1.5B']['metrics']['delta_bertscore_f1']['mean'], 0.03, places=5)
            self.assertTrue((rep / 'report.md').exists())
            self.assertTrue((rep / 'results.csv').exists())
            self.assertTrue((rep / 'results.json').exists())
            self.assertTrue((rep / 'figures' / 'bertscore_vs_peak_vram.png').exists())

    def test_nested_method_directories_and_per_method_reports(self):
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

            for method in ('qlora', 'lora'):
                rid = f'qwen25-15b-{method}-seed-1'
                m = initial_metrics(rid, 'Qwen/Qwen2.5-1.5B', 1, split_manifest='abc', method=method)
                m['status'] = 'completed'
                m['evaluation'].update({'bertscore_f1': 0.89, 'rougeL': 0.34})
                validate_metrics(m)
                atomic_json(runs / method / rid / 'metrics.json', m)

            consolidated = build_report(runs_dir=str(runs), registry_dir=str(reg), reports_dir=str(rep))
            self.assertEqual(consolidated['completed_runs'], 2)
            self.assertEqual(consolidated['methods'], ['lora', 'qlora'])
            self.assertTrue((rep / 'qlora' / 'report.md').exists())
            self.assertTrue((rep / 'lora' / 'report.md').exists())
            reg_runs = json.loads((reg / 'runs.json').read_text())['runs']
            methods_by_id = {r['run_id']: r['method'] for r in reg_runs}
            self.assertEqual(methods_by_id['base-qwen25-15b'], 'base')
            self.assertEqual(methods_by_id['qwen25-15b-qlora-seed-1'], 'qlora')
            self.assertEqual(methods_by_id['qwen25-15b-lora-seed-1'], 'lora')


if __name__ == '__main__':
    unittest.main()
