import json
import tempfile
import unittest
from pathlib import Path

from prompt_tuning_bench.metrics import atomic_json, initial_metrics
from prompt_tuning_bench.reporting import aggregate, build_report, validate_metrics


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
            m1 = initial_metrics('qwen25-15b-prompt-tuning-seed-1', 'Qwen/Qwen2.5-1.5B', 1, split_manifest='abc')
            m1['status'] = 'completed'
            m1['evaluation'].update({'bertscore_f1': 0.90, 'rougeL': 0.34, 'response_only_loss': 1.5, 'perplexity': 4.48})
            m1['training'].update({'training_time_seconds': 3600.0, 'peak_vram_allocated_mb': 7000.0, 'peak_vram_reserved_mb': 11000.0, 'tokens_per_second': 500.0})
            m1['adapter'].update({'trainable_parameters': 30720, 'trainable_percentage': 0.0035, 'adapter_size_mb': 0.12})
            m1['inference'].update({'latency_ms': 2800.0, 'time_to_first_token_ms': 110.0, 'tokens_per_second': 22.0})
            validate_metrics(m1)
            atomic_json(runs / 'qwen25-15b-prompt-tuning-seed-1' / 'metrics.json', m1)

            m2 = initial_metrics('qwen25-15b-prompt-tuning-seed-2', 'Qwen/Qwen2.5-1.5B', 2, split_manifest='abc')
            m2['status'] = 'failed'
            atomic_json(runs / 'qwen25-15b-prompt-tuning-seed-2' / 'metrics.json', m2)

            consolidated = build_report(runs_dir=str(runs), registry_dir=str(reg), reports_dir=str(rep))
            self.assertEqual(consolidated['completed_runs'], 1)
            self.assertEqual(consolidated['planned_runs'], 2)
            self.assertIn('qwen25-15b-prompt-tuning-seed-2', consolidated['missing_or_incomplete'])
            self.assertTrue(consolidated['aggregates']['Qwen/Qwen2.5-1.5B']['seed_coverage_complete'])
            self.assertFalse(consolidated['aggregates']['Qwen/Qwen2.5-3B']['seed_coverage_complete'])
            self.assertAlmostEqual(consolidated['aggregates']['Qwen/Qwen2.5-1.5B']['metrics']['delta_bertscore_f1']['mean'], 0.03, places=5)
            self.assertTrue((rep / 'report.md').exists())
            self.assertTrue((rep / 'results.csv').exists())
            self.assertTrue((rep / 'results.json').exists())
            self.assertTrue((rep / 'figures' / 'bertscore_vs_peak_vram.png').exists())

    def test_nested_method_directory_and_per_method_report(self):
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

            method = 'prompt_tuning'
            rid = 'qwen25-15b-prompt-tuning-seed-1'
            m = initial_metrics(rid, 'Qwen/Qwen2.5-1.5B', 1, split_manifest='abc', method=method)
            m['status'] = 'completed'
            m['evaluation'].update({'bertscore_f1': 0.89, 'rougeL': 0.34})
            validate_metrics(m)
            atomic_json(runs / method / rid / 'metrics.json', m)

            consolidated = build_report(runs_dir=str(runs), registry_dir=str(reg), reports_dir=str(rep))
            self.assertEqual(consolidated['completed_runs'], 1)
            self.assertEqual(consolidated['methods'], ['prompt_tuning'])
            self.assertTrue((rep / 'prompt_tuning' / 'report.md').exists())
            reg_runs = json.loads((reg / 'runs.json').read_text())['runs']
            methods_by_id = {r['run_id']: r['method'] for r in reg_runs}
            self.assertEqual(methods_by_id['base-qwen25-15b'], 'base')
            self.assertEqual(methods_by_id['qwen25-15b-prompt-tuning-seed-1'], 'prompt_tuning')


if __name__ == '__main__':
    unittest.main()
