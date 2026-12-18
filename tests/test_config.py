import unittest
from pathlib import Path
from adalora_bench.config import load_config


class TestConfig(unittest.TestCase):
    def test_benchmark_config_valid(self):
        cfg = load_config('configs/benchmark.yaml')
        self.assertEqual(cfg['schema_version'], '1.0')
        self.assertEqual([m['id'] for m in cfg['models']], ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-3B'])
        self.assertEqual(cfg['seeds'], [1])
        self.assertEqual(cfg['adalora']['quant_type'], 'nf4')
        self.assertTrue(cfg['adalora']['double_quant'])
        self.assertEqual(cfg['adalora']['target_r'], 8)
        self.assertEqual(cfg['adalora']['init_r'], 12)
        self.assertEqual(cfg['training']['micro_batch_size'] * cfg['training']['gradient_accumulation_steps'], cfg['training']['effective_batch_size'])


if __name__ == '__main__':
    unittest.main()
