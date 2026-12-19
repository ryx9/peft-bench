import unittest
from pathlib import Path
from prompt_tuning_bench.config import load_config


class TestConfig(unittest.TestCase):
    def test_benchmark_config_valid(self):
        cfg = load_config('configs/benchmark.yaml')
        self.assertEqual(cfg['schema_version'], '1.0')
        self.assertEqual([m['id'] for m in cfg['models']], ['Qwen/Qwen2.5-1.5B', 'Qwen/Qwen2.5-3B'])
        self.assertEqual(cfg['seeds'], [1])
        self.assertNotIn('qlora', cfg)
        self.assertEqual(cfg['prompt_tuning']['num_virtual_tokens'], 20)
        self.assertEqual(cfg['prompt_tuning']['bits'], 4)
        self.assertEqual(cfg['training']['micro_batch_size'] * cfg['training']['gradient_accumulation_steps'], cfg['training']['effective_batch_size'])


if __name__ == '__main__':
    unittest.main()
