import unittest

from peft_bench.config import get_method_config, load_config
from peft_bench.methods import ALL_METHODS
from peft_bench.metrics import initial_metrics
from peft_bench.reporting import validate_metrics


class TestConfigAndMetrics(unittest.TestCase):
    def test_unified_config_loads_all_five_methods(self):
        cfg = load_config("configs/benchmark.yaml")
        self.assertEqual(cfg["schema_version"], "1.0")
        self.assertEqual([m["id"] for m in cfg["models"]], ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"])
        for method in ALL_METHODS:
            mc = get_method_config(cfg, method)
            self.assertIsInstance(mc, dict)

        self.assertEqual(cfg["methods"]["lora"]["bits"], 16)
        self.assertEqual(cfg["methods"]["qlora"]["bits"], 4)
        self.assertEqual(cfg["methods"]["ia3"]["learning_rate"], 0.001)
        self.assertEqual(cfg["methods"]["adalora"]["init_r"], 12)
        self.assertEqual(cfg["methods"]["prompt_tuning"]["num_virtual_tokens"], 20)
        self.assertEqual(cfg["methods"]["prompt_tuning"]["learning_rate"], 0.03)

    def test_initial_metrics_valid_against_schema_for_all_methods(self):
        for method in ALL_METHODS:
            m = initial_metrics(f"test-{method}-s1", "Qwen/Qwen2.5-1.5B", 1, method=method, total_steps=2253)
            validate_metrics(m)
            self.assertEqual(m["method"], method)
            self.assertIsNone(m["evaluation"]["bertscore_f1"])
            self.assertIsNone(m["training"]["peak_vram_allocated_mb"])


if __name__ == "__main__":
    unittest.main()
