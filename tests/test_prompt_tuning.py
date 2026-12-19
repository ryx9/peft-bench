import importlib.util
import sys
import types
import unittest
from unittest import mock

from prompt_tuning_bench.config import load_config
from prompt_tuning_bench.metrics import initial_metrics, resolve_run_dir
from prompt_tuning_bench.model import check_trainable, load_method_config, load_prompt_tuning_model


class _FakeParam:
    dtype = 'fp32'

    def __init__(self, numel, requires_grad):
        self._numel = numel
        self.requires_grad = requires_grad

    def numel(self):
        return self._numel


class _FakeModel:
    def __init__(self, named_params):
        self._named = named_params

    def parameters(self):
        return [p for _, p in self._named]

    def named_parameters(self):
        return self._named


HAS_TORCH = importlib.util.find_spec('torch') is not None


class TestPromptTuningConfig(unittest.TestCase):
    def test_config_block_is_valid(self):
        cfg = load_config('configs/benchmark.yaml')
        pt = cfg['prompt_tuning']
        self.assertEqual(pt['num_virtual_tokens'], 20)
        self.assertIn(pt['init'], ('text', 'random'))
        self.assertEqual(pt['bits'], 4)  # NF4 by default, matching the existing baselines
        self.assertEqual(load_method_config()['optimizer'], 'adamw_torch')

    def test_invalid_prompt_tuning_config_rejected(self):
        import tempfile
        from pathlib import Path
        import yaml
        cfg = yaml.safe_load(Path('configs/benchmark.yaml').read_text())
        cfg['prompt_tuning']['init'] = 'text'
        cfg['prompt_tuning']['init_text'] = ''
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.yaml'
            p.write_text(yaml.safe_dump(cfg))
            with self.assertRaises(AssertionError):
                load_config(p)


class TestPromptTuningTrainableGuard(unittest.TestCase):
    def test_accepts_only_prompt_encoder_params(self):
        m = _FakeModel([('base.weight', _FakeParam(1000, False)),
                        ('prompt_encoder.default.embedding.weight', _FakeParam(30720, True))])
        self.assertEqual(check_trainable(m), (30720, 31720))

    def test_rejects_other_trainable_params(self):
        m = _FakeModel([('base.weight', _FakeParam(1000, True)),
                        ('prompt_encoder.default.embedding.weight', _FakeParam(10, True))])
        with self.assertRaises(RuntimeError):
            check_trainable(m)

    def test_rejects_lora_params_for_prompt_tuning(self):
        m = _FakeModel([('layers.0.q_proj.lora_A.weight', _FakeParam(16, True))])
        with self.assertRaises(RuntimeError):
            check_trainable(m)

    def test_rejects_no_trainable_params(self):
        m = _FakeModel([('base.weight', _FakeParam(1000, False))])
        with self.assertRaises(RuntimeError):
            check_trainable(m)


class TestPromptTuningLoaderWiring(unittest.TestCase):
    """FP16 prompt tuning must not touch bitsandbytes / k-bit preparation; NF4 must."""

    def _run(self, bits):
        calls = {'bnb': 0, 'kbit': 0, 'pt_cfg': None, 'from_pretrained': None}
        model = _FakeModel([('base.weight', _FakeParam(1000, False)),
                            ('prompt_encoder.default.embedding.weight', _FakeParam(40, True))])
        model.enable_input_require_grads = lambda: calls.__setitem__('input_grads', True)

        def bnb(**kw):
            calls['bnb'] += 1
            return kw

        def kbit(m, **kw):
            calls['kbit'] += 1
            return m

        def from_pretrained(*a, **kw):
            calls['from_pretrained'] = kw
            return model

        fake_torch = types.SimpleNamespace(float16='fp16', float32='fp32')
        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=from_pretrained), BitsAndBytesConfig=bnb)
        fake_peft = types.SimpleNamespace(
            PromptTuningConfig=lambda **kw: calls.__setitem__('pt_cfg', kw) or kw,
            PromptTuningInit=types.SimpleNamespace(TEXT='TEXT', RANDOM='RANDOM'),
            prepare_model_for_kbit_training=kbit,
            get_peft_model=lambda m, cfg: m,
        )
        cfg = dict(load_method_config(), bits=bits)
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            m = load_prompt_tuning_model('Qwen/Qwen2.5-1.5B', method_cfg=cfg)
        return m, calls

    def test_fp16_path(self):
        m, calls = self._run(None)
        self.assertEqual((calls['bnb'], calls['kbit']), (0, 0))
        self.assertNotIn('quantization_config', calls['from_pretrained'])
        self.assertTrue(calls['input_grads'])
        self.assertEqual(calls['pt_cfg']['num_virtual_tokens'], 20)
        self.assertEqual(calls['pt_cfg']['prompt_tuning_init'], 'TEXT')
        self.assertEqual(calls['pt_cfg']['tokenizer_name_or_path'], 'Qwen/Qwen2.5-1.5B')
        self.assertEqual(m.parameter_counts, (40, 1040))

    def test_nf4_path(self):
        _, calls = self._run(4)
        self.assertEqual((calls['bnb'], calls['kbit']), (1, 1))
        self.assertIn('quantization_config', calls['from_pretrained'])


class TestPromptTuningMetrics(unittest.TestCase):
    def test_initial_metrics_records_real_setup_with_nulls(self):
        m = initial_metrics('pt-run', 'Qwen/Qwen2.5-1.5B', 1, method='prompt_tuning')
        self.assertEqual(m['method'], 'prompt_tuning')
        self.assertEqual(m['quantization']['bits'], 4)
        self.assertEqual(m['quantization']['quant_type'], 'nf4')
        for k in ('rank', 'alpha', 'dropout', 'target_modules'):
            self.assertIsNone(m['adapter'][k])
        self.assertEqual(m['adapter']['num_virtual_tokens'], 20)
        self.assertEqual(m['training']['optimizer'], 'adamw_torch')
        self.assertEqual(m['training']['learning_rate'], 0.03)
        self.assertTrue(any('virtual tokens' in d for d in m['deviations']))

    def test_other_methods_rejected(self):
        with self.assertRaises(ValueError):
            initial_metrics('x', 'Qwen/Qwen2.5-1.5B', 1, method='qlora')

    def test_run_dir_is_method_scoped(self):
        self.assertEqual(resolve_run_dir('/nonexistent/runs', 'x', method='prompt_tuning').parts[-2:], ('prompt_tuning', 'x'))


@unittest.skipUnless(HAS_TORCH, 'torch not installed')
class TestGeneratedIds(unittest.TestCase):
    def test_strips_prompt_when_present(self):
        import torch
        from prompt_tuning_bench.evaluate import generated_ids
        prompt = torch.tensor([[5, 6, 7]])
        out = generated_ids(torch.tensor([[5, 6, 7, 8, 9]]), prompt)
        self.assertEqual(out.tolist(), [8, 9])

    def test_keeps_all_when_only_completion_returned(self):
        import torch
        from prompt_tuning_bench.evaluate import generated_ids
        prompt = torch.tensor([[5, 6, 7]])
        out = generated_ids(torch.tensor([[1, 2, 3, 4]]), prompt)
        self.assertEqual(out.tolist(), [1, 2, 3, 4])


if __name__ == '__main__':
    unittest.main()
