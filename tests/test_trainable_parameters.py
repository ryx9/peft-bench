import sys
import types
import unittest
from unittest import mock

from qlora_bench.model import load_peft_model, load_qlora_model


class _FakeParam:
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


class TestTrainableParameters(unittest.TestCase):
    def test_rejects_trainable_non_lora_parameters(self):
        fake_torch = types.SimpleNamespace(float16='fp16')
        bad_model = _FakeModel([('base.weight', _FakeParam(100, True)), ('lora_A.weight', _FakeParam(10, True))])

        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **kw: bad_model),
            BitsAndBytesConfig=lambda **kw: kw,
        )
        fake_peft = types.SimpleNamespace(
            LoraConfig=lambda **kw: kw,
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            with self.assertRaises(RuntimeError):
                load_qlora_model('Qwen/Qwen2.5-1.5B', training=True)

    def test_accepts_only_lora_trainable_parameters(self):
        fake_torch = types.SimpleNamespace(float16='fp16')
        good_model = _FakeModel([('base.weight', _FakeParam(1000, False)), ('lora_A.weight', _FakeParam(16, True))])

        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **kw: good_model),
            BitsAndBytesConfig=lambda **kw: kw,
        )
        fake_peft = types.SimpleNamespace(
            LoraConfig=lambda **kw: kw,
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            m = load_qlora_model('Qwen/Qwen2.5-1.5B', training=True)
            self.assertEqual(m.qlora_parameter_counts, (16, 1016))

    def test_adalora_uses_configured_rank_schedule_and_quantization(self):
        fake_torch = types.SimpleNamespace(float16='fp16')
        model = _FakeModel([('base.weight', _FakeParam(1000, False)), ('lora_E.weight', _FakeParam(16, True))])
        config_values = {}

        def capture_config(**kwargs):
            config_values.update(kwargs)
            return kwargs

        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **kw: model),
            BitsAndBytesConfig=lambda **kw: kw,
        )
        fake_peft = types.SimpleNamespace(
            AdaLoraConfig=capture_config,
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        method_cfg = {
            'bits': 4,
            'quant_type': 'nf4',
            'double_quant': True,
            'init_r': 12,
            'target_r': 8,
            'beta1': 0.85,
            'beta2': 0.85,
            'tinit': 200,
            'tfinal': 1000,
            'deltaT': 10,
            'alpha': 16,
            'dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        }
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            loaded = load_peft_model(
                'Qwen/Qwen2.5-1.5B',
                method='adalora',
                method_cfg=method_cfg,
                total_steps=2253,
            )

        self.assertEqual(config_values['init_r'], 12)
        self.assertEqual(config_values['target_r'], 8)
        self.assertEqual(config_values['total_step'], 2253)
        self.assertEqual(config_values['target_modules'], method_cfg['target_modules'])
        self.assertEqual(loaded.peft_parameter_counts, (16, 1016))

    def test_adalora_rejects_non_lora_trainable_parameters(self):
        fake_torch = types.SimpleNamespace(float16='fp16')
        model = _FakeModel([('base.weight', _FakeParam(1000, True)), ('lora_E.weight', _FakeParam(16, True))])
        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **kw: model),
            BitsAndBytesConfig=lambda **kw: kw,
        )
        fake_peft = types.SimpleNamespace(
            AdaLoraConfig=lambda **kw: kw,
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        method_cfg = {
            'init_r': 12,
            'target_r': 8,
            'beta1': 0.85,
            'beta2': 0.85,
            'tinit': 200,
            'tfinal': 1000,
            'deltaT': 10,
            'alpha': 16,
            'dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        }
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            with self.assertRaises(RuntimeError):
                load_peft_model(
                    'Qwen/Qwen2.5-1.5B',
                    method='adalora',
                    method_cfg=method_cfg,
                    total_steps=2253,
                )

    def test_adalora_requires_full_training_step_count_before_loading(self):
        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=mock.Mock()),
            BitsAndBytesConfig=lambda **kw: kw,
        )
        fake_peft = types.SimpleNamespace(
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        method_cfg = {
            'init_r': 12,
            'target_r': 8,
            'beta1': 0.85,
            'beta2': 0.85,
            'tinit': 200,
            'tfinal': 1000,
            'deltaT': 10,
            'alpha': 16,
            'dropout': 0.05,
            'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        }
        with mock.patch.dict(sys.modules, {
            'torch': types.SimpleNamespace(float16='fp16'),
            'transformers': fake_transformers,
            'peft': fake_peft,
        }):
            with self.assertRaisesRegex(ValueError, 'total number of optimizer steps'):
                load_peft_model('Qwen/Qwen2.5-1.5B', method='adalora', method_cfg=method_cfg)
        fake_transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()


if __name__ == '__main__':
    unittest.main()
