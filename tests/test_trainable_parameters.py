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

    def test_accepts_only_ia3_trainable_parameters(self):
        fake_torch = types.SimpleNamespace(float16='fp16')
        good_model = _FakeModel([('base.weight', _FakeParam(1000, False)), ('ia3_l.weight', _FakeParam(16, True))])
        peft_config = {}
        quant_config = {}

        def capture_ia3_config(**kwargs):
            peft_config.update(kwargs)
            return kwargs

        def capture_quant_config(**kwargs):
            quant_config.update(kwargs)
            return kwargs

        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **kw: good_model),
            BitsAndBytesConfig=capture_quant_config,
        )
        fake_peft = types.SimpleNamespace(
            IA3Config=capture_ia3_config,
            LoraConfig=lambda **kw: kw,
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            model = load_peft_model('Qwen/Qwen2.5-1.5B', method='ia3', training=True)
            self.assertEqual(model.peft_parameter_counts, (16, 1016))
        self.assertEqual(peft_config['target_modules'], ['k_proj', 'v_proj', 'down_proj'])
        self.assertEqual(peft_config['feedforward_modules'], ['down_proj'])
        self.assertEqual(quant_config['bnb_4bit_quant_type'], 'nf4')
        self.assertTrue(quant_config['bnb_4bit_use_double_quant'])

    def test_rejects_non_ia3_trainable_parameters(self):
        fake_torch = types.SimpleNamespace(float16='fp16')
        bad_model = _FakeModel([('base.weight', _FakeParam(100, True)), ('ia3_l.weight', _FakeParam(10, True))])
        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=lambda *a, **kw: bad_model),
            BitsAndBytesConfig=lambda **kw: kw,
        )
        fake_peft = types.SimpleNamespace(
            IA3Config=lambda **kw: kw,
            LoraConfig=lambda **kw: kw,
            prepare_model_for_kbit_training=lambda m, **kw: m,
            get_peft_model=lambda m, cfg: m,
        )
        with mock.patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers, 'peft': fake_peft}):
            with self.assertRaises(RuntimeError):
                load_peft_model('Qwen/Qwen2.5-1.5B', method='ia3', training=True)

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


if __name__ == '__main__':
    unittest.main()
