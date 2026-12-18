import unittest
from types import SimpleNamespace

from adalora_bench.evaluate import _forward_model_for_loss


class TestEvaluationLossModel(unittest.TestCase):
    def test_adapter_loss_uses_underlying_model_with_injected_adapter(self):
        forward_model = object()
        peft_model = SimpleNamespace(base_model=SimpleNamespace(model=forward_model))

        self.assertIs(_forward_model_for_loss(peft_model, adapter_loaded=True), forward_model)

    def test_base_model_loss_uses_model_directly(self):
        model = object()

        self.assertIs(_forward_model_for_loss(model, adapter_loaded=False), model)

    def test_adapter_loss_requires_underlying_model(self):
        with self.assertRaisesRegex(RuntimeError, 'underlying model'):
            _forward_model_for_loss(SimpleNamespace(base_model=object()), adapter_loaded=True)


if __name__ == '__main__':
    unittest.main()
