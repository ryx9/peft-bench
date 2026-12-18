import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from adalora_bench.train import (
    _latest_trainer_checkpoint,
    _restore_adalora_allocator_state,
    _save_adalora_allocator_state,
    _update_adalora_after_optimizer_step,
)


class TestAdaLoRAResume(unittest.TestCase):
    def test_allocator_update_uses_supplied_optimizer_step(self):
        steps = []
        model = SimpleNamespace(base_model=SimpleNamespace(update_and_allocate=steps.append))

        _update_adalora_after_optimizer_step(model, 17)

        self.assertEqual(steps, [17])

    def test_resume_uses_latest_complete_adalora_checkpoint(self):
        required_files = (
            'trainer_state.json',
            'optimizer.pt',
            'scheduler.pt',
            'rng_state.pth',
            'adalora_rank_allocator.pt',
            'adapter_model.safetensors',
        )
        with tempfile.TemporaryDirectory() as tmp:
            trainer_dir = Path(tmp)
            for step in (50, 100):
                checkpoint = trainer_dir / f'checkpoint-{step}'
                checkpoint.mkdir()
                for filename in required_files:
                    if step == 100 and filename == 'adalora_rank_allocator.pt':
                        continue
                    (checkpoint / filename).touch()

            self.assertEqual(_latest_trainer_checkpoint(trainer_dir), str(trainer_dir / 'checkpoint-50'))
            (trainer_dir / 'checkpoint-100' / 'adalora_rank_allocator.pt').touch()
            self.assertEqual(_latest_trainer_checkpoint(trainer_dir), str(trainer_dir / 'checkpoint-100'))

    def test_allocator_state_round_trips_with_checkpoint(self):
        if importlib.util.find_spec('torch') is None:
            self.skipTest('PyTorch is required to test AdaLoRA checkpoint state')
        import torch

        parameter = torch.nn.Parameter(torch.ones(3))
        allocator = SimpleNamespace(
            ipt={'adapter.lora_E': torch.tensor([1.0, 2.0, 3.0])},
            exp_avg_ipt={'adapter.lora_E': torch.tensor([4.0, 5.0, 6.0])},
            exp_avg_unc={'adapter.lora_E': torch.tensor([7.0, 8.0, 9.0])},
        )
        peft_config = SimpleNamespace(rank_pattern={'adapter.lora_E': [True, False, True]})
        base_model = SimpleNamespace(
            named_parameters=lambda: [('adapter.lora_E', parameter)],
        )
        model = SimpleNamespace(
            base_model=SimpleNamespace(rankallocator=allocator, model=base_model),
            peft_config={'default': peft_config},
            named_parameters=lambda: [('base_model.adapter.lora_E', parameter)],
        )

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_dir = Path(tmp) / 'checkpoint-100'
            _save_adalora_allocator_state(model, checkpoint_dir)
            for name in ('ipt', 'exp_avg_ipt', 'exp_avg_unc'):
                getattr(allocator, name).clear()
            peft_config.rank_pattern = None

            _restore_adalora_allocator_state(
                model,
                checkpoint_dir / 'adalora_rank_allocator.pt',
            )

        self.assertTrue(torch.equal(allocator.ipt['adapter.lora_E'], torch.tensor([1.0, 2.0, 3.0])))
        self.assertTrue(torch.equal(allocator.exp_avg_ipt['adapter.lora_E'], torch.tensor([4.0, 5.0, 6.0])))
        self.assertTrue(torch.equal(allocator.exp_avg_unc['adapter.lora_E'], torch.tensor([7.0, 8.0, 9.0])))
        self.assertEqual(peft_config.rank_pattern, {'adapter.lora_E': [True, False, True]})


if __name__ == '__main__':
    unittest.main()
