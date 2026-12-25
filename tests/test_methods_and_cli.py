import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

from peft_bench.cli import main
from peft_bench.config import load_config
from peft_bench.evaluate import _forward_model_for_loss, generated_ids
from peft_bench.methods import ALL_METHODS, default_run_id, parse_methods, parse_models, parse_seeds
from peft_bench.model import check_trainable_parameters


class _FakeParam:
    def __init__(self, n, requires_grad):
        self._n = n
        self.requires_grad = requires_grad

    def numel(self):
        return self._n


class _FakeModel:
    def __init__(self, named):
        self._named = named

    def parameters(self):
        return [p for _, p in self._named]

    def named_parameters(self):
        return list(self._named)


class _FakeArray:
    """Minimal 2D sliceable tensor stub for testing generated_ids without requiring torch."""

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            r, c = idx
            return _Fake1D(self.rows[r][c])
        return _Fake1D(self.rows[idx])


class _Fake1D:
    def __init__(self, vals):
        self.vals = list(vals)
        self.shape = (len(self.vals),)

    def __eq__(self, other):
        return _FakeBoolSeq([a == b for a, b in zip(self.vals, other.vals)])


class _FakeBoolSeq:
    def __init__(self, flags):
        self._flags = flags

    def all(self):
        return all(self._flags)


class TestMethodsAndCLI(unittest.TestCase):
    def test_parse_methods_defaults_to_all_and_accepts_single_or_lists(self):
        self.assertEqual(parse_methods(None), list(ALL_METHODS))
        self.assertEqual(parse_methods("all"), list(ALL_METHODS))
        self.assertEqual(parse_methods(["all"]), list(ALL_METHODS))
        self.assertEqual(parse_methods("qlora"), ["qlora"])
        self.assertEqual(parse_methods("lora,qlora,prompt-tuning"), ["lora", "qlora", "prompt_tuning"])
        self.assertEqual(parse_methods(["ia3", "AdaLoRA", "ia3"]), ["ia3", "adalora"])
        with self.assertRaises(ValueError):
            parse_methods("nonexistent_method")

    def test_parse_models_and_seeds(self):
        cfg = load_config("configs/benchmark.yaml")
        self.assertEqual(parse_models(None, cfg), ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"])
        self.assertEqual(parse_models(["1.5B"], cfg), ["Qwen/Qwen2.5-1.5B"])
        self.assertEqual(parse_models("3b,1.5b", cfg), ["Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-1.5B"])
        self.assertEqual(parse_seeds(None, cfg), [1])
        self.assertEqual(parse_seeds("1,2", cfg), [1, 2])

    def test_default_run_ids_match_repo_convention(self):
        self.assertEqual(default_run_id("Qwen/Qwen2.5-1.5B", "qlora", 1), "qwen25-15b-qlora-seed-1")
        self.assertEqual(default_run_id("Qwen/Qwen2.5-3B", "prompt_tuning", 1), "qwen25-3b-prompt-tuning-seed-1")
        self.assertEqual(default_run_id("Qwen/Qwen2.5-1.5B", "base"), "base-qwen25-15b")
        self.assertEqual(default_run_id("Qwen/Qwen2.5-1.5B", "ia3", 1, pilot=True), "pilot-qwen25-15b-ia3-s1")

    def test_check_trainable_parameters_enforces_method_prefix(self):
        for method, name in (
            ("lora", "model.layers.0.q_proj.lora_A.weight"),
            ("qlora", "model.layers.0.q_proj.lora_B.weight"),
            ("ia3", "model.layers.0.k_proj.ia3_l"),
            ("adalora", "model.layers.0.q_proj.lora_E"),
            ("prompt_tuning", "prompt_encoder.default.embedding.weight"),
        ):
            good = _FakeModel([("model.embed.weight", _FakeParam(100, False)), (name, _FakeParam(10, True))])
            self.assertEqual(check_trainable_parameters(good, method), (10, 110))

            bad = _FakeModel([("model.embed.weight", _FakeParam(100, True)), (name, _FakeParam(10, True))])
            with self.assertRaises(RuntimeError):
                check_trainable_parameters(bad, method)

    def test_generated_ids_handles_prompt_prefix_and_completion_only(self):
        prompt = _FakeArray([[10, 11, 12]])
        with_prefix = _FakeArray([[10, 11, 12, 99, 100]])
        completion_only = _FakeArray([[99, 100]])
        self.assertEqual(generated_ids(with_prefix, prompt).vals, [99, 100])
        self.assertEqual(generated_ids(completion_only, prompt).vals, [99, 100])

    def test_adalora_loss_model_unwraps_underlying_model(self):
        inner = object()
        wrapped = SimpleNamespace(base_model=SimpleNamespace(model=inner))
        self.assertIs(_forward_model_for_loss(wrapped, "adalora", adapter_loaded=True), inner)
        self.assertIs(_forward_model_for_loss(wrapped, "qlora", adapter_loaded=True), wrapped)
        self.assertIs(_forward_model_for_loss(wrapped, "adalora", adapter_loaded=False), wrapped)

    def test_cli_run_dry_run_defaults_to_all_methods_and_filters_lists(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["run", "--dry-run"])
        self.assertEqual(rc, 0)
        plan_all = json.loads(buf.getvalue())
        self.assertEqual(plan_all["methods"], list(ALL_METHODS))
        self.assertEqual(len(plan_all["jobs"]), 10)  # 5 methods x 2 models x 1 seed

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["run", "--methods", "lora,qlora", "--models", "1.5B", "--dry-run"])
        self.assertEqual(rc, 0)
        plan_sub = json.loads(buf.getvalue())
        self.assertEqual(plan_sub["methods"], ["lora", "qlora"])
        self.assertEqual([j["run_id"] for j in plan_sub["jobs"]], ["qwen25-15b-lora-seed-1", "qwen25-15b-qlora-seed-1"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["list-methods"])
        self.assertEqual(rc, 0)
        listed = json.loads(buf.getvalue())
        self.assertEqual([m["method"] for m in listed["methods"]], list(ALL_METHODS))


if __name__ == "__main__":
    unittest.main()
