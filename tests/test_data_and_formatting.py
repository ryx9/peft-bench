import unittest

from peft_bench.data import split_indices
from peft_bench.formatting import format_example, tokenize_example


class _DummyTokenizer:
    eos_token = "<eos>"

    def __call__(self, text, add_special_tokens=True, truncation=False):
        ids = list(range(1, len(text.split()) + 1))
        if add_special_tokens:
            ids = [0] + ids
        return {"input_ids": ids}


class TestDataAndFormatting(unittest.TestCase):
    def test_split_indices_deterministic_and_disjoint(self):
        a = split_indices(15011, seed=2025)
        b = split_indices(15011, seed=2025)
        self.assertEqual(a, b)
        self.assertEqual({k: len(v) for k, v in a.items()}, {"train": 12009, "validation": 1501, "test": 1501})
        all_ids = a["train"] + a["validation"] + a["test"]
        self.assertEqual(len(set(all_ids)), 15011)

    def test_format_example_with_and_without_context(self):
        p_no_ctx, r = format_example({"instruction": "Define PEFT.", "context": "", "response": "Parameter-efficient fine-tuning."})
        self.assertNotIn("### Context:", p_no_ctx)
        self.assertTrue(p_no_ctx.endswith("### Response:\n"))
        self.assertEqual(r, "Parameter-efficient fine-tuning.")

        p_ctx, _ = format_example({"instruction": "Summarize.", "context": "Short text.", "response": "Summary."})
        self.assertIn("### Context:\nShort text.", p_ctx)

    def test_loss_masking_masks_prompt_and_keeps_response(self):
        tok = _DummyTokenizer()
        ex = {"instruction": "What is 2+2?", "context": "", "response": "The answer is four."}
        out = tokenize_example(ex, tok, max_length=512)
        self.assertEqual(len(out["input_ids"]), len(out["labels"]))
        prompt_len = len(out["input_ids"]) - out["response_tokens_retained"]
        self.assertTrue(all(v == -100 for v in out["labels"][:prompt_len]))
        self.assertTrue(all(v != -100 for v in out["labels"][prompt_len:]))
        self.assertFalse(out["truncated"])

    def test_long_prompt_truncation_preserves_response_slot(self):
        tok = _DummyTokenizer()
        ex = {"instruction": " ".join(["word"] * 600), "context": "", "response": "Answer."}
        out = tokenize_example(ex, tok, max_length=64)
        self.assertEqual(len(out["input_ids"]), 64)
        self.assertTrue(out["truncated"])
        self.assertGreaterEqual(out["response_tokens_retained"], 1)


if __name__ == "__main__":
    unittest.main()
