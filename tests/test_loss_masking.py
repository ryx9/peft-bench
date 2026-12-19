import unittest
from prompt_tuning_bench.formatting import tokenize_example


class _DummyTokenizer:
    eos_token = '<EOS>'

    def __call__(self, text, add_special_tokens=True, truncation=False):
        tokens = [100 + i for i in range(len(text.split()))]
        if add_special_tokens:
            tokens = [1] + tokens
        return {'input_ids': tokens}


class TestLossMasking(unittest.TestCase):
    def test_prompt_tokens_masked_and_response_unmasked(self):
        tok = _DummyTokenizer()
        ex = {'instruction': 'Tell me a joke', 'context': '', 'response': 'Knock knock'}
        out = tokenize_example(ex, tok, max_length=128)
        prompt_len = sum(1 for x in out['labels'] if x == -100)
        resp_len = out['response_tokens_retained']
        self.assertGreater(prompt_len, 0)
        self.assertEqual(resp_len, 2)  # "Knock", "knock<EOS>"
        self.assertEqual(len(out['input_ids']), len(out['labels']))
        self.assertEqual(out['labels'][:prompt_len], [-100] * prompt_len)
        self.assertEqual(out['labels'][prompt_len:], out['input_ids'][prompt_len:])

    def test_truncation_keeps_max_length(self):
        tok = _DummyTokenizer()
        ex = {'instruction': 'word ' * 600, 'context': '', 'response': 'answer ' * 50}
        out = tokenize_example(ex, tok, max_length=64)
        self.assertLessEqual(len(out['input_ids']), 64)
        self.assertEqual(len(out['input_ids']), len(out['labels']))


if __name__ == '__main__':
    unittest.main()
