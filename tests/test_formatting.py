import unittest
from prompt_tuning_bench.formatting import format_example


class TestFormatting(unittest.TestCase):
    def test_format_without_context(self):
        prompt, response = format_example({'instruction': 'Say hi', 'context': '', 'response': 'Hello!'})
        self.assertIn('### Instruction:\nSay hi', prompt)
        self.assertNotIn('### Context:', prompt)
        self.assertTrue(prompt.endswith('### Response:\n'))
        self.assertEqual(response, 'Hello!')

    def test_format_with_context(self):
        prompt, response = format_example({'instruction': 'Summarize', 'context': 'Some text', 'response': 'Summary'})
        self.assertIn('### Context:\nSome text', prompt)
        self.assertEqual(response, 'Summary')

    def test_missing_fields_raise(self):
        with self.assertRaises(ValueError):
            format_example({'instruction': '', 'context': '', 'response': 'ok'})
        with self.assertRaises(ValueError):
            format_example({'instruction': 'ok', 'context': '', 'response': '   '})


if __name__ == '__main__':
    unittest.main()
