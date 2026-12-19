import unittest
from prompt_tuning_bench.data import split_indices


class TestDataSplit(unittest.TestCase):
    def test_split_deterministic_and_disjoint(self):
        s1 = split_indices(15011, seed=2025)
        s2 = split_indices(15011, seed=2025)
        self.assertEqual(s1, s2)
        all_ids = s1['train'] + s1['validation'] + s1['test']
        self.assertEqual(len(all_ids), 15011)
        self.assertEqual(len(set(all_ids)), 15011)
        self.assertEqual(len(s1['train']), 12009)
        self.assertEqual(len(s1['validation']), 1501)
        self.assertEqual(len(s1['test']), 1501)


if __name__ == '__main__':
    unittest.main()
